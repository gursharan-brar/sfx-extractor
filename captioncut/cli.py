"""captioncut command line. Every command prints a short summary table.

Exit codes: 0 ok (including verify findings, which are reported, not fatal),
1 hard failure (missing file, ffmpeg/tesseract error, no captions, bad overrides).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from . import __version__, dedupe as dedupe_mod, index, pipeline, readme as readme_mod, verify as verify_mod
from .util import find_videos, fmt_time, library_root, table, work_root

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Turn sound-effects demo reels into a named SFX library. Local video files only.")

WorkOpt = typer.Option(None, "--work", help="Work folder (default ./work or $CAPTIONCUT_WORK)")
LibOpt = typer.Option(None, "--library", help="Library folder (default ./library or $CAPTIONCUT_LIBRARY)")


def _fail(msg: str) -> None:
    typer.echo(f"error: {msg}", err=True)
    raise typer.Exit(1)


def _seg_table(segs: list[dict]) -> str:
    rows = []
    for s in segs:
        rows.append([s.get("id", s.get("key")), s.get("file", ""), s.get("caption") or s.get("label_on_screen", ""),
                     fmt_time(s["start"]), f"{s['end'] - s['start']:.2f}s",
                     "/".join(s.get("cut_reason") or [s.get("start_reason", ""), s.get("end_reason", "")]),
                     "DO NOT USE" if s.get("do_not_use") else "", s.get("note", "")])
    return table(rows, ["id", "file", "caption", "start", "length", "cut", "flag", "note"])


def _verify_table(rows: list[dict]) -> str:
    return table([[r["pack"], r["id"], r["check"], fmt_time(r["at"]), r["detail"]] for r in rows],
                 ["pack", "id", "check", "at", "detail"])


def _print_extract(r: dict) -> None:
    typer.echo(f"\n== {r['pack']} ({r['video']})")
    if r["status"] == "music_bed":
        typer.echo(f"STOPPED: {r['message']}. Nothing was cut.")
        return
    typer.echo(f"region {r['region']} ({r['region_mode']}); stages re-run: {', '.join(r['stages_run']) or 'none (cached)'}")
    typer.echo(_seg_table(r["segments"]))
    typer.echo(f"{r['sounds']} sounds, {r['flagged']} flagged do_not_use -> {r['library_dir']}")
    if r["uncaptioned"]:
        spans = ", ".join(f"{u['start']:.2f}-{u['end']:.2f}s" for u in r["uncaptioned"])
        typer.echo(f"uncaptioned audio (not cut): {spans}")
    if r["other_packs_flagged"]:
        typer.echo("also flagged in other packs: " + ", ".join(r["other_packs_flagged"]))
    if r["duplicate_of"]:
        typer.echo("DUPLICATE: " + r["dedupe_suggestion"])
    if r["verify_failures"]:
        typer.echo(f"verify: {len(r['verify_failures'])} problem(s)")
        typer.echo(_verify_table(r["verify_failures"]))
    else:
        typer.echo("verify: all cuts pass")
    typer.echo(f"check: {r['work_dir']}/region.png and {r['library_dir']}/contact.png")


@app.command()
def extract(
    reel: Path = typer.Argument(..., exists=True, dir_okay=False, help="A local video file you saved yourself."),
    pack: Optional[str] = typer.Option(None, help="Pack name (default: from the file name)."),
    creator: str = typer.Option("", help="Creator handle, e.g. @mio.avi"),
    prefix: Optional[str] = typer.Option(None, help="File prefix, e.g. p1 (default: next free pN)."),
    region: Optional[str] = typer.Option(None, help="Caption strip y0,y1,x0,x1 in pixels (or fractions)."),
    title: str = typer.Option("", help="Source title, e.g. 'SFX Part 1'."),
    threshold: int = typer.Option(150, help="Binarisation threshold for OCR."),
    psm: int = typer.Option(7, help="tesseract page segmentation mode (7 = one line)."),
    polarity: str = typer.Option("auto", help="Caption text: auto, light (on dark) or dark (on light)."),
    from_stage: Optional[str] = typer.Option(None, "--from", help=f"Force re-run from a stage: {', '.join(pipeline.STAGES)}"),
    work: Optional[Path] = WorkOpt,
    library: Optional[Path] = LibOpt,
    as_json: bool = typer.Option(False, "--json", help="Print the summary as JSON."),
) -> None:
    """Extract one reel into library/<pack>/."""
    opt = pipeline.Options(video=reel, pack=pack or pipeline.pack_name(reel), creator=creator, prefix=prefix,
                           title=title, region=region, work=work_root(work), library=library_root(library),
                           threshold=threshold, psm=psm, polarity=polarity, from_stage=from_stage)
    try:
        r = pipeline.extract(opt)
    except Exception as e:  # noqa: BLE001 - every hard failure becomes exit 1 with a message
        _fail(str(e))
    if as_json:
        typer.echo(json.dumps(r, indent=2, default=str))
    else:
        _print_extract(r)


@app.command("extract-all")
def extract_all(
    folder: Path = typer.Argument(..., exists=True, file_okay=False),
    creator: str = typer.Option("", help="Creator handle for every reel in the folder."),
    threshold: int = typer.Option(150),
    psm: int = typer.Option(7),
    work: Optional[Path] = WorkOpt,
    library: Optional[Path] = LibOpt,
) -> None:
    """One pack per video file in FOLDER; prefixes are assigned automatically."""
    videos = find_videos(folder)
    if not videos:
        _fail(f"no video files in {folder}")
    lib = library_root(library)
    rows, failed = [], 0
    taken: set[str] = set()
    for v in videos:
        name = pipeline.pack_name(v)
        existing = lib / name / "index.json"
        prefix = None
        if existing.exists():
            prefix = index.read(existing).get("prefix")
        if not prefix:
            prefix = pipeline.next_prefix(lib, taken)
        taken.add(prefix)
        opt = pipeline.Options(video=v, pack=name, creator=creator, prefix=prefix, work=work_root(work),
                               library=lib, threshold=threshold, psm=psm)
        try:
            r = pipeline.extract(opt)
            _print_extract(r)
            rows.append([name, prefix, r["status"], r["sounds"], r["flagged"], len(r["verify_failures"]),
                         r["duplicate_of"] or ""])
        except Exception as e:  # noqa: BLE001 - keep going, report at the end
            failed += 1
            typer.echo(f"\n== {name}: FAILED: {e}", err=True)
            rows.append([name, prefix, "FAILED", 0, 0, 0, str(e)[:60]])
    typer.echo("\n" + table(rows, ["pack", "prefix", "status", "sounds", "flagged", "verify", "duplicate/error"]))
    if failed == len(videos):
        raise typer.Exit(1)


@app.command()
def review(pack: str, work: Optional[Path] = WorkOpt, library: Optional[Path] = LibOpt) -> None:
    """Regenerate catalogue.png and contact.png and print the segment table."""
    lib = library_root(library)
    try:
        idx = pipeline.review(pack, work_root(work), lib)
    except Exception as e:  # noqa: BLE001
        _fail(str(e))
    typer.echo(_seg_table(idx["events"]))
    typer.echo(f"wrote {lib / pack / 'catalogue.png'} and {lib / pack / 'contact.png'}")


@app.command()
def verify(pack: Optional[str] = typer.Argument(None), library: Optional[Path] = LibOpt,
           strict: bool = typer.Option(False, help="Exit 1 when any check fails.")) -> None:
    """QC every cut: clean start, tail decay, single event, length, overlap."""
    lib = library_root(library)
    if pack and not (lib / pack / "index.json").exists():
        _fail(f"no pack {pack!r} in {lib}")
    rows, total = verify_mod.verify(lib, [pack] if pack else None)
    if rows:
        typer.echo(_verify_table(rows))
    bad = len({(r["pack"], r["id"]) for r in rows})
    typer.echo(f"{total} cuts checked, {bad} with problems. Fix them with overrides.yaml; nothing was changed.")
    if strict and rows:
        raise typer.Exit(1)


@app.command()
def readme(library: Optional[Path] = LibOpt) -> None:
    """Regenerate library/README.md from the indexes."""
    lib = library_root(library)
    p = readme_mod.write(lib)
    packs = index.load_library(lib)
    typer.echo(table([[k, v.get("creator", ""), len(v.get("events", []))] for k, v in packs.items()],
                     ["pack", "creator", "sounds"]))
    typer.echo(f"wrote {p}")


@app.command()
def dedupe(new_pack: str, work: Optional[Path] = WorkOpt, library: Optional[Path] = LibOpt) -> None:
    """Compare NEW_PACK with every other pack. Reports; never deletes."""
    lib, wk = library_root(library), work_root(work)
    if not (lib / new_pack / "index.json").exists():
        _fail(f"no pack {new_pack!r} in {lib}")
    fps = dedupe_mod.pack_fingerprints(lib, wk, new_pack)
    res = dedupe_mod.compare(fps, lib, wk, exclude=new_pack)
    rows = [[k, v["best_pack"] or "-", v["best_file"] or "-", v["score"],
             "match" if dedupe_mod.is_match(v["score"], v["count"]) else ""] for k, v in res["segments"].items()]
    typer.echo(table(rows, ["file", "closest pack", "closest file", "score", ""]))
    typer.echo(dedupe_mod.suggestion(new_pack, res))


@app.command("list")
def list_(pack: Optional[str] = typer.Argument(None), library: Optional[Path] = LibOpt) -> None:
    """List packs, or the sounds in one pack."""
    lib = library_root(library)
    packs = index.load_library(lib)
    if pack:
        if pack not in packs:
            _fail(f"no pack {pack!r} in {lib}")
        typer.echo(_seg_table(packs[pack]["events"]))
        return
    rows = [[k, v.get("creator", ""), v.get("prefix", ""), len(v.get("events", [])),
             sum(1 for e in v.get("events", []) if e.get("do_not_use")),
             sum(1 for e in v.get("events", []) if str(e.get("licence", "")).startswith("CLEARED"))]
            for k, v in packs.items()]
    typer.echo(table(rows, ["pack", "creator", "prefix", "sounds", "do_not_use", "cleared"]))


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(f"captioncut {__version__}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
