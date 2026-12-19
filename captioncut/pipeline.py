"""The extraction pipeline. Every stage writes JSON into work/<pack>/ so a run
can resume anywhere and a person can fix one stage without redoing the rest.

Expensive stages (probe, audio, region, ocr) are reused when their inputs have
not changed; everything from `captions` on is cheap and always re-runs, which
is how overrides.yaml is applied on every run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import (align as align_mod, audio, captions as captions_mod, catalogue, classify, cut, dedupe,
               index, ocr, overrides, probe, readme, region as region_mod, verify)
from .util import read_json, sha256_file, write_json

STAGES = ["probe", "audio", "region", "ocr", "captions", "align", "classify", "dedupe",
          "cut", "index", "catalogue", "readme", "verify"]


class PipelineError(RuntimeError):
    """A hard failure: nothing sensible can be written."""


@dataclass
class Options:
    video: Path
    pack: str
    creator: str = ""
    prefix: str | None = None
    title: str = ""
    region: str | None = None
    work: Path = Path("work")
    library: Path = Path("library")
    threshold: int = ocr.DEFAULT_BIN_THRESHOLD
    psm: int = 7
    polarity: str = "auto"
    from_stage: str | None = None
    log: list[str] = field(default_factory=list)


def used_prefixes(library: Path, exclude: str | None = None) -> dict[str, str]:
    out = {}
    for pack, idx in index.load_library(library).items():
        if pack == exclude:
            continue
        p = idx.get("prefix") or (idx["events"][0]["id"].rsplit("_", 1)[0] if idx.get("events") else None)
        if p:
            out[p] = pack
    return out


def next_prefix(library: Path, taken: set[str] | None = None) -> str:
    used = set(used_prefixes(library)) | (taken or set())
    k = 1
    while f"p{k}" in used:
        k += 1
    return f"p{k}"


def pack_name(path: Path) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", path.stem.lower()).strip("_")
    return s or "pack"


def _say(opt: Options, msg: str) -> None:
    opt.log.append(msg)


def extract(opt: Options) -> dict:
    video_path = Path(opt.video)
    if not video_path.exists():
        raise PipelineError(f"no such file: {video_path}")
    if opt.from_stage and opt.from_stage not in STAGES:
        raise PipelineError(f"unknown stage {opt.from_stage!r}; stages: {', '.join(STAGES)}")
    wd = Path(opt.work) / opt.pack
    ld = Path(opt.library) / opt.pack
    wd.mkdir(parents=True, exist_ok=True)
    ov_path = wd / "overrides.yaml"
    overrides.ensure_template(ov_path)
    try:
        ov = overrides.load(ov_path)
    except (overrides.OverrideError, Exception) as e:  # noqa: BLE001
        raise PipelineError(f"overrides.yaml: {e}") from e
    state_path = wd / "state.json"
    state = read_json(state_path) if state_path.exists() else {}
    force = STAGES.index(opt.from_stage) if opt.from_stage else len(STAGES)
    ran: list[str] = []

    def need(stage: str, key: str, outputs: list[Path]) -> bool:
        if STAGES.index(stage) >= force or state.get(stage) != key or not all(p.exists() for p in outputs):
            state[stage] = key
            ran.append(stage)
            return True
        return False

    # 1. probe -------------------------------------------------------------------
    sha = sha256_file(video_path)
    meta_p = wd / "meta.json"
    if need("probe", sha, [meta_p]):
        meta = probe.probe(video_path)
        meta["sha256"] = sha
        if not meta["audio_streams"]:
            raise PipelineError(f"{video_path.name} has no audio stream")
        if not meta["width"]:
            raise PipelineError(f"{video_path.name} has no video stream")
        write_json(meta_p, meta)
    meta = read_json(meta_p)
    meta["file"] = str(video_path.resolve())  # the reel may have moved since
    write_json(meta_p, meta)

    # 2. audio -------------------------------------------------------------------
    wav = wd / "audio.wav"
    env_p, onsets_p = wd / "envelope.npy", wd / "onsets.json"
    if need("audio", sha, [wav, env_p, onsets_p]) or "probe" in ran:
        audio.extract_wav(video_path, wav)
        x, sr = audio.load(wav)
        env = audio.rms_envelope(x)
        floor = audio.noise_floor(env)
        ons = audio.detect_onsets(x, env, floor)
        np.save(env_p, env)
        write_json(onsets_p, {"hop_s": audio.HOP_S, "noise_floor_db": round(floor, 2),
                              "duration": len(x) / sr, "onsets": ons})
    x, sr = audio.load(wav)
    env = np.load(env_p)
    ons_data = read_json(onsets_p)
    floor = float(ons_data["noise_floor_db"])
    onsets = ons_data["onsets"]
    duration = len(x) / sr

    # 3. region ------------------------------------------------------------------
    forced = ov.get("region") or opt.region
    region_p = wd / "region.json"
    rkey = f"{sha}|{json.dumps(forced)}|{opt.threshold}"
    if need("region", rkey, [region_p, wd / "region.png"]):
        if forced:
            r = region_mod.parse_region(forced, meta["width"], meta["height"])
            rinfo = {"region": r, "mode": "override" if ov.get("region") else "manual"}
        else:
            try:
                rinfo = region_mod.auto_region(video_path, meta, threshold=opt.threshold)
            except region_mod.RegionError as e:
                raise PipelineError(f"caption region: {e}") from e
        write_json(region_p, rinfo)
        region_mod.draw_region(video_path, rinfo["region"], meta, wd / "region.png",
                               label=f"{rinfo['mode']} region {rinfo['region']}")
    rinfo = read_json(region_p)
    reg = rinfo["region"]

    # 4. ocr ---------------------------------------------------------------------
    ocr_p = wd / "ocr.json"
    okey = f"{rkey}|{reg}|{opt.psm}|{opt.polarity}"
    if need("ocr", okey, [ocr_p]) or "region" in ran:
        readings = ocr.run_ocr(video_path, reg, meta, threshold=opt.threshold, psm=opt.psm, polarity=opt.polarity)
        write_json(ocr_p, readings)
    readings = read_json(ocr_p)

    # 5. captions ----------------------------------------------------------------
    caps = captions_mod.build_runs(readings, step=ocr.OCR_STEP_S, rename=overrides.rename_map(ov))
    write_json(wd / "captions.json", caps)

    bed = classify.music_bed(caps, x, env)
    if bed["music_bed"]:
        write_json(wd / "classify.json", {"music_bed": bed})
        write_json(state_path, state)
        return _summary(opt, meta, rinfo, [], status="music_bed", message=bed["message"], ran=ran)
    if not caps:
        write_json(state_path, state)
        raise PipelineError(f"no captions found in region {reg}: open {wd / 'region.png'} and set "
                            f"region in {ov_path} or pass --region")

    # 6. align -------------------------------------------------------------------
    al = align_mod.align(caps, x, env, floor, onsets, duration)
    try:
        segs, ov_log = overrides.apply_segments(al["segments"], ov, audio.mono(x), duration)
    except overrides.OverrideError as e:
        raise PipelineError(f"overrides.yaml: {e}") from e
    write_json(wd / "segments.json", {"floor_db": floor, "segments": segs, "uncaptioned": al["uncaptioned"],
                                      "overrides": ov_log})

    # 7. classify ------------------------------------------------------------------
    cl = classify.classify(segs, opt.pack, opt.creator, x, Path(opt.library), Path(opt.work))
    try:
        cl["overrides"] = overrides.apply_flags(segs, ov)
    except overrides.OverrideError as e:
        raise PipelineError(f"overrides.yaml: {e}") from e
    cl["music_bed"] = bed
    write_json(wd / "classify.json", cl)

    # 8. dedupe ------------------------------------------------------------------
    fps_new = dedupe.segment_fingerprints(x, [s for s in segs if s.get("kind") == "caption"])
    dd = dedupe.compare(fps_new, Path(opt.library), Path(opt.work), exclude=opt.pack)
    dd["suggestion"] = dedupe.suggestion(opt.pack, dd)
    write_json(wd / "dedupe.json", dd)

    # 9. cut ---------------------------------------------------------------------
    prefix = opt.prefix
    old_idx = index.read(ld / "index.json") if (ld / "index.json").exists() else None
    if not prefix:
        prefix = (old_idx or {}).get("prefix") or state.get("prefix") or next_prefix(Path(opt.library))
    clash = used_prefixes(Path(opt.library), exclude=opt.pack).get(prefix)
    if clash:
        raise PipelineError(f"prefix {prefix!r} is already used by pack {clash!r}; pick another with --prefix")
    state["prefix"] = prefix
    segs = cut.number_segments(segs, prefix)
    stale = [e["file"] for e in (old_idx or {}).get("events", [])]
    cut.write_cuts(wav, segs, ld, stale=stale)

    # 10. index ------------------------------------------------------------------
    title = opt.title or (old_idx or {}).get("source_title") or video_path.stem
    creator = opt.creator or (old_idx or {}).get("creator", "")
    idx = index.build(opt.pack, creator, title, sha, reg, segs, previous=old_idx, extra={
        "prefix": prefix, "duration": round(duration, 3), "sample_rate": sr,
        "noise_floor_db": round(floor, 2), "uncaptioned": al["uncaptioned"],
        "duplicate_of": dd["duplicate_of"],
    })
    index.write(ld / "index.json", idx)

    # 11. catalogue ----------------------------------------------------------------
    events = _catalogue_events(idx, segs)
    title_line = f"{opt.pack}  ({creator or 'unknown creator'})  {title}"
    catalogue.catalogue(wav, events, ld / "catalogue.png", title_line, str(video_path), meta.get("fps", 0), reg)
    catalogue.contact_sheet(wav, events, ld / "contact.png", title_line, str(video_path), meta.get("fps", 0), reg)

    # 12. readme -------------------------------------------------------------------
    readme.write(Path(opt.library))

    # 13. verify -------------------------------------------------------------------
    fails = verify.verify_pack(Path(opt.library), opt.pack)
    write_json(wd / "verify.json", fails)
    write_json(state_path, state)
    return _summary(opt, meta, rinfo, segs, status="ok", ran=ran, dedupe_info=dd, classify_info=cl,
                    verify_fails=fails, uncaptioned=al["uncaptioned"], prefix=prefix)


def _catalogue_events(idx: dict, segs: list[dict]) -> list[dict]:
    by_id = {s["id"]: s for s in segs}
    out = []
    for ev in idx["events"]:
        e = dict(ev)
        s = by_id.get(ev["id"], {})
        e["caption_start"] = s.get("caption_start")
        e["caption_end"] = s.get("caption_end")
        out.append(e)
    return out


def review(pack: str, work: Path, library: Path) -> dict:
    """Regenerate catalogue.png and contact.png from the library + work folders."""
    ld, wd = library / pack, work / pack
    idx = index.read(ld / "index.json")
    meta = read_json(wd / "meta.json") if (wd / "meta.json").exists() else {}
    segs = read_json(wd / "segments.json")["segments"] if (wd / "segments.json").exists() else []
    if segs and "id" not in segs[0]:
        segs = cut.number_segments(segs, idx.get("prefix", "p"))
    wav = wd / "audio.wav"
    if not wav.exists():
        raise PipelineError(f"{wav} is missing: re-run `captioncut extract` for {pack}")
    events = _catalogue_events(idx, segs)
    title = f"{pack}  ({idx.get('creator') or 'unknown creator'})  {idx.get('source_title', '')}"
    catalogue.catalogue(wav, events, ld / "catalogue.png", title, meta.get("file"), meta.get("fps", 0), idx["region"])
    catalogue.contact_sheet(wav, events, ld / "contact.png", title, meta.get("file"), meta.get("fps", 0), idx["region"])
    return idx


def _summary(opt: Options, meta: dict, rinfo: dict, segs: list[dict], status: str, ran: list[str],
             message: str = "", dedupe_info: dict | None = None, classify_info: dict | None = None,
             verify_fails: list | None = None, uncaptioned: list | None = None, prefix: str | None = None) -> dict:
    return {
        "pack": opt.pack,
        "prefix": prefix,
        "status": status,
        "message": message,
        "video": str(opt.video),
        "duration": meta.get("duration"),
        "region": rinfo.get("region"),
        "region_mode": rinfo.get("mode"),
        "stages_run": ran,
        "segments": segs,
        "sounds": len(segs),
        "flagged": sum(1 for s in segs if s.get("do_not_use")),
        "duplicate_of": (dedupe_info or {}).get("duplicate_of"),
        "dedupe_suggestion": (dedupe_info or {}).get("suggestion", ""),
        "other_packs_flagged": (classify_info or {}).get("other_packs_flagged", []),
        "verify_failures": verify_fails or [],
        "uncaptioned": uncaptioned or [],
        "work_dir": str(Path(opt.work) / opt.pack),
        "library_dir": str(Path(opt.library) / opt.pack),
    }
