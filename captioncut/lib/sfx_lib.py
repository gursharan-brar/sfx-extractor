"""sfx_lib: load sounds from a captioncut library in mixing code.

Copy this single file into a video project. It needs numpy and soundfile only.

    from sfx_lib import sfx, packs, list_sounds
    gears = sfx("gears")                       # (2, n) float32 at 48 kHz
    slam = sfx("p1_02", gain_db=-6)            # by id, 6 dB quieter
    beep = sfx("beep", pack="mioavi_part2", mono=True)

Gain is the only change this loader can make. There are no pitch, speed,
filter or effect parameters, on purpose: the sounds belong to their creators
and are used as they were made.

The library is found at $SFX_LIBRARY, else ./library, else next to this file.
"""

from __future__ import annotations

import difflib
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
_library: Path | None = None
_cache: dict | None = None


def set_library(path: str | os.PathLike) -> None:
    """Point the loader at a library folder (the one holding <pack>/index.json)."""
    global _library, _cache
    _library = Path(path)
    _cache = None


def library() -> Path:
    if _library is not None:
        return _library
    for cand in [os.environ.get("SFX_LIBRARY"), "library", Path(__file__).resolve().parent / "library",
                 Path(__file__).resolve().parent]:
        if cand and any(Path(cand).glob("*/index.json")):
            return Path(cand)
    return Path(os.environ.get("SFX_LIBRARY", "library"))


def _load() -> dict[str, dict]:
    global _cache
    if _cache is None:
        _cache = {}
        for p in sorted(library().glob("*/index.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            _cache[p.parent.name] = data
    return _cache


def _all(pack: str | None) -> list[tuple[str, dict]]:
    lib = _load()
    if pack is not None and pack not in lib:
        raise KeyError(f"no pack {pack!r} in {library()}; packs: {', '.join(lib) or 'none'}")
    return [(p, ev) for p, idx in lib.items() if pack in (None, p) for ev in idx.get("events", [])]


def _find(key: str, pack: str | None) -> tuple[str, dict]:
    items = _all(pack)
    k = key.strip()
    kl = k.lower()
    tests = [
        ("id", lambda ev: ev.get("id") == k),
        ("file", lambda ev: ev.get("file") == k),
        ("file + .wav", lambda ev: ev.get("file") == k + ".wav"),
        ("caption", lambda ev: (ev.get("label_on_screen") or "").lower() == kl or ev.get("name", "") == kl),
    ]
    if len(k) > 3:
        tests.append(("name contains", lambda ev: kl.replace(" ", "_") in ev.get("name", "")))
    for how, test in tests:
        hits = [(p, ev) for p, ev in items if test(ev)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            names = ", ".join(f"{p}/{ev['file']}" for p, ev in hits[:8])
            raise KeyError(f"{key!r} matches {len(hits)} sounds by {how}: {names}. Pass pack= or an id.")
    pool = {}
    for p, ev in items:
        for s in (ev.get("id"), ev.get("name"), ev.get("label_on_screen"), ev.get("file")):
            if s:
                pool[str(s)] = f"{p}/{ev['file']}"
    close = difflib.get_close_matches(k, list(pool), n=5, cutoff=0.5)
    close += [c for c in difflib.get_close_matches(kl, [s.lower() for s in pool], n=5, cutoff=0.5)
              if c not in close]
    hint = ", ".join(dict.fromkeys(close)) or "none"
    raise KeyError(f"no sound {key!r}{f' in pack {pack!r}' if pack else ''}. Closest: {hint}")


def sfx(key: str, pack: str | None = None, gain_db: float = 0.0, mono: bool = False,
        cleared: bool = False, allow_flagged: bool = False) -> np.ndarray:
    """Return a sound as a (2, n) float32 array at 48 kHz.

    key: id ("p1_06"), file name ("p1_06_gears.wav"), file name without .wav,
         caption ("Gears", any case), or a part of the short name (keys over
         3 characters). Raises KeyError with the closest suggestions.
    gain_db: the only change allowed. mono=True averages the channels and
         returns the same signal on both rows (still shape (2, n)).
    cleared=True refuses sounds whose licence does not start with "CLEARED".
    Sounds marked do_not_use are refused unless allow_flagged=True.
    """
    p, ev = _find(key, pack)
    if cleared and not str(ev.get("licence", "")).startswith("CLEARED"):
        raise PermissionError(f"{p}/{ev['file']} licence is {ev.get('licence')!r}, not CLEARED")
    if ev.get("do_not_use") and not allow_flagged:
        raise PermissionError(f"{p}/{ev['file']} is marked do_not_use ({ev.get('note', '')}); "
                              "pass allow_flagged=True to load it anyway")
    x, sr = sf.read(str(library() / p / ev["file"]), dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{ev['file']} is {sr} Hz; the library is 48 kHz only")
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = x[:, :2].T.copy()
    if mono:
        m = x.mean(axis=0)
        x = np.stack([m, m])
    if gain_db:
        x *= np.float32(10.0 ** (gain_db / 20.0))
    return x.astype(np.float32, copy=False)


def _print(rows: list[list], headers: list[str]) -> None:
    cells = [headers] + [[str(c) for c in r] for r in rows]
    w = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    for n, r in enumerate(cells):
        print("  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip())
        if n == 0:
            print("  ".join("-" * x for x in w))


def packs() -> list[str]:
    """Print and return the packs in the library."""
    lib = _load()
    rows = []
    for name, idx in lib.items():
        evs = idx.get("events", [])
        rows.append([name, idx.get("creator", ""), len(evs), sum(1 for e in evs if e.get("do_not_use")),
                     sum(1 for e in evs if str(e.get("licence", "")).startswith("CLEARED"))])
    _print(rows, ["pack", "creator", "sounds", "do_not_use", "cleared"])
    return list(lib)


def list_sounds(pack: str | None = None) -> list[dict]:
    """Print and return the sounds (optionally in one pack)."""
    items = _all(pack)
    rows = [[p, ev["id"], ev["file"], ev.get("label_on_screen", ""), f"{ev['length']:.2f}s",
             "DO NOT USE" if ev.get("do_not_use") else "", ev.get("licence", "")] for p, ev in items]
    _print(rows, ["pack", "id", "file", "caption", "length", "flag", "licence"])
    return [dict(ev, pack=p) for p, ev in items]
