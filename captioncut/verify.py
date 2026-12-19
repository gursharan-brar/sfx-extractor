"""QC checks on every cut. Failures are reported, never silently fixed."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import audio, index

MIN_LEN = 0.15
MAX_LEN = 8.0
START_WIN = 0.005
TAIL_WIN = 0.020
TAIL_DROP_DB = 30.0
GAP_FRAMES = 15  # 150 ms
SECOND_EVENT_DB = 10.0


def _db(seg: np.ndarray) -> float:
    if len(seg) == 0:
        return audio.EPS_DB
    return float(audio.to_db(np.array([np.mean(seg.astype(np.float64) ** 2)]))[0])


def check_event(ev: dict, xm: np.ndarray, sr: int, floor_db: float) -> list[tuple[str, str, float]]:
    """[(check, detail, time_in_reel)]"""
    fails = []
    length = len(xm) / sr
    t0 = ev["start"]
    reasons = ev.get("cut_reason") or ["", ""]
    # Length
    if not (MIN_LEN <= length <= MAX_LEN):
        fails.append(("length", f"{length:.3f}s outside {MIN_LEN}-{MAX_LEN}s", t0))
    if len(xm) == 0:
        return fails
    # Clean start
    head = _db(xm[: int(START_WIN * sr)])
    if head >= floor_db + 6.0 and reasons[0] not in ("onset", "quietest point"):
        fails.append(("clean start", f"first 5 ms at {head:.1f} dB, floor {floor_db:.1f} dB, "
                                     f"start reason '{reasons[0]}'", t0))
    # Tail decays
    env = audio.rms_envelope(xm[:, None] if xm.ndim == 1 else xm)
    peak = float(env.max()) if len(env) else audio.EPS_DB
    tail = _db(xm[-int(TAIL_WIN * sr):])
    if tail > peak - TAIL_DROP_DB and reasons[1] != "quietest point":
        fails.append(("tail decays", f"last 20 ms at {tail:.1f} dB, only {peak - tail:.1f} dB under the peak",
                      ev["end"]))
    # Single event
    quiet = env <= floor_db + 6.0
    seen_sound = False
    run = 0
    for i, q in enumerate(quiet):
        if not q:
            if seen_sound and run >= GAP_FRAMES and env[i] > floor_db + SECOND_EVENT_DB:
                fails.append(("single event", f"second sound after a {run * 10} ms gap",
                              round(t0 + i * audio.HOP_S, 3)))
                break
            seen_sound = True
            run = 0
        else:
            run += 1
    return fails


def verify_pack(library: Path, pack: str) -> list[dict]:
    idx = index.read(library / pack / "index.json")
    floor = float(idx.get("noise_floor_db", -90.0))
    rows = []
    evs = sorted(idx.get("events", []), key=lambda e: e["start"])
    for ev in evs:
        p = library / pack / ev["file"]
        if not p.exists():
            rows.append({"pack": pack, "id": ev["id"], "file": ev["file"], "check": "file",
                         "detail": "WAV missing", "at": ev["start"]})
            continue
        x, sr = audio.load(p)
        for check, detail, at in check_event(ev, audio.mono(x), sr, floor):
            rows.append({"pack": pack, "id": ev["id"], "file": ev["file"], "check": check,
                         "detail": detail, "at": at})
    for a, b in zip(evs, evs[1:]):
        if a["end"] > b["start"] + 1e-4:
            rows.append({"pack": pack, "id": f"{a['id']}/{b['id']}", "file": b["file"], "check": "overlap",
                         "detail": f"{a['id']} ends {a['end']:.3f}s after {b['id']} starts {b['start']:.3f}s",
                         "at": b["start"]})
    return rows


def verify(library: Path, packs: list[str] | None = None) -> tuple[list[dict], int]:
    names = packs or sorted(index.load_library(library))
    rows: list[dict] = []
    total = 0
    for p in names:
        idx_path = library / p / "index.json"
        if not idx_path.exists():
            rows.append({"pack": p, "id": "-", "file": "-", "check": "index", "detail": "no index.json", "at": 0.0})
            continue
        total += len(index.read(idx_path).get("events", []))
        rows.extend(verify_pack(library, p))
    return rows, total
