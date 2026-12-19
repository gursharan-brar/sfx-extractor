"""Match each caption run to its sound and choose the cut points.

Start: first onset in [caption.start - 0.4 s, caption.start + 0.3 s], else the
       point where RMS first rises 6 dB above the floor ("fallback").
End:   where RMS falls back to floor + 3 dB and stays there for 50 ms, searched
       up to the next sound's start ("silence gap"). If the next sound begins
       first (back to back) both cuts go at the RMS minimum in
       [next.start - 0.25 s, next.start + 0.1 s] ("quietest point").
Both cut points are snapped to the nearest zero crossing within 2 ms.
"""

from __future__ import annotations

import numpy as np

from . import audio
from .audio import HOP, SR

ONSET_BEFORE = 0.4
ONSET_AFTER = 0.3
RISE_DB = 6.0
QUIET_DB = 3.0
QUIET_HOLD_FRAMES = 5  # 50 ms
B2B_BEFORE = 0.25
B2B_AFTER = 0.1
SWELL_MAX = 1.0  # how far before the caption a swell may be followed back


def _frame(t: float) -> int:
    return int(np.floor(t * SR / HOP))


def _t(frame: int) -> float:
    return frame * HOP / SR


def _first_quiet(env: np.ndarray, f0: int, f1: int, thr: float) -> int | None:
    quiet = env <= thr
    f1 = min(f1, len(env))
    for f in range(max(0, f0), f1):
        if quiet[f] and quiet[f:f + QUIET_HOLD_FRAMES].all() and f + QUIET_HOLD_FRAMES <= len(env):
            return f
    return None


def _walk_back(env: np.ndarray, f: int, floor_db: float, f_min: int) -> int:
    """Move a start back over a swell that leads into it: while the energy before
    it is above floor + 3 dB and was not louder 50 ms earlier (still rising, not
    the decaying tail of the sound before)."""
    sm = np.convolve(env, np.ones(5) / 5, mode="same")
    g = f
    while g - 1 >= max(5, f_min) and sm[g - 1] > floor_db + QUIET_DB and sm[g - 6] <= sm[g - 1] + 1.0:
        g -= 1
    return g


def _rise_from_floor(env: np.ndarray, f0: int, f1: int, thr: float, quiet: float) -> int | None:
    """Energy rising out of the floor: an upward crossing of `thr` with a quiet
    frame (<= `quiet`) in the 100 ms before it. Ringing from the sound before
    does not count."""
    for f in range(max(1, f0), min(f1, len(env))):
        if env[f] > thr and env[f - 1] <= thr and env[max(0, f - 10):f].min() <= quiet:
            return f
    return None


def energy_regions(env: np.ndarray, floor_db: float, min_len_s: float = 0.05,
                   bridge_s: float = 0.1) -> list[tuple[float, float]]:
    loud = env > floor_db + RISE_DB
    regions = []
    f = 0
    n = len(env)
    while f < n:
        if loud[f]:
            g = f
            while g < n and loud[g]:
                g += 1
            regions.append([f, g])
            f = g
        else:
            f += 1
    merged: list[list[int]] = []
    for a, b in regions:
        if merged and _t(a - merged[-1][1]) <= bridge_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(_t(a), _t(b)) for a, b in merged if _t(b - a) >= min_len_s]


def align(captions: list[dict], x: np.ndarray, env: np.ndarray, floor_db: float,
          onsets: list[dict], duration: float) -> dict:
    xm = audio.mono(x)
    onset_ts = [o["t"] for o in onsets]
    n = len(captions)
    starts: list[float] = []
    start_reason: list[str] = []
    notes: list[list[str]] = [[] for _ in captions]
    prev = -1.0
    for i, c in enumerate(captions):
        cand = [t for t in onset_ts if c["start"] - ONSET_BEFORE <= t <= c["start"] + ONSET_AFTER and t > prev + 0.05]
        f_min = max(_frame(prev) + 5, _frame(max(0.0, c["start"] - SWELL_MAX)))
        if cand:
            f = _frame(cand[0])
            g = _walk_back(env, f, floor_db, f_min)
            t = audio.refine_attack(xm, _t(g))
            if f - g >= 5:
                notes[i].append(f"starts {_t(f - g):.2f}s before its attack (swell)")
            reason = "onset"
        else:
            f0, f1 = _frame(max(0.0, c["start"] - ONSET_BEFORE)), _frame(c["end"])
            f = _rise_from_floor(env, f0, f1, floor_db + RISE_DB, floor_db + QUIET_DB)
            if f is not None:
                t = audio.refine_attack(xm, _t(_walk_back(env, f, floor_db, max(f_min, f0))))
                notes[i].append("no onset near caption; started where energy rises")
            else:
                t = c["start"]
                notes[i].append("no sound found under this caption")
            reason = "fallback"
        t = max(t, prev + 0.01)
        starts.append(t)
        start_reason.append(reason)
        prev = t

    ends: list[float] = [0.0] * n
    end_reason: list[str] = [""] * n
    for i in range(n):
        s = starts[i]
        limit = starts[i + 1] if i + 1 < n else duration
        fs = _frame(s)
        fl = _frame(limit)
        loud = np.nonzero(env[fs:max(fs + 1, fl)] > floor_db + RISE_DB)[0]
        f_from = fs + int(loud[0]) if len(loud) else fs
        q = _first_quiet(env, f_from, fl, floor_db + QUIET_DB)
        if q is not None:
            e = min(audio.refine_release(xm, _t(q), floor_db), limit)
            ends[i], end_reason[i] = e, "silence gap"
        elif i + 1 < n:
            nxt = starts[i + 1]
            b = audio.quietest_point(xm, env, max(s + 0.05, nxt - B2B_BEFORE), nxt + B2B_AFTER)
            ends[i], end_reason[i] = b, "quietest point"
            starts[i + 1], start_reason[i + 1] = b, "quietest point"
        else:
            ends[i], end_reason[i] = duration, "fallback"
            notes[i].append("sound runs to the end of the reel")

    segments = []
    for i, c in enumerate(captions):
        a = audio.snap_zero(xm, starts[i])
        b = audio.snap_zero(xm, ends[i])
        if b <= a:
            b = min(duration, a + 0.01)
            notes[i].append("empty cut")
        segments.append({
            "key": str(c["n"]),
            "caption": c["text"],
            "ocr_text": c.get("ocr_text", c["text"]),
            "caption_start": c["start"],
            "caption_end": c["end"],
            "start": round(a, 5),
            "end": round(b, 5),
            "length": round(b - a, 5),
            "start_reason": start_reason[i],
            "end_reason": end_reason[i],
            "ocr_conf": c.get("conf", 0),
            "kind": "caption",
            "do_not_use": False,
            "note": "; ".join(notes[i]),
        })

    # Sound with no caption over it.
    covered_to = max((s["end"] for s in segments), default=0.0)
    uncaptioned = []
    trailing = []
    for a, b in energy_regions(env, floor_db):
        inside = any(a < s["end"] - 0.02 and b > s["start"] + 0.02 for s in segments)
        if inside:
            continue
        if a >= covered_to - 0.01:
            trailing.append((a, b))
        else:
            uncaptioned.append({"start": round(a, 3), "end": round(b, 3)})
    if trailing:
        a = audio.snap_zero(xm, audio.refine_attack(xm, trailing[0][0]))
        a = max(a, covered_to)
        fq = _first_quiet(env, _frame(trailing[-1][1]) - 1, len(env), floor_db + QUIET_DB)
        b = audio.refine_release(xm, _t(fq), floor_db) if fq is not None else duration
        b = audio.snap_zero(xm, min(b, duration))
        segments.append({
            "key": "outro", "caption": "", "ocr_text": "",
            "caption_start": None, "caption_end": None,
            "start": round(a, 5), "end": round(b, 5), "length": round(b - a, 5),
            "start_reason": "onset", "end_reason": "silence gap" if fq is not None else "fallback",
            "ocr_conf": 0, "kind": "outro", "do_not_use": False,
            "note": "uncaptioned audio after the last caption",
        })
    return {"segments": segments, "uncaptioned": uncaptioned, "floor_db": floor_db}
