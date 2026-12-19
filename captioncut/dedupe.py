"""Audio fingerprints (log-mel peak pairs) to catch duplicate reels and repeated stings.

Fingerprints are invariant to gain and time offset, so a re-upload of the same
reel at a different level, trimmed differently, still matches. Simple tonal
sounds (a beep, a decaying sine) produce too few spectral peaks to hash, so for
those the pooled log-mel shape is compared by normalised cross-correlation.
Nothing is ever deleted here: duplicates are reported with a suggestion.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import resample_poly

from . import audio, index
from .util import read_json, write_json

FP_SR = 16000
N_FFT = 1024
FP_HOP = 256
N_MELS = 64
FAN_OUT = 5
MAX_DT = 32
MAX_DF = 12
MATCH_SCORE = 0.2
MATCH_MIN = 5
DUPLICATE_FRACTION = 0.5


def _mel_fb(sr: int = FP_SR, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = 50.0,
            fmax: float | None = None) -> np.ndarray:
    fmax = fmax or sr / 2
    mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)  # noqa: E731
    imel = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)  # noqa: E731
    pts = imel(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        l, c, r = pts[i], pts[i + 1], pts[i + 2]
        up = (bins - l) / max(c - l, 1e-9)
        down = (r - bins) / max(r - c, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


_FB = None


def logmel(x_mono: np.ndarray, sr: int = audio.SR) -> np.ndarray:
    global _FB
    if _FB is None:
        _FB = _mel_fb()
    y = resample_poly(x_mono.astype(np.float64), FP_SR, sr) if sr != FP_SR else x_mono.astype(np.float64)
    if len(y) < N_FFT:
        y = np.concatenate([y, np.zeros(N_FFT - len(y))])
    n = 1 + (len(y) - N_FFT) // FP_HOP
    idx = np.arange(N_FFT)[None, :] + (np.arange(n) * FP_HOP)[:, None]
    spec = np.abs(np.fft.rfft(y[idx] * np.hanning(N_FFT)[None, :], axis=1)) ** 2
    return 10.0 * np.log10(_FB @ spec.T + 1e-10)  # (mels, frames)


SHAPE_POOL = 2          # 2 x 16 ms frames
SHAPE_RANGE_DB = 60.0
SHAPE_MATCH = 0.92
FEW_HASHES = 30


def shape(S: np.ndarray) -> np.ndarray:
    """Log-mel pooled to ~32 ms, clipped to 60 dB under its peak (gain-free)."""
    n = S.shape[1] // SHAPE_POOL * SHAPE_POOL
    if n == 0:
        return np.zeros((S.shape[0], 0))
    P = S[:, :n].reshape(S.shape[0], -1, SHAPE_POOL).max(axis=2)
    return np.maximum(P - P.max(), -SHAPE_RANGE_DB)


def shape_corr(a: np.ndarray, b: np.ndarray, min_overlap: float = 0.8) -> float:
    """Best Pearson correlation over time offsets, overlap >= 80 % of the shorter."""
    if a.shape[1] == 0 or b.shape[1] == 0:
        return 0.0
    if a.shape[1] > b.shape[1]:
        a, b = b, a
    la, lb = a.shape[1], b.shape[1]
    need = max(1, int(np.ceil(min_overlap * la)))
    best = 0.0
    for off in range(-(la - need), lb - need + 1):
        a0, b0 = max(0, -off), max(0, off)
        n = min(la - a0, lb - b0)
        if n < need:
            continue
        x = a[:, a0:a0 + n].ravel()
        y = b[:, b0:b0 + n].ravel()
        x = x - x.mean()
        y = y - y.mean()
        d = float(np.sqrt((x * x).sum() * (y * y).sum()))
        if d > 0:
            best = max(best, float((x * y).sum()) / d)
    return best


def fingerprint(x_mono: np.ndarray, sr: int = audio.SR) -> dict:
    """{"h": [(hash, anchor_frame)], "m": pooled log-mel shape, "len": seconds}"""
    S = logmel(x_mono, sr)
    return {"h": _hashes(S), "m": np.round(shape(S), 1).tolist(), "len": round(len(x_mono) / sr, 3)}


def _hashes(S: np.ndarray) -> list[tuple[int, int]]:
    if S.size == 0:
        return []
    top = float(S.max())
    floor = float(np.median(S))
    peaks_mask = (S == maximum_filter(S, size=(5, 7))) & (S > max(top - 50.0, floor + 6.0))
    fs, ts = np.nonzero(peaks_mask)
    order = np.argsort(ts, kind="stable")
    fs, ts = fs[order], ts[order]
    hashes: list[tuple[int, int]] = []
    for i in range(len(ts)):
        made = 0
        for j in range(i + 1, len(ts)):
            dt = ts[j] - ts[i]
            if dt < 1:
                continue
            if dt > MAX_DT or made >= FAN_OUT:
                break
            df = int(fs[j]) - int(fs[i])
            if abs(df) > MAX_DF:
                continue
            hashes.append(((int(fs[i]) << 16) | (int(fs[j]) << 8) | int(dt), int(ts[i])))
            made += 1
    return hashes


def match(q: dict, r: dict) -> tuple[float, int]:
    """(score 0..1, evidence count). Peak-pair hashes first; shape for hash-poor sounds."""
    score, count = match_hashes(q["h"], r["h"])
    if is_match(score, count):
        return score, count
    if min(len(q["h"]), len(r["h"])) < FEW_HASHES and q.get("len") and r.get("len"):
        ratio = q["len"] / r["len"]
        if 0.8 <= ratio <= 1.25:
            c = shape_corr(np.asarray(q["m"]), np.asarray(r["m"]))
            if c >= SHAPE_MATCH:
                return c, MATCH_MIN
    return score, count


def match_hashes(query: list, ref: list) -> tuple[float, int]:
    """(score 0..1, aligned hash count)."""
    if not query or not ref:
        return 0.0, 0
    table = defaultdict(list)
    for h, t in ref:
        table[int(h)].append(t)
    offsets: Counter = Counter()
    for h, t in query:
        for rt in table.get(int(h), ()):
            offsets[rt - t] += 1
    if not offsets:
        return 0.0, 0
    best = offsets.most_common(1)[0][1]
    return best / min(len(query), len(ref)), best


def is_match(score: float, count: int) -> bool:
    return score >= MATCH_SCORE and count >= MATCH_MIN


# ------------------------------------------------------------------ library side

def _cache_path(work: Path, pack: str) -> Path:
    return work / "_fingerprints" / f"{pack}.json"


def pack_fingerprints(library: Path, work: Path, pack: str, idx: dict | None = None) -> dict[str, list]:
    """Fingerprints of every event WAV in a library pack, cached by file size + mtime."""
    idx = idx or index.read(library / pack / "index.json")
    cache_file = _cache_path(work, pack)
    cache = read_json(cache_file) if cache_file.exists() else {}
    out, dirty = {}, False
    for ev in idx.get("events", []):
        p = library / pack / ev["file"]
        if not p.exists():
            continue
        st = p.stat()
        stamp = f"{st.st_size}:{int(st.st_mtime)}"
        hit = cache.get(ev["file"])
        if hit and hit.get("stamp") == stamp and isinstance(hit.get("fp"), dict):
            out[ev["file"]] = hit["fp"]
            continue
        x, sr = audio.load(p)
        fp = fingerprint(audio.mono(x), sr)
        cache[ev["file"]] = {"stamp": stamp, "fp": fp}
        out[ev["file"]] = fp
        dirty = True
    if dirty:
        write_json(cache_file, cache)
    return out


def compare(new_fps: dict[str, list], library: Path, work: Path, exclude: str | None = None,
            only_packs: list[str] | None = None) -> dict:
    """Compare named fingerprints against every other pack in the library."""
    packs = index.load_library(library)
    results = {k: {"best_pack": None, "best_file": None, "score": 0.0, "count": 0} for k in new_fps}
    per_pack: Counter = Counter()
    for pack, idx in packs.items():
        if pack == exclude or (only_packs is not None and pack not in only_packs):
            continue
        ref = pack_fingerprints(library, work, pack, idx)
        hit_this_pack = set()
        for name, fp in new_fps.items():
            for rfile, rfp in ref.items():
                score, count = match(fp, rfp)
                if score > results[name]["score"]:
                    results[name] = {"best_pack": pack, "best_file": rfile, "score": round(score, 3), "count": count}
                if is_match(score, count):
                    hit_this_pack.add(name)
        per_pack[pack] = len(hit_this_pack)
    n = max(1, len(new_fps))
    duplicate_of = None
    if per_pack:
        pack, hits = per_pack.most_common(1)[0]
        if hits / n >= DUPLICATE_FRACTION and hits >= 2:
            duplicate_of = pack
    return {
        "segments": results,
        "matches_per_pack": dict(per_pack),
        "duplicate_of": duplicate_of,
        "fraction": round(per_pack[duplicate_of] / n, 3) if duplicate_of else 0.0,
    }


def segment_fingerprints(x: np.ndarray, segments: list[dict], sr: int = audio.SR) -> dict[str, list]:
    xm = audio.mono(x)
    out = {}
    for s in segments:
        a, b = int(s["start"] * sr), int(s["end"] * sr)
        out[s["key"]] = fingerprint(xm[a:b], sr)
    return out


def suggestion(new_pack: str, dup: dict) -> str:
    if not dup.get("duplicate_of"):
        return f"{new_pack}: no duplicate found"
    old = dup["duplicate_of"]
    return (f"{new_pack} looks like a duplicate of {old} ({dup['fraction']:.0%} of its sounds match). "
            f"Nothing was deleted. If the new copy is better, remove library/{old} yourself "
            f"after checking, or delete library/{new_pack} to keep the old one.")


def dumps(d: dict) -> str:
    return json.dumps(d, indent=2)
