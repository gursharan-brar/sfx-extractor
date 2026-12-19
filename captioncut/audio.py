"""Audio extraction and analysis.

Everything here *reads* audio. Nothing changes the samples: the WAV that
`extract_wav` writes is the reel's own audio, decoded to 48 kHz / 24-bit /
stereo with no filters, and the cut files are byte slices of it.

All analysis runs on 10 ms frames with numpy.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
HOP_S = 0.010
HOP = int(SR * HOP_S)  # 480 samples
EPS_DB = -120.0


class AudioError(RuntimeError):
    pass


# --------------------------------------------------------------------------- I/O

def extract_wav(video: str | Path, out: str | Path, stream: int = 0) -> Path:
    """Decode the reel's audio to 48 kHz, 24-bit, stereo WAV at its original level."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video), "-map", f"0:a:{stream}", "-vn",
        "-ac", "2", "-ar", str(SR), "-c:a", "pcm_s24le", str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise AudioError(f"ffmpeg could not decode audio from {video}: {res.stderr.strip()}")
    return out


def load(path: str | Path) -> tuple[np.ndarray, int]:
    """Load as float32, shape (n, channels)."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x, sr


def load_int(path: str | Path) -> tuple[np.ndarray, int]:
    """Load as int32 so slices can be written back bit-exact."""
    x, sr = sf.read(str(path), dtype="int32", always_2d=True)
    return x, sr


def mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim == 2 else x


# ---------------------------------------------------------------------- envelope

def to_db(power: np.ndarray) -> np.ndarray:
    return np.maximum(10.0 * np.log10(np.maximum(power, 1e-12)), EPS_DB)


def rms_envelope(x: np.ndarray, hop: int = HOP) -> np.ndarray:
    """RMS in dBFS per non-overlapping frame. Frame i covers [i*hop, (i+1)*hop)."""
    p = (x.astype(np.float64) ** 2).mean(axis=1) if x.ndim == 2 else x.astype(np.float64) ** 2
    n = int(np.ceil(len(p) / hop))
    if n == 0:
        return np.zeros(0)
    pad = n * hop - len(p)
    if pad:
        p = np.concatenate([p, np.full(pad, p[-1] if len(p) else 0.0)])
    return to_db(p.reshape(n, hop).mean(axis=1))


def noise_floor(env_db: np.ndarray, pct: float = 20.0) -> float:
    if len(env_db) == 0:
        return EPS_DB
    return float(np.percentile(env_db, pct))


def short_rms_db(x_mono: np.ndarray, centre: int, sr: int = SR, win_ms: float = 5.0) -> float:
    h = max(1, int(sr * win_ms / 2000))
    a, b = max(0, centre - h), min(len(x_mono), centre + h)
    if b <= a:
        return EPS_DB
    seg = x_mono[a:b].astype(np.float64)
    return float(to_db(np.array([np.mean(seg ** 2)]))[0])


def fine_curve(x_mono: np.ndarray, t0: float, t1: float, sr: int = SR,
               step_ms: float = 1.0, win_ms: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """5 ms RMS sampled every 1 ms between t0 and t1 (seconds)."""
    t0 = max(0.0, t0)
    t1 = min(len(x_mono) / sr, t1)
    if t1 <= t0:
        return np.zeros(0), np.zeros(0)
    ts = np.arange(t0, t1, step_ms / 1000.0)
    sq = np.concatenate([[0.0], np.cumsum(x_mono.astype(np.float64) ** 2)])
    h = max(1, int(sr * win_ms / 2000))
    c = (ts * sr).astype(int)
    a = np.clip(c - h, 0, len(x_mono))
    b = np.clip(c + h, 0, len(x_mono))
    n = np.maximum(b - a, 1)
    return ts, to_db((sq[b] - sq[a]) / n)


# ------------------------------------------------------------------------ onsets

def _stft_mag(x_mono: np.ndarray, hop: int = HOP, n_fft: int = 1024) -> np.ndarray:
    """Magnitude frames aligned with the envelope: frame i is centred on i*hop + hop/2."""
    n = int(np.ceil(len(x_mono) / hop))
    pad_l = n_fft // 2 - hop // 2
    xp = np.concatenate([np.zeros(pad_l), x_mono.astype(np.float64), np.zeros(n_fft + hop)])
    idx = np.arange(n_fft)[None, :] + (np.arange(n) * hop)[:, None]
    frames = xp[idx] * np.hanning(n_fft)[None, :]
    return np.abs(np.fft.rfft(frames, axis=1))


def onset_strength(x: np.ndarray, hop: int = HOP) -> np.ndarray:
    """Spectral flux on log-compressed magnitudes, one value per 10 ms frame."""
    m = _stft_mag(mono(x), hop)
    if len(m) == 0:
        return np.zeros(0)
    ref = max(float(m.max()), 1e-9)
    lm = np.log10(1.0 + 1000.0 * m / ref)
    flux = np.zeros(len(lm))
    flux[1:] = np.maximum(lm[1:] - lm[:-1], 0.0).sum(axis=1)
    return flux


def detect_onsets(x: np.ndarray, env_db: np.ndarray, floor_db: float,
                  hop: int = HOP, sr: int = SR) -> list[dict]:
    """Spectral-flux peaks, gated so a peak only counts if sound follows it."""
    odf = onset_strength(x, hop)
    n = len(odf)
    if n == 0 or odf.max() <= 0:
        return []
    delta = 0.06 * float(odf.max())
    out: list[dict] = []
    last = -10**9
    for i in range(1, n):
        lo, hi = max(0, i - 3), min(n, i + 4)
        if odf[i] < odf[lo:hi].max() or odf[i] <= 0:
            continue
        local = float(odf[max(0, i - 10):i + 4].mean())
        if odf[i] < local + delta:
            continue
        after = env_db[i:min(len(env_db), i + 6)]
        if len(after) == 0 or after.max() < floor_db + 6.0:
            continue
        before = env_db[max(0, i - 4):max(1, i - 1)]
        if len(before) and after.max() - float(before.mean()) < 3.0:
            continue  # spectral change inside a decaying tail, not a new sound
        if i - last < 5:  # 50 ms minimum spacing: keep the stronger
            if out and odf[i] > out[-1]["strength"]:
                out[-1] = {"t": round(i * hop / sr, 4), "frame": i, "strength": float(odf[i])}
                last = i
            continue
        out.append({"t": round(i * hop / sr, 4), "frame": i, "strength": float(odf[i])})
        last = i
    peak = max(o["strength"] for o in out) if out else 1.0
    for o in out:
        o["strength"] = round(o["strength"] / peak, 4)
    return out


# ------------------------------------------------------------- boundary refining

def refine_attack(x_mono: np.ndarray, t_guess: float, sr: int = SR,
                  search_s: float = 0.04, preroll_s: float = 0.002) -> float:
    """Move a frame-level onset to the actual attack (1 ms resolution)."""
    ts, r = fine_curve(x_mono, t_guess - search_s, t_guess + search_s, sr)
    if len(r) < 3:
        return t_guess
    mid = int(np.searchsorted(ts, t_guess)) + 1
    k0 = int(np.argmin(r[:max(1, mid)]))
    above = np.nonzero(r[k0:] > r[k0] + 6.0)[0]
    if len(above) == 0:
        return t_guess
    attack = ts[k0 + above[0]] - 0.002  # window centre -> leading edge
    return max(0.0, float(attack - preroll_s))


def refine_release(x_mono: np.ndarray, t_frame: float, floor_db: float, sr: int = SR,
                   postroll_s: float = 0.002) -> float:
    """Move a frame-level 'back to floor' point to the last moment above floor + 3 dB."""
    ts, r = fine_curve(x_mono, t_frame - 0.02, t_frame + 0.012, sr)
    if len(r) == 0:
        return t_frame
    loud = np.nonzero(r > floor_db + 3.0)[0]
    if len(loud) == 0:
        return t_frame
    return float(min(ts[loud[-1]] + 0.0025 + postroll_s, len(x_mono) / sr))


def quietest_point(x_mono: np.ndarray, env_db: np.ndarray, t0: float, t1: float,
                   sr: int = SR, hop: int = HOP) -> float:
    """RMS minimum in [t0, t1]: frame-level search, then 1 ms refinement."""
    f0 = max(0, int(np.floor(t0 * sr / hop)))
    f1 = min(len(env_db), int(np.ceil(t1 * sr / hop)) + 1)
    if f1 <= f0:
        return t0
    f = f0 + int(np.argmin(env_db[f0:f1]))
    tc = (f + 0.5) * hop / sr
    ts, r = fine_curve(x_mono, max(t0, tc - 0.012), min(t1, tc + 0.012), sr)
    if len(r) == 0:
        return tc
    return float(ts[int(np.argmin(r))])


def snap_zero(x_mono: np.ndarray, t: float, sr: int = SR, max_s: float = 0.002) -> float:
    """Nearest zero crossing within +-2 ms (returns t unchanged if there is none)."""
    i = int(round(t * sr))
    w = int(sr * max_s)
    a, b = max(1, i - w), min(len(x_mono) - 1, i + w)
    if b <= a:
        return t
    seg = x_mono[a - 1:b + 1]
    s = np.sign(seg)
    cross = np.nonzero((s[1:] == 0) | (s[1:] != s[:-1]))[0] + a
    if len(cross) == 0:
        return t
    k = int(cross[np.argmin(np.abs(cross - i))])
    return k / sr


# ----------------------------------------------------------------------- tempo

def tempo_strength(x: np.ndarray, hop: int = HOP, sr: int = SR) -> tuple[float, float]:
    """(period seconds, normalised autocorrelation peak) of the onset curve, 0.25-2 s."""
    odf = onset_strength(x, hop)
    if len(odf) < 400:
        return 0.0, 0.0
    o = odf - odf.mean()
    ac = np.correlate(o, o, mode="full")[len(o) - 1:]
    if ac[0] <= 0:
        return 0.0, 0.0
    ac = ac / ac[0]
    lo, hi = int(0.25 * sr / hop), min(len(ac) - 1, int(2.0 * sr / hop))
    k = lo + int(np.argmax(ac[lo:hi]))
    return k * hop / sr, float(ac[k])
