"""Pictures for checking the work.

catalogue.png: the whole reel's spectrogram with each segment shaded and
               labelled by its caption, plus a small frame per caption.
contact.png:   one cell per sound: the caption as it appeared on screen and
               the waveform of the cut. This is the file to look at.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import audio, video  # noqa: E402

FLAG = "#d62728"
COLOURS = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b"]


def _frame_time(ev: dict) -> float:
    cs, ce = ev.get("caption_start"), ev.get("caption_end")
    if cs is not None and ce is not None:
        return (cs + ce) / 2
    return (ev["start"] + ev["end"]) / 2


def _frames(video_path: str | None, events: list[dict], fps: float) -> dict[str, np.ndarray | None]:
    out: dict[str, np.ndarray | None] = {e["id"]: None for e in events}
    if not video_path or not Path(video_path).exists():
        return out
    times = {e["id"]: round(_frame_time(e), 3) for e in events}
    got = video.frames_at(video_path, list(times.values()), fps)
    for k, t in times.items():
        f = got.get(t)
        out[k] = None if f is None else f[:, :, ::-1]  # BGR -> RGB
    return out


def _strip(frame: np.ndarray | None, region: list[int] | None) -> np.ndarray | None:
    if frame is None:
        return None
    if not region:
        return frame
    y0, y1, x0, x1 = region
    h = y1 - y0
    a, b = max(0, y0 - h // 2), min(frame.shape[0], y1 + h // 2)
    return frame[a:b, :]


def _view(frames: dict, ev: dict, region: list[int] | None) -> np.ndarray | None:
    """The caption strip; for uncaptioned audio the whole frame, so a logo shows."""
    f = frames.get(ev["id"])
    return f if not ev.get("label_on_screen") else _strip(f, region)


def _label(ev: dict) -> str:
    name = ev.get("label_on_screen") or ev.get("name", "")
    return name + (" [DNU]" if ev.get("do_not_use") else "")


def catalogue(wav: Path, events: list[dict], out: Path, title: str, video_path: str | None = None,
              fps: float = 0.0, region: list[int] | None = None) -> Path:
    x, sr = audio.load(wav)
    xm = audio.mono(x)
    dur = len(xm) / sr
    frames = _frames(video_path, events, fps)
    n = len(events)
    cols = min(max(n, 1), 12)
    rows = math.ceil(n / cols) if n else 0
    fig = plt.figure(figsize=(max(12, 0.9 * cols + 4), 4.2 + 1.4 * rows), dpi=110)
    gs = fig.add_gridspec(1 + rows, cols, height_ratios=[4] + [1.4] * rows, hspace=0.45, wspace=0.08)
    ax = fig.add_subplot(gs[0, :])
    ax.specgram(xm + 1e-9, NFFT=2048, Fs=sr, noverlap=1536, cmap="magma", vmin=-130, vmax=-20)
    ax.set_ylim(0, min(16000, sr / 2))
    ax.set_xlim(0, dur)
    ax.set_ylabel("Hz")
    ax.set_xlabel("seconds")
    ax.set_title(title, loc="left", fontsize=11)
    for i, ev in enumerate(events):
        c = FLAG if ev.get("do_not_use") else COLOURS[i % len(COLOURS)]
        ax.axvspan(ev["start"], ev["end"], color=c, alpha=0.28, lw=0)
        ax.axvline(ev["start"], color=c, lw=0.8)
        ax.axvline(ev["end"], color=c, lw=0.8, ls="--")
        ax.text((ev["start"] + ev["end"]) / 2, min(15500, sr / 2) * 0.97, f"{i + 1:02d} {_label(ev)}",
                rotation=90, va="top", ha="center", fontsize=7, color="white",
                bbox=dict(facecolor=c, alpha=0.7, lw=0, pad=1))
    for i, ev in enumerate(events):
        a = fig.add_subplot(gs[1 + i // cols, i % cols])
        f = _view(frames, ev, region)
        if f is not None:
            a.imshow(f)
        else:
            a.text(0.5, 0.5, "no frame", ha="center", va="center", fontsize=7)
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(f"{i + 1:02d}", fontsize=7, color=FLAG if ev.get("do_not_use") else "black")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def contact_sheet(wav: Path, events: list[dict], out: Path, title: str, video_path: str | None = None,
                  fps: float = 0.0, region: list[int] | None = None, cols: int = 4) -> Path:
    x, sr = audio.load(wav)
    xm = audio.mono(x)
    frames = _frames(video_path, events, fps)
    n = max(1, len(events))
    cols = min(cols, n)
    rows = math.ceil(n / cols)
    fig = plt.figure(figsize=(4.2 * cols, 2.9 * rows + 0.6), dpi=100)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    outer = fig.add_gridspec(rows, cols, hspace=0.55, wspace=0.12)
    peak = float(np.abs(xm).max()) or 1.0
    for i, ev in enumerate(events):
        inner = outer[i // cols, i % cols].subgridspec(2, 1, height_ratios=[1.1, 1], hspace=0.05)
        a1 = fig.add_subplot(inner[0])
        f = _view(frames, ev, region)
        if f is not None:
            a1.imshow(f, aspect="auto")
        else:
            a1.text(0.5, 0.5, "no frame", ha="center", va="center")
        a1.set_xticks([])
        a1.set_yticks([])
        flag = ev.get("do_not_use")
        a1.set_title(f"{i + 1:02d} {ev['file']}\n\"{ev.get('label_on_screen', '')}\"  {ev['length']:.2f}s"
                     + ("  DO NOT USE" if flag else ""), fontsize=8, color=FLAG if flag else "black")
        a2 = fig.add_subplot(inner[1])
        a, b = int(ev["start"] * sr), int(ev["end"] * sr)
        seg = xm[a:b]
        if len(seg):
            t = np.arange(len(seg)) / sr
            step = max(1, len(seg) // 600, sr // 200)  # >= 5 ms blocks: draw the envelope
            if step > 1:
                m = len(seg) // step * step
                blk = seg[:m].reshape(-1, step)
                tt = t[:m:step]
                a2.fill_between(tt, blk.min(axis=1), blk.max(axis=1), color=FLAG if flag else "#1f77b4", lw=0)
            else:
                a2.plot(t, seg, lw=0.6, color=FLAG if flag else "#1f77b4")
            a2.set_xlim(0, len(seg) / sr)
        a2.set_ylim(-peak, peak)
        a2.set_yticks([])
        a2.tick_params(labelsize=6)
        reasons = ev.get("cut_reason") or []
        a2.set_xlabel(f"{ev['start']:.2f}-{ev['end']:.2f}s  ({' / '.join(reasons)})", fontsize=6)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
