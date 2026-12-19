"""Frame access with OpenCV (bundled ffmpeg, no extra processes)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


class VideoError(RuntimeError):
    pass


def _open(path: str | Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"OpenCV could not open {path}")
    return cap


def iter_samples(path: str | Path, step_s: float, fps: float, duration: float,
                 max_samples: int | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (t, BGR frame) roughly every `step_s` seconds, decoding sequentially."""
    cap = _open(path)
    fps = fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    try:
        j = 0
        next_t = 0.0
        n = 0
        half = 0.5 / fps
        while True:
            if not cap.grab():
                break
            t = j / fps
            j += 1
            if t + half < next_t:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            yield round(t, 3), frame
            n += 1
            next_t += step_s
            while next_t <= t:
                next_t += step_s
            if max_samples and n >= max_samples:
                break
            if duration and next_t > duration:
                break
    finally:
        cap.release()


def frame_at(path: str | Path, t: float) -> np.ndarray | None:
    cap = _open(path)
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def frames_at(path: str | Path, times: list[float], fps: float) -> dict[float, np.ndarray]:
    """Several frames in one sequential pass (seeking is unreliable in some codecs)."""
    want = sorted(set(round(t, 3) for t in times))
    out: dict[float, np.ndarray] = {}
    if not want:
        return out
    cap = _open(path)
    fps = fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    try:
        j = 0
        k = 0
        while k < len(want):
            if not cap.grab():
                break
            t = j / fps
            j += 1
            while k < len(want) and t + 0.5 / fps >= want[k]:
                ok, frame = cap.retrieve()
                if ok:
                    out[want[k]] = frame
                k += 1
    finally:
        cap.release()
    return out


def gray(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def crop(frame: np.ndarray, region: list[int]) -> np.ndarray:
    y0, y1, x0, x1 = region
    return frame[y0:y1, x0:x1]
