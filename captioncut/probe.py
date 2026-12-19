"""ffprobe wrapper: duration, fps, frame size and audio streams."""

from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path


class ProbeError(RuntimeError):
    pass


def _rate(s: str | None) -> float:
    if not s or s in ("0/0", "N/A"):
        return 0.0
    try:
        return float(Fraction(s))
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe(path: str | Path) -> dict:
    if shutil.which("ffprobe") is None:
        raise ProbeError("ffprobe not found: run scripts/setup.sh")
    path = Path(path)
    if not path.exists():
        raise ProbeError(f"no such file: {path}")
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise ProbeError(f"ffprobe failed on {path}: {res.stderr.strip()}")
    info = json.loads(res.stdout)
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    duration = float(info.get("format", {}).get("duration") or 0.0)
    if not duration and video:
        duration = float(video.get("duration") or 0.0)
    meta = {
        "file": str(path.resolve()),
        "duration": duration,
        "fps": _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate")) if video else 0.0,
        "width": int(video.get("width", 0)) if video else 0,
        "height": int(video.get("height", 0)) if video else 0,
        "video_codec": video.get("codec_name") if video else None,
        "audio_streams": [
            {
                "index": int(s.get("index", 0)),
                "codec": s.get("codec_name"),
                "sample_rate": int(s.get("sample_rate") or 0),
                "channels": int(s.get("channels") or 0),
                "bits_per_raw_sample": int(s.get("bits_per_raw_sample") or 0) or None,
                "duration": float(s.get("duration") or 0.0) or None,
            }
            for s in audio
        ],
    }
    return meta
