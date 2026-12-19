"""Write each segment as its own WAV: a bit-exact slice of audio.wav."""

from __future__ import annotations

from pathlib import Path

import soundfile as sf

from . import audio
from .util import snake


def file_name(prefix: str, number: int, caption: str, kind: str = "caption") -> str:
    name = snake(caption) if caption else ("uncaptioned_outro" if kind == "outro" else "uncaptioned")
    return f"{prefix}_{number:02d}_{name}.wav"


def number_segments(segments: list[dict], prefix: str) -> list[dict]:
    """Sort into on-screen order and assign id / name / file."""
    segs = sorted(segments, key=lambda s: s["start"])
    for i, s in enumerate(segs, 1):
        s["id"] = f"{prefix}_{i:02d}"
        s["name"] = snake(s["caption"]) if s["caption"] else (
            "uncaptioned_outro" if s.get("kind") == "outro" else "uncaptioned")
        s["file"] = file_name(prefix, i, s["caption"], s.get("kind", "caption"))
    return segs


def write_cuts(wav_path: Path, segments: list[dict], out_dir: Path, stale: list[str] | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = {s["file"] for s in segments}
    for name in stale or []:
        p = out_dir / name
        if name not in keep and p.suffix == ".wav" and p.exists():
            p.unlink()  # a file this pack wrote on a previous run
    x, sr = audio.load_int(wav_path)
    written = []
    for s in segments:
        a = int(round(s["start"] * sr))
        b = int(round(s["end"] * sr))
        a, b = max(0, a), min(len(x), b)
        p = out_dir / s["file"]
        sf.write(str(p), x[a:b], sr, subtype="PCM_24")
        s["samples"] = [a, b]
        written.append(p)
    return written
