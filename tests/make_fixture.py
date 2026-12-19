"""Build synthetic "SFX demo" reels with known answers.

    python tests/make_fixture.py OUT_DIR

Each reel is an MP4 (H.264 + AAC, 360x640 portrait) with drawtext captions and
generated sounds whose start and end times are known exactly. Next to each
reel, <name>.truth.json lists the captions and the true sound boundaries.

reel_a  white captions on dark: noise bursts, decaying sines, a back-to-back
        pair, a repeated caption, a call-to-action caption, a logo frame with
        an uncaptioned 1 s sting at the end, and a static watermark.
reel_b  dark captions on light, ending with the same sting as reel_a.
reel_c  reel_a re-uploaded: trimmed by 0.5 s, 2 dB quieter, re-encoded.
reel_m  a music bed: one continuous beat under one static caption.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
W, H = 360, 640
FPS = 30
NOISE_DB = -66.0


def _font() -> str:
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
              "/Library/Fonts/Arial Bold.ttf"]:
        if Path(p).exists():
            return p
    if shutil.which("fc-match"):
        out = subprocess.run(["fc-match", "-f", "%{file}", "sans:bold"], capture_output=True, text=True).stdout
        if out and Path(out).exists():
            return out
    raise RuntimeError("no TrueType font found for drawtext (install fonts-dejavu-core)")


# ----------------------------------------------------------------- sound makers

def _t(dur: float) -> np.ndarray:
    return np.arange(int(round(dur * SR))) / SR


def _fade(x: np.ndarray, fin: float = 0.001, fout: float = 0.008) -> np.ndarray:
    x = x.copy()
    a, b = int(fin * SR), int(fout * SR)
    if a:
        x[:a] *= np.linspace(0, 1, a)
    if b:
        x[-b:] *= np.linspace(1, 0, b)
    return x


def release(x: np.ndarray, frac: float = 0.35, depth_db: float = 42.0) -> np.ndarray:
    """Natural-sounding release: the last `frac` of the sound falls `depth_db`."""
    x = x.copy()
    n = int(len(x) * frac)
    if n:
        x[-n:] *= 10 ** (-depth_db * np.linspace(0, 1, n) / 20)
    return x


def burst(dur: float, seed: int, amp: float = 0.25, depth_db: float = 42.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return _fade(release(rng.standard_normal(len(_t(dur))) * amp, depth_db=depth_db), 0.002, 0.01)


def dsine(freq: float, dur: float, amp: float = 0.5, decay: float = 2.2, depth_db: float = 30.0) -> np.ndarray:
    t = _t(dur)
    return _fade(release(amp * np.sin(2 * np.pi * freq * t) * np.exp(-decay * t / dur), depth_db=depth_db))


def chirp(f0: float, f1: float, dur: float, amp: float = 0.45) -> np.ndarray:
    t = _t(dur)
    phase = 2 * np.pi * (f0 * t + (f1 - f0) * t ** 2 / (2 * dur))
    return _fade(release(amp * np.sin(phase) * np.exp(-1.5 * t / dur)))


def chime(dur: float) -> np.ndarray:
    t = _t(dur)
    x = 0.3 * np.sin(2 * np.pi * 880 * t) + 0.2 * np.sin(2 * np.pi * 1320 * t)
    return _fade(release(x * np.exp(-2.0 * t / dur), depth_db=30.0))


def sting() -> np.ndarray:
    t = _t(1.0)
    rng = np.random.default_rng(99)
    chord = sum(np.sin(2 * np.pi * f * t) for f in (220.0, 277.18, 329.63, 440.0)) * 0.12
    shimmer = rng.standard_normal(len(t)) * 0.05 * np.exp(-4 * t)
    hits = np.zeros(len(t))
    for k, f in enumerate((660.0, 990.0, 1320.0)):
        a = int((0.15 + 0.25 * k) * SR)
        tt = t[: len(t) - a]
        hits[a:] += 0.15 * np.sin(2 * np.pi * f * tt) * np.exp(-6 * tt)
    return _fade(release(chord * np.exp(-1.2 * t) + shimmer + hits, 0.3, 36.0), 0.002, 0.01)


# --------------------------------------------------------------------- reels

REELS = {
    "reel_a": {
        "duration": 13.5, "style": "light_on_dark",
        "events": [
            ("Gears", 1.0, 2.4, 1.05, lambda: burst(0.60, 1)),
            ("Door slam", 2.4, 3.9, 2.55, lambda: dsine(180, 0.80)),
            ("Click", 3.9, 4.65, 4.00, lambda: dsine(900, 0.70, decay=1.5, depth_db=0.0)),
            ("Whoosh", 4.65, 5.8, 4.70, lambda: burst(0.60, 2, amp=0.2)),
            ("Gears", 6.2, 7.2, 6.25, lambda: burst(0.50, 3)),
            ("Pop", 7.6, 8.6, 7.65, lambda: chirp(300, 1500, 0.30)),
            ("Follow for more", 9.0, 10.5, 9.10, lambda: chime(0.60)),
        ],
        "sting": 11.2, "logo": (11.0, 13.0),
    },
    "reel_b": {
        "duration": 9.5, "style": "dark_on_light",
        "events": [
            ("Bubble", 0.8, 2.0, 0.85, lambda: chirp(200, 600, 0.50)),
            ("Laser", 2.0, 3.3, 2.10, lambda: chirp(3000, 500, 0.50, amp=0.35)),
            ("Thud", 3.3, 4.6, 3.40, lambda: dsine(80, 0.50, amp=0.6)),
            ("Ding", 4.6, 6.2, 4.70, lambda: dsine(1760, 1.10, amp=0.35)),
        ],
        "sting": 7.2, "logo": (7.0, 9.0),
    },
}

EXPECTED = {
    "reel_a": ["Gears", "Door slam", "Click", "Whoosh", "Gears 2", "Pop", "Follow for more"],
    "reel_b": ["Bubble", "Laser", "Thud", "Ding"],
}


def render_audio(spec: dict) -> tuple[np.ndarray, list[dict]]:
    n = int(spec["duration"] * SR)
    rng = np.random.default_rng(7)
    noise_amp = 10 ** (NOISE_DB / 20)
    x = rng.standard_normal((n, 2)) * noise_amp
    truth = []
    for cap, cs, ce, t0, make in spec["events"]:
        s = make()
        a = int(round(t0 * SR))
        x[a:a + len(s), 0] += s * 0.9
        x[a:a + len(s), 1] += s
        truth.append({"caption": cap, "caption_start": cs, "caption_end": ce,
                      "start": t0, "end": round(t0 + len(s) / SR, 4)})
    st = sting()
    a = int(round(spec["sting"] * SR))
    x[a:a + len(st), 0] += st
    x[a:a + len(st), 1] += st * 0.9
    truth.append({"caption": "", "kind": "outro", "start": spec["sting"], "end": spec["sting"] + 1.0})
    return x.astype(np.float32), truth


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def render_video(spec: dict, wav: Path, out: Path) -> None:
    font = _font()
    dark = spec["style"] == "light_on_dark"
    bg = "0x202028" if dark else "0xE8E8E0"
    fg = "white" if dark else "black"
    filters = [
        f"drawbox=x=0:y=0:w=iw:h=ih:color={bg}:t=fill",
        # a static watermark/handle near the top: auto region must ignore it
        f"drawtext=fontfile={font}:text='@fixture.sfx':fontsize=22:fontcolor={fg}:x=12:y=40",
    ]
    lo, hi = spec["logo"]
    filters.append(f"drawbox=x=105:y=245:w=150:h=150:color=orange:t=fill:enable='gte(t,{lo})*lt(t,{hi})'")
    for cap, cs, ce, _, _ in spec["events"]:
        filters.append(
            f"drawtext=fontfile={font}:text='{_esc(cap)}':fontsize=38:fontcolor={fg}:"
            f"x=(w-text_w)/2:y=h*0.72:enable='gte(t,{cs})*lt(t,{ce})'")
    vf = ",".join(filters)
    # a moving square away from the captions, so frames change like real video
    graph = (f"color=c=black:s={W}x{H}:r={FPS}:d={spec['duration']}[base];"
             f"[base]{vf}[bg];"
             f"color=c=0x3080ff:s=40x40:r={FPS}:d={spec['duration']}[sq];"
             f"[bg][sq]overlay=x='mod(t*90,{W - 40})':y=150:eval=frame[v]")
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=stereo",  # placeholder input 0
           "-i", str(wav), "-filter_complex", graph, "-map", "[v]", "-map", "1:a",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "256k", "-t", str(spec["duration"]), "-movflags", "+faststart", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr)


def make_duplicate(src: Path, out: Path, trim: float = 0.5, gain_db: float = -2.0) -> None:
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(trim), "-i", str(src),
           "-af", f"volume={gain_db}dB", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
           "-c:a", "aac", "-b:a", "192k", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr)


def make_music_bed(out: Path, duration: float = 8.0) -> None:
    """A reel that is one continuous beat under a single static caption: not extractable."""
    n = int(duration * SR)
    t = np.arange(n) / SR
    pad = 0.08 * (np.sin(2 * np.pi * 110 * t) + np.sin(2 * np.pi * 165 * t) + np.sin(2 * np.pi * 220 * t))
    kick = np.zeros(n)
    k = _t(0.12)
    hit = np.sin(2 * np.pi * (60 + 80 * np.exp(-30 * k)) * k) * np.exp(-25 * k) * 0.6
    for b in np.arange(0, duration - 0.15, 0.5):
        a = int(b * SR)
        kick[a:a + len(hit)] += hit
    x = np.stack([pad + kick, pad + kick], axis=1).astype(np.float32)
    wav = out.with_suffix(".src.wav")
    sf.write(str(wav), x, SR, subtype="PCM_24")
    font = _font()
    vf = (f"drawtext=fontfile={font}:text='@fixture.sfx':fontsize=22:fontcolor=white:x=12:y=40,"
          f"drawtext=fontfile={font}:text='Best beat ever':fontsize=38:fontcolor=white:x=(w-text_w)/2:y=h*0.72")
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "lavfi", "-i", f"color=c=0x202028:s={W}x{H}:r={FPS}:d={duration}", "-i", str(wav),
           "-vf", vf, "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-t", str(duration), str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    wav.unlink()
    if res.returncode != 0:
        raise RuntimeError(res.stderr)


def build(out_dir: Path) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = {}
    for name, spec in REELS.items():
        x, truth = render_audio(spec)
        wav = out_dir / f"{name}.src.wav"
        sf.write(str(wav), x, SR, subtype="PCM_24")
        mp4 = out_dir / f"{name}.mp4"
        render_video(spec, wav, mp4)
        wav.unlink()
        (out_dir / f"{name}.truth.json").write_text(json.dumps(
            {"captions": EXPECTED[name], "sounds": truth, "style": spec["style"],
             "duration": spec["duration"]}, indent=2))
        made[name] = mp4
    dup = out_dir / "reel_c.mp4"
    make_duplicate(made["reel_a"], dup)
    ta = json.loads((out_dir / "reel_a.truth.json").read_text())
    for s in ta["sounds"]:
        for k in ("start", "end", "caption_start", "caption_end"):
            if s.get(k) is not None:
                s[k] = round(s[k] - 0.5, 4)
    ta["duplicate_of"] = "reel_a"
    (out_dir / "reel_c.truth.json").write_text(json.dumps(ta, indent=2))
    made["reel_c"] = dup
    bed = out_dir / "reel_m.mp4"
    make_music_bed(bed)
    made["reel_m"] = bed
    return made


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "fixtures")
    for k, v in build(out).items():
        print(k, v)
