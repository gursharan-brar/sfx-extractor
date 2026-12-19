"""OCR of the caption strip.

Every 0.1 s the strip is cropped and turned to grayscale. If it has barely
changed since the last OCR'd frame (mean absolute difference under 1.2) the
previous reading is reused, so tesseract only runs when the caption changes.
Changed strips are upscaled 3x, binarised (threshold 150 by default, polarity
detected automatically) and read with `tesseract --psm 7` in one batch per CPU.
"""

from __future__ import annotations

import csv
import io
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import video
from .util import chunks

OCR_STEP_S = 0.1
CHANGE_THRESHOLD = 1.2
DEFAULT_BIN_THRESHOLD = 150
UPSCALE = 3
BORDER = 16


class OCRError(RuntimeError):
    pass


@dataclass
class Reading:
    text: str = ""
    conf: float = 0.0
    words: list[dict] = field(default_factory=list)


def workers() -> int:
    return max(1, min(2, os.cpu_count() or 1))


def preprocess(gray: np.ndarray, threshold: int = DEFAULT_BIN_THRESHOLD,
               scale: float = UPSCALE, polarity: str = "auto") -> tuple[np.ndarray, bool]:
    """Upscale, binarise and return (black text on white, inverted?)."""
    if scale != 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if polarity == "auto":
        light_text = float(np.median(gray)) < 128.0
    else:
        light_text = polarity == "light"
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    if light_text:
        binary = 255 - binary
    binary = cv2.copyMakeBorder(binary, BORDER, BORDER, BORDER, BORDER, cv2.BORDER_CONSTANT, value=255)
    return binary, light_text


def ink_fraction(binary: np.ndarray) -> float:
    return float((binary < 128).mean())


def _parse_tsv(tsv: str, pages: int) -> list[Reading]:
    out = [Reading() for _ in range(pages)]
    words_by_page: dict[int, list[dict]] = {}
    reader = csv.reader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
    header = next(reader, None)
    if not header:
        return out
    col = {h: i for i, h in enumerate(header)}
    for row in reader:
        if len(row) < len(header):
            continue
        try:
            if int(row[col["level"]]) != 5:
                continue
            conf = float(row[col["conf"]])
        except ValueError:
            continue
        text = row[col["text"]].strip()
        if conf < 0 or not text:
            continue
        page = int(row[col["page_num"]]) - 1
        words_by_page.setdefault(page, []).append({
            "text": text, "conf": conf,
            "left": int(row[col["left"]]), "top": int(row[col["top"]]),
            "width": int(row[col["width"]]), "height": int(row[col["height"]]),
            "key": (int(row[col["block_num"]]), int(row[col["par_num"]]),
                    int(row[col["line_num"]]), int(row[col["word_num"]])),
        })
    for page, words in words_by_page.items():
        if 0 <= page < pages:
            words.sort(key=lambda w: w["key"])
            for w in words:
                del w["key"]
            out[page] = Reading(
                text=" ".join(w["text"] for w in words),
                conf=float(np.mean([w["conf"] for w in words])),
                words=words,
            )
    return out


def _run_batch(paths: list[Path], psm: int, tmp: Path, tag: str) -> list[Reading]:
    lst = tmp / f"list_{tag}.txt"
    lst.write_text("\n".join(str(p) for p in paths) + "\n")
    outbase = tmp / f"out_{tag}"
    env = dict(os.environ, OMP_THREAD_LIMIT="1")
    cmd = ["tesseract", str(lst), str(outbase), "--psm", str(psm), "-l", "eng", "tsv"]
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    tsv_path = outbase.with_suffix(".tsv")
    if res.returncode != 0 or not tsv_path.exists():
        raise OCRError(f"tesseract failed: {res.stderr.strip()[-500:]}")
    return _parse_tsv(tsv_path.read_text(encoding="utf-8", errors="replace"), len(paths))


def ocr_images(images: list[np.ndarray], psm: int = 7, n_workers: int | None = None) -> list[Reading]:
    """OCR many small images with one tesseract process per worker."""
    if not images:
        return []
    if shutil.which("tesseract") is None:
        raise OCRError("tesseract not found: run scripts/setup.sh")
    n_workers = n_workers or workers()
    with tempfile.TemporaryDirectory(prefix="captioncut_ocr_") as d:
        tmp = Path(d)
        paths = []
        for i, im in enumerate(images):
            p = tmp / f"{i:06d}.png"
            cv2.imwrite(str(p), im)
            paths.append(p)
        groups = list(chunks(paths, n_workers))
        with ThreadPoolExecutor(max_workers=len(groups)) as ex:
            results = list(ex.map(lambda ag: _run_batch(ag[1], psm, tmp, str(ag[0])), enumerate(groups)))
    return [r for group in results for r in group]


def run_ocr(video_path: str | Path, region: list[int], meta: dict, threshold: int = DEFAULT_BIN_THRESHOLD,
            psm: int = 7, step_s: float = OCR_STEP_S, change_threshold: float = CHANGE_THRESHOLD,
            polarity: str = "auto") -> list[dict]:
    """Return [{t, text, conf, ocr}] for every sample; `ocr` False means reused."""
    samples: list[dict] = []
    pending: list[np.ndarray] = []
    last_gray: np.ndarray | None = None
    for t, frame in video.iter_samples(video_path, step_s, meta.get("fps", 0), meta.get("duration", 0)):
        g = video.gray(video.crop(frame, region))
        if g.size == 0:
            raise OCRError(f"caption region {region} is empty for frame size {frame.shape[:2]}")
        changed = last_gray is None or float(np.mean(cv2.absdiff(g, last_gray))) >= change_threshold
        entry = {"t": t, "text": "", "conf": 0.0, "ocr": False}
        if changed:
            last_gray = g
            binary, _ = preprocess(g, threshold, polarity=polarity)
            if ink_fraction(binary) >= 0.002:
                entry["ocr"] = True
                entry["_job"] = len(pending)
                pending.append(binary)
            else:
                entry["_job"] = None  # blank strip: no text, no OCR call
        samples.append(entry)
    readings = ocr_images(pending, psm=psm)
    current = Reading()
    for e in samples:
        if "_job" in e:
            job = e.pop("_job")
            current = readings[job] if job is not None else Reading()
        e["text"] = current.text
        e["conf"] = round(current.conf, 1)
    return samples
