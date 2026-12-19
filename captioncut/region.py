"""Find the caption strip.

Auto mode samples one frame per second, OCRs a grid of horizontal bands and
picks the band whose text is confident *and changes over time*. Text that sits
still for the whole reel (a watermark, a handle) does not count.

Manual mode takes `--region y0,y1,x0,x1` in pixels (or fractions of the frame
when every value is <= 1).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from rapidfuzz import fuzz

from . import ocr, video


class RegionError(RuntimeError):
    pass


def parse_region(spec: str | list | tuple, width: int, height: int) -> list[int]:
    if isinstance(spec, str):
        parts = [float(p) for p in spec.replace(" ", "").split(",") if p]
    else:
        parts = [float(p) for p in spec]
    if len(parts) != 4:
        raise RegionError("region must be y0,y1,x0,x1")
    y0, y1, x0, x1 = parts
    if all(0.0 <= v <= 1.0 for v in parts):  # fractions of the frame
        y0, y1, x0, x1 = y0 * height, y1 * height, x0 * width, x1 * width
    r = [int(round(y0)), int(round(y1)), int(round(x0)), int(round(x1))]
    r[0], r[1] = max(0, min(r[0], height)), max(0, min(r[1], height))
    r[2], r[3] = max(0, min(r[2], width)), max(0, min(r[3], width))
    if r[1] - r[0] < 4 or r[3] - r[2] < 4:
        raise RegionError(f"region {r} is too small for a {width}x{height} frame")
    return r


def _norm(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum() or ch == " ").strip()


def _distinct(texts: list[str]) -> list[list[str]]:
    clusters: list[list[str]] = []
    for t in texts:
        for c in clusters:
            if fuzz.ratio(t, c[0]) >= 80:
                c.append(t)
                break
        else:
            clusters.append([t])
    return clusters


def auto_region(video_path: str | Path, meta: dict, threshold: int = ocr.DEFAULT_BIN_THRESHOLD,
                max_frames: int = 60, top_bands: int = 8) -> dict:
    W, H = meta["width"], meta["height"]
    frames = [g for _, g in ((t, video.gray(f)) for t, f in
                             video.iter_samples(video_path, 1.0, meta.get("fps", 0), meta.get("duration", 0),
                                                max_samples=max_frames))]
    if not frames:
        raise RegionError("no frames could be read")
    band_h = max(8, H // 8)
    step = max(4, H // 24)
    ys = list(range(0, max(1, H - band_h + 1), step))
    # Cheap prefilter: edge density says where text-like detail is.
    edges = [cv2.Canny(f, 80, 200) for f in frames]
    dens = []
    for y in ys:
        d = np.mean([float((e[y:y + band_h] > 0).mean()) for e in edges])
        dens.append(d)
    order = [i for i in np.argsort(dens)[::-1] if dens[i] > 0.002][:top_bands]
    if not order:
        raise RegionError("no text-like detail found in any band; pass --region")
    scale = float(np.clip(160.0 / band_h, 0.75, 3.0))
    jobs, meta_jobs = [], []
    for bi in order:
        y = ys[bi]
        for fi, f in enumerate(frames):
            binary, _ = ocr.preprocess(f[y:y + band_h], threshold, scale=scale)
            jobs.append(binary)
            meta_jobs.append((bi, fi))
    readings = ocr.ocr_images(jobs, psm=6)
    per_band: dict[int, list[tuple[int, ocr.Reading]]] = {}
    for (bi, fi), rd in zip(meta_jobs, readings):
        per_band.setdefault(bi, []).append((fi, rd))
    scores = []
    for bi, items in per_band.items():
        present = []
        for fi, rd in items:
            good = [w for w in rd.words if w["conf"] >= 50 and sum(ch.isalnum() for ch in w["text"]) >= 2]
            if good:
                present.append((fi, good))
        frac = len(present) / len(frames)
        if frac < 0.1:
            scores.append((0.0, bi, present, "no text"))
            continue
        texts = [_norm(" ".join(w["text"] for w in good)) for _, good in present]
        clusters = _distinct(texts)
        biggest = max(len(c) for c in clusters) / len(texts)
        mean_conf = float(np.mean([w["conf"] for _, g in present for w in g])) / 100.0
        if len(clusters) <= 1 or (biggest >= 0.85 and len(clusters) <= 2):
            scores.append((0.0, bi, present, "static text"))
            continue
        score = mean_conf * frac * np.log2(1 + len(clusters))
        scores.append((float(score), bi, present, f"{len(clusters)} distinct texts"))
    scores.sort(key=lambda s: s[0], reverse=True)
    if not scores or scores[0][0] <= 0:
        why = "; ".join(f"y={ys[s[1]]}: {s[3]}" for s in scores[:4])
        raise RegionError(f"no band with changing captions found ({why}); pass --region y0,y1,x0,x1")
    best_score, bi, present, why = scores[0]
    y = ys[bi]
    tops, bots, lefts, rights = [], [], [], []
    for _, good in present:
        for w in good:
            tops.append((w["top"] - ocr.BORDER) / scale + y)
            bots.append((w["top"] + w["height"] - ocr.BORDER) / scale + y)
            lefts.append((w["left"] - ocr.BORDER) / scale)
            rights.append((w["left"] + w["width"] - ocr.BORDER) / scale)
    th = float(np.median(np.array(bots) - np.array(tops)))
    y0 = int(max(0, np.percentile(tops, 5) - 0.5 * th))
    y1 = int(min(H, np.percentile(bots, 95) + 0.5 * th))
    x0 = int(max(0, min(lefts) - max(th, 0.1 * W)))
    x1 = int(min(W, max(rights) + max(th, 0.1 * W)))
    return {
        "region": [y0, y1, x0, x1],
        "mode": "auto",
        "score": round(best_score, 3),
        "why": why,
        "candidates": [{"y": ys[s[1]], "h": band_h, "score": round(s[0], 3), "why": s[3]} for s in scores[:6]],
    }


def draw_region(video_path: str | Path, region: list[int], meta: dict, out: Path,
                t: float | None = None, label: str = "") -> Path:
    t = meta.get("duration", 0) / 2 if t is None else t
    frame = video.frame_at(video_path, t)
    if frame is None:
        frame = np.zeros((meta["height"], meta["width"], 3), np.uint8)
    y0, y1, x0, x1 = region
    img = frame.copy()
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 255, 0), -1)
    img = cv2.addWeighted(overlay, 0.15, img, 0.85, 0)
    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 0), 2)
    text = label or f"caption region y={y0}-{y1} x={x0}-{x1} @ {t:.1f}s"
    scale = max(0.4, meta["width"] / 900)
    cv2.putText(img, text, (8, max(20, y0 - 8) if y0 > 30 else min(meta["height"] - 8, y1 + 24)),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 0), max(1, int(scale * 2)), cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return out
