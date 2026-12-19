"""Collapse per-frame OCR readings into caption runs {start, end, text}."""

from __future__ import annotations

import re
from collections import Counter

from rapidfuzz import fuzz

FUZZY_SAME = 85
MIN_RUN_S = 0.3
FLICKER_GAP_S = 0.35
MIN_CONF = 30.0
BUILD_IN_MAX_S = 1.0

_KEEP = re.compile(r"[^0-9A-Za-z_@#&'+\-\s]")


def clean_text(text: str) -> str:
    """Strip stray symbols and fix SHOUTING / lowercase captions to sentence case."""
    t = _KEEP.sub(" ", text)
    t = re.sub(r"\s+", " ", t).strip(" -'")
    words = [w for w in t.split(" ") if w]
    # Drop one-character debris at the edges ("| Gears ." -> "Gears").
    while words and len(words[0]) == 1 and not words[0].isalnum():
        words.pop(0)
    while words and len(words[-1]) == 1 and not words[-1].isalnum():
        words.pop()
    t = " ".join(words)
    letters = [c for c in t if c.isalpha()]
    if letters and (all(c.isupper() for c in letters) or all(c.islower() for c in letters)):
        parts = t.split(" ")
        out = []
        for i, w in enumerate(parts):
            if w.startswith("@") or w.startswith("#"):
                out.append(w.lower())
            elif i == 0:
                out.append(w[:1].upper() + w[1:].lower())
            else:
                out.append(w.lower())
        t = " ".join(out)
    return t


def is_junk(text: str, conf: float) -> bool:
    alnum = sum(c.isalnum() for c in text)
    if alnum < 2:
        return True
    if conf < MIN_CONF:
        return True
    return False


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^0-9a-z ]", "", text.lower())).strip()


def same(a: str, b: str, threshold: int = FUZZY_SAME) -> bool:
    return fuzz.ratio(norm(a), norm(b)) >= threshold


def _new_run(e: dict, step: float) -> dict:
    return {"start": e["t"], "end": round(e["t"] + step, 3), "readings": [(e["text"], e["conf"])]}


def _representative(readings: list[tuple[str, float]]) -> tuple[str, float]:
    weights: Counter = Counter()
    confs: dict[str, list[float]] = {}
    for text, conf in readings:
        weights[text] += max(conf, 1.0)
        confs.setdefault(text, []).append(conf)
    best = weights.most_common(1)[0][0]
    cs = sorted(c for t, c in readings)
    return best, cs[len(cs) // 2]


def build_runs(entries: list[dict], step: float = 0.1, rename: dict | None = None) -> list[dict]:
    """entries: [{t, text, conf}] at a fixed step. Returns caption runs in order."""
    # 1. clean, blank out junk
    clean = []
    for e in entries:
        text = clean_text(e.get("text", ""))
        if is_junk(text, float(e.get("conf", 0))):
            text = ""
        clean.append({"t": float(e["t"]), "text": text, "conf": float(e.get("conf", 0))})
    # 2. group consecutive matching readings
    runs: list[dict] = []
    cur = None
    for e in clean:
        if not e["text"]:
            cur = None
            continue
        if cur is not None and same(e["text"], _representative(cur["readings"])[0]) \
                and e["t"] - cur["end"] <= step * 1.5:
            cur["end"] = round(e["t"] + step, 3)
            cur["readings"].append((e["text"], e["conf"]))
        else:
            cur = _new_run(e, step)
            runs.append(cur)

    def merge_build_ins(rs: list[dict]) -> list[dict]:
        out: list[dict] = []
        for r in rs:
            if out:
                a = norm(_representative(out[-1]["readings"])[0])
                b = norm(_representative(r["readings"])[0])
                if (r["start"] - out[-1]["end"] <= FLICKER_GAP_S and a and b != a and b.startswith(a)
                        and out[-1]["end"] - out[-1]["start"] <= BUILD_IN_MAX_S):
                    # the caption was still appearing: the later, complete text wins
                    r["start"] = out[-1]["start"]
                    out[-1] = r
                    continue
            out.append(r)
        return out

    def merge_pass(rs: list[dict]) -> list[dict]:
        out: list[dict] = []
        for r in rs:
            if out and r["start"] - out[-1]["end"] <= FLICKER_GAP_S and \
                    same(_representative(r["readings"])[0], _representative(out[-1]["readings"])[0]):
                out[-1]["end"] = r["end"]
                out[-1]["readings"].extend(r["readings"])
            else:
                out.append(r)
        return out

    # 3. merge flicker, absorb animated build-ins ("Hook" -> "Hook 3"), drop short
    #    runs, merge again across the dropped debris
    runs = merge_pass(runs)
    runs = merge_build_ins(runs)
    runs = [r for r in runs if r["end"] - r["start"] >= MIN_RUN_S - 1e-6]
    runs = merge_pass(runs)
    # 4. finalise, number repeats
    out = []
    seen: Counter = Counter()
    rename = rename or {}
    for r in runs:
        raw, conf = _representative(r["readings"])
        text = raw
        for k, v in rename.items():
            if isinstance(k, str) and same(k, text, 95):
                text = v
        key = norm(text)
        seen[key] += 1
        label = text if seen[key] == 1 else f"{text} {seen[key]}"
        out.append({
            "n": len(out) + 1,
            "start": round(r["start"], 3),
            "end": round(r["end"], 3),
            "text": label,
            "ocr_text": raw,
            "conf": round(conf, 1),
        })
    # rename by caption number (1-based) last, so numbers refer to on-screen order
    for k, v in rename.items():
        if isinstance(k, int) and 1 <= k <= len(out):
            out[k - 1]["text"] = v
    return out
