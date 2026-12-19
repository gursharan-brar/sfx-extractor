"""Flag audio that isn't a demo sound. Flagged segments are kept, marked do_not_use."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from . import audio, dedupe, index

CTA_PATTERNS = [
    r"\bfollow\b", r"\bcomment", r"\bwant these\b", r"\blink in (my )?bio\b", r"\bsave (this|these|it)\b",
    r"@\w", r"\bdm\b", r"\bdm me\b", r"\bsubscribe\b", r"\blike for more\b", r"\bpart \d+ in\b",
]
_CTA = re.compile("|".join(CTA_PATTERNS), re.IGNORECASE)


def is_cta(caption: str) -> bool:
    return bool(caption and _CTA.search(caption))


def _flag(seg: dict, note: str) -> None:
    seg["do_not_use"] = True
    if note not in (seg.get("note") or ""):
        seg["note"] = "; ".join(filter(None, [seg.get("note"), note]))


def music_bed(captions: list[dict], x: np.ndarray, env: np.ndarray) -> dict:
    """Whole reel is one continuous bed with a beat and no per-sound captions."""
    changes = max(0, len(captions) - 1)
    med = float(np.median(env)) if len(env) else audio.EPS_DB
    continuous = float(np.mean(env > med - 25.0)) if len(env) else 0.0
    period, strength = audio.tempo_strength(x)
    is_bed = changes == 0 and continuous >= 0.95 and med > -60.0 and strength >= 0.3
    return {
        "music_bed": bool(is_bed),
        "caption_changes": changes,
        "continuous_fraction": round(continuous, 3),
        "tempo_period_s": round(period, 3),
        "tempo_strength": round(strength, 3),
        "message": "no per-sound captions, not extractable" if is_bed else "",
    }


def classify(segments: list[dict], pack: str, creator: str, x: np.ndarray,
             library: Path, work: Path) -> dict:
    """Mark CTA, outro and sting segments. Returns a report."""
    report = {"cta": [], "outro": [], "sting": [], "other_packs_flagged": []}
    for s in segments:
        if s.get("kind") == "caption" and is_cta(s["caption"]):
            _flag(s, "call to action")
            report["cta"].append(s["key"])
        if s.get("kind") == "outro":
            _flag(s, "outro/logo sting: no caption over it")
            report["outro"].append(s["key"])

    # Sting: the same audio closes another reel by the same creator.
    ordered = sorted(segments, key=lambda s: s["start"])
    tail = ordered[-1:]  # the last sound of this reel ...
    if not tail:
        return report
    same_creator = [p for p, idx in index.load_library(library).items()
                    if p != pack and (idx.get("creator") or "").lower() == (creator or "").lower()]
    if not same_creator:
        return report
    fps = dedupe.segment_fingerprints(x, tail)
    for p in same_creator:
        idx = index.read(library / p / "index.json")
        evs = sorted(idx.get("events", []), key=lambda e: e["start"])[-1:]  # ... vs the last of theirs
        ref_all = dedupe.pack_fingerprints(library, work, p, idx)
        changed = False
        for s in tail:
            for ev in evs:
                rfp = ref_all.get(ev["file"])
                if not rfp:
                    continue
                score, count = dedupe.match(fps[s["key"]], rfp)
                if dedupe.is_match(score, count):
                    _flag(s, f"outro sting: same audio ends {p}")
                    if s["key"] not in report["sting"]:
                        report["sting"].append(s["key"])
                    note = f"outro sting: same audio ends {pack}"
                    if not ev.get("do_not_use") or note not in (ev.get("note") or ""):
                        ev["do_not_use"] = True
                        if note not in (ev.get("note") or ""):
                            ev["note"] = "; ".join(filter(None, [ev.get("note"), note]))
                        changed = True
                        report["other_packs_flagged"].append(f"{p}/{ev['file']}")
        if changed:
            index.write(library / p / "index.json", idx)
    return report
