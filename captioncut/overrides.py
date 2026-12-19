"""work/<pack>/overrides.yaml: human or agent fixes that survive every re-run.

Segments are referred to by their caption number in captions.json (1-based,
on-screen order, before any split or merge), by "outro", by a split piece
("4a", "4b"), or by caption text.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from . import audio
from .captions import same

TEMPLATE = """\
# captioncut overrides for this pack. Re-run `captioncut extract` after editing.
# Segment keys are caption numbers from captions.json (1, 2, 3 ...), "outro",
# split pieces ("4a", "4b") or the caption text itself.
#
# region: [y0, y1, x0, x1]        # force the caption strip (pixels)
# rename:
#   "Gars": "Gears"               # by OCR text
#   3: "Door slam"                # by caption number
# nudge:
#   6: {start_ms: -20, end_ms: 150}
# split:
#   - {segment: 4, at: 12.80, names: ["Click", "Clack"]}
# merge:
#   - [7, 8]
# do_not_use:
#   9: "music sting"
"""


class OverrideError(ValueError):
    pass


def load(path: Path) -> dict:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise OverrideError(f"{path}: expected a mapping at the top level")
    known = {"region", "rename", "nudge", "split", "merge", "do_not_use"}
    unknown = set(data) - known
    if unknown:
        raise OverrideError(f"{path}: unknown keys {sorted(unknown)} (allowed: {sorted(known)})")
    return data


def ensure_template(path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(TEMPLATE, encoding="utf-8")


def rename_map(ov: dict) -> dict:
    out = {}
    for k, v in (ov.get("rename") or {}).items():
        out[int(k) if isinstance(k, int) or (isinstance(k, str) and k.isdigit()) else str(k)] = str(v)
    return out


def _find(segments: list[dict], key) -> dict | None:
    k = str(key)
    for s in segments:
        if s["key"] == k:
            return s
    for s in segments:
        if s["caption"] and isinstance(key, str) and same(s["caption"], key, 95):
            return s
    return None


def apply_segments(segments: list[dict], ov: dict, x_mono: np.ndarray, duration: float) -> tuple[list[dict], list[str]]:
    """Merge, split, nudge. Returns (segments, log)."""
    log: list[str] = []
    segs = [dict(s) for s in segments]

    for group in ov.get("merge") or []:
        members = [_find(segs, k) for k in group]
        if any(m is None for m in members) or len(members) < 2:
            raise OverrideError(f"merge {group}: unknown segment")
        members.sort(key=lambda s: s["start"])
        first, last = members[0], members[-1]
        first["end"] = last["end"]
        first["end_reason"] = last["end_reason"]
        first["note"] = "; ".join(filter(None, [first.get("note"), f"merged {'+'.join(str(k) for k in group)}"]))
        for m in members[1:]:
            segs.remove(m)
        log.append(f"merged {group}")

    for sp in ov.get("split") or []:
        s = _find(segs, sp.get("segment"))
        if s is None:
            raise OverrideError(f"split {sp}: unknown segment")
        at = float(sp["at"])
        if not (s["start"] < at < s["end"]):
            raise OverrideError(f"split {sp}: {at} is outside {s['start']:.3f}-{s['end']:.3f}")
        at = audio.snap_zero(x_mono, at)
        names = sp.get("names") or [f"{s['caption']} a", f"{s['caption']} b"]
        b = dict(s)
        s["end"], s["end_reason"] = at, "manual split"
        b["start"], b["start_reason"] = at, "manual split"
        s["caption"], b["caption"] = names[0], names[1]
        b["key"] = s["key"] + "b"
        s["key"] = s["key"] + "a"
        segs.insert(segs.index(s) + 1, b)
        log.append(f"split {sp.get('segment')} at {at:.3f}")

    for k, v in (ov.get("nudge") or {}).items():
        s = _find(segs, k)
        if s is None:
            raise OverrideError(f"nudge {k}: unknown segment")
        v = v or {}
        if v.get("start_ms"):
            s["start"] = audio.snap_zero(x_mono, max(0.0, s["start"] + float(v["start_ms"]) / 1000.0))
            s["start_reason"] = "manual nudge"
        if v.get("end_ms"):
            s["end"] = audio.snap_zero(x_mono, min(duration, s["end"] + float(v["end_ms"]) / 1000.0))
            s["end_reason"] = "manual nudge"
        log.append(f"nudged {k} {v}")

    for s in segs:
        s["start"], s["end"] = round(s["start"], 5), round(s["end"], 5)
        s["length"] = round(s["end"] - s["start"], 5)
    return segs, log


def apply_flags(segments: list[dict], ov: dict) -> list[str]:
    log = []
    for k, note in (ov.get("do_not_use") or {}).items():
        s = _find(segments, k)
        if s is None:
            raise OverrideError(f"do_not_use {k}: unknown segment")
        s["do_not_use"] = True
        s["note"] = "; ".join(filter(None, [s.get("note"), str(note or "marked do_not_use by override")]))
        log.append(f"do_not_use {k}")
    return log
