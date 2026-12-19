"""index.json: one per pack, versioned schema."""

from __future__ import annotations

from pathlib import Path

from . import __version__
from .util import read_json, write_json

SCHEMA = 1
DEFAULT_LICENCE = "UNCLEAR"

EVENT_KEYS = ["id", "name", "file", "label_on_screen", "start", "end", "length", "cut_reason",
              "ocr_conf", "do_not_use", "note", "licence"]


class IndexError_(ValueError):
    pass


def build(pack: str, creator: str, source_title: str, source_sha: str, region: list[int],
          segments: list[dict], previous: dict | None = None, extra: dict | None = None) -> dict:
    old = {}
    if previous:
        for ev in previous.get("events", []):
            old[ev.get("name")] = ev
            old[ev.get("id")] = ev
    events = []
    for s in segments:
        prev = old.get(s["id"]) if old.get(s["id"], {}).get("name") == s["name"] else old.get(s["name"])
        licence = (prev or {}).get("licence", DEFAULT_LICENCE) or DEFAULT_LICENCE
        events.append({
            "id": s["id"],
            "name": s["name"],
            "file": s["file"],
            "label_on_screen": s["caption"],
            "start": round(s["start"], 3),
            "end": round(s["end"], 3),
            "length": round(s["end"] - s["start"], 3),
            "cut_reason": [s["start_reason"], s["end_reason"]],
            "ocr_conf": int(round(s.get("ocr_conf") or 0)),
            "do_not_use": bool(s.get("do_not_use")),
            "note": s.get("note", ""),
            "licence": licence,
        })
    idx = {
        "schema": SCHEMA,
        "pack": pack,
        "creator": creator,
        "source_title": source_title,
        "source_file_sha256": source_sha,
        "extracted_with": f"captioncut {__version__}",
        "region": list(region),
        "events": events,
    }
    if extra:
        idx.update(extra)
    return idx


def upgrade(data: dict) -> dict:
    """Bring an older index up to SCHEMA. Version 1 is the first, so only validate."""
    v = data.get("schema")
    if v is None:
        raise IndexError_("index.json has no 'schema' field")
    if v > SCHEMA:
        raise IndexError_(f"index.json schema {v} is newer than this captioncut understands ({SCHEMA})")
    for ev in data.get("events", []):
        ev.setdefault("licence", DEFAULT_LICENCE)
        ev.setdefault("do_not_use", False)
        ev.setdefault("note", "")
    data["schema"] = SCHEMA
    return data


def validate(data: dict) -> list[str]:
    problems = []
    for k in ["schema", "pack", "creator", "source_title", "source_file_sha256", "extracted_with", "region", "events"]:
        if k not in data:
            problems.append(f"missing top-level key {k!r}")
    for i, ev in enumerate(data.get("events", [])):
        for k in EVENT_KEYS:
            if k not in ev:
                problems.append(f"event {i}: missing {k!r}")
    return problems


def read(path: Path) -> dict:
    return upgrade(read_json(path))


def write(path: Path, data: dict) -> None:
    problems = validate(data)
    if problems:
        raise IndexError_("; ".join(problems))
    write_json(path, data)


def load_library(library: Path) -> dict[str, dict]:
    out = {}
    if not library.exists():
        return out
    for p in sorted(library.glob("*/index.json")):
        try:
            out[p.parent.name] = read(p)
        except Exception:  # noqa: BLE001 - a broken index should not stop the others
            continue
    return out
