"""Small shared helpers: paths, JSON, tables, slugs."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}


def work_root(override: str | Path | None = None) -> Path:
    return Path(override or os.environ.get("CAPTIONCUT_WORK", "work"))


def library_root(override: str | Path | None = None) -> Path:
    return Path(override or os.environ.get("CAPTIONCUT_LIBRARY", "library"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def snake(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", text.lower()).strip("_")
    s = re.sub(r"_+", "_", s)
    if len(s) > max_len:
        s = s[:max_len].rstrip("_")
    return s or "untitled"


def fmt_time(t: float | None) -> str:
    if t is None:
        return "-"
    m, s = divmod(float(t), 60.0)
    return f"{int(m)}:{s:06.3f}"


def table(rows: Sequence[Sequence[Any]], headers: Sequence[str]) -> str:
    """Plain-text table (no colour, safe for logs and agents)."""
    cells = [[str(h) for h in headers]] + [["" if c is None else str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    lines = []
    for n, r in enumerate(cells):
        lines.append("  ".join(c.ljust(widths[i]) for i, c in enumerate(r)).rstrip())
        if n == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def find_videos(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)


def chunks(seq: Sequence[Any], n: int) -> Iterable[Sequence[Any]]:
    n = max(1, n)
    k = (len(seq) + n - 1) // n
    for i in range(0, len(seq), max(1, k)):
        yield seq[i : i + k]
