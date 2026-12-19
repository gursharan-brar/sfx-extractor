import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from captioncut import pipeline  # noqa: E402
import make_fixture  # noqa: E402

needs_tools = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("tesseract")),
    reason="ffmpeg and tesseract are required (run scripts/setup.sh)",
)


@pytest.fixture(scope="session")
def fixtures(tmp_path_factory):
    if not (shutil.which("ffmpeg") and shutil.which("tesseract")):
        pytest.skip("ffmpeg and tesseract are required")
    out = tmp_path_factory.mktemp("fixtures")
    made = make_fixture.build(out)
    truth = {k: json.loads((out / f"{k}.truth.json").read_text()) for k in ("reel_a", "reel_b", "reel_c")}
    return {"dir": out, "videos": made, "truth": truth}


@pytest.fixture(scope="session")
def extracted(fixtures, tmp_path_factory):
    """reel_a, then reel_b (same creator, same sting), then reel_c (a duplicate of reel_a)."""
    root = tmp_path_factory.mktemp("lib")
    work, library = root / "work", root / "library"
    results = {}
    for name, prefix in [("reel_a", "p1"), ("reel_b", "p2"), ("reel_c", None)]:
        results[name] = pipeline.extract(pipeline.Options(
            video=fixtures["videos"][name], pack=name, creator="@fixture", prefix=prefix,
            title=f"Fixture {name}", work=work, library=library))
    return {"work": work, "library": library, "results": results, "truth": fixtures["truth"]}
