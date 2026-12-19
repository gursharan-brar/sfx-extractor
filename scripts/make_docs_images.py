"""Regenerate the README screenshots from the synthetic fixtures (no real audio).

    python scripts/make_docs_images.py
"""

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

import make_fixture  # noqa: E402
from captioncut import pipeline  # noqa: E402


def main() -> None:
    out = ROOT / "docs" / "img"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        vids = make_fixture.build(d / "fx")
        for name, prefix in [("reel_a", "p1"), ("reel_b", "p2")]:
            pipeline.extract(pipeline.Options(video=vids[name], pack=name, creator="@fixture", prefix=prefix,
                                              title=f"Fixture {name}", work=d / "work", library=d / "library"))
        shutil.copy(d / "work" / "reel_a" / "region.png", out / "region.png")
        shutil.copy(d / "library" / "reel_a" / "catalogue.png", out / "catalogue.png")
        shutil.copy(d / "library" / "reel_a" / "contact.png", out / "contact.png")
        shutil.copy(d / "library" / "reel_b" / "contact.png", out / "contact_dark_on_light.png")
    for p in sorted(out.glob("*.png")):
        print(p.relative_to(ROOT))


if __name__ == "__main__":
    main()
