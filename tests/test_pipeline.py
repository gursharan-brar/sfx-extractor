"""End-to-end tests on the synthetic reels from make_fixture.py."""

import json
import shutil

import numpy as np
import pytest
import soundfile as sf

from captioncut import index, pipeline, verify
from conftest import needs_tools
import make_fixture

pytestmark = needs_tools
TOL = 0.020  # cut points within 20 ms of the truth


def _caption_segments(r):
    return [s for s in r["segments"] if s["kind"] == "caption"]


@pytest.mark.parametrize("reel", ["reel_a", "reel_b", "reel_c"])
def test_caption_text_matches(extracted, reel):
    r = extracted["results"][reel]
    assert [s["caption"] for s in _caption_segments(r)] == extracted["truth"][reel]["captions"]


@pytest.mark.parametrize("reel", ["reel_a", "reel_b", "reel_c"])
def test_cut_points_within_20ms(extracted, reel):
    segs = sorted(extracted["results"][reel]["segments"], key=lambda s: s["start"])
    truth = extracted["truth"][reel]["sounds"]
    assert len(segs) == len(truth)
    for s, t in zip(segs, truth):
        assert abs(s["start"] - t["start"]) <= TOL, (s["caption"], s["start"], t["start"])
        assert abs(s["end"] - t["end"]) <= TOL, (s["caption"], s["end"], t["end"])


def test_back_to_back_pair_cut_at_quietest_point(extracted):
    segs = {s["caption"]: s for s in extracted["results"]["reel_a"]["segments"]}
    assert segs["Click"]["end_reason"] == "quietest point"
    assert segs["Whoosh"]["start_reason"] == "quietest point"
    assert segs["Click"]["end"] == segs["Whoosh"]["start"]
    assert segs["Gears"]["end_reason"] == "silence gap"


def test_auto_region_skips_watermark(extracted):
    y0, y1, _, _ = extracted["results"]["reel_a"]["region"]
    assert extracted["results"]["reel_a"]["region_mode"] == "auto"
    assert 400 < y0 < 470 and 490 < y1 < 560  # caption baseline at 0.72 * 640, watermark at y=40


def test_cta_flagged(extracted):
    segs = {s["caption"]: s for s in extracted["results"]["reel_a"]["segments"]}
    assert segs["Follow for more"]["do_not_use"]
    assert "call to action" in segs["Follow for more"]["note"]
    assert not segs["Gears"]["do_not_use"]


def test_sting_flagged_in_both_reels(extracted):
    lib = extracted["library"]
    b_out = [s for s in extracted["results"]["reel_b"]["segments"] if s["kind"] == "outro"]
    assert len(b_out) == 1 and b_out[0]["do_not_use"]
    assert "same audio ends reel_a" in b_out[0]["note"]
    a_idx = index.read(lib / "reel_a" / "index.json")
    a_last = sorted(a_idx["events"], key=lambda e: e["start"])[-1]
    assert a_last["do_not_use"] and "sting" in a_last["note"]


def test_duplicate_caught_and_nothing_deleted(extracted):
    r = extracted["results"]["reel_c"]
    assert r["duplicate_of"] == "reel_a"
    assert (extracted["library"] / "reel_a" / "index.json").exists()
    assert (extracted["library"] / "reel_c" / "index.json").exists()
    assert extracted["results"]["reel_b"]["duplicate_of"] is None


def test_index_schema_and_files(extracted):
    lib = extracted["library"]
    idx = index.read(lib / "reel_a" / "index.json")
    assert index.validate(idx) == []
    assert idx["schema"] == 1 and idx["creator"] == "@fixture" and idx["source_title"] == "Fixture reel_a"
    assert idx["extracted_with"].startswith("captioncut ")
    ev = idx["events"][0]
    assert ev["id"] == "p1_01" and ev["file"] == "p1_01_gears.wav" and ev["name"] == "gears"
    assert ev["label_on_screen"] == "Gears" and ev["licence"] == "UNCLEAR"
    assert ev["cut_reason"] == ["onset", "silence gap"]
    assert [e["file"] for e in idx["events"]][4] == "p1_05_gears_2.wav"
    for e in idx["events"]:
        assert (lib / "reel_a" / e["file"]).exists()
    for f in ("catalogue.png", "contact.png"):
        assert (lib / "reel_a" / f).stat().st_size > 10_000
    assert (extracted["work"] / "reel_a" / "region.png").exists()
    for stage_file in ("meta.json", "audio.wav", "envelope.npy", "onsets.json", "region.json", "ocr.json",
                       "captions.json", "segments.json", "classify.json", "dedupe.json", "verify.json"):
        assert (extracted["work"] / "reel_a" / stage_file).exists(), stage_file


def test_cuts_are_bit_exact_slices(extracted):
    lib, work = extracted["library"], extracted["work"]
    src, sr = sf.read(str(work / "reel_a" / "audio.wav"), dtype="int32", always_2d=True)
    idx = index.read(lib / "reel_a" / "index.json")
    for ev in idx["events"]:
        cut, sr2 = sf.read(str(lib / "reel_a" / ev["file"]), dtype="int32", always_2d=True)
        info = sf.info(str(lib / "reel_a" / ev["file"]))
        assert sr2 == 48000 and info.subtype == "PCM_24" and info.channels == 2
        a = int(round(ev["start"] * sr))  # index times are rounded to 1 ms
        assert any(np.array_equal(cut, src[k:k + len(cut)]) for k in range(a - 48, a + 49))


def test_verify_passes_on_clean_cuts(extracted):
    rows, total = verify.verify(extracted["library"])
    assert total == 8 + 5 + 8
    assert rows == [], rows


def test_readme_lists_packs_and_licence(extracted):
    text = (extracted["library"] / "README.md").read_text()
    assert "## reel_a" in text and "p1_01_gears.wav" in text
    assert "grants no rights" in text
    assert "**do not use**" in text


def test_rerun_is_cached_and_keeps_licence(extracted, fixtures):
    lib, work = extracted["library"], extracted["work"]
    p = lib / "reel_b" / "index.json"
    idx = json.loads(p.read_text())
    idx["events"][0]["licence"] = "CLEARED: test"
    p.write_text(json.dumps(idx))
    r = pipeline.extract(pipeline.Options(video=fixtures["videos"]["reel_b"], pack="reel_b", creator="@fixture",
                                          work=work, library=lib))
    assert r["stages_run"] == []  # probe/audio/region/ocr reused
    assert r["prefix"] == "p2"
    assert index.read(p)["events"][0]["licence"] == "CLEARED: test"


def test_verify_catches_bad_cut_and_overrides_apply(fixtures, tmp_path):
    work, lib = tmp_path / "work", tmp_path / "library"
    (work / "bad").mkdir(parents=True)
    (work / "bad" / "overrides.yaml").write_text(
        "rename:\n  4: Bell\n"
        "nudge:\n  1: {end_ms: -250}\n"       # cut Bubble mid-sound: tail fails
        "merge:\n  - [2, 3]\n"                 # Laser + Thud in one file: single event fails
        "do_not_use:\n  4: test flag\n")
    r = pipeline.extract(pipeline.Options(video=fixtures["videos"]["reel_b"], pack="bad", prefix="b1",
                                          work=work, library=lib))
    caps = [s["caption"] for s in r["segments"]]
    assert caps == ["Bubble", "Laser", "Bell", ""]
    checks = {(f["id"], f["check"]) for f in r["verify_failures"]}
    assert ("b1_01", "tail decays") in checks
    assert ("b1_02", "single event") in checks
    bell = [s for s in r["segments"] if s["caption"] == "Bell"][0]
    assert bell["do_not_use"] and "test flag" in bell["note"]
    # the files on disk were not "fixed"
    assert sf.info(str(lib / "bad" / "b1_01_bubble.wav")).duration < 0.3


def test_music_bed_is_refused(fixtures, tmp_path):
    r = pipeline.extract(pipeline.Options(video=fixtures["videos"]["reel_m"], pack="bed",
                                          work=tmp_path / "w", library=tmp_path / "l",
                                          region="440,520,0,360"))
    assert r["status"] == "music_bed"
    assert "not extractable" in r["message"]
    assert not (tmp_path / "l" / "bed").exists()


def test_missing_file_is_hard_failure(tmp_path):
    with pytest.raises(pipeline.PipelineError):
        pipeline.extract(pipeline.Options(video=tmp_path / "nope.mp4", pack="x", work=tmp_path, library=tmp_path))


def test_fixture_truth_shapes(fixtures):
    assert set(make_fixture.EXPECTED) == {"reel_a", "reel_b"}
    assert shutil.which("ffmpeg")
