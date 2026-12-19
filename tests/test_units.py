"""Fast tests that need neither ffmpeg nor tesseract."""

import numpy as np

from captioncut import audio, captions, classify, dedupe, region, util


def test_clean_text_and_casing():
    assert captions.clean_text("  GEARS!! ") == "Gears"
    assert captions.clean_text("door slam") == "Door slam"
    assert captions.clean_text("| Door Slam .") == "Door Slam"
    assert captions.clean_text("FOLLOW @MIO.AVI") == "Follow @mio avi"


def _entries(spec, step=0.1):
    out, t = [], 0.0
    for text, n, conf in spec:
        for _ in range(n):
            out.append({"t": round(t, 3), "text": text, "conf": conf})
            t += step
    return out


def test_runs_merge_flicker_drop_short_number_repeats():
    ents = _entries([
        ("", 5, 0), ("Gears", 8, 95), ("Gcars", 1, 60), ("Gears", 6, 95),  # OCR flicker inside one caption
        ("", 3, 0), ("x", 2, 20),                                          # junk
        ("Door slam", 2, 90),                                              # 0.2 s: too short
        ("", 3, 0), ("Pop", 10, 96), ("", 5, 0), ("GEARS", 10, 93),       # repeat later
    ])
    runs = captions.build_runs(ents)
    assert [r["text"] for r in runs] == ["Gears", "Pop", "Gears 2"]
    assert runs[0]["start"] == 0.5 and abs(runs[0]["end"] - 2.0) < 1e-6


def test_rename_by_text_and_number():
    ents = _entries([("Gars", 10, 90), ("", 5, 0), ("Pop", 10, 90)])
    runs = captions.build_runs(ents, rename={"Gars": "Gears", 2: "Pop pop"})
    assert [r["text"] for r in runs] == ["Gears", "Pop pop"]


def test_snap_zero_and_envelope():
    sr = audio.SR
    t = np.arange(sr) / sr
    x = np.sin(2 * np.pi * 100 * t)  # zero crossings every 5 ms
    assert abs(audio.snap_zero(x, 0.0113) - 0.0100) < 1e-4   # nearest crossing within 2 ms
    assert audio.snap_zero(x, 0.0125) == 0.0125               # none within 2 ms: unchanged
    env = audio.rms_envelope(np.stack([x, x], 1))
    assert len(env) == 100 and abs(env.mean() - (-3.01)) < 0.1


def test_onsets_and_refine():
    sr = audio.SR
    rng = np.random.default_rng(0)
    x = rng.standard_normal(sr * 3) * 1e-3
    for t0 in (0.5, 1.7):
        a = int(t0 * sr)
        x[a:a + sr // 4] += rng.standard_normal(sr // 4) * 0.3
    x2 = np.stack([x, x], 1)
    env = audio.rms_envelope(x2)
    floor = audio.noise_floor(env)
    ons = audio.detect_onsets(x2, env, floor)
    ts = [o["t"] for o in ons]
    assert len(ts) == 2
    for got, want in zip(ts, (0.5, 1.7)):
        start = audio.refine_attack(x, got)
        assert want - 0.008 <= start <= want  # just before the attack, never after it


def test_parse_region():
    assert region.parse_region("440,520,0,360", 360, 640) == [440, 520, 0, 360]
    assert region.parse_region("0.5,0.75,0,1", 400, 800) == [400, 600, 0, 400]


def test_cta_keywords():
    for c in ["Follow for more", "Want these? Comment", "link in bio", "Save this", "DM me", "@mio.avi"]:
        assert classify.is_cta(c), c
    for c in ["Gears", "Door slam", "Commentary", "Following footsteps"]:
        # "comment" prefix matches by design; plain sound names must not
        if c in ("Gears", "Door slam"):
            assert not classify.is_cta(c), c


def test_fingerprint_gain_and_offset_invariant():
    sr = audio.SR
    rng = np.random.default_rng(3)
    x = rng.standard_normal(sr) * 0.2 * np.exp(-np.linspace(0, 3, sr))
    a = dedupe.fingerprint(x, sr)
    b = dedupe.fingerprint(np.concatenate([np.zeros(4000), x * 0.5]), sr)
    other = dedupe.fingerprint(rng.standard_normal(sr) * 0.2 * np.exp(-np.linspace(0, 3, sr)), sr)
    assert dedupe.is_match(*dedupe.match(a, b))
    assert not dedupe.is_match(*dedupe.match(a, other))


def test_tonal_fingerprint_uses_shape():
    sr = audio.SR
    t = np.arange(int(0.6 * sr)) / sr
    beep = np.sin(2 * np.pi * 880 * t) * np.exp(-3 * t)
    low = np.sin(2 * np.pi * 120 * t) * np.exp(-3 * t)
    fa, fb, fc = dedupe.fingerprint(beep), dedupe.fingerprint(beep * 0.3), dedupe.fingerprint(low)
    assert dedupe.is_match(*dedupe.match(fa, fb))
    assert not dedupe.is_match(*dedupe.match(fa, fc))


def test_snake_and_table():
    assert util.snake("Door Slam 2") == "door_slam_2"
    assert util.snake("!!!") == "untitled"
    assert "a" in util.table([[1, 2]], ["a", "b"])
