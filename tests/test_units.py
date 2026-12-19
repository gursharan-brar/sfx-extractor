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


# ---- regressions found on a real reel: animated captions, swells, late sounds, ringing tails

def test_build_in_caption_merges_into_complete_text():
    ents = _entries([("", 5, 0), ("Hook", 4, 50), ("Hook 3", 60, 64), ("", 2, 0), ("ES_Riser Suction", 20, 94)])
    runs = captions.build_runs(ents)
    assert [r["text"] for r in runs] == ["Hook 3", "ES_Riser Suction"]
    assert runs[0]["start"] == 0.5


def _synthetic(spec, dur, seed=1):
    """spec: [(t0, t1, kind)] with kind 'swell' (rises from the floor, then a hard
    hit), 'late' (riser from the floor, hard stop) or 'ring' (decays slowly)."""
    sr = audio.SR
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(dur * sr)) * 10 ** (-70 / 20)
    for t0, t1, kind in spec:
        a, b = int(t0 * sr), int(t1 * sr)
        n = b - a
        u = np.linspace(0, 1, n)
        if kind == "swell":  # 0.5 s fade in from -60 dB, then flat
            env = np.where(u < 0.4, 10 ** ((-60 + 50 * u / 0.4) / 20), 10 ** (-10 / 20))
        elif kind == "late":
            env = 10 ** ((-55 + 45 * u) / 20)
        else:  # ring: tone decaying 40 dB over its length
            env = 10 ** ((-8 - 40 * u) / 20)
        sig = rng.standard_normal(n) if kind != "ring" else np.sin(2 * np.pi * 440 * np.arange(n) / sr) * 1.4
        x[a:b] += sig * env
    return np.stack([x, x], 1)


def test_align_swell_late_sound_and_ringing_tail():
    from captioncut import align
    # 1: swell rising out of the floor 0.5 s before its caption and its attack
    # 2: a tone that is still ringing when caption 3 appears
    # 3: a riser that starts 0.7 s after its caption
    x = _synthetic([(1.0, 2.2, "swell"), (3.0, 5.4, "ring"), (5.9, 7.0, "late")], 8.0)
    env = audio.rms_envelope(x)
    floor = audio.noise_floor(env)
    ons = audio.detect_onsets(x, env, floor)
    caps = [{"n": 1, "start": 1.45, "end": 2.9, "text": "Swell"},
            {"n": 2, "start": 2.95, "end": 5.2, "text": "Ring"},
            {"n": 3, "start": 5.2, "end": 7.5, "text": "Late"}]
    segs = align.align(caps, x, env, floor, ons, 8.0)["segments"]
    s1, s2, s3 = segs[:3]
    assert s1["start"] < 1.3, s1          # followed the swell back, not cut at the attack
    assert abs(s1["end"] - 2.2) < 0.03
    assert abs(s2["start"] - 3.0) < 0.02
    assert s3["start"] > 5.8, s3          # not latched onto ring's tail at 5.2-5.4
    assert abs(s3["end"] - 7.0) < 0.03
    assert s2["end"] <= s3["start"]
