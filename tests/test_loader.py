import numpy as np
import pytest

from captioncut.lib import sfx_lib
from conftest import needs_tools

pytestmark = needs_tools


@pytest.fixture
def lib(extracted):
    sfx_lib.set_library(extracted["library"])
    yield extracted["library"]
    sfx_lib.set_library("library")


@pytest.mark.parametrize("key,pack,file", [
    ("p1_02", None, "p1_02_door_slam.wav"),                # exact id
    ("p1_02_door_slam.wav", None, "p1_02_door_slam.wav"),  # exact file name
    ("p1_02_door_slam", None, "p1_02_door_slam.wav"),      # file name + .wav
    ("DOOR SLAM", "reel_a", "p1_02_door_slam.wav"),        # caption, any case
    ("slam", "reel_a", "p1_02_door_slam.wav"),             # substring of the short name
    ("bubble", None, "p2_01_bubble.wav"),
])
def test_loader_keys(lib, key, pack, file):
    x = sfx_lib.sfx(key, pack=pack)
    assert x.dtype == np.float32 and x.shape[0] == 2 and x.shape[1] > 1000
    import soundfile as sf
    ref, sr = sf.read(str(lib / (pack or ("reel_b" if file.startswith("p2") else "reel_a")) / file),
                      dtype="float32", always_2d=True)
    assert sr == 48000 and np.array_equal(x, ref.T)


def test_gain_and_mono(lib):
    x = sfx_lib.sfx("p1_01")
    y = sfx_lib.sfx("p1_01", gain_db=-6.0)
    assert np.allclose(y, x * 10 ** (-6 / 20), atol=1e-6)
    m = sfx_lib.sfx("p1_01", mono=True)
    assert m.shape == x.shape and np.array_equal(m[0], m[1])


def test_keyerror_suggests(lib):
    with pytest.raises(KeyError) as e:
        sfx_lib.sfx("gearz", pack="reel_a")
    assert "gears" in str(e.value).lower()
    with pytest.raises(KeyError):
        sfx_lib.sfx("gears")  # in reel_a and its duplicate reel_c: ambiguous


def test_flagged_and_cleared(lib):
    with pytest.raises(PermissionError):
        sfx_lib.sfx("Follow for more", pack="reel_a")
    assert sfx_lib.sfx("Follow for more", pack="reel_a", allow_flagged=True).shape[0] == 2
    with pytest.raises(PermissionError):
        sfx_lib.sfx("p1_01", cleared=True)


def test_no_effect_parameters():
    import inspect
    params = set(inspect.signature(sfx_lib.sfx).parameters)
    assert params == {"key", "pack", "gain_db", "mono", "cleared", "allow_flagged"}


def test_listing(lib, capsys):
    assert "reel_a" in sfx_lib.packs()
    sounds = sfx_lib.list_sounds("reel_b")
    assert len(sounds) == 5
    assert "p2_01_bubble.wav" in capsys.readouterr().out
