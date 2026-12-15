"""Auto-calibration on real broadcast frames.

The stills in tests/data/broadcast come from the broadcast test clips. The
reference lane corners are where the reviewed auto-calibration puts them; a
change that moves them more than a few pixels, or that finds a court in the
close-up, is a regression.

Floors and paint differ from arena to arena, so the same frames are also run
with their colours remapped (hue turned, channels swapped): the court must
still be found in the same place.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from court_replay.extract import homography
from court_replay.extract.autocal import auto_calibrate

DATA = Path(__file__).parent / "data" / "broadcast"
REF = json.loads((DATA / "reference.json").read_text())["frames"]


def frame(name: str) -> np.ndarray:
    image = cv2.imread(str(DATA / f"{name}.jpg"))
    assert image is not None, name
    return image


def corner_error(fit, name: str) -> float:
    ref = REF[name]
    got = homography.apply(fit.H, np.array(ref["court_ft"], float))
    return float(np.abs(got - np.array(ref["image_px"])).max())


def turn_hue(image: np.ndarray, degrees: int) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = ((hsv[..., 0].astype(int) + degrees // 2) % 180).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


@pytest.mark.parametrize("name", ["right_basket", "left_basket"])
def test_finds_the_court(name):
    fit = auto_calibrate(frame(name))
    assert fit is not None
    assert corner_error(fit, name) < 25  # px in a 1280-wide frame


def test_close_up_is_not_a_court_view():
    assert auto_calibrate(frame("closeup")) is None


@pytest.mark.parametrize("recolour", [
    lambda im: turn_hue(im, 120),          # purple paint -> green, gold -> blue
    lambda im: turn_hue(im, 240),
    lambda im: im[..., ::-1].copy(),       # swap red and blue
], ids=["hue+120", "hue+240", "rgb-swap"])
@pytest.mark.parametrize("name", ["right_basket", "left_basket"])
def test_does_not_depend_on_team_colours(name, recolour):
    fit = auto_calibrate(recolour(frame(name)))
    assert fit is not None
    assert corner_error(fit, name) < 25  # px in a 1280-wide frame
