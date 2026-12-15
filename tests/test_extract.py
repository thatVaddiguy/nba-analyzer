import numpy as np
import pandas as pd
import pytest

from broadcast import calibration_json, render
from court_replay.extract import homography
from court_replay.extract.calibration import Calibration
from court_replay.extract.camera import chain_homographies
from court_replay.extract.detect import FakeDetector
from court_replay.extract.pipeline import ExtractOptions, extract
from court_replay.extract.teams import assign_teams
from court_replay.stats import analyse


def test_homography_fit_and_loo():
    rng = np.random.default_rng(0)
    H = np.array([[1.2, 0.1, 30], [0.05, 0.9, 10], [0.0004, 0.0002, 1]])
    src = rng.uniform(0, 500, (8, 2))
    dst = homography.apply(H, src)
    fit = homography.fit(src, dst)
    assert np.allclose(homography.apply(fit, src), dst, atol=1e-6)
    assert homography.loo_error(src, dst) < 1e-6
    assert np.isnan(homography.loo_error(src[:4], dst[:4]))
    with pytest.raises(ValueError):
        homography.validate(fit, np.c_[np.arange(5.0), np.arange(5.0)], np.c_[np.arange(5.0), 2 * np.arange(5.0)])


def test_calibration_reports_problems():
    cal = Calibration.from_json({"keyframes": [
        {"frame": 0, "points": {"left_far_corner": [0, 0], "right_far_corner": [10, 0], "far_midcourt": [5, 0]}},
    ]})
    assert not cal.usable()
    assert "need at least 4" in cal.report()[0]["problem"]
    with pytest.raises(ValueError, match="unknown landmark"):
        Calibration.from_json({"keyframes": [{"frame": 0, "points": {"nope": [0, 0]}}]})


def test_chain_blends_between_anchors():
    A = np.eye(3)
    B = np.diag([2.0, 2.0, 1.0])
    out, _ = chain_homographies(5, [np.eye(3)] * 5, {0: A, 4: B})
    assert np.allclose(out[0], A) and np.allclose(out[4], B)
    assert np.allclose(out[2], (A + B) / 2)
    out, _ = chain_homographies(3, [np.eye(3), None, np.eye(3)], {0: A})
    assert out[1] is None and out[2] is None  # motion lost breaks the chain


def test_assign_teams_splits_colours():
    rows = []
    for t in range(10):
        lab = (50, 60, 45) if t < 5 else (90, 0, 0)
        rows += [(t, *lab, 3.0)] * 4
    rows += [(99, 55, 0, 1, 30.0)] * 4  # striped referee
    roles, colours = assign_teams(pd.DataFrame(rows, columns=["track_id", "L", "a", "b", "Lstd"]))
    assert roles[99] == "referee"
    assert len({roles[t] for t in range(5)}) == 1 and len({roles[t] for t in range(5, 10)}) == 1
    assert roles[0] != roles[9]
    assert set(colours) == {"home", "away"}


def test_extract_synthetic_broadcast(tmp_path):
    video = tmp_path / "v.mp4"
    _, dets, truth = render(video, seconds=3)
    cal = Calibration.from_json(calibration_json(0))
    seen = []
    clip = extract(video, cal, tmp_path / "clip", ExtractOptions(home_name="Red", away_name="White"),
                   lambda f, m: seen.append(f), detector=FakeDetector(dets))
    assert seen[-1] == 1.0 and seen == sorted(seen)
    assert (tmp_path / "clip" / "boxes.parquet").exists()
    assert (tmp_path / "clip" / clip.meta.source_video).exists()
    people = clip.frames.loc[clip.frames.role.isin(["home", "away", "referee"]) & clip.frames.observed]
    m = people.merge(truth, on="frame", suffixes=("", "_t"))
    m["d"] = np.hypot(m.x - m.x_t, m.y - m.y_t)
    best = m.loc[m.groupby(["frame", "track_id"]).d.idxmin()]
    # The camera pans ~110 px over the clip; positions must follow it.
    assert best.d.median() < 0.5
    assert best.d.quantile(0.95) < 2.0
    # Each extracted track has one true role; refs are found; teams separate.
    mapping = best.groupby("track_id").agg(role=("role", "first"), true=("role_t", lambda s: s.mode()[0]))
    assert (mapping.loc[mapping.true == "referee", "role"] == "referee").all()
    players = mapping.loc[mapping.true != "referee"]
    majority = {}
    for true_team in ("home", "away"):
        roles = players.loc[players.true == true_team, "role"]
        majority[true_team] = roles.mode()[0]
        assert (roles == majority[true_team]).mean() >= 0.8  # an ID swap may mix one track
    assert majority["home"] != majority["away"]
    ball = clip.frames.loc[clip.frames.role == "ball"]
    assert ball.observed.mean() > 0.8
    analyse(clip)
