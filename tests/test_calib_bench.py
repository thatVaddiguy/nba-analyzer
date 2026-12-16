"""Calibration accuracy on hand-labelled broadcast stills (tests/data/calib_gt)."""

import numpy as np

from court_replay.extract import autocal, bench
from court_replay.extract.shots import Shot, ShotList


def test_camera_position_from_several_views():
    C = (2.0, 128.0, 38.0)
    size = (1280, 720)
    views = autocal.cameras([-12, 3, 15, 22], [14, 16, 13, 17], [1600, 2400, 3000, 2000], C, size)
    pos, rms = autocal.camera_position(list(views), size)
    assert np.allclose(pos, C, atol=1.5)
    assert max(rms) < 1.0
    assert autocal.camera_position(list(views[:1]), size) is None  # one view can't tell


def test_error_measure_is_zero_for_the_truth():
    name, image, H = bench.load()[0]
    G = np.linalg.inv(H)
    ft, px = bench.errors(H, G / G[2, 2], (image.shape[1], image.shape[0]))
    assert len(ft) > 50 and ft.max() < 1e-6 and px.max() < 1e-6


def test_shot_list_keeps_the_camera(tmp_path):
    shots = ShotList(59.94, 100, 1280, 720, [Shot(0, 100, "wide", camera=True)], camera=[1.0, 130.0, 37.5])
    shots.save(tmp_path)
    back = ShotList.from_json(shots.to_json())
    assert back.camera == [1.0, 130.0, 37.5] and back.shots[0].camera


def test_benchmark_found_rate_and_accuracy():
    """No person boxes and no prior: the hardest case. Guard against regressions."""
    s = bench.run(bench.auto())
    d = s.as_dict()
    assert d["found"] >= 10, bench.format_summary(s)
    assert d["median_ft"] < 1.0, bench.format_summary(s)
    assert not any(r.wrong_side for r in s.frames), bench.format_summary(s)
