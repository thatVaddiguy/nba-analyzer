import numpy as np
import pandas as pd
import pytest

from court_replay.tracking import (
    FRAME_COLUMNS, Clip, MatchMeta, TeamMeta, TrackingFormatError, frame_range,
)


def _meta(n=3):
    return MatchMeta(25.0, TeamMeta("H", "#FF0000"), TeamMeta("A", "#0000FF"), "test", n)


def _rows():
    return pd.DataFrame([
        (0, 0.0, 1, "home", 0.0, 0.0, np.nan, True, 1.0),
        (0, 0.0, 0, "ball", 1.0, 0.0, 4.0, True, 1.0),
        (1, 0.04, 1, "home", 0.5, 0.0, np.nan, False, 0.0),
        (2, 0.08, 1, "home", 1.0, 0.0, np.nan, 1, 1.0),
    ], columns=FRAME_COLUMNS)


def test_roundtrip(tmp_path):
    clip = Clip(_meta(), _rows())
    clip.save(tmp_path / "c")
    again = Clip.load(tmp_path / "c")
    assert again.meta.n_frames == 3
    pd.testing.assert_frame_equal(again.frames, clip.frames)
    assert again.frames.observed.dtype == bool


def test_dense_layout():
    pos, tracks = Clip(_meta(), _rows()).dense()
    assert list(tracks) == [0, 1]
    assert pos.shape == (3, 2, 4)
    assert pos[1, 1, 3] == 2  # carried
    assert pos[1, 0, 3] == 0 and np.isnan(pos[1, 0, 0])  # ball absent
    assert pos[0, 0, 2] == 4.0


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.assign(role="goalie"), "invalid roles"),
    (lambda d: d.assign(x=np.inf), "finite"),
    (lambda d: pd.concat([d, d.iloc[:1]]), "duplicate"),
    (lambda d: d.assign(frame=d.frame + 5), "out of range"),
    (lambda d: d.assign(observed="yes"), "observed"),
    (lambda d: d.assign(track_id=1.5), "integral"),
    (lambda d: d.drop(columns="z"), "missing"),
])
def test_validation(mutate, message):
    with pytest.raises(TrackingFormatError, match=message):
        Clip(_meta(), mutate(_rows()))


def test_bad_colour_and_version(tmp_path):
    with pytest.raises(TrackingFormatError):
        TeamMeta("x", "red")
    clip = Clip(_meta(), _rows())
    clip.save(tmp_path / "c")
    text = (tmp_path / "c" / "match.json").read_text().replace('"format_version": 1', '"format_version": 9')
    (tmp_path / "c" / "match.json").write_text(text)
    with pytest.raises(TrackingFormatError, match="format_version"):
        Clip.load(tmp_path / "c")


def test_frame_range():
    assert frame_range(25, 100, 1, 2) == (25, 50)
    assert frame_range(25, 100, 0, 100) == (0, 100)
    with pytest.raises(ValueError):
        frame_range(25, 100, 3, 1)
