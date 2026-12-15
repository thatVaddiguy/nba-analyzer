import numpy as np
import pandas as pd
import pytest

from court_replay.stats import analyse, is_three
from court_replay.synthetic import synthetic_clip_with_truth
from court_replay.tracking import FRAME_COLUMNS, Clip, MatchMeta, TeamMeta


@pytest.mark.parametrize("seed", [0, 1, 2, 4])
def test_detects_scripted_events(seed):
    clip, truth = synthetic_clip_with_truth(120, seed=seed)
    result, _, _ = analyse(clip)
    shots = [e for e in result["events"] if e["type"] == "shot"]
    assert [(e["frame"], e["player"]) for e in shots] == [(f, p) for f, p, _, _ in truth.shots]
    assert [e["result"] == "made" for e in shots] == [m for _, _, m, _ in truth.shots]
    assert [e["points"] for e in shots if e["result"] == "made"] == [pt for _, _, m, pt in truth.shots if m]
    rebounds = [e for e in result["events"] if e["type"] == "rebound"]
    assert len(rebounds) == len(truth.rebounds)
    # Loose-ball scrums can credit a neighbour; most rebounders must match.
    same = sum((e["player"], e["offensive"]) == (p, o) for e, (_, p, o) in zip(rebounds, truth.rebounds))
    assert same >= 0.7 * len(rebounds)
    passes = [e for e in result["events"] if e["type"] == "pass"]
    assert abs(len(passes) - len(truth.passes)) <= max(3, 0.15 * len(truth.passes))


def test_box_score_is_consistent():
    clip, truth = synthetic_clip_with_truth(90, seed=3)
    result, _, _ = analyse(clip)
    for team in ("home", "away"):
        box = [b for b in result["box"] if b["team"] == team]
        assert sum(b["pts"] for b in box) == result["teams"][team]["points"]
        assert sum(b["fga"] for b in box) == result["teams"][team]["fga"]
    for b in result["box"]:
        assert b["top_mph"] is None or 0 < b["top_mph"] < 22
        assert b["distance_ft"] > 0
    share = [result["teams"][t]["possession_share"] for t in ("home", "away")]
    assert abs(sum(share) - 1) < 1e-6
    assert len(result["owner"]) == clip.meta.n_frames


def test_three_point_geometry():
    assert is_three(44.5, 22.6, 1)  # corner
    assert not is_three(44.5, 21.0, 1)
    assert is_three(15.0, 0.0, 1)  # top of the key, deep
    assert not is_three(25.0, 0.0, 1)
    assert is_three(-15.0, 0.0, -1)


def test_no_ball_and_empty_clip():
    meta = MatchMeta(25.0, TeamMeta("H", "#FF0000"), TeamMeta("A", "#0000FF"), "t", 0)
    result, _, _ = analyse(Clip(meta, pd.DataFrame(columns=FRAME_COLUMNS)))
    assert result["events"] == [] and result["owner"] == []
    meta = MatchMeta(25.0, TeamMeta("H", "#FF0000"), TeamMeta("A", "#0000FF"), "t", 10)
    rows = [(f, f / 25, 1, "home", f * 0.5, 0.0, np.nan, True, 1.0) for f in range(10)]
    result, _, _ = analyse(Clip(meta, pd.DataFrame(rows, columns=FRAME_COLUMNS)))
    assert result["events"] == []
    assert result["teams"]["home"]["possession_share"] is None


def test_carried_positions_add_nothing():
    meta = MatchMeta(25.0, TeamMeta("H", "#FF0000"), TeamMeta("A", "#0000FF"), "t", 30)
    rows = [(f, f / 25, 1, "home", f * 0.4, 0.0, np.nan, f < 10, 1.0) for f in range(30)]
    result, _, _ = analyse(Clip(meta, pd.DataFrame(rows, columns=FRAME_COLUMNS)))
    (b,) = result["box"]
    assert b["distance_ft"] == pytest.approx(9 * 0.4, abs=0.6)
