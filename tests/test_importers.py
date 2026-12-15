import io
import json

import pytest

from court_replay.importers import import_csv, import_sportvu
from court_replay.stats import analyse


def _game(n=60):
    players = lambda tid, base: [  # noqa: E731
        {"lastname": f"P{i}", "firstname": "T", "playerid": base + i, "jersey": str(i), "position": "G"} for i in range(5)
    ]
    moments = []
    for k in range(n):
        ents = [[-1, -1, 47 + k * 0.2, 25, 4.0]]
        ents += [[1, 100 + i, 40 + i * 2 + k * 0.2, 20 + i, 0] for i in range(5)]
        ents += [[2, 200 + i, 50 + i * 2, 30 - i, 0] for i in range(5)]
        moments.append([1, 1_000_000 + k * 40, 720 - k * 0.04, 24 - k * 0.04, None, ents])
    gap = [m[:] for m in moments[-5:]]
    for m in gap:
        m[1] += 10_000  # a jump in wall-clock time -> cut
    home = {"name": "Homers", "teamid": 1, "abbreviation": "HMR", "players": players(1, 100)}
    away = {"name": "Visitors", "teamid": 2, "abbreviation": "VIS", "players": players(2, 200)}
    # Events overlap: the second repeats moments of the first.
    return {"gameid": "001", "gamedate": "2016-01-01", "events": [
        {"eventId": "1", "home": home, "visitor": away, "moments": moments},
        {"eventId": "2", "home": home, "visitor": away, "moments": moments[30:] + gap},
    ]}


def test_sportvu_json(tmp_path):
    path = tmp_path / "g.json"
    path.write_text(json.dumps(_game()))
    clip = import_sportvu(path, period=1, end=None)
    assert clip.meta.n_frames == 65  # duplicates removed
    assert clip.meta.home.name == "Homers"
    assert clip.clock.cut.sum() == 2  # start + gap
    ball = clip.frames.loc[clip.frames.role == "ball"]
    assert ball.z.eq(4.0).all()
    assert clip.frames.x.between(-47, 47).all()
    assert {p.name for p in clip.meta.players} >= {"T P0"}
    analyse(clip)


def test_sportvu_7z_bytes(tmp_path):
    py7zr = pytest.importorskip("py7zr")
    src = tmp_path / "game.json"
    src.write_text(json.dumps(_game(20)))
    archive = tmp_path / "g.7z"
    with py7zr.SevenZipFile(archive, "w") as z:
        z.write(src, "game.json")
    clip = import_sportvu(archive.read_bytes(), end=None)
    assert clip.meta.n_frames == 25  # 20 + 5 moments after the gap


def test_csv_metres_corner():
    text = "t,track_id,role,x,y,name,number\n0,1,home,14.3,7.6,Ann,3\n0.04,1,home,14.4,7.6,Ann,3\n0,9,ball,14.5,7.6,,\n"
    clip = import_csv(io.StringIO(text), fps=25, units="m", origin="corner")
    assert clip.meta.n_frames == 2
    row = clip.frames.iloc[0]
    assert row.x == pytest.approx(14.3 * 3.28084 - 47, abs=0.01)
    assert clip.meta.players[0].name == "Ann"
