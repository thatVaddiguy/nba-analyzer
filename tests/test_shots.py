"""Shots: cuts, wide/close sorting, per-shot calibration, and wide-only live playback with seeking."""

import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from broadcast import camera_homography, frame_homography, render
from sequence_detector import SequenceDetector
from court_replay import server
from court_replay.extract import homography
from court_replay.extract.calibration import Calibration
from court_replay.extract.detect import FakeDetector
from court_replay.extract.pipeline import ExtractOptions, extract
from court_replay.extract.shots import ShotList, analyse, find_cuts, load_shots

FPS = 25
CLOSE = (25, 40)  # frames of the close-up
SHOTS = [(0, camera_homography(-8, 23, 900)), (40, camera_homography(14, 25, 1150))]


def _with_close_up(src, dst):
    """The broadcast with a zoomed-in close-up cut into frames CLOSE[0]..CLOSE[1]-1."""
    cap = cv2.VideoCapture(str(src))
    w, h = int(cap.get(3)), int(cap.get(4))
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    f = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if CLOSE[0] <= f < CLOSE[1]:
            crop = img[h // 2 - h // 8 : h // 2 + h // 8, w // 2 - w // 8 : w // 2 + w // 8]
            img = cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC)
        out.write(img)
        f += 1
    out.release()


@pytest.fixture(scope="module")
def footage(tmp_path_factory):
    d = tmp_path_factory.mktemp("shots")
    _, dets, _ = render(d / "raw.mp4", seconds=3.2, fps=FPS, shots=SHOTS, pan_speed=1.0)
    _with_close_up(d / "raw.mp4", d / "game.mp4")
    return d / "game.mp4", dets, analyse(d / "game.mp4")


def test_cuts_are_found(footage):
    video, _, _ = footage
    cuts, info = find_cuts(video)
    assert info["fps"] == pytest.approx(FPS) and info["n_frames"] == 80
    assert cuts == [CLOSE[0], CLOSE[1]]


def test_wide_shots_are_kept_and_calibrated(footage):
    _, _, shots = footage
    assert [(s.start, s.end) for s in shots.shots] == [(0, 25), (25, 40), (40, 80)]
    kinds = [s.kind for s in shots.shots]
    assert kinds[0] == "wide" and kinds[2] == "wide" and kinds[1] != "wide"
    for s in shots.wide():
        assert s.calibrated and s.start_homography is not None
        # The fit carried back to the shot's first frame matches the true camera there.
        G = np.asarray(s.start_homography, float)
        truth = frame_homography(s.start, 1.0, SHOTS)
        pts = np.array([[-30.0, -15.0], [30.0, -15.0], [30.0, 15.0], [-30.0, 15.0], [0.0, 0.0]])
        err = np.linalg.norm(homography.apply(G, pts) - homography.apply(truth, pts), axis=1)
        assert err.max() < 6, err
    assert shots.summary()["wide"] == 2 and shots.summary()["calibrated"] == 2
    kfs = shots.keyframes()
    assert len(kfs) >= 2
    for s in shots.wide():  # every wide shot is anchored at least once
        assert any(s.start <= k.frame < s.end for k in kfs)


def test_shot_list_round_trip(footage, tmp_path):
    _, _, shots = footage
    shots.save(tmp_path)
    again = load_shots(tmp_path)
    assert isinstance(again, ShotList) and again.to_json() == shots.to_json()
    assert again.next_wide(30).start == 40 and again.at(30).kind == shots.shots[1].kind


def _messages(ws, until, limit=2000):
    out = []
    for _ in range(limit):
        m = ws.receive()
        if m.get("bytes"):
            out.append(("frame", None))
            continue
        msg = json.loads(m["text"])
        out.append((msg["type"], msg))
        if until(msg):
            return out
    raise AssertionError("message never came")


def test_live_plays_wide_shots_only_and_seeks(footage, monkeypatch):
    video, dets, shots = footage
    folder = server.videos_root() / "game"
    folder.mkdir(parents=True)
    (folder / "game.mp4").write_bytes(video.read_bytes())
    (folder / "info.json").write_text(json.dumps({"id": "game", "file": "game.mp4"}))
    shots.save(folder)
    monkeypatch.setattr(server, "LIVE_DETECTOR_FACTORY", lambda: SequenceDetector(dets))
    client = TestClient(server.create_app())
    with client.websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "stream", "video_id": "game"})
        msgs = _messages(ws, lambda m: m["type"] == "ended")
        positions = [m["t"] for k, m in msgs if k == "position"]
        results = [m for k, m in msgs if k == "result"]
        # The close-up (1.0-1.6 s) is never shown or analysed.
        assert not any(1.04 < t <= 1.6 for t in positions), positions
        assert not any(1.0 <= r["t"] < 1.6 for r in results)
        # The second wide shot starts with its own calibration, on its first frame.
        shot_msgs = [m for k, m in msgs if k == "shot"]
        assert any(abs(m["start"] - 1.6) < 1e-6 for m in shot_msgs), shot_msgs
        assert any(r.get("recalibrated", {}).get("after") == "shot" and r["calibrated"] for r in results)
        info = next(m for k, m in msgs if k == "position")
        assert info["seekable"] and info["duration"] == pytest.approx(3.2)

        # Seek while paused: the frame there comes back, paused stays paused.
        ws.send_json({"type": "stream", "video_id": "game"})
        _messages(ws, lambda m: m["type"] == "result")
        ws.send_json({"type": "pause"})
        _messages(ws, lambda m: m["type"] == "paused")
        ws.send_json({"type": "seek", "t": 2.4})
        msgs = _messages(ws, lambda m: m["type"] == "position" and m["paused"] and m["t"] > 2.0)
        assert ("frame", None) in msgs
        assert any(k == "result" for k, _ in msgs)
        # A seek into the close-up lands on the next wide shot.
        ws.send_json({"type": "seek", "t": 1.2})
        msgs = _messages(ws, lambda m: m["type"] == "position" and m["paused"] and m["t"] < 2.0)
        assert msgs[-1][1]["t"] == pytest.approx(1.64, abs=0.05)
        assert any(k == "shot" for k, _ in msgs)
        ws.send_json({"type": "resume"})
        msgs = _messages(ws, lambda m: m["type"] == "ended")
        assert any(k == "result" for k, _ in msgs)


class _Recording(FakeDetector):
    def __init__(self, dets):
        super().__init__(dets)
        self.asked = []

    def detect(self, frames):
        self.asked += [f for f, _ in frames]
        return super().detect(frames)


def test_extract_skips_the_close_up(footage, tmp_path):
    video, dets, shots = footage
    cal = Calibration(FPS, shots.keyframes())
    det = _Recording(dets)
    clip = extract(video, cal, tmp_path / "clip", ExtractOptions(), detector=det, shots=shots)
    assert not any(CLOSE[0] <= f < CLOSE[1] for f in det.asked)
    assert clip.meta.n_frames == 80  # still in step with the video
    people = clip.frames.loc[clip.frames.role.isin(["home", "away", "referee"])]
    assert not people.frame.between(CLOSE[0], CLOSE[1] - 1).any()
    assert people.frame.lt(CLOSE[0]).any() and people.frame.ge(CLOSE[1]).any()
    assert bool(clip.clock.loc[clip.clock.frame == CLOSE[1], "cut"].iloc[0])


def test_jobs_shots_endpoints_and_wide_cut(footage):
    from court_replay.jobs import tasks

    video, _, _ = footage
    folder = server.videos_root() / "game"
    folder.mkdir(parents=True)
    (folder / "game.mp4").write_bytes(video.read_bytes())
    info = {"id": "game", "file": "game.mp4", "fps": FPS, "n_frames": 80, "filename": "game.mp4"}
    (folder / "info.json").write_text(json.dumps(info))
    # A stale automatic keyframe is replaced, a clicked one kept.
    (folder / "calibration.json").write_text(json.dumps({"fps": FPS, "keyframes": [
        {"frame": 70, "points": {}, "source": "auto", "homography": np.eye(3).tolist()}]}))
    done = tasks.autocalibrate({"video_id": "game"}, lambda f, m: None)
    assert done["result"]["wide"] == 2 and done["result"]["calibrated"] == 2
    assert "2 wide shots of 3" in done["message"]
    cal = json.loads((folder / "calibration.json").read_text())
    assert all(k["frame"] != 70 for k in cal["keyframes"])

    client = TestClient(server.create_app())
    listed = next(v for v in client.get("/api/videos").json() if v["id"] == "game")
    assert listed["shots"]["wide"] == 2 and listed["calibrated"]
    got = client.get("/api/videos/game/shots").json()
    assert [s["kind"] == "wide" for s in got["shots"]] == [True, False, True]

    cut = tasks.wide_cut_video({"video_id": "game"}, lambda f, m: None)
    new = server.videos_root() / cut["video_id"]
    new_info = json.loads((new / "info.json").read_text())
    assert new_info["n_frames"] == 65 and new_info["cut_from"] == "game"
    again = load_shots(new)
    assert [(s.start, s.end) for s in again.shots] == [(0, 25), (25, 65)]
    # The second shot's calibration moved with it: check against the true camera.
    s = again.shots[1]
    G = np.asarray(s.start_homography, float)
    truth = frame_homography(40, 1.0, SHOTS)
    pts = np.array([[-30.0, -15.0], [30.0, 15.0], [0.0, 0.0]])
    assert np.abs(homography.apply(G, pts) - homography.apply(truth, pts)).max() < 6
    first = cv2.VideoCapture(str(new / "video.mp4"))
    first.set(cv2.CAP_PROP_POS_FRAMES, 25)
    ok, img = first.read()
    ref = cv2.VideoCapture(str(video))
    ref.set(cv2.CAP_PROP_POS_FRAMES, 40)
    assert ok and np.abs(img.astype(int) - ref.read()[1].astype(int)).mean() < 8
    assert (new / "calibration.json").exists()


def test_sorting_hands_out_partial_lists_and_matches_one_process(footage):
    video, _, shots = footage
    updates = []
    import court_replay.extract.shots as mod

    old = mod.SAVE_EVERY_S
    mod.SAVE_EVERY_S = 0.0
    try:
        again = analyse(video, on_update=lambda sl: updates.append(ShotList.from_json(sl.to_json())), workers=1)
    finally:
        mod.SAVE_EVERY_S = old
    assert again.complete and again.sorted_until is None
    assert [(s.start, s.end, s.kind) for s in again.shots] == [(s.start, s.end, s.kind) for s in shots.shots]
    assert updates and not updates[0].complete
    assert any(s.kind == "pending" for u in updates for s in u.shots) or len(updates[0].shots) < 3
    assert all(u.sorted_frames <= 80 for u in updates)


def test_live_plays_past_what_is_sorted_and_picks_up_more(footage, monkeypatch):
    video, dets, shots = footage
    folder = server.videos_root() / "half"
    folder.mkdir(parents=True)
    (folder / "game.mp4").write_bytes(video.read_bytes())
    (folder / "info.json").write_text(json.dumps({"id": "half", "file": "game.mp4"}))
    # Only the first two shots sorted so far: the rest must still play.
    partial = ShotList(shots.fps, CLOSE[1], shots.width, shots.height, shots.shots[:2], complete=False, sorted_until=CLOSE[1])
    partial.save(folder)
    monkeypatch.setattr(server, "LIVE_DETECTOR_FACTORY", lambda: SequenceDetector(dets))
    client = TestClient(server.create_app())
    with client.websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "stream", "video_id": "half"})
        msgs = _messages(ws, lambda m: m["type"] == "ended")
        first = next(m for k, m in msgs if k == "shots")
        assert first["complete"] is False and first["sorted_until"] == pytest.approx(1.6)
        positions = [m["t"] for k, m in msgs if k == "position"]
        assert not any(1.04 < t <= 1.6 for t in positions), positions  # the close-up is skipped
        assert max(positions) > 3.0  # and the unsorted end still plays


def test_calibration_tries_use_person_boxes_when_a_detector_is_there(monkeypatch):
    import numpy as np

    from court_replay.extract import autocal, shots

    seen = []
    monkeypatch.setattr(shots, "_PEOPLE", [lambda image: np.array([[1.0, 2.0, 3.0, 4.0]])])
    monkeypatch.setattr(autocal, "auto_calibrate", lambda image, boxes=None, **kw: seen.append((boxes, kw)) or None)
    frame = np.zeros((72, 128, 3), np.uint8)
    monkeypatch.setattr(shots, "_floor_share", lambda image: 0.4)
    s = shots._sort_shot(lambda f: frame, shots.Shot(0, 120), 60.0, 3, True, camera=[0.0, 130.0, 40.0])
    assert seen and seen[0][0].tolist() == [[1.0, 2.0, 3.0, 4.0]]
    assert seen[0][1]["camera"] == [0.0, 130.0, 40.0] and s.camera


def test_no_person_boxes_without_a_detector(monkeypatch):
    from court_replay.extract import shots

    monkeypatch.delenv("COURT_REPLAY_INFERENCE", raising=False)
    monkeypatch.delenv("COURT_REPLAY_SHOT_BOXES", raising=False)
    monkeypatch.setattr(shots, "_PEOPLE", [])
    assert shots._people_finder() is None
