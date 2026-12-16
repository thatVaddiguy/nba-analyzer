import cv2
import numpy as np
from fastapi.testclient import TestClient

from broadcast import calibration_json, render
from sequence_detector import SequenceDetector
from court_replay import server
from court_replay.live import LiveSession


def _frames(path, n):
    cap = cv2.VideoCapture(str(path))
    out = []
    while len(out) < n:
        ok, img = cap.read()
        if not ok:
            break
        out.append(img)
    return out


def test_session_tracks_and_records(tmp_path):
    _, dets, truth = render(tmp_path / "v.mp4", seconds=3)
    frames = _frames(tmp_path / "v.mp4", 75)
    s = LiveSession(detector=SequenceDetector(dets))
    first = s.process(frames[0], t=0.0)
    assert not first["calibrated"] and first["players"] == []
    cal = calibration_json(0)["keyframes"][0]["points"]
    assert s.calibrate(cal, 960, 540)["ok"]
    s.recording = True
    s.detector.n = 0  # the client re-sends the frozen calibration frame first
    for i, img in enumerate(frames):
        out = s.process(img, t=i / 25)
    assert out["calibrated"] and len(out["players"]) >= 10
    # Positions follow the panning camera: compare with the truth at that frame.
    tr = truth.loc[truth.frame == 74]
    errs = [np.min(np.hypot(tr.x - p["x"], tr.y - p["y"])) for p in out["players"]]
    assert np.median(errs) < 0.5
    teams = {p["team"] for p in out["players"]}
    assert {"home", "away"} <= teams
    assert any(p["speed_mph"] is not None for p in out["players"])
    clip = s.to_clip()
    assert clip.meta.n_frames > 20 and set(clip.frames.role) >= {"home", "away"}


def test_websocket_protocol(tmp_path, monkeypatch):
    _, dets, _ = render(tmp_path / "v.mp4", seconds=1)
    monkeypatch.setattr(server, "LIVE_DETECTOR_FACTORY", lambda: SequenceDetector(dets))
    frames = _frames(tmp_path / "v.mp4", 12)
    client = TestClient(server.create_app())
    with client.websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "calibrate", "points": calibration_json(0)["keyframes"][0]["points"], "width": 960, "height": 540})
        assert ws.receive_json()["type"] == "calibrated"
        ws.send_json({"type": "record", "on": True})
        assert ws.receive_json() == {"type": "recording", "on": True}
        for img in frames:
            ws.send_bytes(cv2.imencode(".jpg", img)[1].tobytes())
            msg = ws.receive_json()
            assert msg["type"] == "result" and msg["calibrated"]
        assert len(msg["players"]) >= 8 and "H" in msg
        ws.send_json({"type": "stream", "url": "file:///etc/passwd"})
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "save", "title": "t"})
        saved = ws.receive_json()
        assert saved["type"] == "saved"
    assert client.get(f"/api/clips/{saved['id']}").status_code == 200


def test_websocket_without_detector(monkeypatch):
    monkeypatch.setattr(server, "LIVE_DETECTOR_FACTORY", None)
    monkeypatch.setattr(server, "extract_available", lambda: (False, "no detector"))
    client = TestClient(server.create_app())
    with client.websocket_connect("/ws/live") as ws:
        assert ws.receive_json() == {"type": "error", "detail": "no detector"}


def test_stream_plays_at_its_own_rate_while_a_slow_detector_keeps_up(tmp_path, monkeypatch):
    """The picture isn't held back by the detector: frames go out at the video's
    rate, and the detector works on the newest frame each time it is free."""
    import json
    import time

    folder = server.videos_root() / "v"
    folder.mkdir(parents=True)
    _, dets, _ = render(folder / "v.mp4", seconds=2.0)  # 25 fps
    (folder / "info.json").write_text(json.dumps({"id": "v", "file": "v.mp4"}))

    class Slow(SequenceDetector):
        def detect(self, frames):
            time.sleep(0.15)  # a detector that manages ~6 frames a second
            return super().detect(frames)

    monkeypatch.setattr(server, "LIVE_DETECTOR_FACTORY", lambda: Slow(dets))
    client = TestClient(server.create_app())
    frames = results = 0
    t0 = time.monotonic()
    with client.websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "stream", "video_id": "v"})
        while True:
            m = ws.receive()
            if m.get("bytes"):
                frames += 1
                continue
            msg = json.loads(m["text"])
            if msg["type"] == "result":
                results += 1
            elif msg["type"] == "ended":
                break
    took = time.monotonic() - t0
    assert 40 <= frames <= 50  # every frame of the 2 s, 25 fps video was shown
    assert 5 <= results <= 20  # the detector took what it could
    assert took < 3.0  # in real time, not frames x 0.15 s


def test_followed_motion_matches_stepping_and_flags_cuts(tmp_path):
    """follow() on every frame, take_motion() on the analysed ones: the camera
    motion composes across the frames in between, and a cut marks it lost."""
    from broadcast import camera_homography

    shots = [(0, camera_homography(-6, 23, 900)), (20, camera_homography(16, 25, 1150))]
    render(tmp_path / "v.mp4", seconds=1.2, shots=shots, pan_speed=2.0)
    cap = cv2.VideoCapture(str(tmp_path / "v.mp4"))
    frames = [cap.read()[1] for _ in range(30)]
    s = LiveSession(detector=None, background=False)
    from court_replay.extract.camera import MotionEstimator

    ref = MotionEstimator()
    ref.step(frames[0])
    s.follow(frames[0])
    s.take_motion()
    total = np.eye(3)
    for f in frames[1:10]:
        total = ref.step(f) @ total
        s.follow(f)
    M, lost = s.take_motion()
    assert not lost
    pts = np.array([[100.0, 100.0], [800.0, 400.0]])
    def apply(H, p):
        q = np.c_[p, np.ones(len(p))] @ H.T
        return q[:, :2] / q[:, 2:]
    assert np.abs(apply(M, pts) - apply(total, pts)).max() < 1.0
    assert np.allclose(s.take_motion()[0], np.eye(3))  # taken: starts again
    for f in frames[10:25]:  # across the cut at frame 20
        s.follow(f)
    assert s.take_motion()[1]
    s.jump()
    assert not s.take_motion()[1]


def test_slowed_playback_gives_the_detector_more_frames(tmp_path, monkeypatch):
    """At half speed a stored video takes twice as long and the detector, which
    takes what it can, gets through more of its frames."""
    import json
    import time

    folder = server.videos_root() / "slow"
    folder.mkdir(parents=True)
    _, dets, _ = render(folder / "v.mp4", seconds=1.6)  # 25 fps
    (folder / "info.json").write_text(json.dumps({"id": "slow", "file": "v.mp4"}))

    class Slow(SequenceDetector):
        def detect(self, frames):
            time.sleep(0.1)
            return super().detect(frames)

    monkeypatch.setattr(server, "LIVE_DETECTOR_FACTORY", lambda: Slow(dets))
    client = TestClient(server.create_app())

    def play(speed):
        results = 0
        t0 = time.monotonic()
        with client.websocket_connect("/ws/live") as ws:
            ws.send_json({"type": "speed", "speed": speed})
            ws.send_json({"type": "stream", "video_id": "slow"})
            while True:
                m = ws.receive()
                if m.get("bytes"):
                    continue
                msg = json.loads(m["text"])
                if msg["type"] == "speed":
                    assert msg["speed"] == speed
                elif msg["type"] == "result":
                    results += 1
                elif msg["type"] == "ended":
                    break
        return time.monotonic() - t0, results

    t1, r1 = play(1.0)
    t2, r2 = play(0.5)
    assert t2 > 1.6 * t1 - 0.5 and t2 > 2.6  # 1.6 s of video at half speed
    assert r2 > r1
