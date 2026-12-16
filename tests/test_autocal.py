"""Automatic calibration on synthetic broadcast frames with known cameras."""

import cv2
import numpy as np
import pytest

from broadcast import camera_homography, frame_homography, render
from court_replay.extract import autocal, homography
from court_replay.extract.calibration import Calibration
from court_replay.extract.detect import FakeDetector
from court_replay.extract.pipeline import ExtractOptions, extract

VIEWS = {
    "wide": camera_homography(0, 22, 700),
    "left basket": camera_homography(-28, 24, 1300),
    "right basket": camera_homography(25, 20, 1200),
    "tight lane": camera_homography(-33, 27, 2200),
    "far zoom": camera_homography(10, 14, 1500),
}
SHOTS = [(i * 4, H) for i, H in enumerate(VIEWS.values())]


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    path = tmp_path_factory.mktemp("ac") / "views.mp4"
    _, dets, _ = render(path, seconds=len(VIEWS) * 4 / 25, shots=SHOTS)
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        out.append(im)
    return out, dets


def floor_error_ft(H_true, H_est, size=(960, 540)):
    """Court-position error over the visible floor (image -> court)."""
    us, vs = np.meshgrid(np.linspace(0, size[0], 25), np.linspace(0, size[1], 15))
    px = np.c_[us.ravel(), vs.ravel()]
    a = homography.apply(np.linalg.inv(H_true), px)
    b = homography.apply(np.linalg.inv(H_est), px)
    w = np.c_[a, np.ones(len(a))] @ H_true[2]
    ok = (np.abs(a[:, 0]) <= 47) & (np.abs(a[:, 1]) <= 25) & (w > 0)
    return np.hypot(*(a - b)[ok].T)


@pytest.mark.parametrize("k,name", list(enumerate(VIEWS)))
def test_finds_the_court_without_clicks(frames, k, name):
    images, dets = frames
    f = SHOTS[k][0] + 1
    boxes = dets.loc[(dets.frame == f) & (dets.cls == "person"), ["x1", "y1", "x2", "y2"]].to_numpy()
    fit = autocal.auto_calibrate(images[f], boxes)
    assert fit is not None, name
    err = floor_error_ft(frame_homography(f, shots=SHOTS), fit.H)
    assert np.median(err) < 0.5 and np.percentile(err, 95) < 1.5, (name, np.median(err), np.percentile(err, 95))
    assert fit.score > 0.6 and len(fit.points) >= 2


def test_prior_makes_it_quick_and_keeps_accuracy(frames):
    images, dets = frames
    f = SHOTS[0][0] + 2
    prior = frame_homography(f - 1, shots=SHOTS)
    fit = autocal.auto_calibrate(images[f], prior=prior)
    assert fit is not None
    assert np.median(floor_error_ft(frame_homography(f, shots=SHOTS), fit.H)) < 0.3


def test_no_court_no_fit():
    rng = np.random.default_rng(1)
    for i in range(6):
        if i % 2:
            img = rng.integers(0, 255, (540, 960, 3), dtype=np.uint8)  # noise
        else:  # "crowd": dark blotches and coloured blobs, no court lines
            img = np.full((540, 960, 3), 40, np.uint8)
            for _ in range(400):
                c = tuple(int(v) for v in rng.integers(0, 255, 3))
                cv2.circle(img, (int(rng.integers(0, 960)), int(rng.integers(0, 540))), int(rng.integers(4, 20)), c, -1)
        assert autocal.auto_calibrate(img) is None


def test_line_mask_ignores_blobs():
    img = np.full((360, 640, 3), (60, 120, 180), np.uint8)
    for x in range(30, 640, 45):
        cv2.circle(img, (x, 120), 8, (240, 240, 240), -1)  # bright blobs
    cv2.line(img, (20, 260), (620, 300), (255, 255, 255), 3)  # one painted line
    mask = autocal.line_mask(img)
    assert mask[100:140].sum() == 0
    assert (mask[240:320] > 0).sum() > 300


def test_rims_from_the_recovered_camera():
    H = camera_homography(-28, 24, 1300)
    rims = autocal.rim_pixels(H, (960, 540))
    # The true camera: same model as broadcast.camera_homography, in 3D.
    p, t = np.radians(-28), np.radians(24)
    fwd = np.array([np.sin(p) * np.cos(t), -np.cos(p) * np.cos(t), -np.sin(t)])
    right = np.array([np.cos(p), np.sin(p), 0])
    R = np.vstack([right, -np.cross(fwd, right), fwd])
    K = np.array([[1300, 0, 480], [0, 1300, 270], [0, 0, 1]])
    q = K @ np.c_[R, -R @ np.array([0, 62, 30])] @ [-41.75, 0, 10, 1]
    assert np.allclose(rims["left_rim"], q[:2] / q[2], atol=1.0)


def test_auto_keyframes_round_trip():
    H = camera_homography(0, 22, 700)
    data = {"fps": 25, "keyframes": [
        {"frame": 0, "points": {}, "source": "auto", "score": 0.9, "homography": H.tolist(), "rims": {"left_rim": [30, 220]}},
        {"frame": 10, "points": {"left_far_corner": [150, 120], "right_far_corner": [810, 120],
                                 "right_near_corner": [940, 500], "left_near_corner": [20, 500]}},
    ]}
    cal = Calibration.from_json(data)
    assert [k.source for k in cal.keyframes] == ["auto", "manual"] and len(cal.usable()) == 2
    assert np.allclose(cal.keyframes[0].H @ H, np.eye(3) * (cal.keyframes[0].H @ H)[2, 2], atol=1e-6)
    again = Calibration.from_json(cal.to_json())
    assert again.keyframes[0].rims() == {"left_rim": (30.0, 220.0)} and again.keyframes[0].score == 0.9
    with pytest.raises(ValueError):
        Calibration.from_json({"keyframes": [{"frame": 0, "points": {}, "source": "auto", "homography": [[1, 2], [3, 4]]}]})
    # Manual keyframes win over automatic ones nearby.
    auto = Calibration.from_json({"keyframes": [{"frame": 11, "points": {}, "source": "auto", "homography": H.tolist()},
                                                {"frame": 40, "points": {}, "source": "auto", "homography": H.tolist()}]})
    merged = cal.merged_with(auto.keyframes, min_gap=5)
    assert [k.frame for k in merged.keyframes] == [10, 40]


def test_extract_with_no_clicks_across_a_cut(tmp_path):
    """No calibration at all: the pipeline finds the court, then again after a hard cut."""
    video = tmp_path / "v.mp4"
    shots = [(0, camera_homography(0, 22, 760)), (30, camera_homography(-22, 23, 1150))]
    _, dets, truth = render(video, seconds=2.4, shots=shots, pan_speed=1.0)
    clip = extract(video, None, tmp_path / "clip", ExtractOptions(reanchor_s=10), detector=FakeDetector(dets))
    people = clip.frames.loc[clip.frames.role.isin(["home", "away", "referee"]) & clip.frames.observed]
    m = people.merge(truth, on="frame", suffixes=("", "_t"))
    m["d"] = np.hypot(m.x - m.x_t, m.y - m.y_t)
    best = m.loc[m.groupby(["frame", "track_id"]).d.idxmin()]
    for name, part in (("before the cut", best.frame < 30), ("after the cut", best.frame >= 31)):
        d = best.loc[part, "d"]
        assert len(d) > 50, name
        assert d.median() < 0.5 and d.quantile(0.95) < 2.0, (name, d.median(), d.quantile(0.95))
    assert bool(clip.clock.loc[clip.clock.frame == 30, "cut"].iloc[0])


def test_live_session_calibrates_itself_and_recovers_after_a_cut(tmp_path):
    from sequence_detector import SequenceDetector
    from court_replay.live import LiveSession

    shots = [(0, camera_homography(0, 22, 760)), (20, camera_homography(-24, 23, 1200))]
    _, dets, truth = render(tmp_path / "v.mp4", seconds=2.0, shots=shots, pan_speed=1.0)
    cap = cv2.VideoCapture(str(tmp_path / "v.mp4"))
    s = LiveSession(detector=SequenceDetector(dets), background=False)
    s.auto = True
    events, errs = [], {"before": [], "after": []}
    for f in range(50):
        ok, img = cap.read()
        assert ok
        out = s.process(img, t=f / 25)
        if "recalibrated" in out:
            events.append((f, out["recalibrated"]["after"]))
        if out["calibrated"] and out["players"]:
            tr = truth.loc[truth.frame == f]
            e = [np.min(np.hypot(tr.x - p["x"], tr.y - p["y"])) for p in out["players"]]
            errs["before" if f < 20 else "after"].append(np.median(e))
    assert events[0] == (0, "start")
    assert any(after == "cut" and 20 <= f <= 22 for f, after in events), events
    assert len(errs["before"]) >= 15 and len(errs["after"]) >= 20
    assert np.median(errs["before"]) < 0.5 and np.median(errs["after"]) < 0.5
    assert out["calib"]["source"] == "auto" and out["calib"]["score"] > 0.6


def test_upload_and_download_are_calibrated_automatically(tmp_path, monkeypatch):
    import time

    from fastapi.testclient import TestClient

    from court_replay import server
    from test_youtube import URL, fake_yt_dlp

    video = tmp_path / "game.mp4"
    render(video, seconds=1.0, shots=[(0, camera_homography(-26, 24, 1250))], pan_speed=0.5)
    client = TestClient(server.create_app())

    def wait(job_id):
        for _ in range(400):
            job = client.get(f"/api/jobs/{job_id}").json()
            if job["state"] in ("done", "error"):
                return job
            time.sleep(0.05)
        raise AssertionError("job did not finish")

    with open(video, "rb") as fh:
        info = client.post("/api/videos", files={"file": ("game.mp4", fh, "video/mp4")}).json()
    job = wait(info["autocal_job"])
    assert job["state"] == "done" and job["result"]["found"] >= 1, job
    listed = client.get("/api/videos").json()[0]
    assert listed["calibrated"] and listed["auto_keyframes"] >= 1 and listed["calibration_score"] > 0.6
    cal = client.get(f"/api/videos/{info['id']}").json()["calibration"]
    kf = cal["keyframes"][0]
    assert kf["source"] == "auto" and len(kf["homography"]) == 3

    one = client.post(f"/api/videos/{info['id']}/autocalibrate/5").json()
    assert one["frame"] == 5 and one["source"] == "auto" and one["score"] > 0.6
    # Saving the page's calibration (a manual keyframe plus the auto one) keeps both kinds.
    manual = {"frame": 20, "points": {n: v for n, v in list(one["points"].items())[:6]}}
    saved = client.put(f"/api/videos/{info['id']}/calibration", json={"keyframes": [kf, manual]}).json()
    assert [r["source"] for r in saved["report"]] == ["auto", "manual"]
    # A new auto run keeps the manual keyframe.
    wait(client.post(f"/api/videos/{info['id']}/autocalibrate", json={"every_s": 0.4}).json()["id"])
    cal = client.get(f"/api/videos/{info['id']}").json()["calibration"]
    assert any(k["source"] == "manual" and k["frame"] == 20 for k in cal["keyframes"])

    # YouTube downloads go through the same calibration step.
    fake_yt_dlp(monkeypatch, {"title": "Clip", "duration": 1, "webpage_url": URL}, source=video)
    done = wait(client.post("/api/videos/youtube", json={"url": URL}).json()["id"])
    assert done["state"] == "done" and done["calibration"]["found"] >= 1
    assert "calibrated" in done["message"]
    assert client.post(f"/api/videos/{done['video_id']}/autocalibrate/999").status_code == 404


def test_live_court_search_never_holds_up_frames(tmp_path):
    """In the background the search runs beside the frames; its fit is moved
    along by the camera motion since the frame it was found on."""
    import time

    from sequence_detector import SequenceDetector
    from court_replay.live import LiveSession

    _, dets, truth = render(tmp_path / "v.mp4", seconds=3.0, shots=[(0, camera_homography(-10, 22, 900))],
                            pan_speed=4.0)
    cap = cv2.VideoCapture(str(tmp_path / "v.mp4"))
    s = LiveSession(detector=SequenceDetector(dets))
    s.auto = True
    slowest, found_at, errs = 0.0, None, []
    for f in range(75):
        ok, img = cap.read()
        assert ok
        t0 = time.perf_counter()
        out = s.process(img, t=f / 25)
        slowest = max(slowest, time.perf_counter() - t0)
        if "recalibrated" in out and found_at is None:
            found_at = f
        if out["calibrated"] and out["players"]:
            tr = truth.loc[truth.frame == f]
            errs.append(np.median([np.min(np.hypot(tr.x - p["x"], tr.y - p["y"])) for p in out["players"]]))
        time.sleep(0.04)  # a live source: frames arrive over time
    assert slowest < 0.3, slowest  # a search takes seconds; no frame waited for one
    assert found_at is not None and found_at > 0  # the fit arrived later, from the background
    assert len(errs) > 20 and np.median(errs) < 0.6  # and was carried to the frame it arrived on
