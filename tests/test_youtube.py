"""YouTube links: URL checks, yt-dlp wrapper (faked), stored videos API, and
playing a stored video through the live socket."""

import json
import shutil
import sys
import time
import types

import pytest
from fastapi.testclient import TestClient

from broadcast import calibration_json, render
from sequence_detector import SequenceDetector
from court_replay import server, youtube

URL = "https://www.youtube.com/watch?v=abcdefghijk"


@pytest.mark.parametrize("url,ok", [
    (URL, True),
    ("https://youtu.be/abcdefghijk", True),
    ("https://m.youtube.com/watch?v=abc&t=30s", True),
    ("https://www.youtube.com/shorts/abc", True),
    ("https://www.youtube.com/live/abc", True),
    ("https://youtube.com/embed/abc", True),
    ("https://www.youtube.com/channel/UC123", False),
    ("https://vimeo.com/123", False),
    ("rtsp://camera/stream", False),
    ("javascript:alert(1)", False),
    ("", False),
])
def test_is_youtube_url(url, ok):
    assert youtube.is_youtube_url(url) is ok


def fake_yt_dlp(monkeypatch, info, source=None, error=None):
    """Install a stand-in yt_dlp module; download copies `source`."""
    calls = []

    class YoutubeDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            calls.append((url, download, self.opts))
            if error:
                raise Exception(error)
            if download:
                target = self.opts["outtmpl"].replace("%(ext)s", "mp4")
                for hook in self.opts.get("progress_hooks", []):
                    hook({"status": "downloading", "downloaded_bytes": 50, "total_bytes": 100})
                shutil.copy(source, target)
                for hook in self.opts.get("progress_hooks", []):
                    hook({"status": "finished"})
            return dict(info)

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=YoutubeDL))
    return calls


def test_resolve_stream_picks_the_media_url(monkeypatch):
    calls = fake_yt_dlp(monkeypatch, {"title": "Game", "url": "https://media.example/v.mp4", "is_live": False,
                                      "duration": 60, "fps": 30, "height": 720})
    got = youtube.resolve_stream(URL)
    assert got["url"] == "https://media.example/v.mp4" and got["title"] == "Game" and not got["is_live"]
    opts = calls[0][2]
    assert opts["noplaylist"] and "avc1" in opts["format"]


def test_resolve_stream_uses_requested_formats(monkeypatch):
    fake_yt_dlp(monkeypatch, {"title": "x", "requested_formats": [
        {"vcodec": "none", "url": "audio"}, {"vcodec": "avc1", "url": "video"}]})
    assert youtube.resolve_stream(URL)["url"] == "video"


def test_friendly_errors(monkeypatch):
    fake_yt_dlp(monkeypatch, {}, error="ERROR: [youtube] x: Sign in to confirm you’re not a bot. Use --cookies")
    with pytest.raises(youtube.YouTubeError, match="cookies"):
        youtube.resolve_stream(URL)
    fake_yt_dlp(monkeypatch, {}, error="ERROR: Unable to download API page: Failed to resolve 'www.youtube.com'")
    with pytest.raises(youtube.YouTubeError, match="Couldn't reach YouTube"):
        youtube.resolve_stream(URL)
    with pytest.raises(youtube.YouTubeError, match="doesn't look like"):
        youtube.resolve_stream("https://example.com/video")


def test_cookies_file_is_passed(monkeypatch, tmp_path):
    cookies = tmp_path / "cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n")
    monkeypatch.setenv("COURT_REPLAY_YTDLP_COOKIES", str(cookies))
    calls = fake_yt_dlp(monkeypatch, {"url": "u"})
    youtube.resolve_stream(URL)
    assert calls[0][2]["cookiefile"] == str(cookies)


def test_download_rejects_live_and_long(monkeypatch, tmp_path):
    fake_yt_dlp(monkeypatch, {"title": "Live", "is_live": True})
    with pytest.raises(youtube.YouTubeError, match="live stream"):
        youtube.download(URL, tmp_path / "a")
    monkeypatch.setenv("COURT_REPLAY_YOUTUBE_MAX_MINUTES", "10")
    fake_yt_dlp(monkeypatch, {"title": "Long", "duration": 3600})
    with pytest.raises(youtube.YouTubeError, match="60 minutes"):
        youtube.download(URL, tmp_path / "b")


@pytest.fixture
def stored_video(tmp_path, monkeypatch):
    """A synthetic broadcast that the fake yt-dlp 'downloads'."""
    src = tmp_path / "broadcast.mp4"
    _, dets, _ = render(src, seconds=1.2)
    fake_yt_dlp(monkeypatch, {"title": "Hawks vs Comets", "duration": 1.2, "webpage_url": URL}, source=src)
    return src, dets


def _wait(client, job_id):
    for _ in range(1200):  # the shot analysis after a download takes a few seconds
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_download_list_and_delete(stored_video):
    client = TestClient(server.create_app())
    assert client.post("/api/videos/youtube", json={"url": "https://vimeo.com/1"}).status_code == 400
    job = client.post("/api/videos/youtube", json={"url": URL}).json()
    assert job["kind"] == "youtube"
    done = _wait(client, job["id"])
    assert done["state"] == "done", done
    vid = done["video_id"]

    videos = client.get("/api/videos").json()
    assert [v["id"] for v in videos] == [vid]
    v = videos[0]
    assert v["filename"] == "Hawks vs Comets" and v["source"] == "youtube" and v["source_url"] == URL
    assert v["size_bytes"] > 1000 and v["n_frames"] >= 25 and not v["calibrated"]
    assert client.get(f"/api/videos/{vid}/frame/0.jpg").status_code == 200
    jobs = client.get("/api/jobs", params={"kind": "youtube", "active": True}).json()
    assert jobs and jobs[0]["video_id"] == vid

    assert client.delete(f"/api/videos/{vid}").json() == {"deleted": vid}
    assert client.get("/api/videos").json() == []
    assert client.get(f"/api/videos/{vid}").status_code == 404
    assert client.delete(f"/api/videos/{vid}").status_code == 404


def test_download_error_cleans_up(monkeypatch):
    fake_yt_dlp(monkeypatch, {}, error="ERROR: Private video. Sign in if you've been granted access")
    client = TestClient(server.create_app())
    job = _wait(client, client.post("/api/videos/youtube", json={"url": URL}).json()["id"])
    assert job["state"] == "error" and "private" in job["message"].lower()
    assert client.get("/api/videos").json() == []
    assert not any((server.videos_root()).iterdir())


def _next_result(ws):
    """Stream mode: frames come at the video's rate and results as they are ready.
    Returns the latest frame seen (or None) and the next result."""
    frame = None
    while True:
        m = ws.receive()
        if m.get("bytes"):
            frame = m["bytes"]
            continue
        msg = json.loads(m["text"])
        if msg["type"] in ("position", "shot", "shots", "status"):
            continue
        assert msg["type"] == "result", msg
        return frame, msg


def _next_json(ws, kind):
    """The next text message of this type (frames and position updates skipped)."""
    while True:
        m = ws.receive()
        if m.get("text"):
            msg = json.loads(m["text"])
            if msg["type"] == kind:
                return msg
            assert msg["type"] in ("position", "result", "shot", "shots", "status"), msg


def test_live_plays_a_stored_video_with_pause_and_calibrate(stored_video, monkeypatch):
    _, dets = stored_video
    monkeypatch.setattr(server, "LIVE_DETECTOR_FACTORY", lambda: SequenceDetector(dets))
    client = TestClient(server.create_app())
    vid = _wait(client, client.post("/api/videos/youtube", json={"url": URL}).json()["id"])["video_id"]
    with client.websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "stream", "video_id": "no-such-video"})
        assert ws.receive_json() == {"type": "error", "detail": "no such video"}

        ws.send_json({"type": "stream", "video_id": vid})
        info = ws.receive_json()
        assert info["type"] == "stream_info" and info["title"] == "Hawks vs Comets"
        t0 = time.monotonic()
        frame, first = _next_result(ws)
        assert frame and not first["calibrated"]
        _next_result(ws)

        ws.send_json({"type": "pause"})
        while True:  # results already in flight, then the frozen frame and "paused"
            m = ws.receive()
            if m.get("text") and json.loads(m["text"])["type"] == "paused":
                break
        cal = calibration_json(0)["keyframes"][0]["points"]
        ws.send_json({"type": "calibrate", "points": cal, "width": 960, "height": 540})
        _next_json(ws, "calibrated")
        ws.send_json({"type": "resume"})
        _, anchored = _next_result(ws)  # the frozen frame, re-processed as the anchor
        assert anchored["calibrated"]
        n, most = 0, 0
        while True:
            m = ws.receive()
            if m.get("text") and json.loads(m["text"])["type"] == "ended":
                break
            if m.get("text"):
                msg = json.loads(m["text"])
                if msg["type"] != "result":
                    continue
                assert msg["calibrated"]
                n += 1
                most = max(most, len(msg["players"]))
        # Played at real time (1.2 s of video), not as fast as possible.
        assert time.monotonic() - t0 >= 0.9
        # (The test detector replays a fixed list of boxes, so the last frames run dry.)
        assert n >= 5 and most >= 8
