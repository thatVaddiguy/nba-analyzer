"""Job queues (inline and RQ), batched detection and the inference service."""

import socket
import threading
import time

import numpy as np
import pandas as pd
import pytest

from court_replay.extract.detect import DET_COLUMNS
from court_replay.inference import BatchingDetector, RemoteDetector
from court_replay.jobs import FileStore, InlineQueue, MemoryStore, run_job, set_queue
from court_replay.jobs import queue as jq
from court_replay.jobs import tasks


# ------------------------------------------------------------------ tasks
def _quick(payload, progress):
    for i in range(3):
        progress(i / 3, f"step {i}")
    return {"answer": payload["x"] * 2, "message": "Done"}


def _slow(payload, progress):
    for i in range(200):
        progress(i / 200, "working")
        time.sleep(0.01)
    return {"message": "Done"}


def _broken(payload, progress):
    raise ValueError("bad input")


@pytest.fixture
def fake_tasks(monkeypatch):
    monkeypatch.setitem(tasks.TASKS, "quick", _quick)
    monkeypatch.setitem(tasks.TASKS, "slow", _slow)
    monkeypatch.setitem(tasks.TASKS, "broken", _broken)
    monkeypatch.setitem(tasks.POOLS, "slow", "gpu")


def _wait(q, job_id, states=("done", "error", "cancelled"), timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        job = q.get(job_id)
        if job["state"] in states:
            return job
        time.sleep(0.02)
    raise AssertionError(f"job stuck: {q.get(job_id)}")


def test_inline_queue_runs_reports_and_fails(fake_tasks):
    q = InlineQueue(MemoryStore(), gpu_workers=1, workers=2)
    ok = q.enqueue("quick", {"x": 21}, title="t")
    bad = q.enqueue("broken", {})
    assert ok["state"] in ("queued", "running", "done") and ok["title"] == "t"
    done = _wait(q, ok["id"])
    assert done["state"] == "done" and done["answer"] == 42 and done["progress"] == 1.0
    failed = _wait(q, bad["id"])
    assert failed["state"] == "error" and "bad input" in failed["message"]
    q.shutdown()


def test_inline_queue_cancel_and_positions(fake_tasks):
    q = InlineQueue(MemoryStore(), gpu_workers=1, workers=1)
    first = q.enqueue("slow", {})
    second = q.enqueue("slow", {})
    third = q.enqueue("slow", {})
    _wait(q, first["id"], ("running",))
    listed = {j["id"]: j for j in q.list(active=True)}
    assert listed[second["id"]]["position"] == 1 and listed[third["id"]]["position"] == 2
    assert q.cancel(second["id"])["state"] == "cancelled"  # queued: cancelled at once
    q.cancel(first["id"])  # running: stops at its next progress report
    assert _wait(q, first["id"])["state"] == "cancelled"
    assert _wait(q, second["id"])["state"] == "cancelled"
    assert _wait(q, third["id"], timeout=15)["state"] == "done"  # the queue moved on
    q.shutdown()


def test_file_store_survives_restart(tmp_path, fake_tasks):
    path = tmp_path / "jobs.json"
    store = FileStore(path)
    q = InlineQueue(store, gpu_workers=1, workers=1)
    done = q.enqueue("quick", {"x": 1})
    _wait(q, done["id"])
    stuck = store.put(jq.new_job("slow", {}))  # queued, never run: the server "stops"
    store.flush()
    q.shutdown()
    again = FileStore(path)
    assert again.get(done["id"])["state"] == "done" and again.get(done["id"])["answer"] == 2
    assert again.get(stuck["id"])["state"] == "error"
    assert "restart" in again.get(stuck["id"])["message"]


def test_rq_queue_with_workers(monkeypatch, fake_tasks):
    fakeredis = pytest.importorskip("fakeredis")
    rq = pytest.importorskip("rq")
    conn = fakeredis.FakeRedis()
    monkeypatch.setattr(jq, "redis_connection", lambda url=None: conn)
    q = jq.RQQueue(conn)
    a = q.enqueue("quick", {"x": 5})
    b = q.enqueue("broken", {})
    c = q.enqueue("quick", {"x": 7})
    q.cancel(c["id"])
    assert q.get(a["id"])["state"] == "queued"
    worker = rq.SimpleWorker([q.queues["default"], q.queues["gpu"]], connection=conn)
    worker.work(burst=True)
    assert q.get(a["id"])["state"] == "done" and q.get(a["id"])["answer"] == 10
    assert q.get(b["id"])["state"] == "error"
    assert q.get(c["id"])["state"] == "cancelled"
    stats = q.stats()
    assert stats["backend"] == "rq" and stats["by_state"][("quick", "done")] == 1


# ----------------------------------------------------------- batching
class StampDetector:
    """One box per frame whose x1 is the image's stamp value; records batch sizes."""

    def __init__(self, delay=0.01):
        self.sizes, self.delay = [], delay

    def detect(self, frames):
        frames = list(frames)
        self.sizes.append(len(frames))
        time.sleep(self.delay)
        rows = [(f, float(im[0, 0, 0]), float(im[0, 0, 1]), 10.0, 20.0, 0.9, "person") for f, im in frames]
        return pd.DataFrame(rows, columns=DET_COLUMNS)


def _image(stamp: int, caller: int) -> np.ndarray:
    im = np.zeros((32, 48, 3), np.uint8)  # flat colour: survives JPEG in the remote test
    im[..., 0], im[..., 1] = stamp, caller
    return im


def test_batching_detector_keeps_results_with_their_callers():
    inner = StampDetector()
    det = BatchingDetector(inner, max_batch=8, max_wait_ms=20)
    results, errors = {}, []

    def caller(c):
        try:
            frames = [(1000 + i, _image(i * 10 + c, c)) for i in range(10)]
            results[c] = det.detect(frames)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=caller, args=(c,)) for c in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    for c, table in results.items():
        assert sorted(table.frame) == list(range(1000, 1010))
        for row in table.itertuples():
            i = row.frame - 1000
            assert row.x1 == i * 10 + c and row.y1 == c
    assert max(inner.sizes) > 1 and max(inner.sizes) <= 8
    assert sum(inner.sizes) == 40
    stats = det.stats()
    assert stats["frames"] == 40 and stats["mean_batch"] > 1
    det.close()


def test_batching_detector_passes_errors_to_callers():
    class Broken:
        def detect(self, frames):
            raise RuntimeError("CUDA out of memory")

    det = BatchingDetector(Broken(), 4, 1)
    with pytest.raises(RuntimeError, match="out of memory"):
        det.detect([(0, _image(1, 1))])
    det.close()


# ---------------------------------------------------- inference service
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_inference_service_and_remote_detector():
    import uvicorn

    from court_replay.inference.service import create_inference_app

    inner = StampDetector(delay=0.02)
    app = create_inference_app(batch=8, wait_ms=20, factory=lambda size: inner)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        remote = RemoteDetector(f"http://127.0.0.1:{port}", size="nano", chunk=3)
        assert remote.health()["ok"]
        out = {}

        def caller(c):
            # Stamps are multiples of 8, so JPEG noise can't mix them up.
            out[c] = remote.detect([(i, _image(8 * (i + 2 * c), 8 * c)) for i in range(5)])

        threads = [threading.Thread(target=caller, args=(c,)) for c in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for c, table in out.items():
            assert list(table.frame) == list(range(5))
            assert np.allclose(table.x1, [8 * (i + 2 * c) for i in range(5)], atol=3)
        assert max(inner.sizes) > 1  # requests from different clients shared passes
        assert remote.health()["models"]["nano"]["frames"] == 15
    finally:
        server.should_exit = True
        thread.join(5)


# ----------------------------------------------------------------- API
def test_jobs_api_metrics_and_history(monkeypatch, fake_tasks):
    from fastapi.testclient import TestClient

    from court_replay import server
    from court_replay.jobs import get_queue

    client = TestClient(server.create_app())
    caps = client.get("/api/capabilities").json()
    assert caps["compute"]["queue"] == "inline"
    q = get_queue()
    job = q.enqueue("slow", {})
    _wait(q, job["id"], ("running",))
    assert client.get(f"/api/jobs/{job['id']}").json()["state"] == "running"
    assert client.delete(f"/api/jobs/{job['id']}").status_code == 200
    _wait(q, job["id"])
    assert client.get("/api/jobs?state=cancelled").json()[0]["id"] == job["id"]
    assert client.delete("/api/jobs/nope").status_code == 404
    text = client.get("/api/metrics").text
    assert 'court_replay_jobs{kind="slow",state="cancelled"} 1' in text
    assert "court_replay_queue_depth" in text and "court_replay_live_sessions 0" in text
    # A restart keeps the history.
    q.shutdown()
    set_queue(None)
    client = TestClient(server.create_app())
    assert client.get(f"/api/jobs/{job['id']}").json()["state"] == "cancelled"
