"""Job queues: run tasks in the web server, or hand them to worker processes.

``get_queue()`` picks the backend from the environment:

- no ``COURT_REPLAY_REDIS``: ``InlineQueue``, thread pools inside the server
  (``COURT_REPLAY_GPU_WORKERS`` extraction jobs at once, default 1;
  ``COURT_REPLAY_WORKERS`` downloads and calibrations, default 2). Job
  history goes to ``data/jobs.json``.
- ``COURT_REPLAY_REDIS=redis://valkey:6379/0``: ``RQQueue``. Jobs go to the
  ``gpu`` and ``default`` RQ queues on the broker and run in
  ``court-replay worker`` processes; records live in the broker so every
  process sees the same progress.

Both offer ``enqueue(kind, payload, **fields)``, ``get``, ``list``,
``cancel`` and a ``stats()`` dict for /api/metrics.
"""

from __future__ import annotations

import os
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor

from .store import ACTIVE, FileStore, JobStore, MemoryStore, RedisStore
from .tasks import POOLS, TASKS, Cancelled


def new_job(kind: str, payload: dict, **fields) -> dict:
    job = {"id": uuid.uuid4().hex[:10], "kind": kind, "state": "queued", "progress": 0.0,
           "message": "Queued", "started": time.time(), "payload": payload,
           "pool": POOLS.get(kind, "default")}
    job.update(fields)
    return job


def run_job(store: JobStore, job_id: str) -> None:
    """Run one queued job to the end, recording progress and the outcome in the store."""
    job = store.get(job_id)
    if job is None or job.get("state") != "queued":
        return  # cancelled while it waited
    task = TASKS[job["kind"]]
    store.update(job_id, state="running", message="Starting", began=time.time(),
                 worker=os.environ.get("HOSTNAME") or f"pid{os.getpid()}")
    last = [0.0]

    def progress(fraction: float, message: str) -> None:
        now = time.time()
        if now - last[0] > 0.25 or fraction >= 1:
            last[0] = now
            cur = store.update(job_id, progress=round(float(fraction), 3), message=message)
            if cur and cur.get("cancel"):
                raise Cancelled()

    try:
        fields = task(job.get("payload") or {}, progress) or {}
        store.update(job_id, state="done", progress=1.0, ended=time.time(), **fields)
    except Cancelled:
        store.update(job_id, state="cancelled", message="Cancelled", ended=time.time())
    except Exception as exc:  # noqa: BLE001
        if type(exc).__name__ != "YouTubeError":
            traceback.print_exc()
        message = str(exc) if type(exc).__name__ == "YouTubeError" else f"{type(exc).__name__}: {exc}"
        store.update(job_id, state="error", message=message or type(exc).__name__, ended=time.time())


class BaseQueue:
    backend = "base"
    store: JobStore

    def get(self, job_id: str) -> dict | None:
        job = self.store.get(job_id)
        if job and job["state"] == "queued":
            job["position"] = self._position(job)
        return job

    def list(self, kind: str | None = None, active: bool = False, recent_s: float = 30.0) -> list[dict]:
        now = time.time()
        jobs = [j for j in self.store.all() if (kind is None or j.get("kind") == kind)
                and (not active or j["state"] in ACTIVE or now - j.get("ended", j["started"]) < recent_s)]
        queued = sorted((j for j in self.store.all() if j["state"] == "queued"), key=lambda j: j["started"])
        for j in jobs:
            if j["state"] == "queued":
                same = [q["id"] for q in queued if q.get("pool") == j.get("pool")]
                j["position"] = same.index(j["id"]) + 1 if j["id"] in same else None
        return sorted(jobs, key=lambda j: -j["started"])

    def _position(self, job: dict) -> int:
        queued = sorted((j for j in self.store.all() if j["state"] == "queued" and j.get("pool") == job.get("pool")),
                        key=lambda j: j["started"])
        return next((i + 1 for i, j in enumerate(queued) if j["id"] == job["id"]), 0)

    def cancel(self, job_id: str) -> dict | None:
        job = self.store.get(job_id)
        if job is None:
            return None
        if job["state"] == "queued":
            return self.store.update(job_id, state="cancelled", message="Cancelled", cancel=True, ended=time.time())
        if job["state"] == "running":
            return self.store.update(job_id, cancel=True, message="Cancelling…")
        return job

    def stats(self) -> dict:
        jobs = self.store.all()
        out = {"backend": self.backend, "by_state": {}, "queued_by_pool": {}, "durations": {}}
        for j in jobs:
            key = (j.get("kind", "?"), j["state"])
            out["by_state"][key] = out["by_state"].get(key, 0) + 1
            if j["state"] == "queued":
                out["queued_by_pool"][j.get("pool", "default")] = out["queued_by_pool"].get(j.get("pool", "default"), 0) + 1
            if j["state"] == "done" and "began" in j and "ended" in j:
                out["durations"].setdefault(j["kind"], []).append(j["ended"] - j["began"])
        return out


class InlineQueue(BaseQueue):
    """Thread pools in this process; the default without a broker."""

    backend = "inline"

    def __init__(self, store: JobStore | None = None, gpu_workers: int | None = None, workers: int | None = None):
        self.store = store or MemoryStore()
        gpu = gpu_workers or int(os.environ.get("COURT_REPLAY_GPU_WORKERS") or 1)
        other = workers or int(os.environ.get("COURT_REPLAY_WORKERS") or 2)
        self.pools = {"gpu": ThreadPoolExecutor(max_workers=max(1, gpu), thread_name_prefix="job-gpu"),
                      "default": ThreadPoolExecutor(max_workers=max(1, other), thread_name_prefix="job")}

    def enqueue(self, kind: str, payload: dict, **fields) -> dict:
        job = self.store.put(new_job(kind, payload, **fields))
        self.pools[job["pool"]].submit(run_job, self.store, job["id"])
        return self.get(job["id"])

    def shutdown(self, wait: bool = True) -> None:
        for pool in self.pools.values():
            pool.shutdown(wait=wait)


class RQQueue(BaseQueue):
    """RQ on a Redis-protocol broker; `court-replay worker` processes run the jobs."""

    backend = "rq"

    def __init__(self, conn):
        from rq import Queue

        self.conn = conn
        self.store = RedisStore(conn)
        self.queues = {name: Queue(name, connection=conn) for name in ("gpu", "default")}

    def enqueue(self, kind: str, payload: dict, **fields) -> dict:
        job = self.store.put(new_job(kind, payload, **fields))
        timeout = int(os.environ.get("COURT_REPLAY_JOB_TIMEOUT") or 6 * 3600)
        self.queues[job["pool"]].enqueue("court_replay.jobs.queue.run_rq", job["id"], job_id=f"cr-{job['id']}",
                                         job_timeout=timeout, result_ttl=3600, failure_ttl=86400)
        return self.get(job["id"])

    def stats(self) -> dict:
        out = super().stats()
        try:
            from rq import Worker

            out["workers"] = len(Worker.all(connection=self.conn))
        except Exception:  # noqa: BLE001
            out["workers"] = None
        return out


def run_rq(job_id: str) -> None:
    """Entry point RQ workers call."""
    run_job(RedisStore(redis_connection()), job_id)


def redis_connection(url: str | None = None):
    import redis

    return redis.Redis.from_url(url or os.environ["COURT_REPLAY_REDIS"])


_queue: BaseQueue | None = None
_lock = threading.Lock()


def get_queue() -> BaseQueue:
    global _queue
    with _lock:
        if _queue is None:
            if os.environ.get("COURT_REPLAY_REDIS"):
                _queue = RQQueue(redis_connection())
            else:
                from ..tracking import data_dir

                _queue = InlineQueue(FileStore(data_dir() / "jobs.json"))
        return _queue


def set_queue(queue: BaseQueue | None) -> None:
    """Swap the queue (tests); None means pick again from the environment."""
    global _queue
    with _lock:
        _queue = queue
