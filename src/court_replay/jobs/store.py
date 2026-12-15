"""Where job records live.

A job record is a plain JSON-able dict:
``{id, kind, state, progress, message, started, ...}`` where ``state`` is
``queued``, ``running``, ``done``, ``error`` or ``cancelled``. Extra fields
(``clip_id``, ``video_id``, ``result`` and so on) depend on the kind.

- ``FileStore`` keeps records in memory and in ``data/jobs.json``, so the job
  history survives a restart. Jobs that were queued or running when the server
  stopped are marked ``error: Interrupted by a server restart``: the in-process
  queue cannot resume them.
- ``RedisStore`` keeps them in a Redis-protocol broker (Valkey), shared with
  worker processes.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

ACTIVE = ("queued", "running")
KEEP = 500  # finished jobs kept in the history


class JobStore:
    def put(self, job: dict) -> dict:
        raise NotImplementedError

    def get(self, job_id: str) -> dict | None:
        raise NotImplementedError

    def update(self, job_id: str, **fields) -> dict | None:
        raise NotImplementedError

    def all(self) -> list[dict]:
        raise NotImplementedError


class MemoryStore(JobStore):
    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._lock = threading.RLock()

    def put(self, job):
        with self._lock:
            self._jobs[job["id"]] = job
            self._changed(job, True)
        return job

    def get(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def update(self, job_id, **fields):
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            important = "state" in fields and fields["state"] != job.get("state")
            job.update(fields)
            self._changed(job, important)
            return dict(job)

    def all(self):
        with self._lock:
            return [dict(j) for j in self._jobs.values()]

    def _changed(self, job: dict, important: bool) -> None:
        pass


class FileStore(MemoryStore):
    """Memory store mirrored to a JSON file (state changes at once, progress at most every 2 s)."""

    def __init__(self, path: Path):
        super().__init__()
        self.path = Path(path)
        self._last_write = 0.0
        if self.path.exists():
            try:
                jobs = json.loads(self.path.read_text())
            except (OSError, ValueError):
                jobs = []
            for job in jobs:
                if job.get("state") in ACTIVE:
                    job.update(state="error", message="Interrupted by a server restart")
                self._jobs[job["id"]] = job

    def _changed(self, job, important):
        now = time.time()
        if important or now - self._last_write > 2.0:
            self._last_write = now
            self._write()

    def _write(self) -> None:
        jobs = sorted(self._jobs.values(), key=lambda j: j.get("started", 0))
        finished = [j for j in jobs if j.get("state") not in ACTIVE]
        drop = {j["id"] for j in finished[:-KEEP]} if len(finished) > KEEP else set()
        for job_id in drop:
            self._jobs.pop(job_id, None)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps([j for j in jobs if j["id"] not in drop], default=str))
        tmp.replace(self.path)

    def flush(self) -> None:
        with self._lock:
            self._write()


class RedisStore(JobStore):
    """Job records as JSON strings in a Redis-protocol broker (Valkey)."""

    PREFIX = "court_replay:job:"
    INDEX = "court_replay:jobs"

    def __init__(self, conn):
        self.conn = conn

    def put(self, job):
        pipe = self.conn.pipeline()
        pipe.set(self.PREFIX + job["id"], json.dumps(job, default=str))
        pipe.zadd(self.INDEX, {job["id"]: float(job.get("started", time.time()))})
        pipe.execute()
        self._trim()
        return job

    def get(self, job_id):
        raw = self.conn.get(self.PREFIX + job_id)
        return json.loads(raw) if raw else None

    def update(self, job_id, **fields):
        key = self.PREFIX + job_id
        # Optimistic transaction: a worker's progress and a cancel can race.
        with self.conn.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(key)
                    raw = pipe.get(key)
                    if not raw:
                        pipe.reset()
                        return None
                    job = json.loads(raw)
                    job.update(fields)
                    pipe.multi()
                    pipe.set(key, json.dumps(job, default=str))
                    pipe.execute()
                    return job
                except Exception as exc:  # redis.WatchError: retry
                    if type(exc).__name__ != "WatchError":
                        raise

    def all(self):
        ids = [i.decode() if isinstance(i, bytes) else i for i in self.conn.zrange(self.INDEX, 0, -1)]
        if not ids:
            return []
        raws = self.conn.mget([self.PREFIX + i for i in ids])
        return [json.loads(r) for r in raws if r]

    def _trim(self) -> None:
        n = self.conn.zcard(self.INDEX)
        if n > KEEP * 2:
            old = self.conn.zrange(self.INDEX, 0, n - KEEP * 2 - 1)
            jobs = [self.get(i.decode() if isinstance(i, bytes) else i) for i in old]
            done = [j["id"] for j in jobs if j and j.get("state") not in ACTIVE]
            if done:
                self.conn.delete(*[self.PREFIX + i for i in done])
                self.conn.zrem(self.INDEX, *done)
