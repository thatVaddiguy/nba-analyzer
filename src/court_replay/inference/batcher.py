"""Micro-batching: many callers, one detector, one forward pass per batch.

A GPU runs a batch of 8 frames in little more time than one, so when several
live streams (or several extraction workers) share a GPU they should share
forward passes too. ``BatchingDetector`` wraps any detector: callers in
different threads call ``detect`` as usual; a single worker thread collects
their frames for up to ``max_wait_ms`` (or until ``max_batch`` frames are
waiting), runs the wrapped detector once, and hands each caller its own rows
back, with its own frame numbers.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from concurrent.futures import Future

import pandas as pd

from ..extract.detect import DET_COLUMNS


class BatchingDetector:
    def __init__(self, inner, max_batch: int = 8, max_wait_ms: float = 8.0):
        self.inner = inner
        self.max_batch = max(1, int(max_batch))
        self.max_wait = max(0.0, float(max_wait_ms)) / 1000.0
        self._q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._closed = False
        # metrics
        self.batches = 0
        self.frames = 0
        self.busy_s = 0.0
        self.recent = deque(maxlen=200)  # (batch size, forward ms, wait ms)

    # ------------------------------------------------------------ callers
    def detect(self, frames) -> pd.DataFrame:
        items = list(frames)
        if not items:
            return pd.DataFrame(columns=DET_COLUMNS)
        self._start()
        # One request per frame, so a caller's big batch is split across passes
        # without starving the others.
        futures = []
        now = time.perf_counter()
        for f, image in items:
            fut: Future = Future()
            self._q.put((image, fut, now))
            futures.append((f, fut))
        tables = []
        for f, fut in futures:
            rows = fut.result()
            if len(rows):
                rows = rows.copy()
                rows["frame"] = f
                tables.append(rows)
        if not tables:
            return pd.DataFrame(columns=DET_COLUMNS)
        return pd.concat(tables, ignore_index=True)[DET_COLUMNS]

    def close(self) -> None:
        self._closed = True
        self._q.put(None)

    # ------------------------------------------------------------- worker
    def _start(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="batching-detector", daemon=True)
                self._thread.start()

    def _run(self) -> None:
        while not self._closed:
            first = self._q.get()
            if first is None:
                return
            batch = [first]
            deadline = time.perf_counter() + self.max_wait
            while len(batch) < self.max_batch:
                timeout = deadline - time.perf_counter()
                try:
                    item = self._q.get(timeout=timeout) if timeout > 0 else self._q.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    self._closed = True
                    break
                batch.append(item)
            self._forward(batch)

    def _forward(self, batch) -> None:
        start = time.perf_counter()
        try:
            dets = self.inner.detect([(i, image) for i, (image, _, _) in enumerate(batch)])
        except BaseException as exc:  # noqa: BLE001 - every caller gets the error
            for _, fut, _ in batch:
                fut.set_exception(exc)
            return
        took = time.perf_counter() - start
        groups = dict(tuple(dets.groupby("frame"))) if len(dets) else {}
        empty = pd.DataFrame(columns=DET_COLUMNS)
        for i, (_, fut, _) in enumerate(batch):
            fut.set_result(groups.get(i, empty))
        wait_ms = max((start - t0) * 1000 for _, _, t0 in batch)
        self.batches += 1
        self.frames += len(batch)
        self.busy_s += took
        self.recent.append((len(batch), took * 1000, wait_ms))

    def stats(self) -> dict:
        recent = list(self.recent)
        sizes = [r[0] for r in recent]
        fwd = sorted(r[1] for r in recent)
        return {
            "batches": self.batches, "frames": self.frames, "busy_s": round(self.busy_s, 3),
            "queue": self._q.qsize(), "max_batch": self.max_batch,
            "mean_batch": round(sum(sizes) / len(sizes), 2) if sizes else 0.0,
            "forward_ms_p50": round(fwd[len(fwd) // 2], 2) if fwd else 0.0,
            "forward_ms_p95": round(fwd[min(len(fwd) - 1, int(len(fwd) * 0.95))], 2) if fwd else 0.0,
        }
