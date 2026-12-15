"""The shared detector: one model per GPU, batched across every caller.

``court-replay inference --device cuda:0 --batch 16`` serves this app. Web
servers and workers find it through ``COURT_REPLAY_INFERENCE`` and use
``RemoteDetector``. Inside one process, ``shared_detector()`` gives the same
batching without the network hop (the web server uses it for live streams).
"""

from __future__ import annotations

import os
import threading
import time

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse

from .batcher import BatchingDetector

_shared: dict[str, BatchingDetector] = {}
_lock = threading.Lock()


def batch_settings() -> tuple[int, float]:
    return (int(os.environ.get("COURT_REPLAY_BATCH") or 8),
            float(os.environ.get("COURT_REPLAY_BATCH_WAIT_MS") or 8.0))


def local_detector(size: str, device: str | None = None, batch: int | None = None):
    from ..extract.detect import RFDetrDetector

    return RFDetrDetector(size=size, device=device or os.environ.get("COURT_REPLAY_DEVICE") or "auto",
                          batch=batch or batch_settings()[0])


def shared_detector(size: str = "nano", factory=None) -> BatchingDetector:
    """One batching detector per model size for this process.

    It wraps the inference service when ``COURT_REPLAY_INFERENCE`` is set (so
    frames from several streams travel in one request), otherwise a local
    model, or ``factory()`` when given (tests).
    """
    with _lock:
        det = _shared.get(size)
        if det is None:
            batch, wait = batch_settings()
            if factory is not None:
                inner = factory()
            elif os.environ.get("COURT_REPLAY_INFERENCE"):
                from .remote import RemoteDetector

                inner = RemoteDetector(os.environ["COURT_REPLAY_INFERENCE"], size=size, chunk=batch)
            else:
                inner = local_detector(size, batch=batch)
            det = _shared[size] = BatchingDetector(inner, batch, wait)
        return det


def shared_stats() -> dict:
    with _lock:
        return {size: det.stats() for size, det in _shared.items()}


def reset_shared() -> None:
    with _lock:
        for det in _shared.values():
            det.close()
        _shared.clear()


def _apple_chip() -> dict:
    """Name and (unified) memory of an Apple Silicon Mac, from sysctl."""
    import subprocess

    def sysctl(key):
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=2).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    name = sysctl("machdep.cpu.brand_string") or "Apple Silicon"
    mem = sysctl("hw.memsize")
    out = {"index": 0, "name": f"{name} (Metal)", "unified_memory": True}
    if mem.isdigit():
        out["memory_gb"] = round(int(mem) / 2**30, 1)
    return out


def device_info(device: str = "auto") -> dict:
    """What the detector will run on, without loading a model."""
    try:
        import torch
    except ImportError:
        return {"device": None, "torch": None, "gpus": []}
    from ..extract.detect import select_device

    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpus.append({"index": i, "name": p.name, "memory_gb": round(p.total_memory / 2**30, 1)})
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        gpus.append(_apple_chip())
    return {"device": select_device(device), "torch": torch.__version__, "gpus": gpus}


def create_inference_app(device: str = "auto", batch: int | None = None, wait_ms: float | None = None,
                         factory=None) -> FastAPI:
    """HTTP front for batched detection. ``factory(size)`` builds a model (tests pass a fake)."""
    from .remote import unpack_frames

    app = FastAPI(title="court-replay inference")
    b, w = batch_settings()
    batch, wait_ms = batch or b, wait_ms if wait_ms is not None else w
    models: dict[str, BatchingDetector] = {}
    lock = threading.Lock()
    started = time.time()
    sizes = ("nano", "small", "medium", "base")

    def model(size: str) -> BatchingDetector:
        if size not in sizes:
            raise HTTPException(400, f"size must be one of {list(sizes)}")
        with lock:
            if size not in models:
                inner = factory(size) if factory else local_detector(size, device, batch)
                models[size] = BatchingDetector(inner, batch, wait_ms)
            return models[size]

    @app.post("/detect")
    async def detect(request: Request, size: str = "nano"):
        import asyncio

        body = await request.body()
        try:
            frames = unpack_frames(body)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        det = model(size)
        # Each request waits in its own thread, so concurrent requests batch together.
        table = await asyncio.to_thread(det.detect, frames)
        return {"rows": table.astype(object).values.tolist()}

    @app.get("/health")
    def health():
        return {"ok": True, "uptime_s": round(time.time() - started), "batch": batch, "wait_ms": wait_ms,
                "models": {k: v.stats() for k, v in models.items()}, **(device_info(device) if not factory else {})}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        from ..metrics import detector_lines

        return "".join(detector_lines({k: v.stats() for k, v in models.items()}, "court_replay_inference"))

    return app
