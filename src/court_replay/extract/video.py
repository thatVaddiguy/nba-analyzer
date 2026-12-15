"""Video probing and frame access (OpenCV)."""

from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path

import numpy as np


def _cv2():
    import cv2

    return cv2


def probe(path: Path) -> dict:
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("unreadable video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, _ = cap.read()
        if not ok:
            raise ValueError("no frames could be decoded")
    finally:
        cap.release()
    if not np.isfinite(fps) or fps <= 0 or fps > 240:
        fps = 25.0
    return {"fps": float(fps), "n_frames": n, "width": w, "height": h, "duration": round(n / fps, 2)}


@lru_cache(maxsize=4)
def _capture(path: str):
    return _cv2().VideoCapture(path)


_lock = threading.Lock()


def forget(folder: Path) -> None:
    """Close cached readers (before a video's folder is deleted)."""
    with _lock:
        _capture.cache_clear()


def read_frame(path: Path, n: int) -> np.ndarray:
    cv2 = _cv2()
    with _lock:
        cap = _capture(str(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n))
        ok, image = cap.read()
    if not ok:
        raise ValueError(f"cannot decode frame {n}")
    return image


def read_frame_jpeg(path: Path, n: int, quality: int = 88) -> bytes:
    cv2 = _cv2()
    ok, buf = cv2.imencode(".jpg", read_frame(path, n), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("jpeg encoding failed")
    return buf.tobytes()


def iter_frames(path: Path, start: int, end: int, stride: int = 1):
    """Yield (frame_number, BGR image) for start <= n < end, every `stride`."""
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        n = start
        while n < end:
            ok, image = cap.read()
            if not ok:
                break
            if (n - start) % stride == 0:
                yield n, image
            n += 1
    finally:
        cap.release()
