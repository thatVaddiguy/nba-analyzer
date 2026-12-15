"""Talk to a shared inference service (``court-replay inference``) over HTTP.

Wire format, chosen to need no extra libraries:

- request: ``POST {url}/detect?size=nano`` with body = for each frame,
  ``uint32 frame number``, ``uint32 length`` (little-endian), then that many
  bytes of JPEG;
- response: ``{"rows": [[frame, x1, y1, x2, y2, confidence, cls], ...]}``.
"""

from __future__ import annotations

import json
import struct
import urllib.request

import numpy as np
import pandas as pd

from ..extract.detect import DET_COLUMNS

_HEAD = struct.Struct("<II")


def pack_frames(frames, quality: int = 90) -> bytes:
    import cv2

    parts = []
    for f, image in frames:
        ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        if not ok:
            raise ValueError(f"could not encode frame {f}")
        data = buf.tobytes()
        parts.append(_HEAD.pack(int(f), len(data)))
        parts.append(data)
    return b"".join(parts)


def unpack_frames(body: bytes) -> list[tuple[int, np.ndarray]]:
    import cv2

    out, i = [], 0
    while i < len(body):
        if i + _HEAD.size > len(body):
            raise ValueError("truncated frame header")
        f, n = _HEAD.unpack_from(body, i)
        i += _HEAD.size
        if i + n > len(body):
            raise ValueError("truncated frame")
        image = cv2.imdecode(np.frombuffer(body, np.uint8, n, i), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"frame {f} is not a JPEG")
        out.append((f, image))
        i += n
    return out


class RemoteDetector:
    """The Detector protocol, served by an inference service."""

    def __init__(self, url: str, size: str = "nano", timeout: float = 60.0, quality: int = 90, chunk: int = 16):
        self.url = url.rstrip("/")
        self.size, self.timeout, self.quality, self.chunk = size, timeout, quality, max(1, chunk)

    def detect(self, frames) -> pd.DataFrame:
        items = list(frames)
        rows = []
        for k in range(0, len(items), self.chunk):
            req = urllib.request.Request(
                f"{self.url}/detect?size={self.size}", data=pack_frames(items[k:k + self.chunk], self.quality),
                headers={"Content-Type": "application/octet-stream"}, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout) as res:
                rows.extend(json.loads(res.read())["rows"])
        df = pd.DataFrame(rows, columns=DET_COLUMNS)
        if len(df):
            df["frame"] = df["frame"].astype(int)
        return df

    def health(self) -> dict:
        with urllib.request.urlopen(f"{self.url}/health", timeout=5) as res:
            return json.loads(res.read())
