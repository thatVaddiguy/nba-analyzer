"""Replaceable detectors: BGR frames in, a plain detection table out."""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Protocol

import numpy as np
import pandas as pd

DET_COLUMNS = ["frame", "x1", "y1", "x2", "y2", "confidence", "cls"]


class Detector(Protocol):
    def detect(self, frames: Iterable[tuple[int, np.ndarray]]) -> pd.DataFrame: ...


def select_device(device: str = "auto") -> str:
    """'auto' picks CUDA, then Apple MPS, then CPU. COURT_REPLAY_DEVICE overrides 'auto'."""
    if device == "auto":
        device = os.environ.get("COURT_REPLAY_DEVICE") or "auto"
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class RFDetrDetector:
    """RF-DETR (Apache-2.0) COCO model: person = 1, sports ball = 37."""

    SIZES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "base": "RFDETRBase"}

    def __init__(self, size: str = "nano", device: str = "auto", person_conf: float = 0.35,
                 ball_conf: float = 0.15, batch: int = 4):
        if size not in self.SIZES:
            raise ValueError(f"size must be one of {sorted(self.SIZES)}")
        self.size, self.device, self.batch = size, device, batch
        self.person_conf, self.ball_conf = person_conf, ball_conf
        self.class_map = {1: "person", 37: "ball"}
        self._model = None
        self._fp16 = None

    def _use_fp16(self) -> bool:
        """Half precision on CUDA by default; on Apple MPS only when COURT_REPLAY_FP16=1.

        COURT_REPLAY_FP16=0 turns it off everywhere. MPS autocast is newer and
        model-dependent, so it is opt-in there; CPU always runs full precision.
        """
        if self._fp16 is None:
            flag = (os.environ.get("COURT_REPLAY_FP16") or "auto").lower()
            kind = select_device(self.device).split(":")[0]
            if flag in ("0", "false", "no", "off"):
                self._fp16 = False
            elif flag in ("1", "true", "yes", "on"):
                self._fp16 = kind in ("cuda", "mps")
            else:
                self._fp16 = kind == "cuda"
        return self._fp16

    def _predict(self, images, threshold):
        model = self._load()
        if self._use_fp16():
            import torch

            kind = select_device(self.device).split(":")[0]
            try:
                with torch.autocast(kind, dtype=torch.float16):
                    return model.predict(images, threshold=threshold)
            except RuntimeError:
                self._fp16 = False  # this model/driver/torch can't: stay in full precision
        return model.predict(images, threshold=threshold)

    def _load(self):
        if self._model is None:
            import rfdetr

            cls = getattr(rfdetr, self.SIZES[self.size], None) or rfdetr.RFDETRBase
            # RF-DETR downloads its checkpoint into the working directory. Load
            # from COURT_REPLAY_WEIGHTS when set, so a container can ship them.
            weights = os.environ.get("COURT_REPLAY_WEIGHTS")
            cwd = os.getcwd()
            try:
                if weights:
                    os.makedirs(weights, exist_ok=True)
                    os.chdir(weights)
                self._model = cls(device=select_device(self.device))
            finally:
                os.chdir(cwd)
        return self._model

    def detect(self, frames):
        import cv2

        rows, pending = [], []

        def flush():
            preds = self._predict([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for _, im in pending],
                                  min(self.person_conf, self.ball_conf))
            if not isinstance(preds, list):
                preds = [preds]
            for (f, _), det in zip(pending, preds, strict=True):
                for box, conf, cat in zip(det.xyxy, det.confidence, det.class_id):
                    role = self.class_map.get(int(cat))
                    if role is None:
                        continue
                    if conf >= (self.ball_conf if role == "ball" else self.person_conf):
                        rows.append((f, *map(float, box), float(conf), role))
            pending.clear()

        for item in frames:
            pending.append(item)
            if len(pending) >= self.batch:
                flush()
        if pending:
            flush()
        return pd.DataFrame(rows, columns=DET_COLUMNS)


class FakeDetector:
    """Returns pre-computed boxes (tests, or detections made elsewhere)."""

    def __init__(self, boxes: pd.DataFrame):
        self.boxes = boxes.copy()

    def detect(self, frames):
        wanted = {f for f, _ in frames}
        df = self.boxes.loc[self.boxes.frame.isin(wanted)].copy()
        if "confidence" not in df:
            df["confidence"] = 1.0
        return df.reindex(columns=DET_COLUMNS).reset_index(drop=True)
