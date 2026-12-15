"""Calibration keyframes: clicked landmark pixels -> image-to-court homographies."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import homography
from .court_model import FLOOR, LANDMARKS, RIMS

MAX_ERROR_FT = 3.0


@dataclass
class Keyframe:
    frame: int
    points: dict[str, tuple[float, float]]
    H: np.ndarray | None = field(default=None, repr=False)  # image -> court
    error: float = float("nan")
    problem: str | None = None
    source: str = "manual"  # "manual" (clicked) or "auto" (found by autocal)
    score: float | None = None  # auto: agreement of the court lines with the picture, 0..1
    homography: np.ndarray | None = field(default=None, repr=False)  # auto: court -> image
    rim_points: dict = field(default_factory=dict)  # auto: estimated rim pixels

    def fit(self) -> None:
        if self.homography is not None:
            try:
                H = np.linalg.inv(np.asarray(self.homography, float))
            except np.linalg.LinAlgError:
                self.problem = "singular homography"
                return
            self.H = H / H[2, 2]
            self.error = 0.0
            return
        floor = [(k, v) for k, v in self.points.items() if k in FLOOR]
        if len(floor) < 4:
            self.problem = f"{len(floor)} floor landmarks; need at least 4"
            return
        src = np.array([v for _, v in floor], float)
        dst = np.array([FLOOR[k] for k, _ in floor], float)
        try:
            H = homography.fit(src, dst)
            homography.validate(H, src, dst)
        except ValueError as exc:
            self.problem = str(exc)
            return
        self.error = homography.loo_error(src, dst)
        if np.isfinite(self.error) and self.error > MAX_ERROR_FT:
            self.problem = f"leave-one-out error {self.error:.1f} ft is above {MAX_ERROR_FT} ft"
            return
        self.H = H

    def rims(self) -> dict[str, tuple[float, float]]:
        out = {k: v for k, v in self.points.items() if k in RIMS}
        return out or dict(self.rim_points)


@dataclass
class Calibration:
    fps: float
    keyframes: list[Keyframe]

    @classmethod
    def from_json(cls, data: dict) -> "Calibration":
        kfs = []
        for kf in data.get("keyframes", []):
            pts = {}
            for name, uv in (kf.get("points") or {}).items():
                if name not in LANDMARKS:
                    raise ValueError(f"unknown landmark {name!r}")
                u, v = float(uv[0]), float(uv[1])
                if not (np.isfinite(u) and np.isfinite(v)):
                    raise ValueError("pixel coordinates must be finite")
                pts[name] = (u, v)
            k = Keyframe(int(kf["frame"]), pts, source=str(kf.get("source") or "manual"),
                         score=None if kf.get("score") is None else float(kf["score"]))
            if k.source == "auto" and kf.get("homography") is not None:
                Hm = np.asarray(kf["homography"], float)
                if Hm.shape != (3, 3) or not np.isfinite(Hm).all():
                    raise ValueError("homography must be a finite 3x3 matrix")
                k.homography = Hm
                k.rim_points = {n: (float(u), float(v)) for n, (u, v) in (kf.get("rims") or {}).items() if n in RIMS}
            kfs.append(k)
        if not kfs:
            raise ValueError("calibration needs at least one keyframe")
        frames = [k.frame for k in kfs]
        if len(set(frames)) != len(frames):
            raise ValueError("duplicate keyframe frames")
        kfs.sort(key=lambda k: k.frame)
        for k in kfs:
            k.fit()
        return cls(float(data.get("fps", 25.0)), kfs)

    def to_json(self) -> dict:
        return {
            "format_version": 1,
            "fps": self.fps,
            "keyframes": [self._kf_json(k) for k in self.keyframes],
        }

    @staticmethod
    def _kf_json(k: Keyframe) -> dict:
        out = {"frame": k.frame, "points": {n: list(v) for n, v in k.points.items()}, "source": k.source}
        if k.source == "auto":
            out["score"] = None if k.score is None else round(float(k.score), 3)
            if k.homography is not None:
                out["homography"] = np.asarray(k.homography, float).round(8).tolist()
            if k.rim_points:
                out["rims"] = {n: [round(u, 1), round(v, 1)] for n, (u, v) in k.rim_points.items()}
        return out

    def merged_with(self, auto: list[Keyframe], min_gap: int = 1) -> "Calibration":
        """Add automatic keyframes; manual keyframes win when they are within `min_gap` frames."""
        manual = [k for k in self.keyframes if k.source != "auto"]
        keep = [k for k in auto if all(abs(k.frame - m.frame) > min_gap for m in manual)]
        kfs = sorted(manual + keep, key=lambda k: k.frame)
        return Calibration(self.fps, kfs)

    def usable(self) -> list[Keyframe]:
        return [k for k in self.keyframes if k.H is not None]

    def report(self) -> list[dict]:
        return [
            {
                "frame": k.frame,
                "ok": k.H is not None,
                "error_ft": None if not np.isfinite(k.error) else round(k.error, 2),
                "problem": k.problem,
                "n_points": len(k.points),
                "source": k.source,
                "score": k.score,
            }
            for k in self.keyframes
        ]
