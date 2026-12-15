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

    def fit(self) -> None:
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
        return {k: v for k, v in self.points.items() if k in RIMS}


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
            kfs.append(Keyframe(int(kf["frame"]), pts))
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
            "keyframes": [{"frame": k.frame, "points": {n: list(v) for n, v in k.points.items()}} for k in self.keyframes],
        }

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
            }
            for k in self.keyframes
        ]
