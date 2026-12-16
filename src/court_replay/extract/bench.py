"""Calibration benchmark: auto-calibration against hand-labelled broadcast stills.

Each still in a ground-truth folder (``truth.json`` plus one JPEG per frame)
has a homography from labelled court lines. The error of a fit is measured on
the floor itself: court points on a 2 ft grid that the true camera sees are
projected into the image with the truth and mapped back to the court with the
fit; the distance in feet is the error.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..tracking import COURT_LENGTH, COURT_WIDTH
from . import homography

DEFAULT_DATA = Path(__file__).resolve().parents[3] / "tests" / "data" / "calib_gt"


@dataclass
class FrameResult:
    name: str
    found: bool
    seconds: float
    score: float | None = None
    median_ft: float | None = None
    p90_ft: float | None = None
    max_ft: float | None = None
    median_px: float | None = None
    wrong_side: bool = False


@dataclass
class Summary:
    frames: list = field(default_factory=list)

    @property
    def found(self) -> int:
        return sum(r.found for r in self.frames)

    def stat(self, key: str, fn=np.median):
        vals = [getattr(r, key) for r in self.frames if r.found and getattr(r, key) is not None]
        return float(fn(vals)) if vals else None

    def as_dict(self) -> dict:
        return {
            "frames": [asdict(r) for r in self.frames],
            "found": self.found,
            "total": len(self.frames),
            "median_ft": self.stat("median_ft"),
            "worst_p90_ft": self.stat("p90_ft", np.max),
            "seconds": self.stat("seconds", np.mean),
        }


def floor_samples(H_true: np.ndarray, size, step: float = 2.0) -> np.ndarray:
    """Court points (feet) on a grid that the true camera sees inside the picture."""
    w, h = size
    xs = np.arange(-COURT_LENGTH / 2, COURT_LENGTH / 2 + 1e-6, step)
    ys = np.arange(-COURT_WIDTH / 2, COURT_WIDTH / 2 + 1e-6, step)
    pts = np.array([(x, y) for x in xs for y in ys], float)
    G = np.linalg.inv(H_true)
    q = np.c_[pts, np.ones(len(pts))] @ G.T
    front = q[:, 2] > 0
    uv = q[:, :2] / np.where(front, q[:, 2], 1)[:, None]
    inside = front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return pts[inside]


def errors(H_true: np.ndarray, G_fit: np.ndarray, size) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample error in feet and in pixels of a court->image fit `G_fit`."""
    court = floor_samples(H_true, size)
    G_true = np.linalg.inv(H_true)
    img = homography.apply(G_true, court)
    back = homography.apply(np.linalg.inv(G_fit), img)
    ft = np.linalg.norm(back - court, axis=1)
    px = np.linalg.norm(homography.apply(G_fit, court) - img, axis=1)
    return ft, px


def load(data: Path | str = DEFAULT_DATA) -> list:
    """[(name, image, H_img_to_court)] from a ground-truth folder."""
    import cv2

    data = Path(data)
    truth = json.loads((data / "truth.json").read_text())
    out = []
    for name, f in sorted(truth["frames"].items()):
        image = cv2.imread(str(data / f"{name}.jpg"))
        if image is None:
            continue
        out.append((name, image, np.array(f["H_img_to_court"], float)))
    return out


def run(calibrate, data: Path | str = DEFAULT_DATA, frames=None, progress=None) -> Summary:
    """Benchmark `calibrate(image) -> court->image H or None` on the ground truth."""
    summary = Summary()
    items = load(data)
    if frames:
        items = [it for it in items if it[0] in frames]
    for i, (name, image, H_true) in enumerate(items):
        if progress:
            progress(i, len(items), name)
        t0 = time.perf_counter()
        out = calibrate(image)
        secs = time.perf_counter() - t0
        G, score = (out if isinstance(out, tuple) else (out, None))
        if G is None:
            summary.frames.append(FrameResult(name, False, round(secs, 2)))
            continue
        size = (image.shape[1], image.shape[0])
        ft, px = errors(H_true, G, size)
        # Mirror images (the other basket) are the classic wrong answer.
        mid = homography.apply(H_true, [[size[0] / 2, size[1] / 2]])[0]
        est = homography.apply(np.linalg.inv(G), [[size[0] / 2, size[1] / 2]])[0]
        summary.frames.append(FrameResult(
            name, True, round(secs, 2), None if score is None else round(float(score), 3),
            round(float(np.median(ft)), 2), round(float(np.percentile(ft, 90)), 2), round(float(ft.max()), 2),
            round(float(np.median(px)), 1), bool(np.sign(mid[0]) != np.sign(est[0]) and abs(mid[0]) > 10)))
    return summary


def auto(boxes=None, **kw):
    """The calibrate function for `run`: plain auto_calibrate."""
    from .autocal import auto_calibrate

    def calibrate(image):
        fit = auto_calibrate(image, boxes, **kw)
        return (None, None) if fit is None else (fit.H, fit.score)

    return calibrate


def format_summary(s: Summary, label: str = "") -> str:
    lines = [f"{'frame':10} {'found':>5} {'score':>6} {'med ft':>7} {'p90 ft':>7} {'max ft':>7} {'med px':>7} {'sec':>5}"]
    for r in s.frames:
        if r.found:
            flag = "  WRONG SIDE" if r.wrong_side else ""
            lines.append(f"{r.name:10} {'yes':>5} {r.score or 0:6.3f} {r.median_ft:7.2f} {r.p90_ft:7.2f} "
                         f"{r.max_ft:7.2f} {r.median_px:7.1f} {r.seconds:5.1f}{flag}")
        else:
            lines.append(f"{r.name:10} {'no':>5} {'':6} {'':7} {'':7} {'':7} {'':7} {r.seconds:5.1f}")
    d = s.as_dict()
    med = "-" if d["median_ft"] is None else f"{d['median_ft']:.2f} ft"
    worst = "-" if d["worst_p90_ft"] is None else f"{d['worst_p90_ft']:.2f} ft"
    lines.append(f"{label + ': ' if label else ''}found {d['found']}/{d['total']}, median error {med}, "
                 f"worst p90 {worst}, {d['seconds'] or 0:.1f} s a frame")
    return "\n".join(lines)
