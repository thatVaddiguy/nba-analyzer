"""Render a synthetic clip as a panning 'broadcast' video with known geometry.

The camera is a fixed court->image homography followed by a slow pan
(an image translation, which is what a camera rotating about its centre
looks like for small angles).  Players are drawn as shirt-coloured boxes,
the ball as an orange disc.  Ground-truth boxes are returned for a
FakeDetector, so the extraction pipeline is tested without a model.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from court_replay.extract import homography
from court_replay.extract.court_model import LANDMARKS
from court_replay.synthetic import synthetic_clip

W, H = 960, 540
SHIRTS = {"home": (40, 60, 220), "away": (230, 230, 235), "referee": None}  # BGR


def base_homography() -> np.ndarray:
    """court (ft) -> image (px) for a high sideline camera."""
    court = np.array([[-47, -25], [47, -25], [47, 25], [-47, 25]], float)
    image = np.array([[150, 120], [810, 120], [940, 500], [20, 500]], float)
    return homography.fit(court, image)


def pan(t: int, speed: float = 1.5) -> np.ndarray:
    return np.array([[1, 0, -speed * t], [0, 1, 0], [0, 0, 1]], float)


def _floor_texture(scale: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Top-down court image (with speckle so optical flow has corners)."""
    rng = np.random.default_rng(3)
    w, h = (94 + 40) * scale, (50 + 30) * scale
    img = np.full((h, w, 3), (60, 110, 170), np.uint8)
    img[15 * scale : 65 * scale, 20 * scale : 114 * scale] = (80, 150, 205)
    for _ in range(9000):
        x, y = rng.integers(0, w), rng.integers(0, h)
        c = int(rng.integers(20, 235))
        cv2.circle(img, (int(x), int(y)), int(rng.integers(2, 6)), (c, c, c), -1)
    # court lines
    def P(x, y):
        return int((x + 67) * scale), int((y + 40) * scale)

    cv2.rectangle(img, P(-47, -25), P(47, 25), (255, 255, 255), 3)
    cv2.line(img, P(0, -25), P(0, 25), (255, 255, 255), 3)
    for s in (-1, 1):
        cv2.rectangle(img, P(s * 47, -8), P(s * 28, 8), (255, 255, 255), 3)
    # texture pixel -> court ft
    T = np.array([[1 / scale, 0, -67], [0, 1 / scale, -40], [0, 0, 1]], float)
    return img, T


def render(out: Path, seconds: float = 2.0, fps: float = 25.0, seed: int = 0, pan_speed: float = 1.5,
           skip: float = 0.0, fourcc: str = "mp4v"):
    """Write the video; `skip` drops the first seconds (frame numbers restart at 0)."""
    first = int(round(skip * fps))
    clip = synthetic_clip(seconds=seconds + skip, fps=fps, seed=seed)
    tex, T = _floor_texture()
    H0 = base_homography()
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*fourcc), fps, (W, H))
    boxes, truth = [], []
    roles = clip.track_table().set_index("track_id").role
    for src in range(first, clip.meta.n_frames):
        f = src - first
        Hf = pan(f, pan_speed) @ H0
        frame = cv2.warpPerspective(tex, Hf @ T, (W, H), borderValue=(30, 30, 30))
        rows = clip.frames.loc[clip.frames.frame == src].copy()
        feet = homography.apply(Hf, rows[["x", "y"]].to_numpy())
        rows["u"], rows["v"] = feet[:, 0], feet[:, 1]
        rows = rows.sort_values("v")  # far players first
        for r in rows.itertuples():
            if r.role == "ball":
                continue
            # pixels per foot near this player, from the homography
            up = homography.apply(Hf, [[r.x, r.y - 1.0]])[0]
            ppf = max(4.0, abs(r.v - up[1]) * 1.6 + 6)
            bh, bw = 6.5 * ppf, 2.2 * ppf
            x1, y1, x2, y2 = r.u - bw / 2, r.v - bh, r.u + bw / 2, r.v
            if r.role == "referee":
                # Grey shirt with black vertical stripes.
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (20, 20, 20), -1)
                cv2.rectangle(frame, (int(x1), int(y1 + 0.15 * bh)), (int(x2), int(y1 + 0.55 * bh)), (150, 150, 150), -1)
                for k in range(1, 5):
                    xx = int(x1 + k * bw / 5)
                    cv2.line(frame, (xx, int(y1 + 0.15 * bh)), (xx, int(y1 + 0.55 * bh)), (15, 15, 15), 1)
            else:
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (40, 40, 40), -1)
                cv2.rectangle(frame, (int(x1), int(y1 + 0.15 * bh)), (int(x2), int(y1 + 0.55 * bh)), SHIRTS[r.role], -1)
            boxes.append((f, x1, y1, x2, y2, 1.0, "person"))
            truth.append((f, int(r.track_id), r.role, r.x, r.y, (x1 + x2) / 2, y2))
        b = rows.loc[rows.role == "ball"]
        if len(b):
            b = b.iloc[0]
            ppf = 8
            u, v = b.u, b.v - (0 if np.isnan(b.z) else b.z) * ppf
            cv2.circle(frame, (int(u), int(v)), 5, (0, 120, 255), -1)
            boxes.append((f, u - 5, v - 5, u + 5, v + 5, 0.9, "ball"))
        writer.write(frame)
    writer.release()
    dets = pd.DataFrame(boxes, columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls"])
    truth = pd.DataFrame(truth, columns=["frame", "track_id", "role", "x", "y", "u", "v"])
    return clip, dets, truth


def calibration_json(frame: int = 0, names=None) -> dict:
    Hf = pan(frame) @ base_homography()
    names = names or ["left_far_corner", "right_far_corner", "left_near_corner", "right_near_corner",
                      "far_midcourt", "near_midcourt", "left_ft_far", "right_ft_near"]
    pts = {}
    for n in names:
        x, y, _, _ = LANDMARKS[n]
        u, v = homography.apply(Hf, [[x, y]])[0]
        if 0 <= u < W and 0 <= v < H:
            pts[n] = [float(u), float(v)]
    return {"fps": 25.0, "keyframes": [{"frame": frame, "points": pts}]}
