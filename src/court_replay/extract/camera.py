"""Frame-to-frame camera motion for a panning/zooming broadcast camera.

A camera that rotates and zooms about a fixed centre maps every scene point,
floor or rim, by one homography between frames.  We estimate it with sparse
optical flow on background corners (people masked out) and RANSAC.
"""

from __future__ import annotations

import numpy as np

from . import homography


def _cv2():
    import cv2

    return cv2


class MotionEstimator:
    def __init__(self, width: int = 640, min_inliers: int = 25):
        self.width, self.min_inliers = width, min_inliers
        self.prev = None
        self.scale = 1.0

    def _prep(self, image: np.ndarray) -> np.ndarray:
        cv2 = _cv2()
        h, w = image.shape[:2]
        self.scale = min(1.0, self.width / w)
        small = cv2.resize(image, (int(w * self.scale), int(h * self.scale))) if self.scale < 1 else image
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def step(self, image: np.ndarray, boxes: np.ndarray | None = None) -> np.ndarray | None:
        """Homography mapping the previous image to this one (full-res pixels).

        Returns identity for the first frame and None when motion is lost
        (a cut or a blurred whip pan).
        """
        cv2 = _cv2()
        gray = self._prep(image)
        prev, self.prev = self.prev, gray
        if prev is None or prev.shape != gray.shape:
            return np.eye(3)
        mask = np.full(prev.shape, 255, np.uint8)
        if boxes is not None:
            for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4) * self.scale:
                mask[max(0, int(y1)) : int(y2) + 1, max(0, int(x1)) : int(x2) + 1] = 0
        pts = cv2.goodFeaturesToTrack(prev, maxCorners=600, qualityLevel=0.01, minDistance=7, mask=mask)
        if pts is None or len(pts) < self.min_inliers:
            return None
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, winSize=(21, 21), maxLevel=3)
        good = status.ravel() == 1
        if good.sum() < self.min_inliers:
            return None
        a, b = pts[good].reshape(-1, 2), nxt[good].reshape(-1, 2)
        M, inliers = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
        if M is None or inliers is None or inliers.sum() < self.min_inliers:
            return None
        if inliers.mean() < 0.5:
            return None
        S = np.diag([self.scale, self.scale, 1.0])
        return np.linalg.inv(S) @ M @ S


def chain_homographies(
    n: int,
    motions: list[np.ndarray | None],
    anchors: dict[int, np.ndarray],
    rims: dict[int, dict[str, tuple[float, float]]] | None = None,
) -> tuple[list[np.ndarray | None], list[dict[str, tuple[float, float]]]]:
    """Per-index image->court homographies from anchor indices and motions.

    motions[i] maps image i-1 -> image i (None = motion lost, breaks chains).
    Between two anchors the forward and backward estimates are blended
    linearly in time; outside, the nearest anchor is propagated one-sidedly.
    """
    rims = rims or {}
    fwd: list = [None] * n
    fwd_rim: list = [{} for _ in range(n)]
    fwd_age = np.full(n, np.inf)
    cur, cur_rim, age = None, {}, np.inf
    for i in range(n):
        if i in anchors:
            cur, age = anchors[i], 0
            cur_rim = dict(rims.get(i, {}))
        elif cur is not None:
            M = motions[i]
            if M is None:
                cur, cur_rim, age = None, {}, np.inf
            else:
                cur = cur @ np.linalg.inv(M)
                cur = cur / cur[2, 2]
                cur_rim = {k: tuple(homography.apply(M, [v])[0]) for k, v in cur_rim.items()}
                age += 1
        fwd[i], fwd_rim[i], fwd_age[i] = cur, cur_rim, age
    bwd: list = [None] * n
    bwd_rim: list = [{} for _ in range(n)]
    bwd_age = np.full(n, np.inf)
    cur, cur_rim, age = None, {}, np.inf
    for i in range(n - 1, -1, -1):
        if i in anchors:
            cur, age = anchors[i], 0
            cur_rim = dict(rims.get(i, {}))
        elif cur is not None:
            M = motions[i + 1] if i + 1 < n else None
            if M is None:
                cur, cur_rim, age = None, {}, np.inf
            else:
                cur = cur @ M
                cur = cur / cur[2, 2]
                Minv = np.linalg.inv(M)
                cur_rim = {k: tuple(homography.apply(Minv, [v])[0]) for k, v in cur_rim.items()}
                age += 1
        bwd[i], bwd_rim[i], bwd_age[i] = cur, cur_rim, age
    out, out_rim = [], []
    for i in range(n):
        a, b = fwd[i], bwd[i]
        if a is not None and b is not None:
            w = fwd_age[i] / (fwd_age[i] + bwd_age[i]) if np.isfinite(fwd_age[i] + bwd_age[i]) and (fwd_age[i] + bwd_age[i]) > 0 else 0.0
            H = (1 - w) * a + w * b
            out.append(H / H[2, 2])
            keys = set(fwd_rim[i]) | set(bwd_rim[i])
            rim = {}
            for k in keys:
                if k in fwd_rim[i] and k in bwd_rim[i]:
                    rim[k] = tuple((1 - w) * np.array(fwd_rim[i][k]) + w * np.array(bwd_rim[i][k]))
                else:
                    rim[k] = fwd_rim[i].get(k) or bwd_rim[i].get(k)
            out_rim.append(rim)
        else:
            out.append(a if a is not None else b)
            out_rim.append(fwd_rim[i] if a is not None else bwd_rim[i])
    return out, out_rim
