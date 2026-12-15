"""Normalised DLT homographies with validation (numpy only)."""

from __future__ import annotations

import numpy as np


def _normaliser(pts: np.ndarray) -> np.ndarray:
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2) / d if d > 1e-12 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def fit(src, dst) -> np.ndarray:
    """Least-squares homography mapping src (n,2) -> dst (n,2), n >= 4."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 4 or src.shape != dst.shape:
        raise ValueError("need at least four point pairs")
    Ts, Td = _normaliser(src), _normaliser(dst)
    a = apply(Ts, src)
    b = apply(Td, dst)
    rows = []
    for (x, y), (u, v) in zip(a, b):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    A = np.array(rows)
    _, sv, vt = np.linalg.svd(A)
    H = vt[-1].reshape(3, 3)
    if sv[-2] < 1e-9:
        raise ValueError("points are degenerate (collinear or repeated)")
    H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2]


def apply(H: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, float).reshape(-1, 2)
    h = np.c_[pts, np.ones(len(pts))] @ H.T
    w = h[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        return h[:, :2] / w


def _collinear(pts: np.ndarray, tol: float) -> bool:
    """True when every point lies near one line (no usable basis)."""
    c = pts - pts.mean(axis=0)
    sv = np.linalg.svd(c, compute_uv=False)
    return sv[-1] / max(sv[0], 1e-12) < tol


def validate(H: np.ndarray, src, dst) -> None:
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if _collinear(src, 0.02) or _collinear(dst, 0.02):
        raise ValueError("points are nearly collinear; spread them across the court")
    if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-14:
        raise ValueError("homography is singular")
    # The mapping must not fold: the projective scale w keeps one sign over the points.
    w = np.c_[src, np.ones(len(src))] @ H[2]
    if not ((w > 0).all() or (w < 0).all()):
        raise ValueError("fit folds the image (a landmark is probably mislabelled)")


def reprojection(H: np.ndarray, src, dst) -> np.ndarray:
    return np.hypot(*(apply(H, src) - np.asarray(dst, float)).T)


def loo_error(src, dst) -> float:
    """RMS leave-one-out error in dst units; NaN with fewer than five points."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 5:
        return float("nan")
    errs = []
    for i in range(len(src)):
        keep = np.arange(len(src)) != i
        try:
            H = fit(src[keep], dst[keep])
        except ValueError:
            return float("inf")
        errs.append(np.hypot(*(apply(H, src[i : i + 1])[0] - dst[i])))
    return float(np.sqrt(np.mean(np.square(errs))))
