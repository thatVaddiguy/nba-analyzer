"""Automatic court calibration: find the painted lines and fit the camera.

No clicks: the court's lines are found in the picture and the court model
(``court_model.court_polylines``) is fitted to them.

1. ``line_mask``: thin, bright, unsaturated ridges (painted lines), with
   people masked out. Blobs (shirts, speckle, logos' fills) are rejected by a
   Hessian ridge test and a minimum length.
2. ``search``: when there is no prior, score thousands of broadcast-camera
   hypotheses (pan, tilt, zoom from a sideline camera position) against the
   distance transform of the mask, all vectorised.
3. ``refine``: polish the best few into a full 8-degree-of-freedom
   homography by robust least squares on the distance transform, then keep
   the one whose projected lines best agree with the mask both ways
   (precision and recall), so a fit that explains only one line loses.

Conventions match the rest of the package: court feet with the origin at the
centre, +x to the right basket, +y toward the near (camera) sideline. A main
broadcast camera sits behind the near sideline, so solutions that mirror the
court or put the camera on the far side are rejected. Everything here works in
the pixels of the image given; callers scale to their own frame size.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage, optimize

from . import homography
from .court_model import FLOOR, court_polylines

WORK_W = 640  # search and mask resolution (pixels wide)
_MODEL = np.vstack(court_polylines(1.0))
_MODEL_COARSE = np.vstack(court_polylines(2.0))


@dataclass
class AutoFit:
    H: np.ndarray  # court ft -> image px (in the pixels of the image given)
    score: float  # 0..1: agreement between projected lines and the mask
    precision: float  # share of projected model lines that land on a mask line
    recall: float  # share of mask line pixels explained by the model
    error_px: float  # median distance of matched model points to the mask
    visible: int  # model points inside the picture
    points: dict = field(default_factory=dict)  # visible landmarks -> [u, v]

    def ok(self, min_score: float = 0.45) -> bool:
        return self.score >= min_score and self.visible >= 60


# ------------------------------------------------------------------ mask
def _shift(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def line_response(L: np.ndarray, widths) -> np.ndarray:
    """How much each pixel looks like a thin bright bar (lightness units).

    A painted line is brighter than the floor on both sides across it, but not
    brighter than its neighbours along it. Small bright blobs are brighter in
    every direction and edges of big ones on one side only, so both score low.
    """
    dirs = [(1.0, 0.0), (0.0, 1.0), (0.7071, 0.7071), (0.7071, -0.7071)]
    best = np.zeros_like(L)
    for d in widths:
        across = []
        for dx, dy in dirs:
            a = L - _shift(L, d * dx, d * dy)
            b = L - _shift(L, -d * dx, -d * dy)
            across.append(np.minimum(a, b))
        for i in range(4):
            along = across[i ^ 1] if i < 2 else across[5 - i]  # the perpendicular direction
            best = np.maximum(best, across[i] - np.maximum(0, along))
    return best


def line_mask(image: np.ndarray, boxes=None, min_len: int | None = None) -> np.ndarray:
    """uint8 mask (0/255) of painted court lines, at the image's resolution."""
    h, w = image.shape[:2]
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    L = cv2.GaussianBlur(lab[..., 0].astype(np.float32), (0, 0), 0.8)
    chroma = np.hypot(lab[..., 1].astype(np.float32) - 128, lab[..., 2].astype(np.float32) - 128)
    k = w / 640
    resp = line_response(L, sorted({max(2.0, r * k) for r in (2, 3.5, 6)}))
    mask = ((resp > 18) & (chroma < 35)).astype(np.uint8) * 255
    if boxes is not None:
        for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4):
            pad = 0.1 * (x2 - x1)
            mask[max(0, int(y1 - pad)) : max(0, int(y2 + pad)), max(0, int(x1 - pad)) : max(0, int(x2 + pad))] = 0
    # Keep long components only (painted lines run on; speckle doesn't).
    min_len = min_len or max(14, int(w / 30))
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, bool)
    span = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep[1:] = span[1:] >= min_len
    return skeleton(np.where(keep[lab_cc], 255, 0).astype(np.uint8))


def skeleton(mask: np.ndarray) -> np.ndarray:
    """One-pixel centre lines of a binary mask (morphological skeleton)."""
    if hasattr(cv2, "ximgproc"):
        return cv2.ximgproc.thinning(mask)
    img = mask.copy()
    out = np.zeros_like(mask)
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(img):
        eroded = cv2.erode(img, k)
        out |= cv2.subtract(img, cv2.dilate(eroded, k))
        img = eroded
    return out


# ------------------------------------------------------- camera hypotheses
def camera_homographies(pans, tilts, focals, position, size) -> np.ndarray:
    """(n, 3, 3) court->image homographies for a pinhole camera grid."""
    P, T, F = np.meshgrid(np.asarray(pans, float), np.asarray(tilts, float), np.asarray(focals, float), indexing="ij")
    return cameras(P.ravel(), T.ravel(), F.ravel(), position, size)


def cameras(pans, tilts, focals, position, size, offset=(0.0, 0.0)) -> np.ndarray:
    """(n, 3, 3) court->image homographies; angles in degrees, one camera per entry.

    `offset` shifts the principal point from the image centre (pixels).
    """
    P, T, F = np.radians(np.asarray(pans, float)), np.radians(np.asarray(tilts, float)), np.asarray(focals, float)
    fwd = np.stack([np.sin(P) * np.cos(T), -np.cos(P) * np.cos(T), -np.sin(T)], 1)
    right = np.stack([np.cos(P), np.sin(P), np.zeros_like(P)], 1)
    down = -np.cross(fwd, right)
    R = np.stack([right, down, fwd], 1)  # rows: camera axes in court coordinates
    C = np.asarray(position, float)
    t = -np.einsum("nij,j->ni", R, C)
    M = np.stack([R[:, :, 0], R[:, :, 1], t], 2)  # [r1 r2 t]
    K = np.zeros((len(P), 3, 3))
    K[:, 0, 0] = K[:, 1, 1] = F
    K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = size[0] / 2 + offset[0], size[1] / 2 + offset[1], 1
    Hs = K @ M
    return Hs / Hs[:, 2:3, 2:3]


def _project_many(Hs: np.ndarray, pts: np.ndarray):
    """Project pts (m,2) with every H (n,3,3) -> u, v, in_front (n, m)."""
    X = np.c_[pts, np.ones(len(pts))].astype(np.float32)
    h = np.matmul(X[None], Hs.astype(np.float32).transpose(0, 2, 1))
    w = h[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return h[..., 0] / w, h[..., 1] / w, w > 1e-9


def _plausible(H: np.ndarray, size) -> bool:
    """Not mirrored, camera on the near side, sane scale over the visible floor."""
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return False
    w, h = size
    centre = homography.apply(Hinv, [[w / 2, h * 0.65]])[0]
    if not np.isfinite(centre).all() or abs(centre[0]) > 80 or abs(centre[1]) > 60:
        return False
    x, y = centre
    p = homography.apply(H, [[x, y], [x + 1, y], [x, y + 1]])
    J = np.c_[p[1] - p[0], p[2] - p[0]]
    if not np.isfinite(J).all() or np.linalg.det(J) <= 0:
        return False  # mirrored
    if J[1, 1] <= 0:
        return False  # near sideline would be at the top: camera on the far side
    ppf = np.sqrt(abs(np.linalg.det(J)))
    return 0.5 < ppf < w / 4  # between a whole arena and a 4-foot close-up


# ---------------------------------------------------------------- scoring
class _Target:
    """Distance transform of a line mask, for fast lookups."""

    def __init__(self, mask: np.ndarray, cap: float):
        self.h, self.w = mask.shape
        self.dt = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3).astype(np.float32)
        np.minimum(self.dt, cap, out=self.dt)
        self.cap = cap
        self.mask = mask

    def lookup(self, u, v):
        """Truncated distance at (u, v); `cap` outside the picture."""
        inside = (u >= 0) & (u <= self.w - 1) & (v >= 0) & (v <= self.h - 1)
        ui = np.clip(np.nan_to_num(u, nan=-1), 0, self.w - 1).astype(np.int32)
        vi = np.clip(np.nan_to_num(v, nan=-1), 0, self.h - 1).astype(np.int32)
        d = self.dt[vi, ui]
        return np.where(inside, d, self.cap), inside

    def smooth(self, u, v):
        inside = (u >= 0) & (u <= self.w - 1) & (v >= 0) & (v <= self.h - 1)
        d = ndimage.map_coordinates(self.dt, [np.nan_to_num(v), np.nan_to_num(u)], order=1, mode="nearest")
        return np.where(inside, d, self.cap), inside


def _search_scores(Hs, target: _Target, sigma: float) -> np.ndarray:
    u, v, front = _project_many(Hs, _MODEL_COARSE)
    d, inside = target.lookup(u, v)
    inside &= front
    good = np.exp(-0.5 * (d / sigma) ** 2) * inside
    n_in = inside.sum(1)
    return good.sum(1) / (n_in + 40.0) * np.minimum(1.0, n_in / 40.0)


def evaluate(H: np.ndarray, mask: np.ndarray, tol: float | None = None) -> AutoFit:
    """How well the court projected with H agrees with a line mask."""
    h, w = mask.shape
    tol = tol or max(2.0, w / 320)
    target = _Target(mask, 50.0)
    uv = homography.apply(H, _MODEL)
    d, inside = target.lookup(uv[:, 0], uv[:, 1])
    w_proj = np.c_[_MODEL, np.ones(len(_MODEL))] @ H[2]
    inside &= w_proj > 0
    n_in = int(inside.sum())
    if n_in < 10:
        return AutoFit(H, 0.0, 0.0, 0.0, float("inf"), n_in)
    precision = float((d[inside] <= tol).mean())
    # Recall: mask pixels near some projected line.
    model_img = np.zeros_like(mask)
    for line in court_polylines(0.5):
        q = homography.apply(H, line)
        wq = np.c_[line, np.ones(len(line))] @ H[2]
        ok = np.isfinite(q).all(1) & (wq > 0) & (np.abs(q) < 1e5).all(1)
        q = q[ok]
        if len(q) > 1:
            cv2.polylines(model_img, [np.round(q).astype(np.int32)], False, 255, 1)
    near = cv2.distanceTransform(255 - model_img, cv2.DIST_L2, 3) <= tol * 1.5
    on = mask > 0
    recall = float((near & on).sum() / max(1, on.sum()))
    score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    err = float(np.median(d[inside & (d <= tol * 3)])) if (inside & (d <= tol * 3)).any() else float("inf")
    return AutoFit(H, score, precision, recall, err, n_in)


# -------------------------------------------------------------- refinement
def _fit(src: np.ndarray, dst: np.ndarray, weights=None) -> np.ndarray:
    """Vectorised normalised DLT (src -> dst), optionally weighted."""
    Ts, Td = homography._normaliser(src), homography._normaliser(dst)
    a = homography.apply(Ts, src)
    b = homography.apply(Td, dst)
    x, y, u, v = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
    o, z = np.ones_like(x), np.zeros_like(x)
    A = np.empty((2 * len(x), 9))
    A[0::2] = np.stack([-x, -y, -o, z, z, z, u * x, u * y, u], 1)
    A[1::2] = np.stack([z, z, z, -x, -y, -o, v * x, v * y, v], 1)
    if weights is not None:
        A *= np.repeat(np.sqrt(weights), 2)[:, None]
    # A full SVD when there are fewer than 9 rows, or the null vector is missing.
    H = np.linalg.svd(A, full_matrices=len(A) < 9)[2][-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2]


class _Nearest:
    """For every pixel: distance to, and position of, the nearest line pixel."""

    def __init__(self, mask: np.ndarray):
        self.h, self.w = mask.shape
        dist, (iy, ix) = ndimage.distance_transform_edt(mask == 0, return_indices=True)
        self.dist, self.ix, self.iy = dist.astype(np.float32), ix, iy


def refine(H: np.ndarray, mask: np.ndarray, near: _Nearest | None = None,
           caps=(30, 20, 14, 10, 7, 5, 4, 3, 2.5)) -> np.ndarray:
    """Polish H (court -> image) so the projected court lines sit on the mask.

    Iterative closest point: project the model, pair each point with the
    nearest line pixel within a shrinking radius, refit the homography.
    """
    near = near or _Nearest(mask)
    for cap in caps:
        for _ in range(2):
            uv = homography.apply(H, _MODEL)
            wv = np.c_[_MODEL, np.ones(len(_MODEL))] @ H[2]
            ok = np.isfinite(uv).all(1) & (wv > 0)
            ok &= (uv[:, 0] >= 0) & (uv[:, 0] <= near.w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= near.h - 1)
            if ok.sum() < 25:
                return H
            ui, vi = np.round(uv[ok]).astype(int).T
            d = near.dist[vi, ui]
            sel = d <= cap
            if sel.sum() < 25:
                return H
            dst = np.c_[near.ix[vi, ui], near.iy[vi, ui]][sel].astype(float)
            w = 1.0 / (1.0 + (d[sel] / cap) ** 2)
            try:
                Hn = _fit(_MODEL[ok][sel], dst, w)
            except np.linalg.LinAlgError:
                return H
            if not np.isfinite(Hn).all():
                return H
            H = Hn
    return H


def _anchor_points(H: np.ndarray, size) -> np.ndarray | None:
    """Four court points spread over the visible floor (the polish's handles)."""
    w, h = size
    img = np.array([[0.2 * w, 0.45 * h], [0.8 * w, 0.45 * h], [0.85 * w, 0.9 * h], [0.15 * w, 0.9 * h]])
    pts = homography.apply(np.linalg.inv(H), img)
    wv = np.c_[pts, np.ones(4)] @ H[2]
    if not np.isfinite(pts).all() or (wv <= 0).any() or (np.abs(pts) > 300).any():
        return None
    return pts


def polish(H: np.ndarray, mask: np.ndarray, caps=(20.0, 8.0, 3.0), max_nfev: int = 40) -> np.ndarray:
    """Least-squares finish on the smooth distance transform (sub-pixel)."""
    size = (mask.shape[1], mask.shape[0])
    for cap in caps:
        court = _anchor_points(H, size)
        if court is None:
            return H
        target = _Target(mask, cap)
        x0 = homography.apply(H, court).ravel()

        def residuals(x):
            try:
                Hx = _fit(court, x.reshape(4, 2))
            except np.linalg.LinAlgError:
                return np.full(len(_MODEL), cap)
            uv = homography.apply(Hx, _MODEL)
            d, _ = target.smooth(uv[:, 0], uv[:, 1])
            return d

        try:
            res = optimize.least_squares(residuals, x0, loss="soft_l1", f_scale=cap / 3, max_nfev=max_nfev, diff_step=1e-3)
            H = _fit(court, res.x.reshape(4, 2))
        except (ValueError, np.linalg.LinAlgError):
            return H
    return H


# ------------------------------------------------------------------- search
_POSITIONS = ((0.0, 60.0, 30.0),)


def _camera(params, size) -> np.ndarray:
    pan, tilt, logf, cx, cy, cz, du, dv = params
    return cameras([pan], [tilt], [np.exp(logf)], (cx, cy, cz), size, (du, dv))[0]


def _smooth_score(H: np.ndarray, target: _Target, sigma: float) -> float:
    uv = homography.apply(H, _MODEL_COARSE)
    wv = np.c_[_MODEL_COARSE, np.ones(len(_MODEL_COARSE))] @ H[2]
    if not np.isfinite(uv).all():
        return 0.0
    d, inside = target.smooth(uv[:, 0], uv[:, 1])
    inside &= wv > 0
    n_in = inside.sum()
    good = (np.exp(-0.5 * (d / sigma) ** 2) * inside).sum()
    return float(good / (n_in + 40.0) * min(1.0, n_in / 40.0))


def optimise_camera(params, target: _Target, size, sigmas=(10.0, 5.0, 2.5), maxfev: int = 400, step=None):
    """Continuous pan / tilt / zoom / position / image-centre search."""
    x = np.asarray(params, float)
    w = size[0]
    step = np.array([2.0, 1.5, 0.12, 6.0, 8.0, 6.0, w / 30, w / 30]) if step is None else step
    for sigma in sigmas:
        def cost(p):
            if not (2 < p[1] < 70 and 15 < p[4] < 150 and 5 < p[5] < 90 and abs(p[3]) < 40
                    and abs(p[6]) < w / 4 and abs(p[7]) < w / 4):
                return 1.0
            return -_smooth_score(_camera(p, size), target, sigma)
        simplex = np.vstack([x] + [x + np.eye(8)[i] * step[i] for i in range(8)])
        res = optimize.minimize(cost, x, method="Nelder-Mead",
                                options={"initial_simplex": simplex, "maxfev": maxfev, "xatol": 0.05, "fatol": 1e-4})
        x = res.x
        step = step * 0.5
    return x, -res.fun, step


_COURT_RES = 0.1  # ft per cell of the court distance map
_COURT_ORIGIN = np.array([-60.0, -36.0])


def _court_distance_map() -> np.ndarray:
    """Distance (ft) from every point of the floor to the nearest painted line."""
    w, h = int(120 / _COURT_RES), int(72 / _COURT_RES)
    img = np.full((h, w), 255, np.uint8)
    for line in court_polylines(0.25):
        q = np.round((line - _COURT_ORIGIN) / _COURT_RES).astype(np.int32)
        cv2.polylines(img, [q], False, 0, 1)
    return cv2.distanceTransform(img, cv2.DIST_L2, 3) * _COURT_RES


_COURT_DT: np.ndarray | None = None


def _recall(Hs: np.ndarray, samples: np.ndarray, tol_px: float) -> np.ndarray:
    """Share of sampled mask pixels that land on a painted line, per H."""
    global _COURT_DT
    if _COURT_DT is None:
        _COURT_DT = _court_distance_map()
    out = np.zeros(len(Hs))
    for i, H in enumerate(Hs):
        try:
            Hinv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            continue
        a = homography.apply(Hinv, samples)
        b = homography.apply(Hinv, samples + [tol_px, 0])
        c = homography.apply(Hinv, samples + [0, tol_px])
        tol_ft = np.maximum(np.hypot(*(b - a).T), np.hypot(*(c - a).T))
        idx = np.round((a - _COURT_ORIGIN) / _COURT_RES)
        ok = np.isfinite(idx).all(1) & (idx[:, 0] >= 0) & (idx[:, 0] < _COURT_DT.shape[1]) \
            & (idx[:, 1] >= 0) & (idx[:, 1] < _COURT_DT.shape[0])
        d = np.full(len(samples), np.inf)
        ii = idx[ok].astype(int)
        d[ok] = _COURT_DT[ii[:, 1], ii[:, 0]]
        out[i] = float((d <= tol_ft).mean())
    return out


def _grid(position, size):
    """Camera hypotheses spaced by where the picture's centre lands on the floor:
    the more zoomed in, the finer the spacing, so every view has a neighbour
    within about 30 pixels."""
    w = size[0]
    C = np.asarray(position, float)
    out_p, out_t, out_f = [], [], []
    for f in w * np.geomspace(0.45, 4.5, 11):
        spacing = float(np.clip(30.0 * 70.0 / f, 1.2, 14.0))
        # Aim points beyond the court too: a low tilt looks past the far sideline.
        gx, gy = np.meshgrid(np.arange(-70, 70.1, spacing), np.arange(-75, 35.1, spacing))
        dx, dy, dz = gx.ravel() - C[0], gy.ravel() - C[1], -C[2]
        out_p.append(np.degrees(np.arctan2(dx, -dy)))
        out_t.append(np.degrees(np.arctan2(-dz, np.hypot(dx, dy))))
        out_f.append(np.full(dx.size, f))
    return np.concatenate(out_p), np.concatenate(out_t), np.concatenate(out_f)


def search(mask: np.ndarray, top: int = 6, thorough: bool = False) -> list:
    """Best camera hypotheses for a mask with no prior: a coarse grid, then
    continuous optimisation of the most promising distinct grid points."""
    h, w = mask.shape
    size = (w, h)
    target = _Target(mask, 40.0)
    sigma = 12.0 * w / 640
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    pick = np.random.default_rng(0).choice(len(xs), min(400, len(xs)), replace=False)
    samples = np.c_[xs[pick], ys[pick]].astype(float)
    grid = []
    for position in _POSITIONS:
        P, T, F = _grid(position, size)
        Hs = cameras(P, T, F, position, size)
        sc = np.concatenate([_search_scores(Hs[i : i + 2500], target, sigma) for i in range(0, len(Hs), 2500)])
        idx = np.argsort(sc)[::-1][:250]
        # Rerank by precision and recall together: a view that touches many
        # detected lines but explains few of them loses.
        prec = sc[idx] / max(sc[idx].max(), 1e-9)
        rec = _recall(Hs[idx], samples, 2.2 * sigma)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
        for k in np.argsort(f1)[::-1][: top * 3]:
            i = idx[k]
            grid.append((float(f1[k]), Hs[i], np.r_[P[i], T[i], np.log(F[i]), position, 0.0, 0.0]))
    grid.sort(key=lambda t: -t[0])
    seeds: list = []
    for s, H, p in grid:
        if not _plausible(H, size):
            continue
        c = homography.apply(H, [[0, 0], [30, 0]])
        if any(np.abs(c - homography.apply(Q, [[0, 0], [30, 0]])).max() < w / 25 for _, Q, _ in seeds):
            continue
        seeds.append((s, H, p))
        if len(seeds) >= top:
            break
    smooth_target = _Target(mask, 30.0)
    # A short first pass for every seed, then the full passes for the best three.
    first = [optimise_camera(p, smooth_target, size, sigmas=(10.0,), maxfev=180) for _, _, p in seeds]
    first.sort(key=lambda r: -r[1])
    out = []
    for q, _, step in first if thorough else first[:3]:
        q, score, _ = optimise_camera(q, smooth_target, size, sigmas=(5.0, 2.5), maxfev=300, step=step)
        H = _camera(q, size)
        if _plausible(H, size):
            out.append((score, H))
    out.sort(key=lambda t: -t[0])
    return out


def _visible_landmarks(H: np.ndarray, size, margin: float = 0.02) -> dict:
    w, h = size
    out = {}
    for name, (x, y) in FLOOR.items():
        u, v = homography.apply(H, [[x, y]])[0]
        if margin * w <= u <= (1 - margin) * w and margin * h <= v <= (1 - margin) * h:
            out[name] = [round(float(u), 1), round(float(v), 1)]
    return out


def auto_calibrate(image: np.ndarray, boxes=None, prior: np.ndarray | None = None,
                   min_score: float = 0.45) -> AutoFit | None:
    """Court -> image homography for a frame, or None when no court view is found.

    `boxes` are person boxes (x1, y1, x2, y2) to ignore; `prior` is a
    court->image homography for this frame's pixels (e.g. the previous frame's)
    that is tried first. Coordinates in the result are in the image's pixels.
    """
    h, w = image.shape[:2]
    scale = WORK_W / w if w > WORK_W else 1.0
    small = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) if scale != 1 else image
    S = np.diag([scale, scale, 1.0])
    sboxes = None if boxes is None or not len(boxes) else np.asarray(boxes, float).reshape(-1, 4) * scale
    mask = line_mask(small, sboxes)
    if (mask > 0).sum() < 0.0015 * mask.size:
        return None  # too few line pixels: close-up, crowd or graphics
    size = (mask.shape[1], mask.shape[0])
    def best_of(candidates):
        coarse = [evaluate(H, mask) for H in candidates if _plausible(H, size)]
        coarse.sort(key=lambda f: -f.score)
        best = None
        for fit in coarse[:3]:
            H = polish(fit.H, mask)
            fit = evaluate(H, mask) if _plausible(H, size) else fit
            if best is None or fit.score > best.score:
                best = fit
        return best

    best = None
    if prior is not None:
        best = best_of([S @ prior])
    if best is None or not best.ok(min_score):
        found = best_of([H for _, H in search(mask)])
        if found is not None and (best is None or found.score > best.score):
            best = found
    if best is None or not best.ok(min_score):
        found = best_of([H for _, H in search(mask, thorough=True)])  # slower, rarely needed
        if found is not None and (best is None or found.score > best.score):
            best = found
    if best is None or not best.ok(min_score):
        return None
    H = np.linalg.inv(S) @ best.H
    H = H / H[2, 2]
    best.H = H
    best.error_px = best.error_px / scale
    best.points = _visible_landmarks(H, (w, h))
    return best


def is_court_view(image: np.ndarray, boxes=None) -> bool:
    return auto_calibrate(image, boxes) is not None


# ----------------------------------------------------------------- 3D: rims
def camera_from_homography(H: np.ndarray, size) -> np.ndarray | None:
    """3x4 projection matrix (court ft, z up -> image px) from a floor homography.

    Assumes square pixels and the principal point at the image centre, and
    estimates the focal length from the homography (Zhang's constraints).
    """
    w, h = size
    T = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]])
    G = T @ H
    (a1, b1, c1), (a2, b2, c2) = G[:, 0], G[:, 1]
    fs = []
    if abs(c1 * c2) > 1e-12:
        f2 = -(a1 * a2 + b1 * b2) / (c1 * c2)
        if f2 > 0:
            fs.append(f2)
    if abs(c1**2 - c2**2) > 1e-12:
        f2 = (a2**2 + b2**2 - a1**2 - b1**2) / (c1**2 - c2**2)
        if f2 > 0:
            fs.append(f2)
    if not fs:
        return None
    f = float(np.sqrt(np.mean(fs)))
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    M = np.linalg.inv(K) @ H
    lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    if (M[:, 2] * lam)[2] < 0:  # the court must be in front of the camera
        lam = -lam
    r1, r2, t = M[:, 0] * lam, M[:, 1] * lam, M[:, 2] * lam
    r3 = np.cross(r1, r2)
    P = K @ np.c_[r1, r2, r3, t]
    # Court +z is "up" only if the rim projects above the floor point under it.
    up = P @ [0, 0, 10, 1]
    base = P @ [0, 0, 0, 1]
    if up[1] / up[2] > base[1] / base[2]:
        P = K @ np.c_[r1, r2, -r3, t]
    return P


def rim_pixels(H: np.ndarray, size, margin: float = 0.0) -> dict:
    """Image position of each rim (10 ft up) that falls inside the picture."""
    from ..tracking import RIM_HEIGHT, RIM_X

    P = camera_from_homography(H, size)
    if P is None:
        return {}
    out = {}
    for name, x in (("left_rim", -RIM_X), ("right_rim", RIM_X)):
        p = P @ [x, 0, RIM_HEIGHT, 1]
        if p[2] <= 0:
            continue
        u, v = p[0] / p[2], p[1] / p[2]
        if -margin * size[0] <= u <= (1 + margin) * size[0] and -margin * size[1] <= v <= (1 + margin) * size[1]:
            out[name] = (round(float(u), 1), round(float(v), 1))
    return out


def auto_keyframe(image: np.ndarray, frame: int, boxes=None, prior: np.ndarray | None = None):
    """A calibration keyframe found automatically, or None."""
    from .calibration import Keyframe

    fit = auto_calibrate(image, boxes, prior)
    if fit is None:
        return None
    size = (image.shape[1], image.shape[0])
    k = Keyframe(int(frame), {n: tuple(v) for n, v in fit.points.items()}, source="auto",
                 score=round(fit.score, 3), homography=fit.H, rim_points=rim_pixels(fit.H, size))
    k.fit()
    return k if k.H is not None else None


# ------------------------------------------------------------ whole videos
def calibrate_video(path, n_frames: int, fps: float, every_s: float = 4.0, start: float = 0.0,
                    end: float | None = None, max_frames: int = 40, progress=None) -> tuple[list, int]:
    """Auto keyframes sampled through a video; returns (keyframes, frames tried)."""
    from .video import read_frame

    a = max(0, int(round(start * fps)))
    b = n_frames if end in (None, "") else min(n_frames, int(round(float(end) * fps)))
    if b <= a:
        return [], 0
    step = max(1, int(round(every_s * fps)))
    picks = list(range(a, b, step))
    if len(picks) > max_frames:
        picks = [int(round(x)) for x in np.linspace(a, b - 1, max_frames)]
    found = []
    for i, n in enumerate(picks):
        if progress:
            progress(i / len(picks), f"Finding the court: frame {i + 1} of {len(picks)}")
        try:
            image = read_frame(path, n)
        except Exception:  # noqa: BLE001 - an unreadable frame is just skipped
            continue
        kf = auto_keyframe(image, n)
        if kf is not None:
            found.append(kf)
    if progress:
        progress(1.0, f"Court found in {len(found)} of {len(picks)} sampled frames")
    return found, len(picks)
