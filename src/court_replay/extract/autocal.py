"""Automatic court calibration: find the painted lines and fit the camera.

No clicks: the court's lines are found in the picture and the court model
(``court_model.court_polylines``) is fitted to them.

1. ``court_view``: where the floor is and which pixels are court lines. No
   court colours are assumed (every arena paints its floor differently). The
   floor is the large smooth area around the picture's dominant floor colour;
   lines are thin bars brighter *or* darker than both sides, plus the borders
   of big painted areas (lanes, aprons) that many floors use instead of
   painted lines; players are blobs whose gradients point every which way.
   Court lines that fall off the visible floor (crowd, graphics, players)
   don't count for or against a fit, and visible floor that maps far off the
   court counts against it.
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
_TWIN = 12.0  # Lab distance under which two colour clusters are one floor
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


@dataclass
class CourtView:
    """What a frame offers for calibration (all at the image's resolution)."""

    mask: np.ndarray  # uint8 0/255: court line pixels (one pixel wide)
    visible: np.ndarray | None = None  # bool: floor a court line could be seen on (None: everywhere)
    floor_pts: np.ndarray | None = None  # sampled floor pixels (N x 2), for the floor-consistency check
    quads: list = field(default_factory=list)  # 4-corner painted areas that may be a lane (image px)


def _texture(L: np.ndarray, k: float) -> np.ndarray:
    """Strong gradients pointing every which way (crowd, players), not one way (lines, edges)."""
    g = cv2.GaussianBlur(L, (0, 0), 1.0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    r = int(9 * k) | 1
    jxx, jyy, jxy = cv2.blur(gx * gx, (r, r)), cv2.blur(gy * gy, (r, r)), cv2.blur(gx * gy, (r, r))
    tr = jxx + jyy
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (tr + 1e-6)
    return (np.sqrt(np.maximum(tr, 0)) > 25) & (coherence < 0.55)


def _floor(image: np.ndarray, L: np.ndarray, tex: np.ndarray):
    """(floor region, base-colour mask, painted areas), or None when no floor is found.

    The floor's base colour is learnt per frame: the biggest smooth colour
    cluster centred in the lower part of the picture.
    """
    h, w = image.shape[:2]
    k = w / 640
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    edges = cv2.Canny(cv2.GaussianBlur(image, (0, 0), 1.0), 40, 100) > 0
    smooth = cv2.blur(edges.astype(np.float32), (int(9 * k) | 1,) * 2) < 0.06
    # Lightness counts half: lighting changes it along the floor more than the hue.
    feat = np.stack([lab[..., 0] * 0.5, lab[..., 1], lab[..., 2]], -1)
    pts = feat[smooth]
    if len(pts) < 0.05 * h * w:
        return None
    rng = np.random.default_rng(0)
    sample = pts[rng.choice(len(pts), min(len(pts), 6000), replace=False)]
    n_clusters = 6
    cv2.setRNGSeed(0)
    _, _, centres = cv2.kmeans(sample, n_clusters, None,
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 2, cv2.KMEANS_PP_CENTERS)
    cls = np.linalg.norm(feat[:, :, None, :] - centres[None, None], axis=-1).argmin(-1)
    # Lighting splits one wooden floor into two clusters a few units apart:
    # each cluster brings its near twins along, or the floor falls apart in pieces.
    near = np.linalg.norm(centres[:, None] - centres[None], axis=-1) < _TWIN
    seed, base, base_area = None, -1, 0
    for c in range(n_clusters):
        m = (near[c][cls] & smooth).astype(np.uint8)
        m[: h // 4] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab_cc, st, centroids = cv2.connectedComponentsWithStats(m)
        # A broadcast's floor sits in the middle and lower part and reaches well down the
        # picture; backdrops and stands sit higher.
        ok = [i for i in range(1, n) if centroids[i, 1] > 0.42 * h and st[i, 1] + st[i, 3] > 0.7 * h]
        if not ok:
            continue
        i = max(ok, key=lambda j: st[j, 4])
        if st[i, 4] > base_area:
            base_area, base, seed = st[i, 4], c, lab_cc == i
    if seed is None or base_area < 0.04 * h * w:
        return None
    dist = np.linalg.norm(feat[:, :, None, :] - centres[near[base]][None, None], axis=-1).min(-1)
    crowd = cv2.blur(tex.astype(np.float32), (int(25 * k) | 1,) * 2) > 0.3
    ck = int(5 * k) | 1
    region = cv2.morphologyEx(((~crowd) | (dist < 12)).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((ck, ck), np.uint8))
    n, lab_cc, st, centroids = cv2.connectedComponentsWithStats(region)
    ids = np.unique(lab_cc[seed])
    ids = ids[ids > 0]
    if not len(ids):
        return None
    region = np.isin(lab_cc, ids)
    # Players bunched along a lane can wall part of the floor off from the
    # seed: sizeable smooth pieces of the floor's own colour count too.
    bare = cv2.morphologyEx(((dist < 16) & smooth).astype(np.uint8), cv2.MORPH_OPEN, np.ones((ck, ck), np.uint8))
    n, lab_cc, st, centroids = cv2.connectedComponentsWithStats(bare)
    more = [i for i in range(1, n) if st[i, 4] > 0.004 * h * w and centroids[i, 1] > 0.3 * h]
    region |= np.isin(lab_cc, more)
    region = cv2.morphologyEx(region.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((3 * ck, 3 * ck), np.uint8))
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    floor = np.zeros_like(region)
    cv2.drawContours(floor, contours, -1, 255, -1)
    floor = floor > 0
    # Painted areas, one label per colour cluster, so a lane doesn't merge with an apron.
    paint = np.zeros((h, w), np.int8) - 1
    far = np.linalg.norm(centres - centres[base], axis=1) > 26
    cand = ~tex & far[cls] & (dist > 20)
    cand[: h // 5] = False  # stands and signage
    for c in np.flatnonzero(far):
        pm = cv2.morphologyEx(((cls == c) & cand).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # Pieces a few pixels apart (players and lines cut a lane up) go together.
        r = int(15 * k) | 1
        n, lab_cc = cv2.connectedComponents(cv2.dilate(pm, np.ones((r, r), np.uint8)))
        if n < 2:
            continue
        lab_cc = np.where(pm > 0, lab_cc, 0)
        # A painted area that lies mostly on the floor belongs to it whole:
        # a lane often runs past the edge of the floor found so far.
        area = np.bincount(lab_cc.ravel(), minlength=n)
        on = np.bincount(lab_cc[floor], minlength=n)
        keep = np.zeros(n, bool)
        keep[1:] = (on[1:] >= 0.3 * area[1:]) & (area[1:] >= 0.002 * h * w)
        sel = keep[lab_cc] | ((cls == c) & cand & floor)
        paint[sel] = c
        floor |= keep[lab_cc]
    return floor, (dist < 16) & floor, paint


def _quad(contour: np.ndarray) -> np.ndarray | None:
    """Four corners of a roughly four-sided region (players cut bites out of it: use the hull)."""
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.08, 15):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(float)
        if len(approx) < 4:
            return None
    return None


def _paint_borders(paint: np.ndarray, base: np.ndarray, quads: list | None = None) -> np.ndarray:
    """Borders between bare floor and big, compact painted areas (lanes, aprons, circles).

    Compact four-sided areas are also returned in `quads`: on most courts the
    lane is painted, and its corners pin the camera down on their own.
    """
    h, w = paint.shape
    big = np.zeros((h, w), np.uint8)
    for c in np.unique(paint[paint >= 0]):
        pm = cv2.morphologyEx((paint == c).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        pm = cv2.morphologyEx(pm, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, lab_cc, st, _ = cv2.connectedComponentsWithStats(pm)
        for i in range(1, n):
            area = st[i, 4]
            if area < 0.004 * h * w:
                continue  # lettering, small logos
            comp = (lab_cc == i).astype(np.uint8)
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour = max(contours, key=cv2.contourArea)
            hull = cv2.contourArea(cv2.convexHull(contour))
            solid = area / max(hull, 1.0)
            if area > 0.04 * h * w or solid > 0.75:  # big (apron) or compact (lane)
                big[comp > 0] = 255
        if quads is None:
            continue
        # Lane candidates: same-colour pieces close together (players split a lane), as one shape.
        r = int(15 * w / 640) | 1
        groups = cv2.dilate(pm, np.ones((r, r), np.uint8))
        n, lab_g, st, _ = cv2.connectedComponentsWithStats(groups)
        for i in range(1, n):
            piece = (lab_g == i) & (pm > 0)
            area = int(piece.sum())
            if not 0.004 * h * w <= area <= 0.3 * h * w:
                continue
            hull_pts = cv2.convexHull(cv2.findNonZero(piece.astype(np.uint8)))
            hull = cv2.contourArea(hull_pts)
            if area / max(hull, 1.0) < 0.6:
                continue
            q = _quad(hull_pts)
            if q is not None and cv2.contourArea(q.astype(np.float32)) > 0.8 * hull:
                quads.append(q)
                big[piece] = 255  # its edges are lane lines, however cut up by players
    border = cv2.morphologyEx(big, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    near_base = cv2.dilate(cv2.morphologyEx(base.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)),
                           np.ones((7, 7), np.uint8)) > 0
    out = border & near_base
    out[:3], out[-3:], out[:, :3], out[:, -3:] = False, False, False, False
    return out.astype(np.uint8) * 255


def _people(tex: np.ndarray, floor: np.ndarray, k: float) -> np.ndarray:
    """Players and referees on the floor: textured blobs (lines are too coherent to count)."""
    blobs = cv2.morphologyEx((tex & floor).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab_cc, st, _ = cv2.connectedComponentsWithStats(blobs)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, 4] >= int(60 * k * k)
    r = int(7 * k) | 1
    return cv2.dilate(np.where(keep[lab_cc], 255, 0).astype(np.uint8), np.ones((r, r), np.uint8)) > 0


def _long(mask: np.ndarray, min_len: int) -> np.ndarray:
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]) >= min_len
    return np.where(keep[lab_cc], 255, 0).astype(np.uint8)


def court_view(image: np.ndarray, boxes=None, min_len: int | None = None) -> CourtView:
    """Court lines and the visible floor, at the image's resolution."""
    h, w = image.shape[:2]
    k = w / 640
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    L = cv2.GaussianBlur(lab[..., 0].astype(np.float32), (0, 0), 0.8)
    widths = sorted({max(2.0, r * k) for r in (2, 3.5, 6)})
    min_len = min_len or max(14, int(w / 30))
    people = np.zeros((h, w), bool)
    if boxes is not None:
        for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4):
            pad = 0.1 * (x2 - x1)
            people[max(0, int(y1 - pad)) : max(0, int(y2 + pad)), max(0, int(x1 - pad)) : max(0, int(x2 + pad))] = True
    tex = _texture(L, k)
    found = _floor(image, L, tex)
    if found is None:
        # No floor found (synthetic or unusual pictures): bright, unsaturated bars anywhere.
        chroma = np.hypot(lab[..., 1].astype(np.float32) - 128, lab[..., 2].astype(np.float32) - 128)
        mask = ((line_response(L, widths) > 18) & (chroma < 35) & ~people).astype(np.uint8) * 255
        return CourtView(skeleton(_long(mask, min_len)))
    floor, base, paint = found
    people |= _people(tex, floor, k)
    resp = np.maximum(line_response(L, widths), line_response(-L, widths))
    lines = skeleton(_long(((resp > 16) & floor & ~people).astype(np.uint8) * 255, min_len))
    quads: list = []
    borders = skeleton(_paint_borders(paint, base, quads))
    borders[people] = 0
    visible = floor & ~people
    ys, xs = np.nonzero(floor)
    pick = np.random.default_rng(1).choice(len(xs), min(400, len(xs)), replace=False)
    return CourtView(lines | borders, visible, np.c_[xs[pick], ys[pick]].astype(float), quads)


def lane_hypotheses(view: CourtView, size) -> list:
    """(court -> image homography, (lane corners, quad corners)) for each way a
    painted four-sided area can be a lane.

    Each quad is tried as either lane, with every way round its corners go;
    implausible cameras (mirrored, far side) are dropped and the rest are left
    for scoring against the whole court.
    """
    from ..tracking import FREE_THROW_DIST, HALF_L, LANE_WIDTH

    out = []
    a, b, hw = HALF_L - FREE_THROW_DIST, HALF_L, LANE_WIDTH / 2
    for q in view.quads:
        for side in (1, -1):
            court = np.array([[a, -hw], [b, -hw], [b, hw], [a, hw]]) * [side, 1]
            for flip in (False, True):
                img = q[::-1] if flip else q
                for r in range(4):
                    corners = np.roll(img, r, axis=0)
                    try:
                        H = _fit(court, corners)
                    except np.linalg.LinAlgError:
                        continue
                    if np.isfinite(H).all() and _plausible(H, size):
                        out.append((H / H[2, 2], (court, corners)))
    return out


def line_mask(image: np.ndarray, boxes=None, min_len: int | None = None) -> np.ndarray:
    """uint8 mask (0/255) of court lines, at the image's resolution."""
    return court_view(image, boxes, min_len).mask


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

    def __init__(self, mask: np.ndarray, cap: float, visible: np.ndarray | None = None):
        self.h, self.w = mask.shape
        self.dt = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3).astype(np.float32)
        np.minimum(self.dt, cap, out=self.dt)
        self.cap = cap
        self.mask = mask
        self.visible = visible

    def _inside(self, u, v):
        inside = (u >= 0) & (u <= self.w - 1) & (v >= 0) & (v <= self.h - 1)
        ui = np.clip(np.nan_to_num(u, nan=-1), 0, self.w - 1).astype(np.int32)
        vi = np.clip(np.nan_to_num(v, nan=-1), 0, self.h - 1).astype(np.int32)
        if self.visible is not None:
            inside &= self.visible[vi, ui]  # off the visible floor: neither hit nor miss
        return inside, ui, vi

    def lookup(self, u, v):
        """Truncated distance at (u, v); `cap` outside the visible floor (and `inside` False)."""
        inside, ui, vi = self._inside(u, v)
        d = self.dt[vi, ui]
        return np.where(inside, d, self.cap), inside

    def smooth(self, u, v):
        inside, _, _ = self._inside(u, v)
        d = ndimage.map_coordinates(self.dt, [np.nan_to_num(v), np.nan_to_num(u)], order=1, mode="nearest")
        return np.where(inside, d, self.cap), inside


def _search_scores(Hs, target: _Target, sigma: float) -> np.ndarray:
    u, v, front = _project_many(Hs, _MODEL_COARSE)
    d, inside = target.lookup(u, v)
    inside &= front
    good = np.exp(-0.5 * (d / sigma) ** 2) * inside
    n_in = inside.sum(1)
    return good.sum(1) / (n_in + 40.0) * np.minimum(1.0, n_in / 40.0)


def evaluate(H: np.ndarray, mask, tol: float | None = None) -> AutoFit:
    """How well the court projected with H agrees with a line mask (or a CourtView).

    The score is the F1 of precision (projected lines that land on detected
    lines, over the visible floor) and recall (detected line pixels the model
    explains), times the share of the visible floor that maps onto the court.
    """
    view = mask if isinstance(mask, CourtView) else CourtView(mask)
    mask = view.mask
    h, w = mask.shape
    tol = tol or max(2.0, w / 320)
    target = _Target(mask, 50.0, view.visible)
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
    if view.floor_pts is not None:
        score *= float(_on_court(H[None], view.floor_pts)[0])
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


def polish(H: np.ndarray, mask, caps=(20.0, 8.0, 3.0), max_nfev: int = 40, anchors=None) -> np.ndarray:
    """Least-squares finish on the smooth distance transform (sub-pixel).

    Only model points on the visible floor at the start of each stage count,
    so the fit can't improve by sliding lines off the floor. `anchors`
    (court points, image points) hold the fit near points known from
    elsewhere, such as the corners of a painted lane: on a frame with few
    clean lines they stop it settling on clutter.
    """
    view = mask if isinstance(mask, CourtView) else CourtView(mask)
    mask = view.mask
    size = (mask.shape[1], mask.shape[0])
    for cap in caps:
        court = _anchor_points(H, size)
        if court is None:
            return H
        target = _Target(mask, cap)
        x0 = homography.apply(H, court).ravel()
        uv0 = homography.apply(H, _MODEL)
        use = _Target(mask, cap, view.visible)._inside(uv0[:, 0], uv0[:, 1])[0]
        if use.sum() < 20:
            return H
        model = _MODEL[use]

        def residuals(x):
            try:
                Hx = _fit(court, x.reshape(4, 2))
            except np.linalg.LinAlgError:
                return np.full(len(model), cap)
            uv = homography.apply(Hx, model)
            d, _ = target.smooth(uv[:, 0], uv[:, 1])
            if anchors is None:
                return d
            # Each corner weighs as much as a tenth of the lines; a few pixels'
            # slack (players hide corners) costs little.
            off = (homography.apply(Hx, anchors[0]) - anchors[1]).ravel()
            return np.r_[d, off * np.sqrt(0.1 * len(model) / len(off)) / 4]

        try:
            res = optimize.least_squares(residuals, x0, loss="soft_l1", f_scale=cap / 3, max_nfev=max_nfev, diff_step=1e-3)
            H = _fit(court, res.x.reshape(4, 2))
        except (ValueError, np.linalg.LinAlgError):
            return H
    return H


# ------------------------------------------------------------------- search
# Where broadcast cameras sit: low and close (smaller arenas, the synthetic
# renders) and high and far (an NBA arena's main camera, often 100+ ft back
# and 40-50 ft up). The optimiser moves the camera from there.
_POSITIONS = ((0.0, 60.0, 30.0), (0.0, 130.0, 50.0))


def _camera(params, size) -> np.ndarray:
    pan, tilt, logf, cx, cy, cz, du, dv = params
    return cameras([pan], [tilt], [np.exp(logf)], (cx, cy, cz), size, (du, dv))[0]


def _smooth_score(H: np.ndarray, target: _Target, sigma: float, floor_pts=None) -> float:
    uv = homography.apply(H, _MODEL_COARSE)
    wv = np.c_[_MODEL_COARSE, np.ones(len(_MODEL_COARSE))] @ H[2]
    if not np.isfinite(uv).all():
        return 0.0
    d, inside = target.smooth(uv[:, 0], uv[:, 1])
    inside &= wv > 0
    n_in = inside.sum()
    good = (np.exp(-0.5 * (d / sigma) ** 2) * inside).sum()
    score = float(good / (n_in + 40.0) * min(1.0, n_in / 40.0))
    if floor_pts is not None:
        score *= float(_on_court(H[None], floor_pts)[0])
    return score


def optimise_camera(params, target: _Target, size, sigmas=(10.0, 5.0, 2.5), maxfev: int = 400, step=None,
                    floor_pts=None, free=None):
    """Continuous pan / tilt / zoom / position / image-centre search.

    `free` lists the parameters to optimise (all eight by default); the rest
    keep their values, e.g. pan, tilt and zoom only for a known camera position.
    """
    full = np.asarray(params, float).copy()
    w = size[0]
    free = np.arange(8) if free is None else np.asarray(free)
    step = np.array([2.0, 1.5, 0.12, 6.0, 8.0, 6.0, w / 30, w / 30]) if step is None else step
    n = len(free)

    def expand(q):
        p = full.copy()
        p[free] = q
        return p

    x = full[free]
    for sigma in sigmas:
        def cost(q):
            p = expand(q)
            if not (2 < p[1] < 70 and 15 < p[4] < 260 and 5 < p[5] < 130 and abs(p[3]) < 40
                    and abs(p[6]) < w / 4 and abs(p[7]) < w / 4):
                return 1.0
            return -_smooth_score(_camera(p, size), target, sigma, floor_pts)
        simplex = np.vstack([x] + [x + np.eye(n)[i] * step[free][i] for i in range(n)])
        res = optimize.minimize(cost, x, method="Nelder-Mead",
                                options={"initial_simplex": simplex, "maxfev": maxfev, "xatol": 0.05, "fatol": 1e-4})
        x = res.x
        step = step * 0.5
    return expand(x), -res.fun, step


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


def _on_court(Hs: np.ndarray, floor_pts: np.ndarray, margin: float = 9.0) -> np.ndarray:
    """Share of the visible floor that maps onto the court or its apron, per H.

    A fit that puts floor where there is no court (beyond the baselines, or
    the far side of the arena) is wrong, however well its lines match.
    """
    from ..tracking import HALF_L, HALF_W

    Hs = np.asarray(Hs, np.float64)
    out = np.zeros(len(Hs))
    det = np.linalg.det(Hs)
    good = np.isfinite(det) & (np.abs(det) > 1e-12)
    if not good.any():
        return out
    Hinv = np.linalg.inv(Hs[good]).astype(np.float32)
    pts = np.c_[floor_pts, np.ones(len(floor_pts))].astype(np.float32)
    for s in range(0, len(Hinv), 2000):
        q = np.einsum("nij,pj->npi", Hinv[s : s + 2000], pts)
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]
        ok = (np.abs(x) <= HALF_L + margin) & (np.abs(y) <= HALF_W + margin)
        idx = np.nonzero(good)[0][s : s + 2000]
        out[idx] = ok.mean(1)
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


def search(mask, top: int = 6, thorough: bool = False, camera=None) -> list:
    """Best camera hypotheses for a mask (or CourtView) with no prior: a coarse
    grid, then continuous optimisation of the most promising distinct grid points.

    `camera` is a known camera position (court feet, z up): only pan, tilt and
    zoom are then searched, which leaves far fewer wrong views to fall into.
    """
    view = mask if isinstance(mask, CourtView) else CourtView(mask)
    mask = view.mask
    h, w = mask.shape
    size = (w, h)
    target = _Target(mask, 40.0, view.visible)
    sigma = 12.0 * w / 640
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    pick = np.random.default_rng(0).choice(len(xs), min(400, len(xs)), replace=False)
    samples = np.c_[xs[pick], ys[pick]].astype(float)
    grid = []
    for position in (_POSITIONS if camera is None else (tuple(float(c) for c in camera),)):
        P, T, F = _grid(position, size)
        Hs = cameras(P, T, F, position, size)
        sc = np.concatenate([_search_scores(Hs[i : i + 2500], target, sigma) for i in range(0, len(Hs), 2500)])
        if view.floor_pts is not None:
            sc = sc * _on_court(Hs, view.floor_pts[::4])
        idx = np.argsort(sc)[::-1][:400]
        # Rerank by precision and recall together: a view that touches many
        # detected lines but explains few of them loses.
        prec = sc[idx] / max(sc[idx].max(), 1e-9)
        rec = _recall(Hs[idx], samples, 2.2 * sigma)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
        if view.floor_pts is not None:
            f1 = f1 * _on_court(Hs[idx], view.floor_pts)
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
    smooth_target = _Target(mask, 30.0, view.visible)
    fp = view.floor_pts
    # A short first pass for every seed, then the full passes for the best three.
    free = None if camera is None else [0, 1, 2]
    first = [optimise_camera(p, smooth_target, size, sigmas=(10.0,), maxfev=180, floor_pts=fp, free=free)
             for _, _, p in seeds]
    first.sort(key=lambda r: -r[1])
    out = []
    for q, _, step in first if thorough else first[:3]:
        q, score, _ = optimise_camera(q, smooth_target, size, sigmas=(5.0, 2.5), maxfev=300, step=step,
                                      floor_pts=fp, free=free)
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


# Acceptance thresholds. On real broadcast footage (a floor was found) fits are
# scored over the visible floor only and pay for floor that maps off the court;
# on 40 hand-checked frames from NBA broadcasts every wrong fit scored 0.36 or
# less. Pictures with no recognisable floor keep the stricter plain score.
MIN_SCORE_FLOOR = 0.38

# An NBA arena's main broadcast camera: on the centre line, about 110 ft back
# from the near sideline and 40 ft up (median of the hand-labelled stills in
# tests/data/calib_gt, give or take 20 ft, which the search tolerates).
BROADCAST_CAMERA = (0.0, 135.0, 40.0)
_SEARCH_ORDER = (BROADCAST_CAMERA, None)
MIN_SCORE_PLAIN = 0.45


def auto_calibrate(image: np.ndarray, boxes=None, prior: np.ndarray | None = None,
                   min_score: float | None = None, thorough: bool | None = None,
                   camera=None) -> AutoFit | None:
    """Court -> image homography for a frame, or None when no court view is found.

    `boxes` are person boxes (x1, y1, x2, y2) to ignore; `prior` is a
    court->image homography for this frame's pixels (e.g. the previous frame's)
    that is tried first; `camera` is the camera's position in court feet when
    it is known (see `camera_position`), so that only where it points and its
    zoom are searched. Coordinates in the result are in the image's pixels.
    """
    h, w = image.shape[:2]
    scale = WORK_W / w if w > WORK_W else 1.0
    small = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) if scale != 1 else image
    S = np.diag([scale, scale, 1.0])
    sboxes = None if boxes is None or not len(boxes) else np.asarray(boxes, float).reshape(-1, 4) * scale
    view = court_view(small, sboxes)
    mask = view.mask
    if (mask > 0).sum() < 0.0015 * mask.size:
        return None  # too few line pixels: close-up, crowd or graphics
    if view.visible is not None and view.visible.mean() < 0.08:
        return None  # hardly any floor in view
    if min_score is None:
        min_score = MIN_SCORE_PLAIN if view.visible is None else MIN_SCORE_FLOOR
    size = (mask.shape[1], mask.shape[0])

    def best_of(candidates, anchors=None):
        anchors = anchors or [None] * len(candidates)
        coarse = [(evaluate(H, view), a) for H, a in zip(candidates, anchors) if _plausible(H, size)]
        coarse.sort(key=lambda fa: -fa[0].score)
        best = None
        for fit, a in coarse[:3]:
            H = polish(fit.H, view, anchors=a)
            if _plausible(H, size):
                polished = evaluate(H, view)
                if polished.score >= fit.score:  # polishing can wander off onto clutter
                    fit = polished
            if best is None or fit.score > best.score:
                best = fit
        return best

    best = None
    if prior is not None:
        best = best_of([S @ prior])
    if (best is None or not best.ok(min_score)) and view.quads:
        lanes = lane_hypotheses(view, size)
        found = best_of([H for H, _ in lanes], [a for _, a in lanes])
        if found is not None and (best is None or found.score > best.score):
            best = found
    # Where to look for the camera: the known position, else on a real floor a
    # standard main-camera position first (three free parameters leave far fewer
    # wrong views than eight), then anywhere.
    if camera is not None:
        positions = [camera]
    elif view.visible is not None:
        positions = list(_SEARCH_ORDER)
    else:
        positions = [None]
    if thorough is None:
        thorough = view.visible is None
    for deep in (False, True) if thorough else (False,):
        # thorough: every seed optimised, a few seconds more. Off by default on
        # real floors (live use); whole-video calibration turns it on.
        for position in positions:
            if best is not None and best.ok(min_score):
                break
            found = best_of([H for _, H in search(view, thorough=deep, camera=position)])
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


def auto_keyframe(image: np.ndarray, frame: int, boxes=None, prior: np.ndarray | None = None,
                  thorough: bool = True):
    """A calibration keyframe found automatically, or None.

    Keyframes are found offline, so this spends the extra seconds on the
    thorough search by default (live overlays call auto_calibrate directly).
    """
    from .calibration import Keyframe

    fit = auto_calibrate(image, boxes, prior, thorough=thorough)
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
    prior = None
    for i, n in enumerate(picks):
        if progress:
            progress(i / len(picks), f"Finding the court: frame {i + 1} of {len(picks)}")
        try:
            image = read_frame(path, n)
        except Exception:  # noqa: BLE001 - an unreadable frame is just skipped
            continue
        # The previous sample's camera is tried first: it is cheap, and it is
        # still only accepted if it scores well on this frame.
        kf = auto_keyframe(image, n, prior=prior)
        prior = None if kf is None else kf.homography
        if kf is not None:
            found.append(kf)
    if progress:
        progress(1.0, f"Court found in {len(found)} of {len(picks)} sampled frames")
    return found, len(picks)


# ------------------------------------------------------- camera position
def _aim(H: np.ndarray, C: np.ndarray, size) -> np.ndarray:
    """(pan, tilt, log focal) for a camera at C that roughly matches the view H."""
    w, h = size
    X = homography.apply(np.linalg.inv(H), [[w / 2, h / 2], [w / 2 + 100, h / 2]])
    d = np.r_[X[0], 0.0] - C
    pan = np.degrees(np.arctan2(d[0], -d[1]))
    tilt = np.degrees(np.arctan2(-d[2], np.hypot(d[0], d[1])))
    # 100 px across the centre spans this many feet: focal from the distance.
    f = 100.0 * np.linalg.norm(d) / max(np.linalg.norm(X[1] - X[0]), 1e-6)
    return np.array([pan, tilt, np.log(np.clip(f, 0.2 * w, 12 * w))])


def camera_position(fits, size, start=(0.0, 130.0, 45.0)):
    """Where the camera stands (court feet, z up), from several fitted views.

    One frame cannot tell a far camera zoomed in from a nearer one zoomed out,
    but views at different pans and zooms from the same camera can: the
    position that explains all of them (each with its own pan, tilt and zoom)
    is found by least squares. Returns (position, rms error in pixels per
    fit), or None with fewer than two usable fits.
    """
    w, h = size
    us, vs = np.meshgrid(np.linspace(0.1, 0.9, 7) * w, np.linspace(0.45, 0.95, 5) * h)
    grid = np.c_[us.ravel(), vs.ravel()]
    views = []
    for H in fits:
        H = np.asarray(H, float)
        if not _plausible(H, size):
            continue
        court = homography.apply(np.linalg.inv(H), grid)
        ok = np.isfinite(court).all(1) & (np.abs(court[:, 0]) < 60) & (np.abs(court[:, 1]) < 40)
        if ok.sum() >= 8:
            views.append((H, court[ok], grid[ok]))
    if len(views) < 2:
        return None
    C0 = np.asarray(start, float)
    x0 = np.r_[C0, np.concatenate([_aim(H, C0, size) for H, _, _ in views])]

    def residuals(x):
        C = x[:3]
        out = []
        for i, (_, court, img) in enumerate(views):
            pan, tilt, logf = x[3 + 3 * i: 6 + 3 * i]
            G = cameras([pan], [tilt], [np.exp(logf)], C, size)[0]
            out.append((homography.apply(G, court) - img).ravel())
        r = np.concatenate(out)
        return np.where(np.isfinite(r), r, 1e4)

    lo = np.r_[[-40.0, 20.0, 8.0], np.tile([-180.0, 1.0, np.log(0.2 * w)], len(views))]
    hi = np.r_[[40.0, 260.0, 120.0], np.tile([180.0, 80.0, np.log(15 * w)], len(views))]
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
    try:
        res = optimize.least_squares(residuals, x0, bounds=(lo, hi), loss="soft_l1", f_scale=5.0, max_nfev=400)
    except (ValueError, np.linalg.LinAlgError):
        return None
    r = res.fun.reshape(-1, 2)
    rms, k = [], 0
    for _, court, _ in views:
        rms.append(float(np.sqrt((r[k: k + len(court)] ** 2).sum(1).mean())))
        k += len(court)
    return tuple(round(float(c), 1) for c in res.x[:3]), rms
