"""Jersey colours -> home / away / referee per track."""

from __future__ import annotations

import numpy as np
import pandas as pd


def torso_colour(image: np.ndarray, box) -> tuple[float, float, float, float] | None:
    """Median CIELAB of the shirt area plus lightness spread (stripes)."""
    import cv2

    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    a, b = int(max(0, x1 + 0.25 * bw)), int(min(w, x2 - 0.25 * bw))
    c, d = int(max(0, y1 + 0.18 * bh)), int(min(h, y1 + 0.5 * bh))
    crop = image[c:d, a:b]
    if crop.size < 12:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    lab[:, 0] *= 100 / 255
    lab[:, 1:] -= 128
    med = np.median(lab, axis=0)
    return float(med[0]), float(med[1]), float(med[2]), float(lab[:, 0].std())


def _kmeans2(x: np.ndarray, iters: int = 30) -> np.ndarray:
    c0 = x[np.argmax(np.linalg.norm(x - x.mean(axis=0), axis=1))]
    c1 = x[np.argmax(np.linalg.norm(x - c0, axis=1))]
    centres = np.array([c0, c1])
    for _ in range(iters):
        lab = np.argmin(np.linalg.norm(x[:, None] - centres[None], axis=2), axis=1)
        new = np.array([x[lab == k].mean(axis=0) if (lab == k).any() else centres[k] for k in range(2)])
        if np.allclose(new, centres):
            break
        centres = new
    return lab


def lab_to_hex(L: float, a: float, b: float) -> str:
    import cv2

    px = np.uint8([[[np.clip(L * 255 / 100, 0, 255), np.clip(a + 128, 0, 255), np.clip(b + 128, 0, 255)]]])
    bgr = cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0]
    return "#{:02X}{:02X}{:02X}".format(int(bgr[2]), int(bgr[1]), int(bgr[0]))


def assign_teams(colours: pd.DataFrame) -> tuple[dict[int, str], dict[str, str]]:
    """colours: track_id, L, a, b, Lstd (one row per sample).

    Referees: low-chroma shirts with strong lightness variation (stripes).
    The remaining tracks are split in two by colour; the larger cluster
    is "home" (rename or swap in the viewer).
    """
    per = colours.groupby("track_id")[["L", "a", "b", "Lstd"]].median()
    roles: dict[int, str] = {}
    chroma = np.hypot(per.a, per.b)
    # Striped grey shirts: colourless, strongly varying lightness, mid-grey on
    # average (a plain white or black kit is colourless but uniform).
    refs = (chroma < 10) & (per.Lstd > 12) & (per.L > 25) & (per.L < 75)
    for tid in per.index[refs]:
        roles[int(tid)] = "referee"
    rest = per.loc[~refs]
    colours_out = {}
    if len(rest) >= 2:
        lab = _kmeans2(rest[["L", "a", "b"]].to_numpy() * np.array([0.6, 1, 1]))
        if (lab == 0).sum() < (lab == 1).sum():
            lab = 1 - lab
        for tid, k in zip(rest.index, lab):
            roles[int(tid)] = "home" if k == 0 else "away"
        for k, team in ((0, "home"), (1, "away")):
            sel = rest.loc[lab == k]
            if len(sel):
                colours_out[team] = lab_to_hex(*sel[["L", "a", "b"]].median())
    else:
        for tid in rest.index:
            roles[int(tid)] = "home"
    return roles, colours_out
