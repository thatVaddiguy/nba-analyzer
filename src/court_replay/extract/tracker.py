"""Court-space multi-object tracker: constant velocity + Hungarian matching."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


@dataclass
class _Track:
    tid: int
    pos: np.ndarray
    vel: np.ndarray
    last: int
    hits: int = 1


def track_people(dets: pd.DataFrame, fps: float, gate_ft: float = 5.0, max_age_s: float = 1.2,
                 breaks: set[int] | None = None) -> pd.DataFrame:
    """Assign track ids to per-frame court detections.

    dets needs frame, cx, cy (court feet) plus any extra columns, which are
    carried through.  `breaks` are frame indices where all tracks are reset.
    """
    breaks = breaks or set()
    max_age = max(1, int(round(max_age_s * fps)))
    tracks: list[_Track] = []
    next_id = 1
    ids = np.full(len(dets), -1, dtype=np.int64)
    dets = dets.reset_index(drop=True)
    for f, group in dets.groupby("frame", sort=True):
        f = int(f)
        if f in breaks:
            tracks = []
        tracks = [t for t in tracks if f - t.last <= max_age]
        pts = group[["cx", "cy"]].to_numpy(float)
        if tracks and len(pts):
            pred = np.array([t.pos + t.vel * (f - t.last) for t in tracks])
            cost = np.hypot(pred[:, None, 0] - pts[None, :, 0], pred[:, None, 1] - pts[None, :, 1])
            gates = np.array([gate_ft + 1.0 * (f - t.last - 1) for t in tracks])[:, None]
            big = 1e6
            cost = np.where(cost <= gates, cost, big)
            r, c = linear_sum_assignment(cost)
            pairs = [(i, j) for i, j in zip(r, c) if cost[i, j] < big]
        else:
            pairs = []
        used = set()
        for i, j in pairs:
            t = tracks[i]
            dt = max(1, f - t.last)
            new_vel = (pts[j] - t.pos) / dt
            t.vel = 0.6 * t.vel + 0.4 * new_vel
            t.pos, t.last, t.hits = pts[j], f, t.hits + 1
            ids[group.index[j]] = t.tid
            used.add(j)
        for j in range(len(pts)):
            if j not in used:
                t = _Track(next_id, pts[j], np.zeros(2), f)
                next_id += 1
                tracks.append(t)
                ids[group.index[j]] = t.tid
    out = dets.copy()
    out["track_id"] = ids
    return out


def clean_tracks(tracked: pd.DataFrame, fps: float, min_seconds: float = 0.6, fill_gap_s: float = 1.0) -> pd.DataFrame:
    """Drop short tracks; fill short gaps with unobserved linear positions."""
    keep = tracked.groupby("track_id").frame.transform("count") >= max(3, min_seconds * fps)
    tracked = tracked.loc[keep].copy()
    tracked["observed"] = True
    rows = [tracked]
    max_gap = int(round(fill_gap_s * fps))
    for tid, g in tracked.groupby("track_id"):
        g = g.sort_values("frame")
        fr = g.frame.to_numpy()
        for a, b, (xa, ya), (xb, yb) in zip(fr[:-1], fr[1:], g[["cx", "cy"]].to_numpy()[:-1], g[["cx", "cy"]].to_numpy()[1:]):
            if 1 < b - a <= max_gap:
                missing = np.arange(a + 1, b)
                w = (missing - a) / (b - a)
                rows.append(pd.DataFrame({
                    "frame": missing, "track_id": tid,
                    "cx": xa + (xb - xa) * w, "cy": ya + (yb - ya) * w, "observed": False,
                }))
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values(["frame", "track_id"]).reset_index(drop=True)


class OnlineTracker:
    """Frame-by-frame version of `track_people` for live sessions."""

    def __init__(self, gate_ft: float = 5.0, max_age_s: float = 1.2):
        self.gate_ft, self.max_age_s = gate_ft, max_age_s
        self.tracks: list[_Track] = []
        self.next_id = 1

    def reset(self) -> None:
        self.tracks = []

    def update(self, t: float, pts: np.ndarray) -> np.ndarray:
        """t in seconds, pts (n, 2) court feet -> track ids (n,)."""
        self.tracks = [tr for tr in self.tracks if t - tr.last <= self.max_age_s]
        ids = np.full(len(pts), -1, dtype=np.int64)
        pairs = []
        if self.tracks and len(pts):
            pred = np.array([tr.pos + tr.vel * (t - tr.last) for tr in self.tracks])
            cost = np.hypot(pred[:, None, 0] - pts[None, :, 0], pred[:, None, 1] - pts[None, :, 1])
            gates = np.array([self.gate_ft + 6.0 * (t - tr.last) for tr in self.tracks])[:, None]
            cost = np.where(cost <= gates, cost, 1e6)
            r, c = linear_sum_assignment(cost)
            pairs = [(i, j) for i, j in zip(r, c) if cost[i, j] < 1e6]
        used = set()
        for i, j in pairs:
            tr = self.tracks[i]
            dt = max(1e-3, t - tr.last)
            tr.vel = 0.6 * tr.vel + 0.4 * (pts[j] - tr.pos) / dt
            tr.pos, tr.last, tr.hits = pts[j], t, tr.hits + 1
            ids[j] = tr.tid
            used.add(j)
        for j in range(len(pts)):
            if j not in used:
                tr = _Track(self.next_id, pts[j], np.zeros(2), t)
                self.next_id += 1
                self.tracks.append(tr)
                ids[j] = tr.tid
        return ids
