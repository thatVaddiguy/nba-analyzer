"""Broadcast clip -> tracking clip.

1. Read frames in the window (every `stride`), estimate camera motion and
   run the detector.
2. Chain calibration keyframes through the camera motion to get an
   image->court homography (and rim pixels) for every processed frame.
3. Project each person's feet onto the court, track in court space, and
   split tracks into home / away / referee by shirt colour.
4. Place the ball: in a player's hands (inside his box), at the rim (near
   the clicked rim pixel, with height from the image), or interpolated
   in flight as unobserved.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..tracking import (
    DEFAULT_TEAM_COLOURS,
    FRAME_COLUMNS,
    HALF_L,
    HALF_W,
    RIM_X,
    Clip,
    MatchMeta,
    PlayerMeta,
    TeamMeta,
)
from . import homography
from .calibration import Calibration
from .camera import MotionEstimator, chain_homographies
from .detect import Detector, RFDetrDetector
from .teams import assign_teams, torso_colour
from .tracker import clean_tracks, track_people
from .video import iter_frames, probe

COURT_MARGIN_FT = 3.0
BALL_ID = 0


@dataclass
class ExtractOptions:
    start: float = 0.0
    end: float | None = None
    stride: int = 1
    home_name: str = "Home"
    away_name: str = "Away"
    detector_size: str = "nano"
    home_attacks: str | None = None
    auto_calibrate: bool = False  # find the court automatically (no clicks needed)
    reanchor_s: float = 8.0  # with auto_calibrate: re-check the fit this often


AUTO_MIN_GAP_S = 1.0  # manual keyframes this close override automatic ones


def _noop(fraction: float, message: str) -> None:  # pragma: no cover
    pass


def extract(
    video: Path,
    cal: Calibration | None,
    out: Path,
    opts: ExtractOptions | None = None,
    progress: Callable[[float, str], None] = _noop,
    detector: Detector | None = None,
    shots=None,
) -> Clip:
    """Turn a video window into a clip.

    With `shots` (an extract.shots.ShotList), frames in close-ups, replays and
    crowd shots are kept in the clip (so it stays in step with the video) but
    get no detections or court mapping, and every shot start is a camera cut.
    """
    opts = opts or ExtractOptions()
    info = probe(video)
    vfps = info["fps"]
    stride = max(1, int(opts.stride))
    a = max(0, int(round(opts.start * vfps)))
    b = info["n_frames"] if opts.end in (None, "") else min(info["n_frames"], int(round(float(opts.end) * vfps)))
    if b <= a:
        raise ValueError("empty time window")
    auto = opts.auto_calibrate or cal is None
    if cal is None:
        cal = Calibration(vfps, [])
    if not auto and not cal.usable():
        problems = "; ".join(f"frame {k.frame}: {k.problem}" for k in cal.keyframes)
        raise ValueError(f"no usable calibration keyframe ({problems})")
    fps = vfps / stride
    reanchor = max(1, int(round(opts.reanchor_s * vfps / stride)))
    auto_kfs: list = []
    state = {"last": -10**9, "G": None}  # last auto index; running court->image estimate
    detector = detector or RFDetrDetector(size=opts.detector_size)

    # ---- pass 1: motion + detections + shirt colours -------------------------
    progress(0.01, "Reading video")
    motions: list[np.ndarray | None] = []
    source_frames: list[int] = []
    det_tables, colour_rows = [], []
    motion = MotionEstimator()
    batch: list[tuple[int, np.ndarray]] = []
    total = max(1, (b - a + stride - 1) // stride)

    def run_batch():
        dets = detector.detect(batch)
        images = dict(batch)
        for (src, image) in batch:
            idx = source_frames.index(src)
            mine = dets.loc[dets.frame == src]
            people = mine.loc[mine.cls == "person", ["x1", "y1", "x2", "y2"]].to_numpy()
            for row in mine.itertuples():
                if row.cls == "person":
                    col = torso_colour(images[src], (row.x1, row.y1, row.x2, row.y2))
                    if col:
                        colour_rows.append((idx, row.x1, row.y1, row.x2, row.y2, *col))
            mine = mine.assign(frame=idx)
            det_tables.append(mine)
            if src in starts and idx > 0:
                motion.prev = None  # a cut: don't chain the camera across it
                motion.step(image, people)
                motions[idx] = None
            else:
                motions[idx] = motion.step(image, people)
            if auto:
                _auto_anchor(idx, src, image, people)
        batch.clear()

    def _auto_anchor(idx, src, image, people):
        """Calibrate from the picture at the start, after a cut, and every `reanchor`."""
        from .autocal import auto_keyframe

        m = motions[idx]
        if state["G"] is not None and m is not None:
            state["G"] = m @ state["G"]
        else:
            state["G"] = None
        cut = idx == 0 or m is None
        if not cut and idx - state["last"] < reanchor:
            return
        state["last"] = idx  # also after a failure: don't retry every frame
        kf = auto_keyframe(image, src, people, prior=None if cut else state["G"])
        if kf is not None:
            auto_kfs.append(kf)
            state["G"] = kf.homography

    def skipped(src: int) -> bool:
        shot = shots.at(src) if shots is not None else None
        return shot is not None and shot.kind != "wide"

    # Shot starts as they fall on the strided frames.
    starts = set()
    if shots is not None:
        for shot in shots.shots:
            first = max(shot.start, a)
            first = a + -(-(first - a) // stride) * stride
            if first < shot.end:
                starts.add(first)
    skipped_frames = 0
    for src, image in iter_frames(video, a, b, stride):
        source_frames.append(src)
        motions.append(None)
        if skipped(src):
            skipped_frames += 1
            continue
        batch.append((src, image))
        if len(batch) >= 8:
            run_batch()
            progress(0.05 + 0.75 * len(source_frames) / total, f"Detecting players: frame {len(source_frames)}/{total}")
    if batch:
        run_batch()
    n = len(source_frames)
    if n == 0:
        raise ValueError("no frames decoded in the window")
    dets = pd.concat(det_tables, ignore_index=True) if det_tables else pd.DataFrame(
        columns=["frame", "x1", "y1", "x2", "y2", "confidence", "cls"])

    # ---- homographies -------------------------------------------------------
    progress(0.82, "Mapping image to court")
    anchors, rim_px = {}, {}
    src_index = np.array(source_frames)
    if auto_kfs:
        cal = cal.merged_with(auto_kfs, min_gap=int(round(AUTO_MIN_GAP_S * vfps)))
    for kf in sorted(cal.usable(), key=lambda k: k.source != "auto"):  # manual last: it wins
        i = int(np.argmin(np.abs(src_index - kf.frame)))
        if abs(src_index[i] - kf.frame) <= stride:
            anchors[i] = kf.H
            rim_px[i] = kf.rims()
    if not anchors:
        if auto:
            raise ValueError("could not find the court automatically in this window: calibrate a frame by hand")
        raise ValueError("no calibration keyframe lies inside the extraction window")
    H, rims = chain_homographies(n, motions, anchors, rim_px)
    mapped = np.array([h is not None for h in H])

    # ---- people -> court -> tracks -------------------------------------------
    progress(0.86, "Tracking players")
    people = dets.loc[dets.cls == "person"].copy()
    cx = np.full(len(people), np.nan)
    cy = np.full(len(people), np.nan)
    for i, g in people.groupby("frame"):
        if H[int(i)] is None:
            continue
        feet = np.c_[(g.x1 + g.x2) / 2, g.y2]
        xy = homography.apply(H[int(i)], feet)
        cx[people.index.get_indexer(g.index)] = xy[:, 0]
        cy[people.index.get_indexer(g.index)] = xy[:, 1]
    people["cx"], people["cy"] = cx, cy
    on_court = (people.cx.abs() <= HALF_L + COURT_MARGIN_FT) & (people.cy.abs() <= HALF_W + COURT_MARGIN_FT)
    people = people.loc[on_court].reset_index(drop=True)
    breaks = {i for i in range(1, n) if not mapped[i] or not mapped[i - 1] or motions[i] is None}
    tracked = track_people(people, fps, breaks=breaks)
    clean = clean_tracks(tracked[["frame", "track_id", "cx", "cy"]], fps)
    boxes = tracked.loc[tracked.track_id.isin(clean.track_id.unique()), ["frame", "track_id", "x1", "y1", "x2", "y2"]]

    # ---- teams --------------------------------------------------------------
    progress(0.9, "Splitting teams by shirt colour")
    col = pd.DataFrame(colour_rows, columns=["frame", "x1", "y1", "x2", "y2", "L", "a", "b", "Lstd"])
    col = col.merge(tracked[["frame", "x1", "y1", "x2", "y2", "track_id"]], on=["frame", "x1", "y1", "x2", "y2"])
    roles, team_colours = assign_teams(col) if len(col) else ({}, {})
    clean["role"] = clean.track_id.map(roles).fillna("unknown")

    # ---- ball ---------------------------------------------------------------
    progress(0.94, "Placing the ball")
    ball_rows = _place_ball(dets, boxes, clean, H, rims, n)

    rows = pd.DataFrame({
        "frame": clean.frame.astype(int),
        "t": clean.frame / fps,
        "track_id": clean.track_id.astype(int),
        "role": clean.role,
        "x": clean.cx, "y": clean.cy, "z": np.nan,
        "observed": clean.observed.astype(bool),
        "confidence": np.where(clean.observed, 1.0, 0.0),
    })
    if ball_rows:
        rows = pd.concat([rows, pd.DataFrame(ball_rows, columns=FRAME_COLUMNS).assign(t=lambda d: d.frame / fps)], ignore_index=True)
    rows = rows.loc[rows.frame.map(lambda f: mapped[int(f)])]
    rows = rows.loc[np.isfinite(rows.x) & np.isfinite(rows.y)]

    clock = pd.DataFrame({
        "frame": np.arange(n), "period": 1,
        "game_clock": np.nan, "shot_clock": np.nan,
        "cut": [i == 0 or i in breaks for i in range(n)],
    })
    players = [PlayerMeta(int(t), r, "", "", "") for t, r in roles.items() if t in set(clean.track_id)]
    out = Path(out)
    meta = MatchMeta(
        fps=fps,
        home=TeamMeta(opts.home_name, team_colours.get("home", DEFAULT_TEAM_COLOURS["home"])),
        away=TeamMeta(opts.away_name, team_colours.get("away", DEFAULT_TEAM_COLOURS["away"])),
        source=f"Extracted from {Path(video).name}" + (
            f" ({skipped_frames} frames of close-ups and replays left out)" if skipped_frames else ""),
        n_frames=n,
        title=f"{opts.home_name} vs {opts.away_name} (footage)",
        players=players,
        source_video="source" + Path(video).suffix.lower(),
        video_start_s=a / vfps,
        home_attacks=opts.home_attacks,
    )
    clip = Clip(meta, rows, clock)
    progress(0.97, "Saving")
    clip.save(out)
    target = out / meta.source_video
    if not target.exists():
        try:
            target.hardlink_to(video)
        except OSError:
            shutil.copy2(video, target)
    boxes.to_parquet(out / "boxes.parquet", index=False)
    if stride != 1:
        (out / "stride.txt").write_text(str(stride))
    progress(1.0, "Done")
    return clip


def _place_ball(dets, boxes, people, H, rims, n) -> list[tuple]:
    balls = dets.loc[dets.cls == "ball"].sort_values("confidence", ascending=False).drop_duplicates("frame")
    balls = balls.set_index("frame")
    pos = people.loc[people.observed].set_index(["frame", "track_id"])[["cx", "cy"]]
    by_frame = {int(f): g for f, g in boxes.groupby("frame")}
    known: dict[int, tuple[float, float, float, bool]] = {}
    for f in range(n):
        if H[f] is None or f not in balls.index:
            continue
        r = balls.loc[f]
        u, v = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
        placed = _near_rim(u, v, H[f], rims[f])
        if placed is None:
            g = by_frame.get(f)
            if g is not None:
                pad_w = 0.15 * (g.x2 - g.x1)
                inside = (u >= g.x1 - pad_w) & (u <= g.x2 + pad_w) & (v >= g.y1) & (v <= g.y2)
                if inside.any():
                    hit = g.loc[inside]
                    # Prefer the box whose centre is closest to the ball.
                    k = int(np.argmin(np.hypot((hit.x1 + hit.x2) / 2 - u, (hit.y1 + hit.y2) / 2 - v)))
                    row = hit.iloc[k]
                    key = (f, int(row.track_id))
                    if key in pos.index:
                        px, py = pos.loc[key]
                        z = float(np.clip((row.y2 - v) / max(1.0, row.y2 - row.y1) * 6.5, 0, 8))
                        placed = (float(px), float(py), z)
        if placed is not None:
            known[f] = (*placed, True)
    rows = []
    frames = sorted(known)
    for f0, f1 in zip(frames[:-1], frames[1:]):
        x0, y0, _, _ = known[f0]
        x1, y1, _, _ = known[f1]
        if 1 < f1 - f0 <= 75:
            for f in range(f0 + 1, f1):
                w = (f - f0) / (f1 - f0)
                rows.append((f, 0.0, BALL_ID, "ball", x0 + (x1 - x0) * w, y0 + (y1 - y0) * w, np.nan, False, 0.0))
    for f, (x, y, z, _) in known.items():
        rows.append((f, 0.0, BALL_ID, "ball", x, y, z, True, 1.0))
    return rows


def _near_rim(u, v, H, rims) -> tuple[float, float, float] | None:
    """Ball close to a clicked rim pixel -> rim-relative position and height."""
    for name, (ur, vr) in rims.items():
        side = -1 if name.startswith("left") else 1
        rim_xy = np.array([[side * RIM_X, 0.0]])
        try:
            Hinv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None
        floor = homography.apply(Hinv, rim_xy)[0]
        px_per_ft_v = (floor[1] - vr) / 10.0
        one_ft = homography.apply(Hinv, rim_xy + [[1.0, 0.0]])[0]
        px_per_ft_u = one_ft[0] - floor[0]
        if px_per_ft_v <= 0 or abs(px_per_ft_u) < 1e-6:
            continue
        dx = (u - ur) / px_per_ft_u
        dz = (vr - v) / px_per_ft_v
        if abs(dx) <= 2.5 and -5 <= dz <= 6:
            return float(side * RIM_X + dx), 0.0, float(10.0 + dz)
    return None
