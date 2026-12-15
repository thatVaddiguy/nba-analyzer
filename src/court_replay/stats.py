"""Basketball measurements derived from tracking only.

Everything here is a heuristic over positions: ownership is "nearest player
within reach of a low, slow ball", shots are "free balls that reach the rim",
and passes/turnovers are ownership changes.  None of it is an official stat.
Distances are feet, speeds ft/s (mph in the box score).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .tracking import RIM_HEIGHT, RIM_X, Clip

FTS_TO_MPH = 3600 / 5280
OWN_RADIUS = 3.0  # ft, ball to player for control
OWN_MAX_Z = 8.0  # ft, ball must be below this to be controlled
OWN_MAX_BALL_SPEED = 30.0  # ft/s, a ball in flight is nobody's
MIN_RUN_S = 0.16  # shorter ownership flickers are ignored
SHOT_RIM_RADIUS = 2.2  # ft, xy distance from rim centre to call a shot
MADE_RADIUS = 1.0  # ft, xy distance when crossing rim height downwards
MAX_PLAYER_SPEED = 32.0  # ft/s, faster steps are tracking glitches
SPEED_WINDOW_S = 0.4
SPRINT_MPH = 15.0


@dataclass
class Dense:
    pos: np.ndarray  # (F, T, 4) x, y, z, flags
    tracks: np.ndarray  # (T,) track ids
    roles: np.ndarray  # (T,) role strings
    continuity: np.ndarray  # (F,)


def dense(clip: Clip) -> Dense:
    pos, tracks = clip.dense()
    table = clip.track_table().set_index("track_id")
    roles = np.array([table.role.get(t, "unknown") for t in tracks], dtype=object)
    return Dense(pos, tracks, roles, clip.continuity())


def is_three(x: float, y: float, side: int) -> bool:
    """Whether a shot from (x, y) at the rim on `side` is a three."""
    ax = side * x
    corner_x = RIM_X - math.sqrt(23.75**2 - 22.0**2)
    if ax >= corner_x:
        return abs(y) > 22.0
    return math.hypot(RIM_X - ax, y) > 23.75


def speeds(d: Dense, fps: float) -> np.ndarray:
    """Centred-window speed (ft/s), NaN where the window is incomplete."""
    F, T = d.pos.shape[:2]
    h = max(1, int(round(SPEED_WINDOW_S * fps / 2)))
    out = np.full((F, T), np.nan, dtype=np.float32)
    if F <= 2 * h:
        return out
    observed = d.pos[..., 3] == 1
    # good[f] is True when frames f-h..f+h are all present, observed and continuous.
    ok = observed.copy()
    cont = d.continuity
    run = np.ones((F, T), dtype=bool)
    for k in range(-h, h + 1):
        shifted = np.zeros_like(ok)
        if k >= 0:
            shifted[: F - k] = ok[k:]
        else:
            shifted[-k:] = ok[: F + k]
        run &= shifted
    breaks = np.zeros(F, dtype=bool)
    for k in range(-h + 1, h + 1):
        shifted = np.ones(F, dtype=bool)
        if k >= 0:
            shifted[: F - k] = cont[k:]
        else:
            shifted[-k:] = cont[: F + k]
        breaks |= ~shifted
    run &= ~breaks[:, None]
    disp = np.full((F, T), np.nan, dtype=np.float32)
    disp[h : F - h] = np.hypot(
        d.pos[2 * h :, :, 0] - d.pos[: F - 2 * h, :, 0],
        d.pos[2 * h :, :, 1] - d.pos[: F - 2 * h, :, 1],
    ) / (2 * h / fps)
    out = np.where(run, disp, np.nan).astype(np.float32)
    people = np.isin(d.roles, ["home", "away", "referee", "unknown"])
    out[:, people] = np.where(out[:, people] > MAX_PLAYER_SPEED, np.nan, out[:, people])
    return out


def step_distances(d: Dense, fps: float) -> np.ndarray:
    """Per-frame step length (ft) from f-1 to f, 0 where not trustworthy."""
    F, T = d.pos.shape[:2]
    out = np.zeros((F, T), dtype=np.float32)
    if F < 2:
        return out
    obs = d.pos[..., 3] == 1
    step = np.hypot(np.diff(d.pos[..., 0], axis=0), np.diff(d.pos[..., 1], axis=0))
    valid = obs[1:] & obs[:-1] & d.continuity[1:, None] & (step * fps <= MAX_PLAYER_SPEED)
    out[1:] = np.where(valid, step, 0)
    return out


def _runs(values: np.ndarray) -> list[tuple[int, int, int]]:
    """(start, end_inclusive, value) runs."""
    if len(values) == 0:
        return []
    change = np.flatnonzero(np.diff(values)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change - 1, len(values) - 1]
    return [(int(s), int(e), int(values[s])) for s, e in zip(starts, ends)]


def ownership(d: Dense, fps: float) -> np.ndarray:
    """Owner column index per frame (-1 = nobody)."""
    F = d.pos.shape[0]
    owner = np.full(F, -1, dtype=np.int32)
    ball_cols = np.flatnonzero(d.roles == "ball")
    players = np.flatnonzero(np.isin(d.roles, ["home", "away"]))
    if len(ball_cols) == 0 or len(players) == 0 or F == 0:
        return owner
    b = d.pos[:, ball_cols[0]]
    ball_ok = b[:, 3] == 1
    bv = np.full(F, np.nan)
    if F > 2:
        bv[1:-1] = np.hypot(b[2:, 0] - b[:-2, 0], b[2:, 1] - b[:-2, 1]) * fps / 2
        bad = ~(d.continuity[2:] & d.continuity[1:-1])
        bv[1:-1][bad] = np.nan
    p = d.pos[:, players]
    dist = np.hypot(p[..., 0] - b[:, None, 0], p[..., 1] - b[:, None, 1])
    dist = np.where(p[..., 3] == 1, dist, np.inf)
    low = np.isnan(b[:, 2]) | (b[:, 2] <= OWN_MAX_Z)
    slow = np.isnan(bv) | (bv <= OWN_MAX_BALL_SPEED)
    best = np.argmin(dist, axis=1)
    best_d = dist[np.arange(F), best]
    ok = ball_ok & low & slow & (best_d <= OWN_RADIUS)
    owner[ok] = players[best[ok]]
    # Hysteresis: a handler keeps the ball while it stays within reach, so a
    # tight defender brushing past does not "own" it for a few frames.
    col_of = {int(c): k for k, c in enumerate(players)}
    prev = -1
    for f in range(F):
        if not d.continuity[f]:
            prev = -1
        if owner[f] >= 0 and prev >= 0 and owner[f] != prev:
            k = col_of[prev]
            if dist[f, k] <= OWN_RADIUS * 1.15 and dist[f, k] - best_d[f] < 1.0:
                owner[f] = prev
        prev = owner[f]
    # Debounce short flickers (ball passing a defender, loose-ball scrums).
    min_run = max(2, int(round(MIN_RUN_S * fps)))
    for s, e, v in _runs(owner):
        if v >= 0 and e - s + 1 < min_run:
            owner[s : e + 1] = -1
    return owner


def _team(role: str) -> str | None:
    return role if role in ("home", "away") else None


def detect_events(d: Dense, owner: np.ndarray, fps: float) -> list[dict]:
    """Passes, shots, rebounds, turnovers, assists from ownership + ball path."""
    events: list[dict] = []
    ball_cols = np.flatnonzero(d.roles == "ball")
    if len(ball_cols) == 0:
        return events
    b = d.pos[:, ball_cols[0]]
    defenders_for = {
        "home": np.flatnonzero(d.roles == "away"),
        "away": np.flatnonzero(d.roles == "home"),
    }
    runs = [r for r in _runs(owner) if r[2] >= 0]
    tid = lambda col: int(d.tracks[col])  # noqa: E731
    last_pass: dict | None = None
    for k, (s, e, col) in enumerate(runs):
        nxt = runs[k + 1] if k + 1 < len(runs) else None
        gap_end = nxt[0] - 1 if nxt else len(owner) - 1
        gap = slice(e + 1, gap_end + 1)
        team = _team(d.roles[col])
        # Ownership interrupted by a cut never makes an event.
        if gap_end >= e + 1 and not d.continuity[e + 1 : gap_end + 1].all():
            last_pass = None
            continue
        shot = None
        if gap_end > e and team:
            bx, by, bz = b[gap, 0], b[gap, 1], b[gap, 2]
            obs = b[gap, 3] == 1
            for side in (-1, 1):
                rd = np.hypot(bx - side * RIM_X, by)
                has_z = ~np.isnan(bz)
                near = obs & (rd <= SHOT_RIM_RADIUS) & (~has_z | ((bz >= 8.5) & (bz <= 14)))
                if not near.any():
                    continue
                arrive = int(np.flatnonzero(near)[0])
                result = None
                if has_z[near].any():
                    result = "missed"
                    za, zb = bz[:-1], bz[1:]
                    cross = (za >= RIM_HEIGHT) & (zb < RIM_HEIGHT) & (rd[:-1] <= MADE_RADIUS + 0.4) & (rd[1:] <= MADE_RADIUS)
                    if cross.any():
                        result = "made"
                x, y = float(d.pos[e, col, 0]), float(d.pos[e, col, 1])
                three = is_three(x, y, side)
                contest = None
                defs = defenders_for[team]
                if len(defs):
                    dd = np.hypot(d.pos[e, defs, 0] - x, d.pos[e, defs, 1] - y)
                    dd = np.where(d.pos[e, defs, 3] == 1, dd, np.inf)
                    j = int(np.argmin(dd))
                    if np.isfinite(dd[j]):
                        contest = {"defender": tid(defs[j]), "distance": round(float(dd[j]), 1)}
                shot = {
                    "type": "shot",
                    "frame": e,
                    "end_frame": e + 1 + arrive,
                    "team": team,
                    "player": tid(col),
                    "x": round(x, 2),
                    "y": round(y, 2),
                    "side": side,
                    "distance": round(math.hypot(x - side * RIM_X, y), 1),
                    "three": three,
                    "result": result,
                    "points": (3 if three else 2) if result == "made" else 0,
                    "contest": contest,
                    "assist": None,
                }
                # Assist: the shooter caught a teammate's pass and scored quickly.
                if result == "made" and last_pass and last_pass["target"] == tid(col) and (e - s) <= 4 * fps:
                    shot["assist"] = last_pass["player"]
                    last_pass["assist"] = True
                events.append(shot)
                break
        if nxt is None:
            break
        ncol = nxt[2]
        nteam = _team(d.roles[ncol])
        if shot:
            if shot["result"] != "made" and nteam:
                events.append({
                    "type": "rebound",
                    "frame": nxt[0],
                    "team": nteam,
                    "player": tid(ncol),
                    "offensive": nteam == team,
                    "x": round(float(d.pos[nxt[0], ncol, 0]), 2),
                    "y": round(float(d.pos[nxt[0], ncol, 1]), 2),
                })
            last_pass = None
            continue
        if ncol == col or not team or not nteam:
            continue
        if nteam == team:
            last_pass = {
                "type": "pass",
                "frame": e,
                "end_frame": nxt[0],
                "team": team,
                "player": tid(col),
                "target": tid(ncol),
                "x": round(float(d.pos[e, col, 0]), 2),
                "y": round(float(d.pos[e, col, 1]), 2),
                "x2": round(float(d.pos[nxt[0], ncol, 0]), 2),
                "y2": round(float(d.pos[nxt[0], ncol, 1]), 2),
                "length": round(float(np.hypot(*(d.pos[nxt[0], ncol, :2] - d.pos[e, col, :2]))), 1),
                "assist": False,
            }
            events.append(last_pass)
        else:
            steal = (nxt[0] - e) <= 2.5 * fps
            events.append({
                "type": "turnover",
                "frame": e,
                "end_frame": nxt[0],
                "team": team,
                "player": tid(col),
                "steal_by": tid(ncol) if steal else None,
                "x": round(float(d.pos[nxt[0], ncol, 0]), 2),
                "y": round(float(d.pos[nxt[0], ncol, 1]), 2),
            })
            last_pass = None
    events.sort(key=lambda ev: ev["frame"])
    return events


def possession_team(d: Dense, owner: np.ndarray) -> np.ndarray:
    """0 unknown, 1 home, 2 away: last owner's team, carried through free balls."""
    out = np.zeros(len(owner), dtype=np.int8)
    current = 0
    for f, col in enumerate(owner):
        if not d.continuity[f]:
            current = 0
        if col >= 0:
            current = 1 if d.roles[col] == "home" else 2 if d.roles[col] == "away" else 0
        out[f] = current
    return out


def _cross(o, a, b) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def _hull_area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return float("nan")
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def half(points):
        h = []
        for p in points:
            while len(h) >= 2 and _cross(h[-2], h[-1], p) <= 0:
                h.pop()
            h.append(p)
        return h

    hull = np.array(half(pts)[:-1] + half(pts[::-1])[:-1])
    if len(hull) < 3:
        return 0.0
    x, y = hull[:, 0], hull[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def spacing(d: Dense, poss: np.ndarray, stride: int = 5) -> dict:
    """Mean convex-hull area (sq ft) of the team with the ball, sampled."""
    out = {}
    for code, team in ((1, "home"), (2, "away")):
        cols = np.flatnonzero(d.roles == team)
        areas = []
        for f in range(0, len(poss), stride):
            if poss[f] != code:
                continue
            obs = d.pos[f, cols, 3] == 1
            if obs.sum() >= 4:
                areas.append(_hull_area(d.pos[f, cols][obs][:, :2].astype(float)))
        out[team] = round(float(np.nanmean(areas)), 0) if areas else None
    return out


def analyse(clip: Clip) -> dict:
    """Everything the viewer needs that is not raw positions."""
    fps = clip.meta.fps
    d = dense(clip)
    spd = speeds(d, fps)
    steps = step_distances(d, fps)
    owner = ownership(d, fps)
    poss = possession_team(d, owner)
    events = detect_events(d, owner, fps)
    info = {p.track_id: p for p in clip.meta.players}

    box = []
    for c, t in enumerate(d.tracks):
        role = d.roles[c]
        if role not in ("home", "away"):
            continue
        t = int(t)
        obs = d.pos[:, c, 3] == 1
        s = spd[:, c]
        valid = s[~np.isnan(s)]
        mine = lambda typ, key="player": [e for e in events if e["type"] == typ and e.get(key) == t]  # noqa: E731
        shots = mine("shot")
        made = [e for e in shots if e["result"] == "made"]
        threes = [e for e in shots if e["three"]]
        owned = owner == c
        touches = sum(1 for r in _runs(owned.astype(np.int8)) if r[2] == 1)
        sprint = valid * FTS_TO_MPH >= SPRINT_MPH
        p = info.get(t)
        box.append({
            "track_id": t,
            "team": role,
            "name": p.name if p else f"#{t}",
            "number": p.number if p else "",
            "position": p.position if p else "",
            "seconds": round(float(obs.sum() / fps), 1),
            "distance_ft": round(float(steps[:, c].sum()), 0),
            "avg_mph": round(float(valid.mean() * FTS_TO_MPH), 1) if len(valid) else None,
            "top_mph": round(float(valid.max() * FTS_TO_MPH), 1) if len(valid) else None,
            "sprint_s": round(float(sprint.sum() / fps), 1),
            "touches": touches,
            "hold_s": round(float(owned.sum() / fps), 1),
            "passes": len(mine("pass")),
            "received": len(mine("pass", "target")),
            "ast": sum(1 for e in events if e["type"] == "shot" and e.get("assist") == t),
            "fga": len(shots),
            "fgm": len(made),
            "tpa": len(threes),
            "tpm": sum(1 for e in made if e["three"]),
            "pts": sum(e["points"] for e in made),
            "oreb": sum(1 for e in mine("rebound") if e["offensive"]),
            "dreb": sum(1 for e in mine("rebound") if not e["offensive"]),
            "stl": sum(1 for e in events if e["type"] == "turnover" and e.get("steal_by") == t),
            "tov": len(mine("turnover")),
        })

    teams = {}
    known = (poss > 0).sum()
    space = spacing(d, poss)
    for code, team in ((1, "home"), (2, "away")):
        ts = [e for e in events if e["type"] == "shot" and e["team"] == team]
        made = [e for e in ts if e["result"] == "made"]
        changes = sum(1 for r in _runs(poss) if r[2] == code)
        teams[team] = {
            "possession_share": round(float((poss == code).sum() / known), 3) if known else None,
            "possessions": changes,
            "points": sum(e["points"] for e in made),
            "fga": len(ts),
            "fgm": len(made),
            "tpa": sum(1 for e in ts if e["three"]),
            "tpm": sum(1 for e in made if e["three"]),
            "passes": sum(1 for e in events if e["type"] == "pass" and e["team"] == team),
            "assists": sum(1 for e in made if e.get("assist") is not None),
            "turnovers": sum(1 for e in events if e["type"] == "turnover" and e["team"] == team),
            "rebounds": sum(1 for e in events if e["type"] == "rebound" and e["team"] == team),
            "spacing_sqft": space[team],
            "distance_ft": round(sum(r["distance_ft"] for r in box if r["team"] == team), 0),
        }
    owner_ids = np.where(owner >= 0, d.tracks[np.maximum(owner, 0)], -1)
    return {
        "events": events,
        "box": box,
        "teams": teams,
        "owner": owner_ids.astype(int).tolist(),
        "possession": poss.astype(int).tolist(),
        "notes": "Derived from tracking only: ownership, shots, passes and rebounds are heuristics, not official stats.",
    }, d, spd


def summary(clip: Clip) -> dict:
    """Whole-clip team and player totals (CLI `stats`)."""
    result, _, _ = analyse(clip)
    return {"teams": result["teams"], "box": result["box"], "events": len(result["events"])}
