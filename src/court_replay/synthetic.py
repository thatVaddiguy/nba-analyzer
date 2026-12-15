"""Deterministic offline demo: a small 5-on-5 possession simulator.

Players steer towards tactical spots with acceleration limits, defenders
mark their man between him and the rim, and a script drives dribbles,
passes, steals, jump shots, layups, rebounds, inbounds and transition.
Nothing here is real data; names and numbers are invented.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .tracking import (
    DEFAULT_TEAM_COLOURS,
    HALF_L,
    RIM_HEIGHT,
    RIM_X,
    Clip,
    MatchMeta,
    PlayerMeta,
    TeamMeta,
)

BALL_ID = 0
HOME_IDS = [1, 2, 3, 4, 5]
AWAY_IDS = [6, 7, 8, 9, 10]
REF_IDS = [11, 12, 13]
POSITIONS = ["PG", "SG", "SF", "PF", "C"]

# Offensive spots in the "attack frame" (rim at +RIM_X); y as on court.
SPOTS = {
    "top": (16.5, 0.0),
    "lwing": (24.0, -17.0),
    "rwing": (24.0, 17.0),
    "lcorner": (44.5, -22.6),
    "rcorner": (44.5, 22.6),
    "lelbow": (28.0, -8.0),
    "relbow": (28.0, 8.0),
    "lpost": (38.5, -7.0),
    "rpost": (38.5, 7.0),
    "lslot": (20.0, -9.0),
    "rslot": (20.0, 9.0),
}
HOME_SPOTS = ["top", "lwing", "rcorner", "relbow", "lpost"]
MAX_SPEED = 21.0  # ft/s, ~14 mph
MAX_ACCEL = 28.0  # ft/s^2


@dataclass
class Truth:
    """Scripted ground truth, used by tests to check the stat detectors."""

    passes: list = field(default_factory=list)  # (release_frame, from, to)
    shots: list = field(default_factory=list)  # (release_frame, shooter, made, points)
    steals: list = field(default_factory=list)  # (frame, from, thief)
    rebounds: list = field(default_factory=list)  # (frame, player, offensive)


def _is_three(ax: float, y: float) -> bool:
    d = np.hypot(RIM_X - ax, y)
    corner_x = RIM_X - np.sqrt(23.75**2 - 22.0**2)
    return bool(abs(y) > 22.0) if ax >= corner_x else bool(d > 23.75)


class _Sim:
    def __init__(self, fps: float, seed: int):
        self.fps, self.dt = fps, 1.0 / fps
        self.rng = np.random.default_rng(seed)
        self.ids = HOME_IDS + AWAY_IDS + REF_IDS
        n = len(self.ids)
        self.pos = np.zeros((n, 2))
        self.vel = np.zeros((n, 2))
        self.target = np.zeros((n, 2))
        self.speed_cap = np.full(n, MAX_SPEED)
        self.phase_offset = self.rng.uniform(0, 2 * np.pi, n)
        self.offense = "home"
        self.spots = {pid: SPOTS[s] for pid, s in zip(HOME_IDS, HOME_SPOTS)}
        self.spots.update({pid: SPOTS[s] for pid, s in zip(AWAY_IDS, HOME_SPOTS)})
        self.owner: int | None = HOME_IDS[0]
        self.ball = np.zeros(3)
        self.phase = "advance"
        self.flight: dict = {}
        self.timer = 0.0
        self.hold = 1.5
        self.passes_this_poss = 0
        self.shot_clock = 24.0
        self.game_clock = 720.0
        self.truth = Truth()
        self.frame = 0
        self.dribble_phase = 0.0
        self.picked_up = False
        self.cut_timer = 2.0
        # Tip-off-ish start: home has it in the backcourt.
        for i, pid in enumerate(self.ids):
            if pid in HOME_IDS:
                self.pos[i] = (-30 + 4 * i, -12 + 6 * i)
            elif pid in AWAY_IDS:
                k = i - 5
                self.pos[i] = (-20 + 4 * k, -10 + 5 * k)
            else:
                self.pos[i] = [(-10, 27), (10, -27), (-45, 18)][i - 10]
        self.target[:] = self.pos

    # ---- helpers ------------------------------------------------------------
    def idx(self, pid: int) -> int:
        return self.ids.index(pid)

    def team(self, pid: int) -> str:
        return "home" if pid in HOME_IDS else "away"

    def side(self, team: str) -> int:
        return 1 if team == "home" else -1

    def off_ids(self):
        return HOME_IDS if self.offense == "home" else AWAY_IDS

    def def_ids(self):
        return AWAY_IDS if self.offense == "home" else HOME_IDS

    def court(self, ax: float, y: float, team: str | None = None) -> np.ndarray:
        s = self.side(team or self.offense)
        return np.array([s * ax, y])

    def rim(self, team: str | None = None) -> np.ndarray:
        return np.array([self.side(team or self.offense) * RIM_X, 0.0])

    def hand(self, pid: int) -> np.ndarray:
        i = self.idx(pid)
        v = self.vel[i]
        sp = np.hypot(*v)
        facing = v / sp if sp > 1 else (self.rim() - self.pos[i]) / max(1e-6, np.linalg.norm(self.rim() - self.pos[i]))
        side = np.array([-facing[1], facing[0]])
        return self.pos[i] + 0.9 * facing + 0.7 * side

    def nearest(self, point, ids) -> int:
        return min(ids, key=lambda p: np.linalg.norm(self.pos[self.idx(p)] - point))

    def flip_possession(self):
        self.offense = "away" if self.offense == "home" else "home"
        self.passes_this_poss = 0
        self.shot_clock = 24.0

    # ---- scripted actions ---------------------------------------------------
    def start_pass(self, frm: int, to: int, next_phase: str = "halfcourt", steal_ok: bool = True):
        receiver = to
        if steal_ok and self.rng.random() < 0.07:
            # The receiver's defender jumps the lane.
            k = self.off_ids().index(to)
            thief = self.def_ids()[k]
            self.target[self.idx(thief)] = 0.5 * (self.pos[self.idx(to)] + self.pos[self.idx(frm)])
            self.speed_cap[self.idx(thief)] = MAX_SPEED * 1.15
            receiver = thief
        dist = np.linalg.norm(self.hand(receiver) - self.ball[:2])
        speed = self.rng.uniform(34, 42)
        self.flight = {
            "kind": "pass",
            "start": self.ball.copy(),
            "to": receiver,
            "intended": to,
            "from": frm,
            "T": max(0.35, dist / speed),
            "t": 0.0,
            "lob": self.rng.uniform(0.5, 2.5),
            "next": next_phase,
        }
        self.truth.passes.append((self.frame, frm, receiver))
        self.owner = None
        self.phase = "pass"

    def start_shot(self, shooter: int):
        i = self.idx(shooter)
        ax = self.side(self.offense) * self.pos[i, 0]
        y = self.pos[i, 1]
        d = np.hypot(RIM_X - ax, y)
        three = _is_three(ax, y)
        p_make = 0.62 if d < 8 else 0.44 if not three else 0.37
        made = bool(self.rng.random() < p_make)
        rim = self.rim()
        if made:
            end = rim.copy()
        else:
            ang = self.rng.uniform(0, 2 * np.pi)
            end = rim + 1.35 * np.array([np.cos(ang), np.sin(ang)])
        start = np.array([*self.hand(shooter), 7.5 if d > 6 else 8.5])
        self.flight = {
            "kind": "shot",
            "start": start,
            "end": end,
            "T": 0.75 + d / 55.0,
            "t": 0.0,
            "apex": RIM_HEIGHT + 3.0 + min(d, 26) * 0.22,
            "made": made,
            "shooter": shooter,
        }
        self.truth.shots.append((self.frame, shooter, made, 3 if three else 2))
        self.owner = None
        self.phase = "shot"
        self.target[i] = self.pos[i]

    def after_shot(self):
        f = self.flight
        rim = self.rim()
        if f["made"]:
            new_off = "away" if self.offense == "home" else "home"
            picker = AWAY_IDS[4] if new_off == "away" else HOME_IDS[4]
            # Ball drops through the net then bounces towards the baseline.
            spot = rim + np.array([np.sign(rim[0]) * 2.5, self.rng.uniform(-2, 2)])
            self.flight = {"kind": "drop", "start": np.array([*rim, RIM_HEIGHT]), "end": spot,
                           "T": 0.7, "t": 0.0, "picker": picker, "inbound": True}
            self.phase = "drop"
        else:
            out = rim - np.sign(rim[0]) * np.array([self.rng.uniform(4, 11), 0]) + np.array([0, self.rng.uniform(-9, 9)])
            offensive = self.rng.random() < 0.28
            ids = self.off_ids() if offensive else self.def_ids()
            grabber = self.nearest(out, ids)
            self.flight = {"kind": "rebound", "start": self.ball.copy(), "end": out, "T": 0.85, "t": 0.0,
                           "picker": grabber, "inbound": False}
            self.phase = "drop"
            self.target[self.idx(grabber)] = out
            self.speed_cap[self.idx(grabber)] = MAX_SPEED * 1.1

    # ---- per-frame update ---------------------------------------------------
    def set_targets(self):
        t = self.frame * self.dt
        rim = self.rim()
        off, dfn = self.off_ids(), self.def_ids()
        for pid in off:
            i = self.idx(pid)
            if pid == self.owner or (self.phase == "drop" and self.flight.get("picker") == pid):
                continue
            if self.phase == "shot" and pid == self.flight.get("shooter"):
                continue
            ax, ay = self.spots[pid]
            wob = 1.2 * np.array([np.sin(0.7 * t + self.phase_offset[i]), np.cos(0.5 * t + self.phase_offset[i])])
            spot = self.court(ax, ay) + wob
            if self.phase == "advance":
                # Fill the lanes up the floor.
                handler = self.pos[self.idx(self.owner)] if self.owner else self.ball[:2]
                lead = self.side(self.offense) * min(abs(spot[0]), abs(handler[0]) + 18 + 4 * (pid % 3))
                spot = np.array([lead if np.sign(lead) == np.sign(spot[0]) else spot[0], spot[1]])
            self.target[i] = spot
        for k, pid in enumerate(dfn):
            i = self.idx(pid)
            if self.phase == "drop" and self.flight.get("picker") == pid:
                continue
            if self.phase == "pass" and self.flight.get("to") == pid:
                continue
            man = self.pos[self.idx(off[k])]
            drim = self.rim() - man
            n = np.linalg.norm(drim)
            u = drim / n if n > 1e-6 else np.zeros(2)
            gap = 4.3 if off[k] == self.owner else min(7.0, 0.35 * n + 2)
            ballxy = self.ball[:2]
            self.target[i] = man + u * gap + 0.12 * (ballxy - man)
            self.speed_cap[i] = MAX_SPEED
        # Only the designated player chases a loose ball; others give room.
        if self.phase == "drop":
            picker = self.flight.get("picker")
            for pid in off + dfn:
                if pid == picker:
                    continue
                i = self.idx(pid)
                away = self.target[i] - self.ball[:2]
                n = np.linalg.norm(away)
                if n < 6.0:
                    self.target[i] = self.ball[:2] + (away / n if n > 1e-6 else np.array([0.0, 1.0])) * 6.0
        # Referees shadow the play.
        bx = float(np.clip(self.ball[0], -40, 40))
        s = self.side(self.offense)
        self.target[self.idx(REF_IDS[0])] = (np.clip(bx - 8 * s, -44, 44), 27.5)
        self.target[self.idx(REF_IDS[1])] = (np.clip(bx + 6 * s, -44, 44), -27.5)
        self.target[self.idx(REF_IDS[2])] = (s * 48.5, 18 if rim[1] >= 0 else -18)

    def move_people(self):
        d = self.target - self.pos
        dist = np.linalg.norm(d, axis=1, keepdims=True)
        desired = np.where(dist > 1e-6, d / np.maximum(dist, 1e-6), 0) * np.minimum(self.speed_cap[:, None], 2.2 * dist)
        dv = desired - self.vel
        mag = np.linalg.norm(dv, axis=1, keepdims=True)
        dv = np.where(mag > MAX_ACCEL * self.dt, dv / np.maximum(mag, 1e-6) * MAX_ACCEL * self.dt, dv)
        self.vel += dv
        self.pos += self.vel * self.dt
        # Bodies do not overlap: push apart pairs closer than 2.6 ft.
        diff = self.pos[:, None, :] - self.pos[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(dist, np.inf)
        close = dist < 2.6
        if close.any():
            push = np.where(close[..., None], diff / np.maximum(dist, 1e-6)[..., None] * (2.6 - np.minimum(dist, 2.6))[..., None] * 0.5, 0)
            self.pos += push.sum(axis=1)
        self.pos[:, 0] = np.clip(self.pos[:, 0], -HALF_L - 3, HALF_L + 3)
        self.pos[:, 1] = np.clip(self.pos[:, 1], -28.5, 28.5)

    def handler_logic(self):
        """Decide what the ball handler does next."""
        pid = self.owner
        i = self.idx(pid)
        rim = self.rim()
        self.timer += self.dt
        if self.phase == "advance":
            top = self.court(*SPOTS["top"])
            self.target[i] = top
            if np.linalg.norm(self.pos[i] - top) < 6 or self.side(self.offense) * self.pos[i, 0] > 14:
                self.phase = "halfcourt"
                self.timer, self.hold = 0.0, self.rng.uniform(0.8, 1.8)
            return
        if self.phase == "drive":
            lay = rim - np.sign(rim[0]) * np.array([3.0, 0]) + np.array([0, self.flight.get("lane", 2.0)])
            self.target[i] = lay
            if np.linalg.norm(self.pos[i] - lay) < 2.5:
                self.start_shot(pid)
            return
        if self.phase == "inbound":
            base = np.array([np.sign(self.flight["rim_x"]) * 48.3, self.flight["y"]])
            self.target[i] = base
            if np.linalg.norm(self.pos[i] - base) < 1.5 or self.timer > 3.0:
                pg = self.off_ids()[0]
                self.start_pass(pid, pg, next_phase="advance", steal_ok=False)
            return
        ax, ay = self.spots[pid]
        self.target[i] = self.court(ax, ay)
        if self.timer < self.hold:
            return
        self.timer, self.hold = 0.0, self.rng.uniform(1.0, 2.4)
        shoot_bias = 0.12 + 0.09 * self.passes_this_poss + (0.6 if self.shot_clock < 5 else 0)
        r = self.rng.random()
        if r < shoot_bias * 0.35:
            self.phase = "drive"
            self.flight = {"lane": float(self.rng.choice([-2.5, 2.5]))}
            self.speed_cap[i] = MAX_SPEED
        elif r < shoot_bias:
            self.start_shot(pid)
        else:
            mates = [p for p in self.off_ids() if p != pid]
            to = int(self.rng.choice(mates))
            self.passes_this_poss += 1
            self.start_pass(pid, to)

    def off_ball_cuts(self):
        self.cut_timer -= self.dt
        if self.cut_timer > 0 or self.phase not in ("halfcourt",):
            return
        self.cut_timer = self.rng.uniform(1.5, 3.0)
        movers = [p for p in self.off_ids() if p != self.owner]
        pid = int(self.rng.choice(movers))
        used = {self.spots[p] for p in self.off_ids()}
        free = [v for v in SPOTS.values() if v not in used]
        self.spots[pid] = free[self.rng.integers(len(free))]

    def update_ball(self):
        t = self.frame * self.dt
        if self.owner is not None:
            h = self.hand(self.owner)
            i = self.idx(self.owner)
            moving = np.hypot(*self.vel[i]) > 2.0 or self.phase in ("advance", "drive")
            if moving and self.phase != "inbound":
                self.dribble_phase += self.dt * 1.8
                z = 0.35 + 3.0 * abs(np.sin(np.pi * self.dribble_phase))
            else:
                z = 3.8
            self.ball[:] = (h[0], h[1], z)
            return
        f = self.flight
        f["t"] += self.dt
        s = min(1.0, f["t"] / f["T"])
        if f["kind"] == "pass":
            end = np.array([*self.hand(f["to"]), 4.0])
            xy = f["start"][:2] + (end[:2] - f["start"][:2]) * s
            z = f["start"][2] + (end[2] - f["start"][2]) * s + 4 * f["lob"] * s * (1 - s)
            self.ball[:] = (*xy, z)
            if s >= 1.0:
                recv = f["to"]
                self.owner = recv
                self.speed_cap[:] = MAX_SPEED
                if self.team(recv) != self.offense:
                    self.truth.steals.append((self.frame, f["from"], recv))
                    self.flip_possession()
                    self.phase = "advance"
                else:
                    self.phase = f["next"]
                self.timer, self.hold = 0.0, self.rng.uniform(0.9, 2.2)
        elif f["kind"] == "shot":
            xy = f["start"][:2] + (f["end"] - f["start"][:2]) * s
            z0, z1, h = f["start"][2], RIM_HEIGHT, f["apex"]
            # Quadratic through (0,z0), (1,z1) with the requested apex height.
            a = z0 + z1 - 2 * h - 2 * np.sqrt(max((h - z0) * (h - z1), 0))
            b = z1 - z0 - a
            z = z0 + b * s + a * s * s
            self.ball[:] = (*xy, z)
            if s >= 1.0:
                self.after_shot()
        elif f["kind"] in ("drop", "rebound"):
            xy = f["start"][:2] + (f["end"] - f["start"][:2]) * min(1, s)
            if s < 1.0:
                if f["inbound"]:
                    z = RIM_HEIGHT * (1 - s) ** 1.5
                else:
                    z = f["start"][2] + 2.5 * np.sin(np.pi * s) - (f["start"][2] - 6.5) * s
            else:
                # Loose ball bouncing where it landed until someone grabs it.
                k = f["t"] - f["T"]
                z = (6.5 if not f["inbound"] else 3.0) * np.exp(-1.8 * k) * abs(np.cos(4.0 * k))
            self.ball[:] = (*xy, max(z, 0.4))
            picker = f["picker"]
            pi_ = self.idx(picker)
            self.target[pi_] = xy
            self.speed_cap[pi_] = MAX_SPEED * 1.1
            if s >= 1.0 and np.linalg.norm(self.pos[pi_] - xy) < 2.2:
                self.owner = picker
                self.speed_cap[:] = MAX_SPEED
                if f["inbound"]:
                    rim_x = f["start"][0]
                    self.flip_possession()
                    self.phase = "inbound"
                    self.timer = 0.0
                    self.flight = {"rim_x": rim_x, "y": float(self.rng.choice([-5.0, 5.0]))}
                else:
                    offensive = self.team(picker) == self.offense
                    self.truth.rebounds.append((self.frame, picker, offensive))
                    if offensive:
                        self.shot_clock = 14.0
                        self.phase = "halfcourt"
                    else:
                        self.flip_possession()
                        self.phase = "advance"
                    self.timer, self.hold = 0.0, self.rng.uniform(0.6, 1.4)

    def step(self):
        self.set_targets()
        if self.owner is not None:
            self.handler_logic()
            if self.shot_clock <= 1.0 and self.phase in ("halfcourt", "drive") and self.owner is not None:
                self.start_shot(self.owner)
        self.off_ball_cuts()
        self.move_people()
        self.update_ball()
        self.frame += 1
        self.game_clock = max(0.0, self.game_clock - self.dt)
        if self.phase not in ("drop", "inbound"):
            self.shot_clock = max(0.0, self.shot_clock - self.dt)


def synthetic_clip_with_truth(seconds: float = 120.0, fps: float = 25.0, seed: int = 0) -> tuple[Clip, Truth]:
    if not np.isfinite(seconds) or seconds < 0 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("seconds must be nonnegative and fps positive")
    n = int(round(seconds * fps))
    sim = _Sim(fps, seed)
    rows, clock = [], []
    roles = {pid: "home" for pid in HOME_IDS} | {pid: "away" for pid in AWAY_IDS} | {pid: "referee" for pid in REF_IDS}
    for frame in range(n):
        t = frame / fps
        for i, pid in enumerate(sim.ids):
            x, y = sim.pos[i]
            rows.append((frame, t, pid, roles[pid], x, y, np.nan, True, 1.0))
        bx, by, bz = sim.ball
        rows.append((frame, t, BALL_ID, "ball", bx, by, bz, True, 1.0))
        clock.append((frame, 1, sim.game_clock, sim.shot_clock, frame == 0))
        sim.step()
    players = []
    numbers = {1: "3", 2: "11", 3: "23", 4: "8", 5: "34", 6: "1", 7: "7", 8: "15", 9: "21", 10: "44"}
    for k, pid in enumerate(HOME_IDS):
        players.append(PlayerMeta(pid, "home", f"Home {POSITIONS[k]}", numbers[pid], POSITIONS[k]))
    for k, pid in enumerate(AWAY_IDS):
        players.append(PlayerMeta(pid, "away", f"Away {POSITIONS[k]}", numbers[pid], POSITIONS[k]))
    for k, pid in enumerate(REF_IDS):
        players.append(PlayerMeta(pid, "referee", f"Referee {k + 1}", "", "REF"))
    meta = MatchMeta(
        fps=fps,
        home=TeamMeta("Home Hawks", DEFAULT_TEAM_COLOURS["home"], "HOM"),
        away=TeamMeta("Away Comets", DEFAULT_TEAM_COLOURS["away"], "AWY"),
        source=f"Synthetic demonstration (seed {seed})",
        n_frames=n,
        title=f"Demo scrimmage (seed {seed})",
        players=players,
        home_attacks="right",
    )
    frames = pd.DataFrame(rows, columns=["frame", "t", "track_id", "role", "x", "y", "z", "observed", "confidence"])
    clock_df = pd.DataFrame(clock, columns=["frame", "period", "game_clock", "shot_clock", "cut"])
    return Clip(meta, frames, clock_df), sim.truth


def synthetic_clip(seconds: float = 120.0, fps: float = 25.0, seed: int = 0) -> Clip:
    return synthetic_clip_with_truth(seconds, fps, seed)[0]
