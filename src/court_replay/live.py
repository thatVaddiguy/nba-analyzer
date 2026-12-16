"""Live overlay sessions: frames arrive one at a time, results go straight back.

A session holds a calibration (image->court homography from clicked
landmarks), follows camera pans with optical flow, detects people and the
ball, tracks them on the court, splits teams by shirt colour as evidence
builds up, and keeps running stats.  Everything it measures can be saved as
an ordinary clip for the replay viewer.
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .extract import homography
from .extract.calibration import Keyframe
from .extract.camera import MotionEstimator
from .extract.court_model import RIMS
from .extract.pipeline import _near_rim
from .extract.teams import assign_teams, torso_colour
from .extract.tracker import OnlineTracker
from .stats import FTS_TO_MPH
from .tracking import (
    DEFAULT_TEAM_COLOURS, FRAME_COLUMNS, HALF_L, HALF_W, Clip, MatchMeta, PlayerMeta, TeamMeta,
)

RECORD_FPS = 10.0
COURT_MARGIN_FT = 3.0

# Court searches take 0.5-5 s of CPU: they run here, beside the frame loop,
# so a live picture never waits for one. Shared by every live session.
_calibrators: ThreadPoolExecutor | None = None
_calibrators_lock = threading.Lock()


def _calibrator_pool() -> ThreadPoolExecutor:
    global _calibrators
    with _calibrators_lock:
        if _calibrators is None:
            n = int(os.environ.get("COURT_REPLAY_LIVE_CALIBRATORS") or 2)
            _calibrators = ThreadPoolExecutor(max_workers=max(1, n), thread_name_prefix="live-autocal")
        return _calibrators


@dataclass
class _CalJob:
    """A court search running in the background on a snapshot of one frame."""

    future: Future
    since: np.ndarray  # camera motion from the snapshot to the latest frame
    size: tuple[int, int]
    cuts: int  # the session's cut count when it started: a cut since voids it
    uncalibrated: bool
    lost: bool


class LiveSession:
    def __init__(self, detector=None, detector_size: str = "nano", background: bool = True):
        self._detector = detector
        # Court searches run beside the frame loop (False: inline, for tests
        # and offline use where every frame may wait).
        self.background = background
        self._job: _CalJob | None = None
        self._cuts = 0
        self._hint: np.ndarray | None = None  # court->image guess after a jump (a prior for the search)
        self.detector_size = detector_size
        self.H: np.ndarray | None = None  # image -> court
        self.rims: dict[str, tuple[float, float]] = {}
        self.size: tuple[int, int] | None = None
        self.motion = MotionEstimator()
        self.tracker = OnlineTracker()
        self.t0: float | None = None
        self.history: dict[int, deque] = defaultdict(lambda: deque(maxlen=40))
        self.distance: dict[int, float] = defaultdict(float)
        self.colours: list[tuple] = []
        self.roles: dict[int, str] = {}
        self.team_colours: dict[str, str] = {}
        self.owner: int | None = None
        self.owner_since = 0
        self.last_owner_team: str | None = None
        self.last_owner: int | None = None
        self.passes = {"home": 0, "away": 0}
        self.turnovers = {"home": 0, "away": 0}
        self.poss_time = {"home": 0.0, "away": 0.0}
        self.records: list[tuple] = []
        self.recording = False
        self.frames = 0
        self.last_t = None
        self.proc_ms = deque(maxlen=30)
        self.lock = threading.Lock()
        # Automatic calibration: find the court by itself, and again after a cut.
        self.auto = False
        self.calib_source: str | None = None
        self.calib_score: float | None = None
        self._auto_tried = -1e9  # t of the last failed attempt
        self._auto_checked = -1e9  # t of the last successful fit
        self.stale = False  # auto mode: the camera cut away and the court isn't found yet
        # Camera motion followed on every frame of a server-read stream (follow()),
        # between the frames the detector gets: fast pans stay tracked.
        self._follow_lock = threading.Lock()
        self._follower = MotionEstimator()
        self._acc = np.eye(3)
        self._acc_lost = False

    # ------------------------------------------------------------ control
    @property
    def detector(self):
        if self._detector is None:
            from .extract.detect import RFDetrDetector

            self._detector = RFDetrDetector(size=self.detector_size, batch=1)
        return self._detector

    def calibrate(self, points: dict, width: int, height: int) -> dict:
        with self.lock:
            return self._calibrate(points, width, height)

    def _calibrate(self, points: dict, width: int, height: int) -> dict:
        kf = Keyframe(0, {k: (float(v[0]), float(v[1])) for k, v in points.items()})
        kf.fit()
        if kf.H is None:
            raise ValueError(kf.problem or "calibration failed")
        self.H = kf.H
        self.rims = kf.rims()
        self.size = (width, height)
        self.motion = MotionEstimator()
        self.tracker.reset()
        self.calib_source, self.calib_score = "manual", None
        self.stale = False
        return {"ok": True, "error_ft": None if not np.isfinite(kf.error) else round(kf.error, 2)}

    RETRY_S = 1.0  # while uncalibrated or lost: try again this often
    RECHECK_S = 5.0  # automatic calibrations are re-fitted this often (drift)

    def _auto_step(self, image, boxes, t: float, lost: bool) -> dict | None:
        from .extract.autocal import auto_calibrate

        if self._job is not None:
            if not self._job.future.done():
                return None  # still searching; frames carry on with the camera-tracked fit
            job, self._job = self._job, None
            try:
                fit = job.future.result()
            except Exception:  # noqa: BLE001 - a failed search is just no fit
                fit = None
            if job.cuts != self._cuts or job.size != (image.shape[1], image.shape[0]):
                self._auto_tried = -1e9  # the picture changed under it: look again now
                return None
            self._auto_tried = t  # the retry wait starts when a search ends, not when it starts
            if fit is None:
                return None
            if self.calib_source == "manual" and not (lost or job.lost):
                return None  # the user calibrated by hand meanwhile
            return self._apply_fit(fit, job.since, image, boxes, job.uncalibrated, job.lost)

        uncalibrated = self.H is None
        if self.calib_source == "manual" and not lost:
            return None  # the user's clicks win until the camera cuts away
        due = (uncalibrated or lost) and t - self._auto_tried >= self.RETRY_S
        due |= self.calib_source == "auto" and t - self._auto_checked >= self.RECHECK_S
        if not due:
            return None
        self._auto_tried = t
        prior = self._hint
        if self.H is not None:
            try:
                prior = np.linalg.inv(self.H)
            except np.linalg.LinAlgError:
                prior = None
        if not self.background:
            fit = auto_calibrate(image, boxes, prior=prior)
            return None if fit is None else self._apply_fit(fit, None, image, boxes, uncalibrated, lost)
        self._auto_checked = t  # don't queue another check while this one runs
        if self.H is None:
            # Motion isn't followed while uncalibrated: start from this frame.
            self.motion = MotionEstimator()
            self.motion.step(image, boxes)
        future = _calibrator_pool().submit(auto_calibrate, image.copy(), np.array(boxes, float), prior)
        self._job = _CalJob(future, np.eye(3), (image.shape[1], image.shape[0]), self._cuts, uncalibrated, lost)
        return None

    def _apply_fit(self, fit, since, image, boxes, uncalibrated: bool, lost: bool) -> dict:
        """Use a court fit. `since` is the camera motion from the frame it was found
        on to this one (None: found on this very frame)."""
        from .extract.autocal import rim_pixels

        h, w = image.shape[:2]
        G = fit.H if since is None else since @ fit.H  # court -> this frame
        G = G / G[2, 2]
        H = np.linalg.inv(G)
        self.H = H / H[2, 2]
        self.rims = rim_pixels(G, (w, h))
        self.size = (w, h)
        if since is None:
            self.motion = MotionEstimator()
            self.motion.step(image, boxes)
        if uncalibrated or lost:
            self.tracker.reset()
        self.calib_source, self.calib_score = "auto", round(fit.score, 3)
        self._auto_checked = self.last_t if self.last_t is not None else 0.0
        self._auto_tried = -1e9  # the retry throttle is for failures only
        self._hint = None
        return {"source": "auto", "score": self.calib_score, "error_px": round(fit.error_px, 2),
                "after": "start" if uncalibrated else "cut" if lost else "check"}

    def reset_stats(self) -> None:
        self.passes = {"home": 0, "away": 0}
        self.turnovers = {"home": 0, "away": 0}
        self.poss_time = {"home": 0.0, "away": 0.0}
        self.distance.clear()

    # ------------------------------------------------------------- frames
    def follow(self, image: np.ndarray) -> None:
        """Track the camera on a frame the detector may not see. A stream reader
        calls this on every frame, then process(..., motion=take_motion()) on the
        frames it analyses."""
        with self._follow_lock:
            M = self._follower.step(image)
            if M is None:
                self._acc_lost = True
                self._follower = MotionEstimator()
                self._follower.step(image)
            else:
                self._acc = M @ self._acc

    def take_motion(self) -> tuple[np.ndarray, bool]:
        """The camera motion followed since the last call, and whether it was lost."""
        with self._follow_lock:
            out = (self._acc, self._acc_lost)
            self._acc, self._acc_lost = np.eye(3), False
            return out

    def _reset_follow(self) -> None:
        with self._follow_lock:
            self._follower = MotionEstimator()
            self._acc, self._acc_lost = np.eye(3), False

    def process(self, image: np.ndarray, t: float | None = None, shot: dict | None = None,
                motion: tuple[np.ndarray, bool] | None = None) -> dict:
        """One frame. `shot` starts a new camera shot on this frame with a known
        calibration: ``{"homography": court->image, "score": float}``. `motion`
        is the camera motion from the last processed frame (from take_motion);
        without it, it is measured between the two frames."""
        with self.lock:
            return self._process(image, t, shot, motion)

    def jump(self, hint: np.ndarray | None = None) -> None:
        """The source jumped (a seek, or skipped shots): forget the camera motion
        and the tracks. An automatic calibration is found again (from `hint`, a
        court->image homography likely close to the new picture's, when given);
        one clicked by hand is kept."""
        with self.lock:
            self.motion = MotionEstimator()
            self._reset_follow()
            self.tracker.reset()
            self.history.clear()
            self.owner = None
            self.last_t = None
            self._cuts += 1  # voids a background court search on the old picture
            self._job = None
            self._auto_tried = -1e9
            self._hint = None if hint is None else np.asarray(hint, float)
            if self.calib_source != "manual":
                self.H, self.rims, self.stale = None, {}, False

    def _start_shot(self, image: np.ndarray, shot: dict, t: float) -> dict:
        from .extract.autocal import rim_pixels

        h, w = image.shape[:2]
        G = np.asarray(shot["homography"], float)
        H = np.linalg.inv(G)
        self.H = H / H[2, 2]
        self.rims = rim_pixels(G, (w, h))
        self.size = (w, h)
        self.motion = MotionEstimator()
        self.tracker.reset()
        self._cuts += 1
        self._job = None
        self.stale = False
        self.calib_source, self.calib_score = "auto", None if shot.get("score") is None else round(float(shot["score"]), 3)
        self._auto_checked = t  # a fresh fit: the next re-check is RECHECK_S away
        self._auto_tried = -1e9
        return {"source": "auto", "score": self.calib_score, "error_px": None, "after": "shot"}

    def _process(self, image: np.ndarray, t: float | None = None, shot: dict | None = None,
                 motion: tuple[np.ndarray, bool] | None = None) -> dict:
        start = time.perf_counter()
        now = time.monotonic() if t is None else t
        if self.t0 is None:
            self.t0 = now
        t = now - self.t0
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        self.frames += 1
        shot_rec = self._start_shot(image, shot, t) if shot else None
        h, w = image.shape[:2]
        if self.size and self.size != (w, h) and self.H is not None:
            # The client changed its frame size: rescale the calibration.
            sx, sy = self.size[0] / w, self.size[1] / h
            S = np.diag([sx, sy, 1.0])
            self.H = self.H @ S
            self.rims = {k: (u / sx, v / sy) for k, (u, v) in self.rims.items()}
            self.size = (w, h)
            self.motion = MotionEstimator()
        dets = self.detector.detect([(0, image)])
        people = dets.loc[dets.cls == "person"]
        boxes = people[["x1", "y1", "x2", "y2"]].to_numpy(float)
        out = {"t": round(t, 3), "frame": self.frames, "calibrated": self.H is not None, "players": [], "ball": None}
        if shot_rec:
            out["recalibrated"] = shot_rec
        if shot_rec:
            pass  # this frame is the shot's anchor: no motion to apply
        elif self.H is not None or self._job is not None:
            if motion is not None:
                M = None if motion[1] else motion[0]
            else:
                M = self.motion.step(image, boxes)
            if M is None:
                self._cuts += 1  # voids a court search started before the cut
                self._auto_tried = -1e9  # look for the court again straight away
                if self.H is not None:
                    out["lost"] = True
                self.motion = MotionEstimator()
                self.motion.step(image, boxes)
            else:
                if self._job is not None:
                    self._job.since = M @ self._job.since
                if self.H is not None:
                    self.H = self.H @ np.linalg.inv(M)
                    self.H /= self.H[2, 2]
                    self.rims = {k: tuple(homography.apply(M, [v])[0]) for k, v in self.rims.items()}
        if self.auto:
            if out.get("lost"):
                self.stale = True
            rec = None if shot_rec else self._auto_step(image, boxes, t, lost=self.stale)
            if rec:
                self.stale = False
                out["recalibrated"] = rec
                out.pop("lost", None)
            out["calibrated"] = self.H is not None and not self.stale
        if self.H is not None and not self.stale:
            # Only a court that is in view now: after a cut (or in a close-up) the
            # old mapping is kept to search from, but not shown.
            out["calib"] = {"source": self.calib_source, "score": self.calib_score}
            out["H"] = np.round(self.H, 8).tolist()
            out["rims"] = {k: [round(v[0], 1), round(v[1], 1)] for k, v in self.rims.items()}
        players = []
        if self.H is not None and not self.stale and len(boxes):
            feet = homography.apply(self.H, np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
            keep = (np.abs(feet[:, 0]) <= HALF_L + COURT_MARGIN_FT) & (np.abs(feet[:, 1]) <= HALF_W + COURT_MARGIN_FT)
            boxes, feet = boxes[keep], feet[keep]
            ids = self.tracker.update(t, feet)
            for box, (x, y), tid in zip(boxes, feet, ids):
                tid = int(tid)
                hist = self.history[tid]
                if hist and dt > 0:
                    step = float(np.hypot(x - hist[-1][1], y - hist[-1][2]))
                    if step / max(dt, 1e-3) < 32:
                        self.distance[tid] += step
                hist.append((t, float(x), float(y)))
                col = torso_colour(image, box) if self.frames % 3 == 0 or tid not in self.roles else None
                if col:
                    self.colours.append((tid, *col))
                players.append({"id": tid, "box": [round(float(v), 1) for v in box], "x": round(float(x), 2), "y": round(float(y), 2)})
            if self.frames % 15 == 0 or (len(self.roles) < len(players) and self.frames % 5 == 0):
                self._update_teams()
        for p in players:
            p["team"] = self.roles.get(p["id"], "unknown")
            p["speed_mph"] = self._speed(p["id"])
            p["dist_ft"] = round(self.distance.get(p["id"], 0.0))
        # Ball.
        ball = dets.loc[dets.cls == "ball"].sort_values("confidence", ascending=False).head(1)
        if len(ball) and self.H is not None:
            r = ball.iloc[0]
            u, v = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
            info = {"box": [round(float(r.x1), 1), round(float(r.y1), 1), round(float(r.x2), 1), round(float(r.y2), 1)]}
            rim = _near_rim(u, v, self.H, self.rims)
            holder = None
            for p in players:
                x1, y1, x2, y2 = p["box"]
                pad = 0.15 * (x2 - x1)
                if x1 - pad <= u <= x2 + pad and y1 <= v <= y2:
                    if holder is None or abs((x1 + x2) / 2 - u) < abs((holder["box"][0] + holder["box"][2]) / 2 - u):
                        holder = p
            if rim:
                info.update(x=round(rim[0], 2), y=round(rim[1], 2), z=round(rim[2], 1), at_rim=True)
            elif holder:
                info.update(x=holder["x"], y=holder["y"], holder=holder["id"])
            out["ball"] = info
            self._ownership(holder, dt, t)
        else:
            self._ownership(None, dt, t)
        out["owner"] = self.owner
        out["players"] = players
        out["stats"] = self._stats(players)
        out["team_colours"] = self.team_colours
        if self.recording and self.H is not None:
            self._record(t, players, out["ball"])
        self.proc_ms.append((time.perf_counter() - start) * 1000)
        out["proc_ms"] = round(float(np.mean(self.proc_ms)), 1)
        return out

    def _speed(self, tid: int) -> float | None:
        hist = self.history.get(tid)
        if not hist or len(hist) < 3:
            return None
        recent = [h for h in hist if hist[-1][0] - h[0] <= 0.6]
        if len(recent) < 2 or recent[-1][0] - recent[0][0] < 0.15:
            return None
        d = np.hypot(recent[-1][1] - recent[0][1], recent[-1][2] - recent[0][2])
        v = d / (recent[-1][0] - recent[0][0])
        return round(float(v * FTS_TO_MPH), 1) if v < 32 else None

    def _update_teams(self) -> None:
        if len(self.colours) < 4:
            return
        col = pd.DataFrame(self.colours[-4000:], columns=["track_id", "L", "a", "b", "Lstd"])
        roles, colours = assign_teams(col)
        # Keep home/away labels stable as clusters update.
        if self.team_colours and colours:
            flipped = sum(1 for t, r in roles.items() if t in self.roles and r in ("home", "away") and self.roles[t] in ("home", "away") and r != self.roles[t])
            same = sum(1 for t, r in roles.items() if t in self.roles and r in ("home", "away") and r == self.roles.get(t))
            if flipped > same:
                swap = {"home": "away", "away": "home"}
                roles = {t: swap.get(r, r) for t, r in roles.items()}
                colours = {swap[k]: v for k, v in colours.items()}
        self.roles.update(roles)
        self.team_colours.update(colours)

    def _ownership(self, holder: dict | None, dt: float, t: float) -> None:
        if holder is not None and self.roles.get(holder["id"]) in ("home", "away"):
            new = holder["id"]
            if new != self.owner:
                self.owner_since = t
                prev, prev_team = self.last_owner, self.last_owner_team
                team = self.roles[new]
                if prev is not None and prev != new:
                    if prev_team == team:
                        self.passes[team] += 1
                    elif prev_team in ("home", "away"):
                        self.turnovers[prev_team] += 1
                self.owner = new
                self.last_owner, self.last_owner_team = new, team
        elif holder is None and self.owner is not None and t - self.owner_since > 0.3:
            self.owner = None
        if self.last_owner_team in self.poss_time:
            self.poss_time[self.last_owner_team] += dt

    def _stats(self, players: list[dict]) -> dict:
        total = sum(self.poss_time.values())
        spacing = {}
        for team in ("home", "away"):
            pts = np.array([[p["x"], p["y"]] for p in players if p["team"] == team])
            if len(pts) >= 3:
                from .stats import _hull_area

                spacing[team] = round(_hull_area(pts))
        leaders = sorted(({"id": p["id"], "team": p["team"], "speed": p["speed_mph"]} for p in players if p["speed_mph"]), key=lambda r: -r["speed"])[:3]
        return {
            "possession": {k: round(v / total, 3) if total else None for k, v in self.poss_time.items()},
            "passes": dict(self.passes),
            "turnovers": dict(self.turnovers),
            "spacing": spacing,
            "fastest": leaders,
            "on_court": {team: sum(p["team"] == team for p in players) for team in ("home", "away")},
        }

    # ---------------------------------------------------------- recording
    def _record(self, t: float, players: list[dict], ball: dict | None) -> None:
        f = int(round(t * RECORD_FPS))
        if self.records and self.records[-1][0] == f:
            return
        for p in players:
            self.records.append((f, p["id"], p["x"], p["y"], np.nan))
        if ball and "x" in ball:
            self.records.append((f, 0, ball["x"], ball["y"], ball.get("z", np.nan)))

    def to_clip(self, title: str = "Live session") -> Clip:
        if not self.records:
            raise ValueError("nothing recorded yet")
        df = pd.DataFrame(self.records, columns=["frame", "track_id", "x", "y", "z"]).drop_duplicates(["frame", "track_id"])
        df["frame"] -= df.frame.min()
        df["role"] = df.track_id.map(lambda t: "ball" if t == 0 else self.roles.get(t, "unknown"))
        df["t"] = df.frame / RECORD_FPS
        df["observed"] = True
        df["confidence"] = 1.0
        n = int(df.frame.max()) + 1
        frames = set(df.frame)
        clock = pd.DataFrame({"frame": range(n), "period": 1, "game_clock": np.nan, "shot_clock": np.nan,
                              "cut": [f == 0 or (f not in frames) or (f - 1 not in frames) for f in range(n)]})
        meta = MatchMeta(
            fps=RECORD_FPS,
            home=TeamMeta("Home", self.team_colours.get("home", DEFAULT_TEAM_COLOURS["home"])),
            away=TeamMeta("Away", self.team_colours.get("away", DEFAULT_TEAM_COLOURS["away"])),
            source="Live overlay session",
            n_frames=n,
            title=title,
            players=[PlayerMeta(int(t), r) for t, r in self.roles.items() if r in ("home", "away", "referee")],
        )
        return Clip(meta, df[FRAME_COLUMNS], clock)


RIM_NAMES = sorted(RIMS)
