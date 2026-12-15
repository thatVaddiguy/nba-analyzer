"""The clip format: metadata JSON plus a typed Parquet frames table.

Coordinates are in **feet** with the origin at the centre of the court.
+x points to the right-hand basket, +y points to the near (bottom) sideline.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

FORMAT_VERSION = 1
ROLES = ("home", "away", "referee", "ball", "unknown")
FRAME_COLUMNS = ["frame", "t", "track_id", "role", "x", "y", "z", "observed", "confidence"]
CLOCK_COLUMNS = ["frame", "period", "game_clock", "shot_clock", "cut"]
DEFAULT_TEAM_COLOURS = {"home": "#E4572E", "away": "#2E86DE"}
_COLOUR = re.compile(r"^#[0-9A-Fa-f]{6}$")

# NBA court geometry, feet.
COURT_LENGTH = 94.0
COURT_WIDTH = 50.0
HALF_L = COURT_LENGTH / 2
HALF_W = COURT_WIDTH / 2
RIM_HEIGHT = 10.0
RIM_OFFSET = 5.25  # rim centre from baseline
RIM_X = HALF_L - RIM_OFFSET  # 41.75
RIM_RADIUS = 0.75
THREE_RADIUS = 23.75
THREE_CORNER_Y = 22.0
LANE_WIDTH = 16.0
FREE_THROW_DIST = 19.0  # baseline to free-throw line


def rim_position(side: int) -> tuple[float, float]:
    """Rim centre for side -1 (left basket) or +1 (right basket)."""
    return (side * RIM_X, 0.0)


class TrackingFormatError(ValueError):
    """Raised when a clip on disk or in memory violates the format."""


@dataclass
class TeamMeta:
    name: str
    colour: str
    abbreviation: str = ""

    def __post_init__(self):
        if not _COLOUR.match(self.colour or ""):
            raise TrackingFormatError(f"invalid team colour {self.colour!r}")


@dataclass
class PlayerMeta:
    track_id: int
    team: str
    name: str = ""
    number: str = ""
    position: str = ""


@dataclass
class MatchMeta:
    fps: float
    home: TeamMeta
    away: TeamMeta
    source: str
    n_frames: int
    title: str = ""
    players: list[PlayerMeta] = field(default_factory=list)
    source_video: str | None = None
    video_start_s: float = 0.0
    home_attacks: str | None = None  # "left" | "right" | None (first period)
    format_version: int = FORMAT_VERSION

    def to_json(self) -> dict:
        data = asdict(self)
        return data

    @classmethod
    def from_json(cls, data: dict) -> "MatchMeta":
        version = data.get("format_version")
        if version != FORMAT_VERSION:
            raise TrackingFormatError(f"unsupported format_version {version!r}")
        try:
            fps = float(data["fps"])
            n_frames = int(data["n_frames"])
        except (KeyError, TypeError, ValueError) as exc:
            raise TrackingFormatError(f"bad match.json: {exc}") from exc
        if not math.isfinite(fps) or fps <= 0 or n_frames < 0:
            raise TrackingFormatError("fps must be positive and n_frames nonnegative")
        attacks = data.get("home_attacks")
        if attacks not in (None, "left", "right"):
            raise TrackingFormatError("home_attacks must be left, right or null")
        return cls(
            fps=fps,
            home=TeamMeta(**data["home"]),
            away=TeamMeta(**data["away"]),
            source=str(data.get("source", "")),
            n_frames=n_frames,
            title=str(data.get("title", "")),
            players=[PlayerMeta(**p) for p in data.get("players", [])],
            source_video=data.get("source_video"),
            video_start_s=float(data.get("video_start_s", 0.0)),
            home_attacks=attacks,
        )


def _validate_frames(df: pd.DataFrame, n_frames: int) -> pd.DataFrame:
    missing = [c for c in FRAME_COLUMNS if c not in df.columns]
    if missing:
        raise TrackingFormatError(f"missing columns {missing}")
    df = df[FRAME_COLUMNS].copy()
    for col in ("frame", "track_id"):
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any() or (values != np.round(values)).any():
            raise TrackingFormatError(f"{col} must be integral and non-null")
        if (values.abs() > 2**31 - 1).any():
            raise TrackingFormatError(f"{col} outside int32 range")
        df[col] = values.astype("int32")
    if ((df.frame < 0) | (df.frame >= n_frames)).any():
        raise TrackingFormatError("frame out of range")
    bad_roles = set(df.role.astype(str)) - set(ROLES)
    if bad_roles:
        raise TrackingFormatError(f"invalid roles {sorted(bad_roles)}")
    df["role"] = df.role.astype(str)
    df["t"] = df.t.astype("float64")
    for col in ("x", "y", "z", "confidence"):
        df[col] = df[col].astype("float32")
    if not np.isfinite(df[["x", "y"]].to_numpy()).all():
        raise TrackingFormatError("x and y must be finite (z may be NaN)")
    obs = df.observed
    if obs.dtype != bool:
        if obs.isna().any() or not obs.isin([0, 1]).all():
            raise TrackingFormatError("observed must be boolean or 0/1")
    df["observed"] = obs.astype(bool)
    if df.duplicated(["frame", "track_id"]).any():
        raise TrackingFormatError("duplicate (frame, track_id)")
    return df.sort_values(["frame", "track_id"]).reset_index(drop=True)


def _validate_clock(clock: pd.DataFrame | None, n_frames: int) -> pd.DataFrame | None:
    if clock is None:
        return None
    missing = [c for c in CLOCK_COLUMNS if c not in clock.columns]
    if missing:
        raise TrackingFormatError(f"clock table missing {missing}")
    clock = clock[CLOCK_COLUMNS].copy()
    clock["frame"] = clock.frame.astype("int32")
    clock["period"] = clock.period.astype("int16")
    clock["game_clock"] = clock.game_clock.astype("float32")
    clock["shot_clock"] = clock.shot_clock.astype("float32")
    clock["cut"] = clock.cut.astype(bool)
    if ((clock.frame < 0) | (clock.frame >= n_frames)).any() or clock.frame.duplicated().any():
        raise TrackingFormatError("clock frames must be unique and in range")
    return clock.sort_values("frame").reset_index(drop=True)


class Clip:
    """Metadata + frames (+ optional per-frame game clock)."""

    def __init__(self, meta: MatchMeta, frames: pd.DataFrame, clock: pd.DataFrame | None = None):
        self.meta = meta
        self.frames = _validate_frames(frames, meta.n_frames)
        self.clock = _validate_clock(clock, meta.n_frames)

    # ---- derived helpers -------------------------------------------------
    @property
    def duration(self) -> float:
        return self.meta.n_frames / self.meta.fps

    def continuity(self) -> np.ndarray:
        """continuity[f] is True when frame f follows on from f-1 without a cut."""
        out = np.ones(self.meta.n_frames, dtype=bool)
        if self.meta.n_frames:
            out[0] = False
        if self.clock is not None:
            cuts = self.clock.frame[self.clock.cut].to_numpy()
            out[cuts] = False
        return out

    def track_table(self) -> pd.DataFrame:
        """One row per track: role (most common), plus player metadata."""
        if self.frames.empty:
            return pd.DataFrame(columns=["track_id", "role", "name", "number", "position"])
        roles = (
            self.frames.groupby("track_id").role.agg(lambda r: r.value_counts().index[0]).reset_index()
        )
        info = {p.track_id: p for p in self.meta.players}
        roles["name"] = roles.track_id.map(lambda t: info[t].name if t in info else "")
        roles["number"] = roles.track_id.map(lambda t: info[t].number if t in info else "")
        roles["position"] = roles.track_id.map(lambda t: info[t].position if t in info else "")
        return roles

    def dense(self) -> tuple[np.ndarray, np.ndarray]:
        """Dense (n_frames, n_tracks, 4) float32 array: x, y, z, flags.

        flags: 0 = absent, 1 = observed, 2 = carried (unobserved).
        Absent rows have NaN coordinates.  Returns (array, track_ids).
        """
        tracks = np.sort(self.frames.track_id.unique()) if len(self.frames) else np.array([], int)
        out = np.full((self.meta.n_frames, len(tracks), 4), np.nan, dtype=np.float32)
        out[..., 3] = 0
        if len(tracks):
            col = np.searchsorted(tracks, self.frames.track_id.to_numpy())
            f = self.frames.frame.to_numpy()
            out[f, col, 0] = self.frames.x.to_numpy()
            out[f, col, 1] = self.frames.y.to_numpy()
            out[f, col, 2] = self.frames.z.to_numpy()
            out[f, col, 3] = np.where(self.frames.observed.to_numpy(), 1, 2)
        return out, tracks

    # ---- persistence -----------------------------------------------------
    def save(self, folder: str | os.PathLike) -> Path:
        """Write atomically: build in a temp folder and rename into place."""
        folder = Path(folder)
        folder.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=folder.parent))
        try:
            (tmp / "match.json").write_text(json.dumps(self.meta.to_json(), indent=2))
            self.frames.to_parquet(tmp / "frames.parquet", index=False)
            if self.clock is not None:
                self.clock.to_parquet(tmp / "clock.parquet", index=False)
            if folder.exists():
                # Keep extra files (e.g. boxes, source video) from an existing folder.
                for extra in folder.iterdir():
                    if not (tmp / extra.name).exists():
                        shutil.move(str(extra), tmp / extra.name)
                shutil.rmtree(folder)
            tmp.rename(folder)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return folder

    @classmethod
    def load(cls, folder: str | os.PathLike) -> "Clip":
        folder = Path(folder)
        try:
            meta = MatchMeta.from_json(json.loads((folder / "match.json").read_text()))
        except FileNotFoundError as exc:
            raise TrackingFormatError(f"no match.json in {folder}") from exc
        frames = pd.read_parquet(folder / "frames.parquet")
        clock_path = folder / "clock.parquet"
        clock = pd.read_parquet(clock_path) if clock_path.exists() else None
        return cls(meta, frames, clock)


def frame_range(fps: float, n_frames: int, start: float | None, end: float | None) -> tuple[int, int]:
    """Start-inclusive, end-exclusive frame window from seconds, clamped."""
    start = 0.0 if start is None else float(start)
    end = n_frames / fps if end is None else float(end)
    if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end < start:
        raise ValueError("need finite 0 <= start <= end")
    a = min(n_frames, int(round(start * fps)))
    b = min(n_frames, int(round(end * fps)))
    return a, b


def data_dir() -> Path:
    """Root folder for clips, uploads and caches (COURT_REPLAY_DATA or ./data)."""
    root = Path(os.environ.get("COURT_REPLAY_DATA", "data")).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root
