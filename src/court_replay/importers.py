"""Importers: SportVU game logs (open 2015-16 NBA movement JSON) and plain CSV."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .tracking import (
    DEFAULT_TEAM_COLOURS,
    FRAME_COLUMNS,
    HALF_L,
    HALF_W,
    Clip,
    MatchMeta,
    PlayerMeta,
    TeamMeta,
    TrackingFormatError,
)

SPORTVU_FPS = 25.0
BALL_ID = 0


def _read_sportvu(source: str | os.PathLike | bytes) -> dict:
    """Load the JSON from a .json path, a .7z/.zip archive path, or raw bytes."""
    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
        if data[:6] == b"7z\xbc\xaf\x27\x1c":
            return _from_7z(io.BytesIO(data))
        if data[:2] == b"PK":
            return _from_zip(io.BytesIO(data))
        return json.loads(data)
    path = Path(source)
    if path.suffix == ".7z":
        with open(path, "rb") as fh:
            return _from_7z(io.BytesIO(fh.read()))
    if path.suffix == ".zip":
        with open(path, "rb") as fh:
            return _from_zip(io.BytesIO(fh.read()))
    return json.loads(path.read_text())


def _from_7z(buffer: io.BytesIO) -> dict:
    try:
        import py7zr
    except ImportError as exc:  # pragma: no cover - dependency is in the default install
        raise RuntimeError("py7zr is needed to read .7z SportVU archives") from exc
    with py7zr.SevenZipFile(buffer, "r") as archive:
        names = [n for n in archive.getnames() if n.endswith(".json")]
        if not names:
            raise TrackingFormatError("no .json inside the archive")
        target = names[0]
        if hasattr(archive, "read"):
            data = archive.read([target])[target].read()
        else:  # py7zr >= 1.0 removed read(); extract to a temp dir instead
            import tempfile

            with tempfile.TemporaryDirectory() as tmp:
                archive.extract(path=tmp, targets=[target])
                data = (Path(tmp) / target).read_bytes()
    return json.loads(data)


def _from_zip(buffer: io.BytesIO) -> dict:
    import zipfile

    with zipfile.ZipFile(buffer) as archive:
        names = [n for n in archive.namelist() if n.endswith(".json")]
        if not names:
            raise TrackingFormatError("no .json inside the archive")
        return json.loads(archive.read(names[0]))


def sportvu_periods(game: dict) -> list[int]:
    periods = set()
    for event in game.get("events", []):
        for m in event.get("moments", []):
            periods.add(int(m[0]))
    return sorted(periods)


def clip_from_sportvu(
    game: dict,
    period: int | None = None,
    start: float = 0.0,
    end: float | None = 120.0,
) -> Clip:
    """Convert a SportVU game log to a clip.

    Moments are de-duplicated by wall-clock timestamp (events overlap) and
    sorted.  `start`/`end` are seconds of tracking time from the first moment
    of the chosen period (or of the game).  Gaps over 2 frames become cuts.
    """
    events = game.get("events", [])
    if not events:
        raise TrackingFormatError("SportVU file has no events")
    home_info = events[0]["home"]
    away_info = events[0]["visitor"]
    moments: dict[int, list] = {}
    for event in events:
        for m in event.get("moments", []):
            if period is not None and int(m[0]) != period:
                continue
            moments.setdefault(int(m[1]), m)
    if not moments:
        raise TrackingFormatError(f"no moments for period {period}")
    stamps = np.array(sorted(moments))
    rel = (stamps - stamps[0]) / 1000.0
    keep = rel >= start
    if end is not None:
        keep &= rel < end
    stamps = stamps[keep]
    if not len(stamps):
        raise TrackingFormatError("window contains no moments")
    team_role = {int(home_info["teamid"]): "home", int(away_info["teamid"]): "away"}
    rows, clock = [], []
    prev_stamp = None
    for f, stamp in enumerate(stamps):
        m = moments[int(stamp)]
        t = f / SPORTVU_FPS
        cut = prev_stamp is None or (stamp - prev_stamp) > 2.5 * 1000 / SPORTVU_FPS
        prev_stamp = stamp
        clock.append((f, int(m[0]), float(m[2]) if m[2] is not None else np.nan,
                      float(m[3]) if m[3] is not None else np.nan, bool(cut)))
        seen = set()
        for entity in m[5]:
            team_id, player_id, x, y, z = entity[:5]
            if int(team_id) == -1:
                tid, role, zz = BALL_ID, "ball", float(z)
            else:
                tid, role, zz = int(player_id), team_role.get(int(team_id), "unknown"), np.nan
            if tid in seen:
                continue
            seen.add(tid)
            rows.append((f, t, tid, role, float(x) - HALF_L, float(y) - HALF_W, zz, True, 1.0))
    players = []
    for info, role in ((home_info, "home"), (away_info, "away")):
        for p in info.get("players", []):
            players.append(PlayerMeta(
                int(p["playerid"]), role, f"{p.get('firstname', '')} {p.get('lastname', '')}".strip(),
                str(p.get("jersey", "")), str(p.get("position", "")),
            ))
    title = f"{away_info.get('abbreviation', 'AWY')} @ {home_info.get('abbreviation', 'HOM')}"
    if game.get("gamedate"):
        title += f" · {game['gamedate']}"
    if period is not None:
        title += f" · Q{period}"
    meta = MatchMeta(
        fps=SPORTVU_FPS,
        home=TeamMeta(home_info.get("name", "Home"), DEFAULT_TEAM_COLOURS["home"], home_info.get("abbreviation", "")),
        away=TeamMeta(away_info.get("name", "Away"), DEFAULT_TEAM_COLOURS["away"], away_info.get("abbreviation", "")),
        source=f"SportVU game log {game.get('gameid', '')}".strip(),
        n_frames=len(stamps),
        title=title,
        players=players,
    )
    frames = pd.DataFrame(rows, columns=FRAME_COLUMNS)
    clock_df = pd.DataFrame(clock, columns=["frame", "period", "game_clock", "shot_clock", "cut"])
    return Clip(meta, frames, clock_df)


def import_sportvu(source, period: int | None = None, start: float = 0.0, end: float | None = 120.0) -> Clip:
    return clip_from_sportvu(_read_sportvu(source), period, start, end)


def import_csv(
    source,
    fps: float = 25.0,
    units: str = "ft",
    origin: str = "center",
    home_name: str = "Home",
    away_name: str = "Away",
) -> Clip:
    """Generic long-format CSV.

    Required columns: frame (or t), track_id, role (home/away/referee/ball),
    x, y.  Optional: z, observed, confidence, name, number.
    `units` is "ft" or "m"; `origin` is "center" or "corner" (0..94 x 0..50).
    """
    df = pd.read_csv(source)
    if "frame" not in df.columns:
        if "t" not in df.columns:
            raise TrackingFormatError("CSV needs a frame or t column")
        df["frame"] = np.round(df.t.astype(float) * fps).astype(int)
    df["frame"] = df.frame.astype(int)
    df["frame"] -= df.frame.min() if len(df) else 0
    if "t" not in df.columns:
        df["t"] = df.frame / fps
    scale = {"ft": 1.0, "m": 3.28084}.get(units)
    if scale is None:
        raise ValueError("units must be ft or m")
    for col in ("x", "y", "z"):
        if col in df.columns:
            df[col] = df[col].astype(float) * scale
    if origin == "corner":
        df["x"] -= HALF_L
        df["y"] -= HALF_W
    elif origin != "center":
        raise ValueError("origin must be center or corner")
    if "z" not in df.columns:
        df["z"] = np.nan
    if "observed" not in df.columns:
        df["observed"] = True
    if "confidence" not in df.columns:
        df["confidence"] = 1.0
    df["role"] = df.role.astype(str).str.lower()
    players = []
    if "name" in df.columns or "number" in df.columns:
        info = df.drop_duplicates("track_id")
        for _, r in info.iterrows():
            if r.role in ("home", "away", "referee"):
                players.append(PlayerMeta(int(r.track_id), r.role, str(r.get("name", "") or ""), str(r.get("number", "") or "")))
    n = int(df.frame.max()) + 1 if len(df) else 0
    meta = MatchMeta(
        fps=fps,
        home=TeamMeta(home_name, DEFAULT_TEAM_COLOURS["home"]),
        away=TeamMeta(away_name, DEFAULT_TEAM_COLOURS["away"]),
        source="CSV import",
        n_frames=n,
        title="CSV import",
        players=players,
    )
    return Clip(meta, df[FRAME_COLUMNS])
