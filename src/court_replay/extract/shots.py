"""Shots: split broadcast footage at camera cuts and keep the wide court views.

Highlight videos cut every few seconds between the main (wide) camera,
close-ups, crowd shots and replays. Court calibration only makes sense on
the wide shots, and inside one shot the camera moves smoothly, so one fit
found anywhere in a shot can be carried through all of it with the camera
motion. This module:

1. finds the cuts (a jump in the colour histogram between frames);
2. sorts the shots into ``wide`` (the court in view, the main camera),
   ``close`` (players filling the picture) and ``short`` (too brief to use);
3. calibrates each wide shot, trying frames through it until the court is
   found, and carries that fit back to the shot's first frame.

The result is saved as ``shots.json`` next to a stored video. Extraction
skips the other shots and uses the per-shot fits; the live overlay skips
them while playing a stored video and starts each wide shot calibrated.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

CUT_THRESHOLD = 0.4  # Bhattacharyya distance between colour histograms of consecutive frames
CUT_MERGE = 6  # frames: cuts this close are one cut (frame doubling, flashes, wipes)
MIN_SHOT_S = 0.5  # shorter shots are transitions, not worth calibrating
CLOSE_FLOOR = 0.75  # floor covering more of the picture than this: a close-up
WIDE_FLOOR = (0.15, 0.72)  # a wide shot's floor share
TRY_EVERY_S = 0.5  # calibration attempts this far apart through a wide shot
MAX_TRIES = 10  # ... at most this many per shot
SHOTS_FILE = "shots.json"


@dataclass
class Shot:
    start: int  # first frame
    end: int  # one past the last frame
    kind: str = "unknown"  # wide | close | short | unknown
    floor: float | None = None  # median share of the picture that is floor (None: no floor found)
    anchor: int | None = None  # frame the court was found on
    score: float | None = None
    homography: list | None = None  # court -> image at `anchor`
    start_homography: list | None = None  # court -> image at `start` (carried back by camera motion)
    tries: int = 0

    @property
    def calibrated(self) -> bool:
        return self.homography is not None

    def frames(self) -> range:
        return range(self.start, self.end)


@dataclass
class ShotList:
    fps: float
    n_frames: int
    width: int
    height: int
    shots: list[Shot] = field(default_factory=list)

    def wide(self) -> list[Shot]:
        return [s for s in self.shots if s.kind == "wide"]

    def at(self, frame: int) -> Shot | None:
        for s in self.shots:
            if s.start <= frame < s.end:
                return s
        return None

    def next_wide(self, frame: int) -> Shot | None:
        """The wide shot holding `frame`, or the next one after it."""
        for s in self.shots:
            if s.kind == "wide" and s.end > frame:
                return s
        return None

    def summary(self) -> dict:
        wide = self.wide()
        seconds = sum(len(s.frames()) for s in wide) / self.fps if self.fps else 0.0
        return {"shots": len(self.shots), "wide": len(wide), "calibrated": sum(s.calibrated for s in wide),
                "wide_s": round(seconds, 1), "total_s": round(self.n_frames / self.fps, 1) if self.fps else 0.0}

    def keyframes(self) -> list:
        """One automatic calibration keyframe per calibrated wide shot."""
        from .autocal import rim_pixels
        from .calibration import Keyframe

        out = []
        for s in self.wide():
            if not s.calibrated:
                continue
            G = np.asarray(s.homography, float)
            k = Keyframe(int(s.anchor), {}, source="auto", score=s.score, homography=G,
                         rim_points=rim_pixels(G, (self.width, self.height)))
            k.fit()
            if k.H is not None:
                out.append(k)
            # The fit carried back to the shot's first frame anchors its start too.
            if s.start_homography is not None and s.anchor - s.start > self.fps / 2:
                G0 = np.asarray(s.start_homography, float)
                k0 = Keyframe(int(s.start), {}, source="auto", score=s.score, homography=G0,
                              rim_points=rim_pixels(G0, (self.width, self.height)))
                k0.fit()
                if k0.H is not None:
                    out.append(k0)
        return sorted(out, key=lambda k: k.frame)

    def to_json(self) -> dict:
        return {"fps": self.fps, "n_frames": self.n_frames, "width": self.width, "height": self.height,
                "summary": self.summary(), "shots": [asdict(s) for s in self.shots]}

    @classmethod
    def from_json(cls, data: dict) -> ShotList:
        shots = [Shot(**{k: v for k, v in s.items() if k in Shot.__dataclass_fields__}) for s in data.get("shots", [])]
        return cls(float(data["fps"]), int(data["n_frames"]), int(data.get("width", 0)), int(data.get("height", 0)), shots)

    def save(self, folder: Path) -> Path:
        path = Path(folder) / SHOTS_FILE
        path.write_text(json.dumps(self.to_json()))
        return path


def load_shots(folder: Path) -> ShotList | None:
    path = Path(folder) / SHOTS_FILE
    if not path.exists():
        return None
    try:
        return ShotList.from_json(json.loads(path.read_text()))
    except (ValueError, KeyError, TypeError):
        return None


def _progress_noop(fraction: float, message: str) -> None:
    pass


# ------------------------------------------------------------------- cuts
def _signature(image: np.ndarray):
    import cv2

    small = cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist, 1, 0, cv2.NORM_L1)
    return hist


def find_cuts(path: Path, progress=_progress_noop) -> tuple[list[int], dict]:
    """Frames where a new shot starts (not counting frame 0), and the video's info."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cuts: list[int] = []
    prev = None
    n = 0
    w = h = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if n == 0:
                h, w = image.shape[:2]
            sig = _signature(image)
            if prev is not None and cv2.compareHist(prev, sig, cv2.HISTCMP_BHATTACHARYYA) > CUT_THRESHOLD:
                if cuts and n - cuts[-1] <= CUT_MERGE:
                    cuts[-1] = n  # one cut seen over a few frames: the shot starts after it
                elif n > CUT_MERGE:
                    cuts.append(n)
            prev = sig
            n += 1
            if total and n % 120 == 0:
                progress(min(0.99, n / total), f"Finding camera cuts: {n / fps:.0f} of {total / fps:.0f} s")
    finally:
        cap.release()
    return cuts, {"fps": float(fps), "n_frames": n, "width": w, "height": h}


# -------------------------------------------------------------- analysis
def _floor_share(image: np.ndarray) -> float | None:
    import cv2

    from .autocal import court_view

    h, w = image.shape[:2]
    small = cv2.resize(image, (640, int(round(h * 640 / w))), interpolation=cv2.INTER_AREA) if w > 640 else image
    v = court_view(small)
    return None if v.visible is None else float(v.visible.mean())


def classify(floors: list[float | None], seconds: float) -> str:
    if seconds < MIN_SHOT_S:
        return "short"
    seen = [f for f in floors if f is not None]
    if not seen:
        return "unknown"  # no floor found in any sample: decided by trying to calibrate
    share = float(np.median(seen))
    if share >= CLOSE_FLOOR:
        return "close"
    if WIDE_FLOOR[0] <= share <= WIDE_FLOOR[1]:
        return "wide"
    return "unknown"


def _carry_back(read, anchor: int, start: int, G: np.ndarray, step: int = 2) -> np.ndarray | None:
    """Court->image at `start`, from the fit G at `anchor`, through the camera motion between."""
    from .camera import MotionEstimator

    if anchor == start:
        return G
    frames = list(range(anchor, start - 1, -step))
    if frames[-1] != start:
        frames.append(start)
    motion = MotionEstimator()
    for f in frames:
        M = motion.step(read(f))  # maps the previous (later) frame to this (earlier) one
        if M is None:
            return None
        G = M @ G
    return G / G[2, 2]


def analyse(path: Path, progress: Callable[[float, str], None] = _progress_noop,
            samples: int = 5, calibrate: bool = True) -> ShotList:
    """Split a video into shots, sort them and calibrate the wide ones."""
    import cv2

    from .autocal import auto_calibrate

    cuts, info = find_cuts(path, lambda f, m: progress(0.3 * f, m))
    fps, n = info["fps"], info["n_frames"]
    bounds = [0, *cuts, n]
    shots = [Shot(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    out = ShotList(fps, n, info["width"], info["height"], shots)
    cap = cv2.VideoCapture(str(path))
    cache: dict[int, np.ndarray] = {}

    def read(f: int) -> np.ndarray:
        if f not in cache:
            if len(cache) > 64:
                cache.clear()
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"could not read frame {f}")
            cache[f] = image
        return cache[f]

    try:
        for i, s in enumerate(shots):
            progress(0.3 + 0.7 * i / len(shots), f"Sorting shots: {i + 1} of {len(shots)}")
            seconds = (s.end - s.start) / fps
            if seconds < MIN_SHOT_S:
                s.kind = "short"
                continue
            picks = sorted({int(round(x)) for x in np.linspace(s.start + 1, s.end - 2, samples)})
            floors = [_floor_share(read(f)) for f in picks]
            seen = [f for f in floors if f is not None]
            s.floor = round(float(np.median(seen)), 3) if seen else None
            s.kind = classify(floors, seconds)
            if not calibrate or s.kind not in ("wide", "unknown"):
                continue
            # Try frames through the shot until the court is found (a lane in
            # view, players out of the way...): one fit serves the whole shot.
            step = max(1, int(round(TRY_EVERY_S * fps)))
            tries = list(range(s.start + min(step // 2, s.end - s.start - 1), s.end, step))[:MAX_TRIES]
            for f in tries:
                s.tries += 1
                fit = auto_calibrate(read(f))
                if fit is not None:
                    s.anchor, s.score = int(f), round(float(fit.score), 3)
                    s.homography = np.round(fit.H, 10).tolist()
                    break
            if s.kind == "unknown":
                s.kind = "wide" if s.calibrated else "unknown"
            if s.calibrated:
                G = _carry_back(read, s.anchor, s.start, np.asarray(s.homography, float))
                s.start_homography = None if G is None else np.round(G, 10).tolist()
    finally:
        cap.release()
    progress(1.0, "Shots sorted")
    return out


# --------------------------------------------------------------- export
def wide_cut(src: Path, dst: Path, shots: ShotList) -> ShotList:
    """Write a video holding only the wide shots, and the shot list that goes with it."""
    import shutil
    import subprocess

    wide = shots.wide()
    if not wide:
        raise ValueError("no wide shots in this video")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is needed to cut the video")
    expr = "+".join(f"between(n,{s.start},{s.end - 1})" for s in wide)
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
           "-vf", f"select='{expr}',setpts=N/FRAME_RATE/TB", "-an",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-r", f"{shots.fps:.6f}", "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True, capture_output=True, timeout=3600)
    # The new video's shots: the wide ones, back to back, frame numbers moved.
    out = ShotList(shots.fps, 0, shots.width, shots.height)
    pos = 0
    for s in wide:
        d = pos - s.start
        out.shots.append(Shot(pos, s.end + d, "wide", s.floor, None if s.anchor is None else s.anchor + d,
                              s.score, s.homography, s.start_homography, s.tries))
        pos += s.end - s.start
    out.n_frames = pos
    return out
