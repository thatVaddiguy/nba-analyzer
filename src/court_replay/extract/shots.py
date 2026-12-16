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
MAX_TRIES = 6  # ... at most this many per shot
SHOTS_FILE = "shots.json"
SAVE_EVERY_S = 2.0  # a partial shot list is handed out this often while sorting
CAMERA_FITS = (3, 6, 12)  # the camera position is worked out (again) at this many calibrated shots
CAMERA_SCORE = 0.42  # ... from fits scoring at least this
CAMERA_RMS = 0.02  # ... that agree with it to this share of the picture's width


@dataclass
class Shot:
    start: int  # first frame
    end: int  # one past the last frame
    kind: str = "unknown"  # wide | close | short | unknown | pending (not sorted yet)
    floor: float | None = None  # median share of the picture that is floor (None: no floor found)
    anchor: int | None = None  # frame the court was found on
    score: float | None = None
    homography: list | None = None  # court -> image at `anchor`
    start_homography: list | None = None  # court -> image at `start` (carried back by camera motion)
    tries: int = 0
    camera: bool = False  # sorted knowing where the camera stands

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
    complete: bool = True  # False while the video is still being sorted
    sorted_until: int | None = None  # frames before this are all sorted (None: all of them)
    camera: list | None = None  # the main camera's position (court feet, z up), once known

    @property
    def sorted_frames(self) -> int:
        return self.n_frames if self.sorted_until is None else self.sorted_until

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
        out = {"shots": len(self.shots), "wide": len(wide), "calibrated": sum(s.calibrated for s in wide),
               "wide_s": round(seconds, 1), "total_s": round(self.n_frames / self.fps, 1) if self.fps else 0.0,
               "complete": self.complete}
        if not self.complete:
            out["sorted_s"] = round(self.sorted_frames / self.fps, 1) if self.fps else 0.0
            out["pending"] = sum(s.kind == "pending" for s in self.shots)
        return out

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
                "complete": self.complete, "sorted_until": self.sorted_until, "camera": self.camera,
                "summary": self.summary(), "shots": [asdict(s) for s in self.shots]}

    @classmethod
    def from_json(cls, data: dict) -> ShotList:
        shots = [Shot(**{k: v for k, v in s.items() if k in Shot.__dataclass_fields__}) for s in data.get("shots", [])]
        until = data.get("sorted_until")
        cam = data.get("camera")
        return cls(float(data["fps"]), int(data["n_frames"]), int(data.get("width", 0)), int(data.get("height", 0)), shots,
                   bool(data.get("complete", True)), None if until is None else int(until),
                   None if cam is None else [float(c) for c in cam])

    def save(self, folder: Path) -> Path:
        path = Path(folder) / SHOTS_FILE
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_json()))
        tmp.replace(path)  # readers never see half a file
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


def _scan_cuts(path: Path, on_shot: Callable[[int, int], None], progress=_progress_noop,
               poll: Callable[[], None] | None = None) -> dict:
    """Read the video once; call ``on_shot(start, end)`` for each shot as soon as
    its end is certain. Returns the video's info."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    prev = None
    n = 0
    start = 0  # first frame of the shot being read
    pending = None  # a cut seen, which may still move a few frames on
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            sig = _signature(image)
            if pending is not None and n - pending > CUT_MERGE:
                on_shot(start, pending)
                start, pending = pending, None
            if prev is not None and cv2.compareHist(prev, sig, cv2.HISTCMP_BHATTACHARYYA) > CUT_THRESHOLD:
                if pending is not None:
                    pending = n  # one cut seen over a few frames: the shot starts after it
                elif n > CUT_MERGE and n - start > CUT_MERGE:
                    pending = n
            prev = sig
            n += 1
            if n % 120 == 0:
                if total:
                    progress(min(0.99, n / total), f"Finding camera cuts: {n / fps:.0f} of {total / fps:.0f} s")
                if poll is not None:
                    poll()
    finally:
        cap.release()
    if pending is not None:
        on_shot(start, pending)
        start = pending
    if n > start:
        on_shot(start, n)
    return {"fps": float(fps), "n_frames": n, "total": total, "width": w, "height": h}


def _video_info(path: Path) -> dict:
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"could not open {path}")
        return {"fps": float(cap.get(cv2.CAP_PROP_FPS) or 25.0), "total": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)}
    finally:
        cap.release()


def find_cuts(path: Path, progress=_progress_noop) -> tuple[list[int], dict]:
    """Frames where a new shot starts (not counting frame 0), and the video's info."""
    starts: list[int] = []
    info = _scan_cuts(path, lambda a, b: starts.append(a), progress)
    return starts[1:], {k: info[k] for k in ("fps", "n_frames", "width", "height")}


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


_PEOPLE: list = []  # [finder or None], made once per process


def _people_finder():
    """image -> person boxes for the calibration tries, or None.

    Players standing on the lines are the main thing that hides them from the
    court search. Boxes cost a detector pass per try, so they are used when a
    detector service is already running (COURT_REPLAY_INFERENCE), or when
    COURT_REPLAY_SHOT_BOXES=1; COURT_REPLAY_SHOT_BOXES=0 turns them off.
    """
    import os

    if _PEOPLE:
        return _PEOPLE[0]
    flag = (os.environ.get("COURT_REPLAY_SHOT_BOXES") or "auto").lower()
    finder = None
    if flag in ("1", "true", "yes", "on") or (flag == "auto" and os.environ.get("COURT_REPLAY_INFERENCE")):
        try:
            from ..inference.service import shared_detector

            det = shared_detector("nano")

            def finder(image):
                try:
                    df = det.detect([(0, image)])
                except Exception:  # noqa: BLE001 - no boxes is the old behaviour, not a failure
                    return None
                return df.loc[df.cls == "person", ["x1", "y1", "x2", "y2"]].to_numpy()
        except Exception:  # noqa: BLE001
            finder = None
    _PEOPLE.append(finder)
    return finder


def _sort_shot(read, s: Shot, fps: float, samples: int, calibrate: bool, camera=None) -> Shot:
    """Sort one shot (wide, close, short) and, if wide, find the court in it.

    `camera` is the main camera's position when it is known: the search is
    then for where it points and its zoom only.
    """
    from .autocal import auto_calibrate

    seconds = (s.end - s.start) / fps
    if seconds < MIN_SHOT_S:
        s.kind = "short"
        return s
    picks = sorted({int(round(x)) for x in np.linspace(s.start + 1, s.end - 2, samples)})
    floors = [_floor_share(read(f)) for f in picks]
    seen = [f for f in floors if f is not None]
    s.floor = round(float(np.median(seen)), 3) if seen else None
    s.kind = classify(floors, seconds)
    if not calibrate or s.kind not in ("wide", "unknown"):
        return s
    # Try frames through the shot until the court is found (a lane in view,
    # players out of the way...): one fit serves the whole shot.
    step = max(1, int(round(TRY_EVERY_S * fps)))
    tries = list(range(s.start + min(step // 2, s.end - s.start - 1), s.end, step))
    if len(tries) > MAX_TRIES:  # spread the attempts over the whole shot
        tries = [tries[int(round(i))] for i in np.linspace(0, len(tries) - 1, MAX_TRIES)]
    for f in tries:
        s.tries += 1
        image = read(f)
        people = _people_finder()
        fit = auto_calibrate(image, None if people is None else people(image), camera=camera)
        if fit is not None:
            s.anchor, s.score = int(f), round(float(fit.score), 3)
            s.homography = np.round(fit.H, 10).tolist()
            break
    s.camera = camera is not None
    if s.kind == "unknown":
        s.kind = "wide" if s.calibrated else "unknown"
    if s.calibrated:
        G = _carry_back(read, s.anchor, s.start, np.asarray(s.homography, float))
        s.start_homography = None if G is None else np.round(G, 10).tolist()
    return s


class _Reader:
    """Random access to a video's frames, with a small cache."""

    def __init__(self, path: Path):
        import cv2

        self.cv2 = cv2
        self.cap = cv2.VideoCapture(str(path))
        self.cache: dict[int, np.ndarray] = {}

    def __call__(self, f: int) -> np.ndarray:
        if f not in self.cache:
            if len(self.cache) > 64:
                self.cache.clear()
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, f)
            ok, image = self.cap.read()
            if not ok:
                raise ValueError(f"could not read frame {f}")
            self.cache[f] = image
        return self.cache[f]

    def close(self) -> None:
        self.cap.release()


class _Workers:
    """Sort shots in `n` worker processes (``python -m court_replay.extract.shots
    --worker``, one JSON request and reply per line). Plain subprocesses: they
    work however the app was started, which multiprocessing's spawn does not."""

    def __init__(self, n: int):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        self.pool = ThreadPoolExecutor(n, thread_name_prefix="shot-worker")
        self.local = threading.local()
        self.procs: list = []
        self.lock = threading.Lock()

    def _proc(self):
        import os
        import subprocess
        import sys

        proc = getattr(self.local, "proc", None)
        if proc is None or proc.poll() is not None:
            src = str(Path(__file__).resolve().parents[2])
            env = {**os.environ, "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep),
                   "OMP_NUM_THREADS": "1"}
            proc = subprocess.Popen([sys.executable, "-m", "court_replay.extract.shots", "--worker"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, bufsize=1)
            self.local.proc = proc
            with self.lock:
                self.procs.append(proc)
        return proc

    def _run(self, request: dict) -> dict:
        proc = self._proc()
        proc.stdin.write(json.dumps(request) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("a shot worker stopped")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def submit(self, path: Path, start: int, end: int, fps: float, samples: int, calibrate: bool, camera=None):
        return self.pool.submit(self._run, {"path": str(path), "start": start, "end": end, "fps": fps,
                                            "samples": samples, "calibrate": calibrate,
                                            "camera": None if camera is None else list(camera)})

    def close(self, kill: bool = False) -> None:
        self.pool.shutdown(wait=not kill, cancel_futures=kill)
        with self.lock:
            for proc in self.procs:
                if kill:
                    proc.kill()
                else:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
            for proc in self.procs:
                try:
                    proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    proc.kill()


def _worker_main() -> None:
    """The worker process: sort the shots asked for on stdin, one per line."""
    import sys
    import traceback

    import cv2

    cv2.setNumThreads(1)  # one core per worker: the workers are the parallelism
    out, sys.stdout = sys.stdout, sys.stderr  # stray prints must not break the replies
    readers: dict[str, _Reader] = {}
    for line in sys.stdin:
        try:
            r = json.loads(line)
            if r["path"] not in readers:
                for old in readers.values():
                    old.close()
                readers = {r["path"]: _Reader(Path(r["path"]))}
            shot = _sort_shot(readers[r["path"]], Shot(r["start"], r["end"]), r["fps"], r["samples"], r["calibrate"],
                              r.get("camera"))
            reply = asdict(shot)
        except Exception:  # noqa: BLE001 - reported to the parent
            reply = {"error": traceback.format_exc(limit=5)}
        out.write(json.dumps(reply) + "\n")
        out.flush()


def estimate_camera(shots: ShotList) -> list | None:
    """The main camera's position from the shots calibrated so far, or None.

    Every wide shot of a broadcast comes from the same main camera, so where
    it stands is one answer for the whole video: worked out from a few good
    fits, it narrows the search on every other shot to pan, tilt and zoom.
    """
    from .autocal import camera_position

    good = sorted((s for s in shots.shots if s.calibrated and (s.score or 0) >= CAMERA_SCORE),
                  key=lambda s: -(s.score or 0))[: CAMERA_FITS[-1]]
    if len(good) < CAMERA_FITS[0] or not shots.width:
        return None
    found = camera_position([np.asarray(s.homography, float) for s in good], (shots.width, shots.height))
    if found is None:
        return None
    position, rms = found
    if sum(r <= CAMERA_RMS * shots.width for r in rms) < CAMERA_FITS[0]:
        return None  # the fits don't agree on one camera
    return [float(c) for c in position]


def shot_workers() -> int:
    """Processes sorting shots in parallel (COURT_REPLAY_SHOT_WORKERS; default:
    the cores but one, at most 8)."""
    import os

    n = os.environ.get("COURT_REPLAY_SHOT_WORKERS")
    if n:
        return max(1, int(n))
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def analyse(path: Path, progress: Callable[[float, str], None] = _progress_noop,
            samples: int = 5, calibrate: bool = True, on_update: Callable[[ShotList], None] | None = None,
            workers: int | None = None) -> ShotList:
    """Split a video into shots, sort them and calibrate the wide ones.

    The video is read once for its cuts; each shot is sorted as soon as it
    ends, by `workers` processes in parallel. `on_update` gets the shot list
    so far (``complete`` False, unsorted shots of kind "pending") every couple
    of seconds, so playback can use the start of a long video straight away.
    """
    import time

    path = Path(path)
    info = _video_info(path)
    fps = info["fps"]
    out = ShotList(fps, 0, info["width"], info["height"], complete=False, sorted_until=0)
    workers = shot_workers() if workers is None else max(1, workers)
    pool = _Workers(workers) if workers > 1 else None
    local = _Reader(path)  # sorts here when there are no workers, or one fails
    futures: dict = {}  # future -> index in out.shots
    state = {"scanned": 0.0, "saved": 0.0, "fits": 0}

    def note(fraction: float | None = None):
        done = sum(s.kind != "pending" for s in out.shots)
        until = 0
        for s in out.shots:
            if s.kind == "pending":
                break
            until = s.end
        out.sorted_until = until
        if fraction is not None:
            state["scanned"] = fraction
        total = max(1, len(out.shots))
        f = 0.5 * state["scanned"] + 0.5 * state["scanned"] * done / total
        mins = lambda fr: f"{int(fr / fps // 60)}:{int(fr / fps % 60):02d}"  # noqa: E731
        progress(min(0.99, f), f"Sorting shots: {done} of {len(out.shots)} sorted, up to {mins(until)}"
                 + (f" of {mins(info['total'])}" if info["total"] else ""))
        if on_update is not None and time.monotonic() - state["saved"] >= SAVE_EVERY_S:
            state["saved"] = time.monotonic()
            on_update(out)

    def sort(i: int):
        a, b = out.shots[i].start, out.shots[i].end
        if pool is not None:
            futures[pool.submit(path, a, b, fps, samples, calibrate, out.camera)] = i
        else:
            out.shots[i] = _sort_shot(local, Shot(a, b), fps, samples, calibrate, out.camera)

    def collect():
        for fut in [f for f in futures if f.done()]:
            i = futures.pop(fut)
            try:
                out.shots[i] = Shot(**fut.result())
            except Exception:  # noqa: BLE001 - a worker failed: sort this shot here instead
                a, b = out.shots[i].start, out.shots[i].end
                out.shots[i] = _sort_shot(local, Shot(a, b), fps, samples, calibrate, out.camera)
        fits = sum(s.calibrated and (s.score or 0) >= CAMERA_SCORE for s in out.shots)
        if calibrate and fits != state["fits"] and fits in CAMERA_FITS:
            state["fits"] = fits
            out.camera = estimate_camera(out) or out.camera

    def on_shot(a: int, b: int):
        out.shots.append(Shot(a, b, "pending"))
        out.n_frames = b
        sort(len(out.shots) - 1)
        collect()
        note()

    def wait():
        while futures:
            time.sleep(0.2)
            collect()
            note()
        collect()

    try:
        scanned = _scan_cuts(path, on_shot, lambda f, m: note(f), poll=lambda: (collect(), note()))
        out.n_frames = scanned["n_frames"]
        state["scanned"] = 1.0
        wait()
        if calibrate and out.camera is not None:
            # Shots sorted before the camera was known get a second look with it.
            for i, s in enumerate(out.shots):
                if s.kind in ("wide", "unknown") and not s.calibrated and not s.camera:
                    sort(i)
            wait()
    except BaseException:
        if pool is not None:
            pool.close(kill=True)
            pool = None
        raise
    finally:
        if pool is not None:
            pool.close()
        local.close()
    out.complete, out.sorted_until = True, None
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


if __name__ == "__main__":
    import sys

    if "--worker" in sys.argv:
        _worker_main()
