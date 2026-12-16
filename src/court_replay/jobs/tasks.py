"""The work behind each job kind.

A task is ``fn(payload, progress) -> dict``: the payload is the JSON the job
was queued with, ``progress(fraction, message)`` reports progress (and raises
``Cancelled`` once the job is cancelled), and the returned fields are merged
into the job record when it finishes. Tasks only touch the data directory,
so they run the same in the web server (inline queue) or in a worker process
that mounts the same ``/data`` volume (RQ queue).
"""

from __future__ import annotations

import json
import shutil
import traceback
from pathlib import Path

import numpy as np


class Cancelled(Exception):
    """Raised inside a task when its job was cancelled."""


# Tests (or custom deployments) can swap in another detector for extraction.
DETECTOR_FACTORY = None


def detector_for(size: str):
    """The detector extraction uses: a test stand-in, or this process's shared batching detector.

    The shared detector loads the model once per process and batches frames
    from every job (and live stream) running at the same time; with
    ``COURT_REPLAY_INFERENCE`` set it forwards them to the inference service.
    """
    if DETECTOR_FACTORY is not None:
        return DETECTOR_FACTORY()
    from ..inference.service import shared_detector

    return shared_detector(size)


def _video(vid: str) -> tuple[Path, dict]:
    from ..server import videos_root

    folder = videos_root() / vid
    return folder, json.loads((folder / "info.json").read_text())


def autocalibrate_folder(folder: Path, info: dict, progress, every_s: float = 4.0, start: float = 0.0,
                         end: float | None = None) -> dict:
    """Find the court in sampled frames and merge the keyframes into calibration.json.

    Clicked (manual) keyframes are kept and win over automatic ones within a second.
    """
    from ..extract.autocal import calibrate_video
    from ..extract.calibration import Calibration

    fps = float(info["fps"])
    found, tried = calibrate_video(folder / info["file"], int(info["n_frames"]), fps, every_s, start, end,
                                   progress=progress)
    path = folder / "calibration.json"
    old = Calibration.from_json(json.loads(path.read_text())).keyframes if path.exists() else []
    a = int(round(start * fps))
    b = int(info["n_frames"]) if end in (None, "") else int(round(float(end) * fps))
    manual = [k for k in old if k.source != "auto"]
    kept_auto = [k for k in old if k.source == "auto" and not a <= k.frame < b]
    new = [k for k in found if all(abs(k.frame - m.frame) > fps for m in manual)]
    cal = Calibration(fps, sorted(manual + kept_auto + new, key=lambda k: k.frame))
    if cal.keyframes:
        path.write_text(json.dumps(cal.to_json(), indent=2))
    scores = [k.score for k in found if k.score is not None]
    return {"found": len(found), "tried": tried, "keyframes": len(cal.keyframes),
            "score": round(float(np.mean(scores)), 3) if scores else None}


def shots_folder(folder: Path, info: dict, progress) -> dict:
    """Split the video into camera shots, calibrate each wide one, save shots.json and
    merge one keyframe per wide shot into calibration.json (manual keyframes win)."""
    from ..extract.calibration import Calibration
    from ..extract.shots import analyse

    # The shot list is saved as it grows, so the overlay can skip close-ups at the
    # start of a long video while the rest is still being sorted.
    shots = analyse(folder / info["file"], progress, on_update=lambda partial: partial.save(folder))
    shots.save(folder)
    fps = float(info["fps"])
    found = shots.keyframes()
    path = folder / "calibration.json"
    old = Calibration.from_json(json.loads(path.read_text())).keyframes if path.exists() else []
    manual = [k for k in old if k.source != "auto"]
    new = [k for k in found if all(abs(k.frame - m.frame) > fps for m in manual)]
    cal = Calibration(fps, sorted(manual + new, key=lambda k: k.frame))
    if cal.keyframes:
        path.write_text(json.dumps(cal.to_json(), indent=2))
    elif path.exists():
        path.unlink()  # only stale automatic keyframes were there
    summary = shots.summary()
    scores = [s.score for s in shots.wide() if s.calibrated and s.score is not None]
    return {**summary, "found": len(found), "keyframes": len(cal.keyframes),
            "score": round(float(np.mean(scores)), 3) if scores else None}


def _shots_message(r: dict) -> str:
    return (f"{r['wide']} wide shots of {r['shots']} ({r['wide_s']:.0f} s of {r['total_s']:.0f} s), "
            f"court found in {r['calibrated']}")


def autocalibrate(payload: dict, progress) -> dict:
    folder, info = _video(payload["video_id"])
    if payload.get("mode", "shots") == "shots" and not payload.get("every_s"):
        result = shots_folder(folder, info, progress)
        return {"result": result, "message": _shots_message(result)}
    result = autocalibrate_folder(folder, info, progress, float(payload.get("every_s") or 4.0),
                                  float(payload.get("start") or 0.0), payload.get("end"))
    return {"result": result, "message": f"Court found in {result['found']} of {result['tried']} sampled frames"}


def youtube_download(payload: dict, progress) -> dict:
    from .. import youtube
    from ..extract.video import probe
    from ..server import _new_id, videos_root

    url = payload["url"]
    vid = _new_id("youtube")
    folder = videos_root() / vid
    try:
        got = youtube.download(url, folder, lambda f, m: progress(0.75 * f, m))
        info = probe(got["path"])
        info.update({"id": vid, "filename": got["title"], "file": got["path"].name,
                     "source_url": got["webpage_url"], "source": "youtube"})
        (folder / "info.json").write_text(json.dumps(info))
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    # Calibration step: find the court so the video is ready to analyse.
    try:
        result = shots_folder(folder, info, lambda f, m: progress(0.75 + 0.25 * f, m))
    except Cancelled:
        result = None
    except Exception:  # noqa: BLE001 - the download itself succeeded
        traceback.print_exc()
        result = None
    return {"video_id": vid, "title": got["title"], "calibration": result,
            "message": "Downloaded and calibrated" if result and result["found"] else
            "Downloaded (no court found automatically: calibrate by hand)"}


def extract_video(payload: dict, progress) -> dict:
    from ..extract.calibration import Calibration
    from ..extract.pipeline import ExtractOptions, extract
    from ..server import _new_id, clips_root

    folder, info = _video(payload["video_id"])
    body = payload.get("options") or {}
    path = folder / "calibration.json"
    cal = Calibration.from_json(json.loads(path.read_text())) if path.exists() else None
    opts = ExtractOptions(
        start=float(body.get("start") or 0), end=body.get("end"),
        stride=int(body.get("stride") or 1),
        home_name=str(body.get("home_name") or "Home"),
        away_name=str(body.get("away_name") or "Away"),
        detector_size=str(body.get("detector") or "nano"),
        home_attacks=body.get("home_attacks") or None,
        auto_calibrate=bool(body.get("auto_calibrate")),
    )
    clip_id = _new_id(Path(info.get("filename") or payload["video_id"]).stem)
    out = clips_root() / clip_id
    shots = None
    if body.get("wide_only", True):
        from ..extract.shots import load_shots

        shots = load_shots(folder)
    try:
        extract(folder / info["file"], cal, out, opts, progress, detector=detector_for(opts.detector_size),
                shots=shots)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return {"clip_id": clip_id, "message": "Done"}


def wide_cut_video(payload: dict, progress) -> dict:
    """Store a new video holding only the wide (full-court) shots of another one."""
    from ..extract.calibration import Calibration
    from ..extract.shots import load_shots, wide_cut
    from ..extract.video import probe
    from ..server import _new_id, videos_root

    folder, info = _video(payload["video_id"])
    shots = load_shots(folder)
    if shots is None:
        progress(0.0, "Finding the camera shots")
        shots_folder(folder, info, lambda f, m: progress(0.6 * f, m))
        shots = load_shots(folder)
    progress(0.6, "Cutting out the wide shots")
    stem = Path(info.get("filename") or payload["video_id"]).stem
    vid = _new_id(f"{stem}-wide")
    out = videos_root() / vid
    out.mkdir(parents=True)
    try:
        new_shots = wide_cut(folder / info["file"], out / "video.mp4", shots)
        new = probe(out / "video.mp4")
        new.update({"id": vid, "filename": f"{stem} (wide shots)", "file": "video.mp4",
                    "source": "wide_cut", "cut_from": payload["video_id"]})
        if info.get("source_url"):
            new["source_url"] = info["source_url"]
        new_shots.n_frames = min(new_shots.n_frames, int(new["n_frames"]) or new_shots.n_frames)
        new_shots.save(out)
        kfs = new_shots.keyframes()
        if kfs:
            (out / "calibration.json").write_text(json.dumps(Calibration(float(new["fps"]), kfs).to_json(), indent=2))
        (out / "info.json").write_text(json.dumps(new))
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    s = new_shots.summary()
    return {"video_id": vid, "message": f"Saved {s['wide']} wide shots ({s['total_s']:.0f} s) as a new video"}


TASKS = {
    "extract": extract_video,
    "autocalibrate": autocalibrate,
    "youtube": youtube_download,
    "wide_cut": wide_cut_video,
}

# Which queue each kind goes to: "gpu" work is detector-bound, "default" is
# downloads and CPU work.
POOLS = {"extract": "gpu", "autocalibrate": "default", "youtube": "default", "wide_cut": "default"}
