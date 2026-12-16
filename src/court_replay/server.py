"""HTTP API + static web viewer."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import re
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

import numpy as np

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import __version__, youtube
from .jobs import get_queue
from .importers import import_csv, import_sportvu
from .stats import analyse
from .synthetic import synthetic_clip
from .tracking import Clip, TeamMeta, TrackingFormatError, data_dir

WEB = Path(__file__).parent / "web"
_ID = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_cache: dict[str, tuple[float, dict, bytes]] = {}
_cache_lock = threading.Lock()
# Tests (or custom deployments) can swap in another detector factory for live
# mode (one detector per session). Otherwise sessions share one batching
# detector per model size (see inference/service.py).
LIVE_DETECTOR_FACTORY = None
_live_sessions: dict[str, dict] = {}


def clips_root() -> Path:
    p = data_dir() / "clips"
    p.mkdir(parents=True, exist_ok=True)
    return p


def videos_root() -> Path:
    p = data_dir() / "videos"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _safe(identifier: str) -> str:
    if not _ID.match(identifier) or identifier.startswith("."):
        raise HTTPException(400, "bad id")
    return identifier


def _clip_dir(clip_id: str) -> Path:
    folder = clips_root() / _safe(clip_id)
    if not (folder / "match.json").exists():
        raise HTTPException(404, "no such clip")
    return folder


def _new_id(prefix: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", prefix.lower()).strip("-")[:40] or "clip"
    return f"{slug}-{uuid.uuid4().hex[:6]}"


def _round(a, nd=2):
    return [None if (v is None or (isinstance(v, float) and not np.isfinite(v))) else round(float(v), nd) for v in a]


def load_bundle(clip_id: str) -> tuple[dict, bytes]:
    """Analysis JSON + packed frames, cached by match/frames mtime."""
    folder = _clip_dir(clip_id)
    stamp = max((folder / n).stat().st_mtime for n in ("match.json", "frames.parquet"))
    with _cache_lock:
        hit = _cache.get(clip_id)
        if hit and hit[0] == stamp:
            return hit[1], hit[2]
    clip = Clip.load(folder)
    result, d, spd = analyse(clip)
    F, T = d.pos.shape[:2]
    packed = np.empty((F, T, 5), dtype="<f4")
    packed[..., :4] = d.pos
    packed[..., 4] = spd
    table = clip.track_table().set_index("track_id")
    tracks = []
    for k, t in enumerate(d.tracks):
        t = int(t)
        row = table.loc[t]
        tracks.append({
            "index": k,
            "track_id": t,
            "role": d.roles[k],
            "name": row["name"] or "",
            "number": row["number"] or "",
            "position": row["position"] or "",
        })
    meta = clip.meta
    clock = None
    if clip.clock is not None:
        full = clip.clock.set_index("frame").reindex(range(meta.n_frames))
        clock = {
            "period": [None if np.isnan(v) else int(v) for v in full.period.astype(float)],
            "game_clock": _round(full.game_clock, 2),
            "shot_clock": _round(full.shot_clock, 2),
        }
    has_video = bool(meta.source_video) and (folder / meta.source_video).exists()
    boxes = folder / "boxes.parquet"
    info = {
        "id": clip_id,
        "title": meta.title or clip_id,
        "source": meta.source,
        "fps": meta.fps,
        "n_frames": meta.n_frames,
        "n_tracks": T,
        "home": {"name": meta.home.name, "colour": meta.home.colour, "abbreviation": meta.home.abbreviation},
        "away": {"name": meta.away.name, "colour": meta.away.colour, "abbreviation": meta.away.abbreviation},
        "home_attacks": meta.home_attacks,
        "tracks": tracks,
        "clock": clock,
        "continuity": np.flatnonzero(~d.continuity).astype(int).tolist(),
        "video": {"url": f"/api/clips/{clip_id}/video", "start": meta.video_start_s,
                  "boxes": f"/api/clips/{clip_id}/boxes" if boxes.exists() else None} if has_video else None,
        **result,
    }
    data = packed.tobytes()
    with _cache_lock:
        _cache[clip_id] = (stamp, info, data)
    return info, data


def _summary(folder: Path) -> dict | None:
    try:
        meta = json.loads((folder / "match.json").read_text())
    except (OSError, ValueError):
        return None
    return {
        "id": folder.name,
        "title": meta.get("title") or folder.name,
        "source": meta.get("source", ""),
        "duration": round(meta.get("n_frames", 0) / meta.get("fps", 25), 1),
        "home": meta.get("home"),
        "away": meta.get("away"),
        "has_video": bool(meta.get("source_video")),
        "modified": (folder / "match.json").stat().st_mtime,
    }


def extract_available() -> tuple[bool, str]:
    try:
        import cv2  # noqa: F401
    except ImportError:
        return False, "OpenCV is not installed in this image."
    if os.environ.get("COURT_REPLAY_INFERENCE"):
        return True, ""  # the inference service runs the detector
    try:
        import rfdetr  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False, "The detector (torch + rfdetr) is not installed. Build the 'full' Docker target to extract footage."
    return True, ""


def create_app() -> FastAPI:
    app = FastAPI(title="court-replay", version=__version__)
    _cache_info: dict = {}
    app.add_middleware(GZipMiddleware, minimum_size=2048)

    # ---------------------------------------------------------------- clips
    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__}

    @app.get("/api/capabilities")
    def capabilities():
        ok, why = extract_available()
        try:
            import cv2  # noqa: F401
            video = True
        except ImportError:
            video = False
        live = ok or LIVE_DETECTOR_FACTORY is not None
        yt_ok, yt_why = youtube.available()
        return {"extract": ok, "extract_detail": why, "live": live, "video": video, "autocal": True,
                "youtube": yt_ok, "youtube_detail": yt_why, "version": __version__, "compute": _compute()}

    def _compute() -> dict:
        """Where heavy work runs: queue backend, inference service, device (cached: torch import is slow)."""
        if "compute" not in _cache_info:
            from .inference.service import device_info

            remote = os.environ.get("COURT_REPLAY_INFERENCE")
            if remote:
                dev = _remote_device(remote)
            else:
                dev = device_info(os.environ.get("COURT_REPLAY_DEVICE") or "auto") if extract_available()[0] else {}
            info = {"queue": get_queue().backend, "inference": "remote" if remote else "local", **dev}
            if remote and not dev:
                return info  # the service may still be starting: ask again next time
            _cache_info["compute"] = info
        return _cache_info["compute"]

    def _remote_device(url: str) -> dict:
        """Device and GPUs the inference service reports (empty if it doesn't answer)."""
        import urllib.request

        try:
            with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=2) as r:
                h = json.loads(r.read())
        except (OSError, ValueError):
            return {}
        return {k: h[k] for k in ("device", "torch", "gpus") if k in h}

    @app.get("/api/clips")
    def list_clips():
        items = [s for f in clips_root().iterdir() if f.is_dir() and not f.name.startswith(".") and (s := _summary(f))]
        return sorted(items, key=lambda s: -s["modified"])

    @app.post("/api/demo")
    def make_demo(seconds: float = Body(120.0, embed=True), seed: int = Body(0, embed=True)):
        if not 1 <= seconds <= 900:
            raise HTTPException(400, "seconds must be between 1 and 900")
        clip = synthetic_clip(seconds=seconds, seed=seed)
        clip_id = f"demo-seed{seed}-{int(seconds)}s"
        clip.save(clips_root() / clip_id)
        _cache.pop(clip_id, None)
        return {"id": clip_id}

    @app.post("/api/import/sportvu")
    async def import_sportvu_route(
        file: UploadFile = File(...),
        period: int | None = Form(None),
        start: float = Form(0.0),
        end: float | None = Form(120.0),
    ):
        data = await file.read()
        try:
            clip = import_sportvu(data, period=period, start=start, end=end)
        except (TrackingFormatError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise HTTPException(400, f"could not read SportVU file: {exc}") from exc
        clip_id = _new_id(clip.meta.title or "sportvu")
        clip.save(clips_root() / clip_id)
        return {"id": clip_id}

    @app.post("/api/import/csv")
    async def import_csv_route(
        file: UploadFile = File(...),
        fps: float = Form(25.0),
        units: str = Form("ft"),
        origin: str = Form("center"),
    ):
        import io

        try:
            clip = import_csv(io.BytesIO(await file.read()), fps=fps, units=units, origin=origin)
        except (TrackingFormatError, ValueError, KeyError) as exc:
            raise HTTPException(400, f"could not read CSV: {exc}") from exc
        clip_id = _new_id(Path(file.filename or "csv").stem)
        clip.save(clips_root() / clip_id)
        return {"id": clip_id}

    @app.get("/api/clips/{clip_id}")
    def get_clip(clip_id: str):
        try:
            info, _ = load_bundle(clip_id)
        except TrackingFormatError as exc:
            raise HTTPException(422, str(exc)) from exc
        return info

    @app.get("/api/clips/{clip_id}/frames.bin")
    def get_frames(clip_id: str):
        _, data = load_bundle(clip_id)
        return Response(data, media_type="application/octet-stream", headers={"Cache-Control": "no-cache"})

    @app.patch("/api/clips/{clip_id}")
    def patch_clip(clip_id: str, body: dict = Body(...)):
        folder = _clip_dir(clip_id)
        clip = Clip.load(folder)
        meta = clip.meta
        if "title" in body:
            meta.title = str(body["title"])[:200]
        for side in ("home", "away"):
            if isinstance(body.get(side), dict):
                cur = getattr(meta, side)
                upd = body[side]
                try:
                    setattr(meta, side, TeamMeta(
                        str(upd.get("name", cur.name))[:80], upd.get("colour", cur.colour),
                        str(upd.get("abbreviation", cur.abbreviation))[:6],
                    ))
                except TrackingFormatError as exc:
                    raise HTTPException(400, str(exc)) from exc
        frames = clip.frames
        for p in body.get("players", []):
            tid = int(p["track_id"])
            existing = next((x for x in meta.players if x.track_id == tid), None)
            if existing is None:
                from .tracking import PlayerMeta

                existing = PlayerMeta(tid, "unknown")
                meta.players.append(existing)
            for key in ("name", "number", "position"):
                if key in p:
                    setattr(existing, key, str(p[key])[:60])
            if p.get("role") in ("home", "away", "referee", "unknown"):
                existing.team = p["role"]
                frames.loc[frames.track_id == tid, "role"] = p["role"]
        Clip(meta, frames, clip.clock).save(folder)
        with _cache_lock:
            _cache.pop(clip_id, None)
        return get_clip(clip_id)

    @app.delete("/api/clips/{clip_id}")
    def delete_clip(clip_id: str):
        folder = _clip_dir(clip_id)
        shutil.rmtree(folder)
        _cache.pop(clip_id, None)
        return {"deleted": clip_id}

    @app.get("/api/clips/{clip_id}/export.csv")
    def export_csv(clip_id: str):
        clip = Clip.load(_clip_dir(clip_id))
        return Response(
            clip.frames.to_csv(index=False),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{clip_id}.csv"'},
        )

    @app.get("/api/clips/{clip_id}/video")
    def clip_video(clip_id: str):
        folder = _clip_dir(clip_id)
        meta = json.loads((folder / "match.json").read_text())
        name = meta.get("source_video")
        if not name or "/" in name or not (folder / name).exists():
            raise HTTPException(404, "no video")
        return FileResponse(folder / name)

    @app.get("/api/clips/{clip_id}/boxes")
    def clip_boxes(clip_id: str):
        import pandas as pd

        path = _clip_dir(clip_id) / "boxes.parquet"
        if not path.exists():
            raise HTTPException(404, "no boxes")
        df = pd.read_parquet(path)
        return {
            "frame": df.frame.astype(int).tolist(),
            "track_id": df.track_id.astype(int).tolist(),
            "box": np.round(df[["x1", "y1", "x2", "y2"]].to_numpy(), 1).ravel().tolist(),
        }

    # ------------------------------------------------------ footage + extract
    @app.get("/api/landmarks")
    def landmarks():
        from .extract.court_model import LANDMARKS

        return [{"name": k, "x": v[0], "y": v[1], "z": v[2], "label": v[3]} for k, v in LANDMARKS.items()]

    @app.post("/api/videos")
    async def upload_video(file: UploadFile = File(...)):
        from .extract.video import probe

        vid = _new_id(Path(file.filename or "video").stem)
        folder = videos_root() / vid
        folder.mkdir(parents=True)
        suffix = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
        if suffix not in (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"):
            shutil.rmtree(folder)
            raise HTTPException(400, "unsupported video type")
        target = folder / f"source{suffix}"
        with open(target, "wb") as out:
            while chunk := await file.read(1 << 20):
                out.write(chunk)
        try:
            info = probe(target)
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(folder)
            raise HTTPException(400, f"could not open video: {exc}") from exc
        info.update({"id": vid, "filename": file.filename, "file": target.name})
        (folder / "info.json").write_text(json.dumps(info))
        # Calibrate in the background so the video is ready to analyse.
        info["autocal_job"] = _start_autocal_job(info)["id"]
        return info

    @app.post("/api/videos/youtube")
    def import_youtube(body: dict = Body(...)):
        """Download a YouTube video in the background; the job ends with a video_id."""
        url = str(body.get("url") or "").strip()
        if not youtube.is_youtube_url(url):
            raise HTTPException(400, "That doesn't look like a YouTube video link.")
        ok, why = youtube.available()
        if not ok:
            raise HTTPException(409, why)
        return get_queue().enqueue("youtube", {"url": url}, message="Looking up the video", url=url,
                                   video_id=None, title=None)

    def _start_autocal_job(info: dict, body: dict | None = None) -> dict:
        body = body or {}
        payload = {"video_id": info["id"], **{k: body[k] for k in ("every_s", "start", "end", "mode") if k in body}}
        return get_queue().enqueue("autocalibrate", payload, message="Waiting to find the court",
                                   video_id=info["id"], title=info.get("filename"))

    @app.post("/api/videos/{vid}/autocalibrate")
    def autocalibrate_video(vid: str, body: dict = Body(default={})):
        """Find the court automatically (a job).

        By default the video is split into camera shots and each wide shot is
        calibrated (saved as shots.json too); with `every_s` frames sampled that
        often are tried instead."""
        _, info = _video(vid)
        return _start_autocal_job(info, body)

    @app.post("/api/videos/{vid}/autocalibrate/{n}")
    def autocalibrate_frame(vid: str, n: int):
        """Find the court in one frame; returns a keyframe for the calibration page."""
        from .extract.autocal import auto_keyframe
        from .extract.calibration import Calibration
        from .extract.video import read_frame

        folder, info = _video(vid)
        if not 0 <= n < max(1, info["n_frames"]):
            raise HTTPException(404, "frame out of range")
        kf = auto_keyframe(read_frame(folder / info["file"], n), n)
        if kf is None:
            raise HTTPException(422, "No court found in this frame: pick a wider shot, or click the landmarks yourself.")
        return Calibration._kf_json(kf)

    def _video(vid: str) -> tuple[Path, dict]:
        folder = videos_root() / _safe(vid)
        if not (folder / "info.json").exists():
            raise HTTPException(404, "no such video")
        return folder, json.loads((folder / "info.json").read_text())

    @app.get("/api/videos")
    def list_videos():
        out = []
        for f in videos_root().iterdir():
            if (f / "info.json").exists():
                info = json.loads((f / "info.json").read_text())
                path = f / info.get("file", "")
                info["size_bytes"] = path.stat().st_size if path.is_file() else 0
                info["added"] = (f / "info.json").stat().st_mtime
                info["calibrated"] = False
                cal = f / "calibration.json"
                if cal.exists():
                    try:
                        kfs = json.loads(cal.read_text()).get("keyframes", [])
                    except ValueError:
                        kfs = []
                    auto = [k for k in kfs if k.get("source") == "auto"]
                    scores = [k["score"] for k in auto if k.get("score") is not None]
                    info.update(calibrated=bool(kfs), keyframes=len(kfs), auto_keyframes=len(auto),
                                calibration_score=round(float(np.mean(scores)), 2) if scores else None)
                shots = _shots_summary(f)
                if shots:
                    info["shots"] = shots
                out.append(info)
        return sorted(out, key=lambda v: -v["added"])

    @app.delete("/api/videos/{vid}")
    def delete_video(vid: str):
        """Remove a stored video. Clips extracted from it keep their own copy."""
        folder, _ = _video(vid)
        from .extract.video import forget

        forget(folder)
        shutil.rmtree(folder)
        return {"deleted": vid}

    @app.get("/api/videos/{vid}")
    def get_video(vid: str):
        folder, info = _video(vid)
        cal = folder / "calibration.json"
        info["calibration"] = json.loads(cal.read_text()) if cal.exists() else None
        info["shots"] = _shots_summary(folder)
        return info

    def _shots_summary(folder: Path) -> dict | None:
        from .extract.shots import load_shots

        try:
            shots = load_shots(folder)
        except (ValueError, KeyError):
            return None
        return shots.summary() if shots else None

    @app.get("/api/videos/{vid}/shots")
    def video_shots(vid: str):
        """The camera shots found in a video: kind (wide, close, unknown), frames and calibration."""
        folder, _ = _video(vid)
        if not (folder / "shots.json").exists():
            raise HTTPException(404, "shots not analysed yet: run auto-calibration")
        data = json.loads((folder / "shots.json").read_text())
        data["summary"] = _shots_summary(folder)
        return data

    @app.post("/api/videos/{vid}/wide_cut")
    def wide_cut_video(vid: str):
        """Save the wide shots of a video as a new stored video (a job)."""
        _, info = _video(vid)
        return get_queue().enqueue("wide_cut", {"video_id": vid}, message="Waiting to cut the wide shots",
                                   video_id=vid, title=info.get("filename"))

    @app.get("/api/videos/{vid}/file")
    def video_file(vid: str):
        folder, info = _video(vid)
        return FileResponse(folder / info["file"])

    @app.get("/api/videos/{vid}/frame/{n}.jpg")
    def video_frame(vid: str, n: int):
        from .extract.video import read_frame_jpeg

        folder, info = _video(vid)
        if not 0 <= n < max(1, info["n_frames"]):
            raise HTTPException(404, "frame out of range")
        return Response(read_frame_jpeg(folder / info["file"], n), media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=3600"})

    @app.put("/api/videos/{vid}/calibration")
    def save_calibration(vid: str, body: dict = Body(...)):
        from .extract.calibration import Calibration

        folder, info = _video(vid)
        try:
            cal = Calibration.from_json({**body, "fps": info["fps"]})
            report = cal.report()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        (folder / "calibration.json").write_text(json.dumps(cal.to_json(), indent=2))
        return {"saved": True, "report": report}

    @app.post("/api/videos/{vid}/extract")
    def start_extract(vid: str, body: dict = Body(default={})):
        ok, why = extract_available()
        if not ok:
            raise HTTPException(409, why)
        folder, info = _video(vid)
        auto = bool(body.get("auto_calibrate"))
        if not auto and not (folder / "calibration.json").exists():
            raise HTTPException(400, "calibrate the video first (or extract with auto_calibrate)")
        return get_queue().enqueue("extract", {"video_id": info["id"], "options": body}, clip_id=None,
                                   video_id=info["id"], title=info.get("filename"))

    @app.get("/api/jobs")
    def list_jobs(kind: str | None = None, active: bool = False, state: str | None = None):
        """Jobs, newest first. `active` keeps running/queued ones and those that ended in the last 30 s."""
        jobs = get_queue().list(kind, active)
        return [j for j in jobs if state is None or j["state"] == state]

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = get_queue().get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job

    @app.delete("/api/jobs/{job_id}")
    def cancel_job(job_id: str):
        """Cancel a queued job, or ask a running one to stop at its next progress report."""
        job = get_queue().cancel(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job

    @app.get("/api/metrics")
    def metrics():
        """Prometheus text: job queue, shared detector batching, live sessions."""
        from .inference.service import shared_stats
        from .metrics import detector_lines, job_lines, live_lines

        lines = job_lines(get_queue().stats()) + detector_lines(shared_stats())
        lines += live_lines([{"id": k, **v} for k, v in list(_live_sessions.items())])
        return Response("".join(lines), media_type="text/plain; version=0.0.4")

    # ----------------------------------------------------------------- live
    DISPLAY_FPS = float(os.environ.get("COURT_REPLAY_DISPLAY_FPS") or 30)

    @app.websocket("/ws/live")
    async def live_socket(ws: WebSocket):
        """Binary JPEG frames in, JSON overlay results out (see docs/live.md)."""
        import cv2

        from .live import LiveSession

        await ws.accept()
        ok, why = extract_available()
        if not ok and LIVE_DETECTOR_FACTORY is None:
            await ws.send_json({"type": "error", "detail": why})
            await ws.close()
            return
        if LIVE_DETECTOR_FACTORY is not None:
            detector = LIVE_DETECTOR_FACTORY()
        else:
            from .inference.service import shared_detector

            detector = shared_detector("nano")
        session = LiveSession(detector=detector)
        sid = uuid.uuid4().hex[:8]
        _live_sessions[sid] = {"fps": 0.0, "proc_ms": 0.0}
        tick = {"t": None}

        def process(image, t=None, shot=None, motion=None):
            result = session.process(image) if t is None else session.process(image, t, shot, motion)
            now = time.monotonic()
            rec = _live_sessions.get(sid)
            if rec is not None:
                if tick["t"] is not None and now > tick["t"]:
                    rec["fps"] = round(0.9 * rec["fps"] + 0.1 / (now - tick["t"]), 2)
                rec["proc_ms"] = round(float(result.get("proc_ms") or 0.0), 1)
            tick["t"] = now
            return result
        stream_task: asyncio.Task | None = None
        send_lock = asyncio.Lock()
        # Server-read streams pause while the user calibrates on a frozen frame,
        # then re-anchor camera tracking on exactly that frame.
        running = asyncio.Event()
        running.set()
        poke = asyncio.Event()  # wakes a stream for a pause, resume or seek
        ctl: dict = {"seek": None, "speed": 1.0, "rebase": False}
        anchor = {"pending": False}

        async def send_json(data):
            async with send_lock:
                await ws.send_json(data)

        async def run_stream(url: str, every: int, title: str | None = None, shots_dir: Path | None = None):
            is_live = False
            if title:
                await send_json({"type": "stream_info", "title": title, "is_live": False, "source": "local"})
            if youtube.is_youtube_url(url):
                await send_json({"type": "status", "detail": "Looking up the YouTube video…"})
                try:
                    meta = await asyncio.to_thread(youtube.resolve_stream, url)
                except youtube.YouTubeError as exc:
                    await send_json({"type": "error", "detail": str(exc)})
                    return
                await send_json({"type": "stream_info", "title": meta["title"], "is_live": meta["is_live"],
                                 "duration": meta["duration"], "source": "youtube"})
                url = meta["url"]
                is_live = bool(meta["is_live"])
            # Every use of the capture runs on this one thread, in order: a read still
            # running when the stream stops then finishes before the release, and
            # the release never blocks the event loop.
            reader = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="stream-read")
            loop = asyncio.get_running_loop()

            def io(fn, *args):
                return loop.run_in_executor(reader, fn, *args)

            try:
                cap = await io(cv2.VideoCapture, url)
            except BaseException:
                reader.shutdown(wait=False)
                raise
            if not cap.isOpened():
                reader.submit(cap.release)
                reader.shutdown(wait=False)
                await send_json({"type": "error", "detail": "could not open the stream"})
                return
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if 1 <= fps <= 120 else 30.0
            n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            seekable = n_total > 0 and not is_live

            def rate() -> float:
                """Frames a second of wall time: slowed playback gives the detector
                more time per frame (a live broadcast can't be slowed)."""
                return fps * (1.0 if is_live else ctl["speed"])
            duration = n_total / fps if seekable else None
            # A stored video sorted into camera shots plays only its wide shots, each
            # starting with its own calibration. The shot list may still be growing
            # (sorting runs in the background): it is re-read as it changes, and the
            # part not sorted yet plays as it is.
            from .extract.shots import load_shots

            wide_only = shots_dir is not None
            shots = None
            shots_seen = {"mtime": None, "checked": 0.0}

            def skipped(shot) -> bool:
                # A finished list with no wide shot at all plays everything.
                if shot is None or shot.kind in ("wide", "pending") or (shots.complete and not shots.wide()):
                    return False
                return True

            async def refresh_shots(force: bool = False) -> None:
                nonlocal shots
                now = time.monotonic()
                if not wide_only or (shots is not None and shots.complete) or (not force and now - shots_seen["checked"] < 2.0):
                    return
                shots_seen["checked"] = now
                path = shots_dir / "shots.json"
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    return
                if mtime == shots_seen["mtime"]:
                    return
                new = await asyncio.to_thread(load_shots, shots_dir)
                if new is None:
                    return
                shots_seen["mtime"], shots = mtime, new
                await send_json({"type": "shots", "complete": new.complete,
                                 "sorted_until": round(new.sorted_frames / fps, 3),
                                 "shots": [{"start": round(x.start / fps, 3), "end": round(x.end / fps, 3), "kind": x.kind}
                                           for x in new.shots]})

            await refresh_shots(force=True)
            if shots is not None:
                more = "" if shots.complete else f" (still sorting: done up to {shots.sorted_frames / fps:.0f} s)"
                await send_json({"type": "status", "detail": f"Playing the wide shots only; close-ups and replays are skipped{more}."})
            # The picture goes out at the source's rate (at most DISPLAY_FPS) whatever
            # the detector manages; the detector always takes the newest frame, and
            # its results follow as they are ready.
            show_every = max(1, round(fps / DISPLAY_FPS))
            last_jpg: bytes | None = None
            last_image = None
            busy: asyncio.Task | None = None
            pos = {"n": 0, "sent": 0.0, "shot": None}  # next frame to read; last position sent; start of the shot we're in

            async def show(image):
                nonlocal last_jpg, last_image
                ok, jpg = await asyncio.to_thread(cv2.imencode, ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                last_jpg, last_image = jpg.tobytes(), image
                async with send_lock:
                    await ws.send_bytes(last_jpg)

            async def analyse(image, t, motion, shot=None):
                result = await asyncio.to_thread(process, image, t, shot, motion)
                await send_json({"type": "result", **result})

            async def position(paused: bool = False, force: bool = False):
                now = time.monotonic()
                if force or now - pos["sent"] >= 0.25:
                    pos["sent"] = now
                    await send_json({"type": "position", "t": round(pos["n"] / fps, 3), "duration": duration,
                                     "seekable": seekable, "paused": paused})

            def shot_calibration(shot):
                if shot is None or not shot.start_homography:
                    return None
                return {"homography": shot.start_homography, "score": shot.score}

            async def go_to(frame: int) -> tuple[int, object] | None:
                """Move the source to `frame` (the next wide shot from there, in
                wide-only mode). Returns (frame, the shot it starts, if any)."""
                shot = shots.at(frame) if shots is not None else None
                if skipped(shot):
                    # On to the next shot that plays: wide, or not sorted yet.
                    nxt = next((x for x in shots.shots if x.start >= frame and not skipped(x)), None)
                    if nxt is not None:
                        frame, shot = nxt.start, nxt
                    elif not shots.complete and shots.n_frames < max(n_total, 1):
                        frame, shot = shots.n_frames, None  # past what has been sorted
                    else:
                        return None
                if shot is not None and shot.kind != "wide":
                    shot = None
                if seekable:
                    frame = max(0, min(frame, n_total - 1))
                    await io(cap.set, cv2.CAP_PROP_POS_FRAMES, frame)
                return frame, (shot if shot is not None and frame == shot.start else None)

            async def jump_to(frame: int) -> bool:
                """Seek (or skip shots): the picture changes, so the session starts over
                from the shot's calibration, or finds the court again."""
                nonlocal busy
                moved = await go_to(frame)
                if moved is None:
                    return False
                frame, starts = moved
                if busy and not busy.done():
                    await busy
                inside = shots.at(frame) if shots is not None else None
                hint = inside.homography if inside is not None and inside.kind == "wide" and inside.homography else None
                await asyncio.to_thread(session.jump, None if hint is None else np.asarray(hint, float))
                pos["n"] = frame
                ok, image = await io(cap.read)
                if not ok:
                    return False
                pos["n"] = frame + 1
                pos["shot"] = None if inside is None else inside.start
                image = fit_width(image)
                await show(image)
                await asyncio.to_thread(session.follow, image)
                await analyse(image, frame / fps, session.take_motion(), shot_calibration(starts))
                if starts is not None:
                    await send_json({"type": "shot", "kind": starts.kind, "start": round(starts.start / fps, 3),
                                     "end": round(starts.end / fps, 3)})
                return True

            def fit_width(image):
                h, w = image.shape[:2]
                return cv2.resize(image, (1280, int(h * 1280 / w))) if w > 1280 else image

            try:
                if shots is not None and skipped(shots.at(0)):
                    if not await jump_to(0):
                        await send_json({"type": "ended"})
                        return
                follow_every = max(1, round(fps / 30))
                clock = time.monotonic() - pos["n"] / rate()
                while True:
                    if not running.is_set() or ctl["seek"] is not None:
                        # Paused (or a seek asked for): show where we are, wait for
                        # resume; seeks while paused show their frame straight away.
                        if busy and not busy.done():
                            await busy
                        if not running.is_set():
                            async with send_lock:
                                if last_jpg is not None:
                                    await ws.send_bytes(last_jpg)
                                await ws.send_json({"type": "paused"})
                            await position(paused=True, force=True)
                        while True:
                            if ctl["seek"] is not None:
                                target, ctl["seek"] = ctl["seek"], None
                                if seekable and not await jump_to(int(round(target * fps))):
                                    await send_json({"type": "ended"})
                                    return
                                await position(paused=not running.is_set(), force=True)
                            if running.is_set():
                                break
                            poke.clear()
                            try:  # paused: still pick up shots sorted meanwhile, for the seek bar
                                await asyncio.wait_for(poke.wait(), 2.0)
                            except asyncio.TimeoutError:
                                await refresh_shots()
                        if anchor["pending"] and last_image is not None:
                            anchor["pending"] = False
                            session.take_motion()  # calibrated on this very frame
                            await analyse(last_image, pos["n"] / fps, (np.eye(3), False))
                        clock = time.monotonic() - pos["n"] / rate()
                        await position(force=True)
                    n = pos["n"]
                    # Keep to real time: drop frames we are behind on (grab skips
                    # decoding), and wait when a file or VOD runs ahead of the clock.
                    if ctl["rebase"]:  # the speed changed: carry on from here at the new rate
                        ctl["rebase"] = False
                        clock = time.monotonic() - n / rate()
                    behind = (time.monotonic() - clock) - n / rate()
                    await refresh_shots()
                    here = shots.at(n) if shots is not None else None
                    if behind > 2 / rate() and not (here is not None and here.start == n):  # never drop a shot's first frame
                        ok = await io(cap.grab)
                        if not ok:
                            await send_json({"type": "ended"})
                            return
                        pos["n"] = n + 1
                        continue
                    if behind < 0:
                        try:  # sleep, but wake for a pause or a seek
                            await asyncio.wait_for(poke.wait(), -behind)
                            poke.clear()
                            continue
                        except asyncio.TimeoutError:
                            pass
                    if skipped(here):
                        # Skip the close-ups, replays, crowd: on to the next wide shot,
                        # with no wait for the time skipped.
                        if not await jump_to(n):
                            await send_json({"type": "ended"})
                            return
                        clock = time.monotonic() - pos["n"] / rate()
                        await position(force=True)
                        continue
                    ok, image = await io(cap.read)
                    if not ok:
                        if busy:
                            await busy
                        await send_json({"type": "ended"})
                        return
                    pos["n"] = n + 1
                    image = fit_width(image)
                    if n % show_every == 0:
                        await show(image)
                    starts = None
                    here_start = None if here is None else here.start
                    entering = here_start != pos["shot"]
                    pos["shot"] = here_start
                    if entering and here is not None and here.kind == "wide":
                        # Into the next wide shot (a cut): from its first frame with its
                        # own calibration; if that frame was missed, from a good guess.
                        if here.start == n and here.start_homography:
                            starts = here
                        else:
                            if busy and not busy.done():
                                await busy
                            hint = np.asarray(here.homography, float) if here.homography else None
                            await asyncio.to_thread(session.jump, hint)
                    # Follow the camera on every frame (at most 30 a second), so fast
                    # pans between the frames the detector gets don't lose the court.
                    analysing = starts is not None or (n % every == 0 and (busy is None or busy.done()))
                    if analysing or n % follow_every == 0:
                        await asyncio.to_thread(session.follow, image)
                    if starts is not None:
                        # A new wide shot: process this very frame, with the shot's calibration.
                        if busy and not busy.done():
                            await busy
                        busy = asyncio.create_task(analyse(image, n / fps, session.take_motion(),
                                                           shot_calibration(starts)))
                        await send_json({"type": "shot", "kind": starts.kind, "start": round(starts.start / fps, 3),
                                         "end": round(starts.end / fps, 3)})
                    elif n % every == 0 and (busy is None or busy.done()):
                        if busy is not None:
                            busy.result()  # surface an error from the last frame
                        busy = asyncio.create_task(analyse(image, n / fps, session.take_motion()))
                    await position()
            finally:
                if busy and not busy.done():
                    busy.cancel()
                reader.submit(cap.release)
                reader.shutdown(wait=False)

        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    if stream_task and not stream_task.done():
                        continue  # the server is reading its own stream
                    image = cv2.imdecode(np.frombuffer(msg["bytes"], np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        await send_json({"type": "error", "detail": "could not decode frame"})
                        continue
                    result = await asyncio.to_thread(process, image)
                    await send_json({"type": "result", **result})
                    continue
                try:
                    data = json.loads(msg.get("text") or "{}")
                except ValueError:
                    continue
                kind = data.get("type")
                try:
                    if kind == "calibrate":
                        r = session.calibrate(data["points"], int(data["width"]), int(data["height"]))
                        if stream_task and not stream_task.done():
                            anchor["pending"] = True
                        await send_json({"type": "calibrated", **r})
                    elif kind == "autocalibrate":
                        session.auto = bool(data.get("on", True))
                        await send_json({"type": "autocalibrate", "on": session.auto})
                    elif kind == "pause":
                        running.clear()
                        poke.set()
                    elif kind == "resume":
                        running.set()
                        poke.set()
                    elif kind == "seek":
                        ctl["seek"] = max(0.0, float(data["t"]))
                        poke.set()
                    elif kind == "speed":
                        ctl["speed"] = min(1.0, max(0.1, float(data.get("speed", 1.0))))
                        ctl["rebase"] = True
                        poke.set()
                        await send_json({"type": "speed", "speed": ctl["speed"]})
                    elif kind == "seek_hint":
                        pass  # the browser seeked its own video: the motion tracker sees a cut
                    elif kind == "record":
                        session.recording = bool(data.get("on"))
                        await send_json({"type": "recording", "on": session.recording})
                    elif kind == "reset":
                        session.reset_stats()
                        await send_json({"type": "reset"})
                    elif kind == "save":
                        clip = session.to_clip(str(data.get("title") or "Live session")[:120])
                        clip_id = _new_id("live")
                        clip.save(clips_root() / clip_id)
                        await send_json({"type": "saved", "id": clip_id})
                    elif kind == "stream":
                        if stream_task:
                            stream_task.cancel()
                        running.set()
                        anchor["pending"] = False
                        ctl["seek"] = None
                        if data.get("video_id"):
                            folder, info = _video(str(data["video_id"]))
                            stream_task = asyncio.create_task(run_stream(
                                str(folder / info["file"]), max(1, int(data.get("every", 1))),
                                title=info.get("filename") or info["id"],
                                shots_dir=folder if data.get("wide_only", True) else None))
                            continue
                        url = str(data.get("url", ""))
                        if not re.match(r"^(rtsp|rtmp|https?|udp|srt)://", url):
                            raise ValueError("stream URL must be a YouTube link or start with rtsp://, rtmp://, "
                                             "http(s)://, udp:// or srt://")
                        stream_task = asyncio.create_task(run_stream(url, max(1, int(data.get("every", 1)))))
                    elif kind == "stop_stream" and stream_task:
                        stream_task.cancel()
                        stream_task = None
                        running.set()
                except (ValueError, KeyError) as exc:
                    await send_json({"type": "error", "detail": str(exc)})
                except HTTPException as exc:
                    await send_json({"type": "error", "detail": str(exc.detail)})
        except WebSocketDisconnect:
            pass
        finally:
            _live_sessions.pop(sid, None)
            if stream_task:
                stream_task.cancel()

    @app.exception_handler(TrackingFormatError)
    def _format_error(_, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app


app = create_app()
