"""HTTP API + static web viewer."""

from __future__ import annotations

import asyncio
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
        payload = {"video_id": info["id"], **{k: body[k] for k in ("every_s", "start", "end") if k in body}}
        return get_queue().enqueue("autocalibrate", payload, message="Waiting to find the court",
                                   video_id=info["id"], title=info.get("filename"))

    @app.post("/api/videos/{vid}/autocalibrate")
    def autocalibrate_video(vid: str, body: dict = Body(default={})):
        """Find the court automatically in frames sampled every `every_s` seconds (a job)."""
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
        return info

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

        def process(image, t=None):
            result = session.process(image) if t is None else session.process(image, t)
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
        anchor = {"pending": False}

        async def send_json(data):
            async with send_lock:
                await ws.send_json(data)

        async def run_stream(url: str, every: int, title: str | None = None):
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
            cap = await asyncio.to_thread(cv2.VideoCapture, url)
            if not cap.isOpened():
                await send_json({"type": "error", "detail": "could not open the stream"})
                return
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = fps if 1 <= fps <= 120 else 30.0
            # The picture goes out at the source's rate (at most DISPLAY_FPS) whatever
            # the detector manages; the detector always takes the newest frame, and
            # its results follow as they are ready.
            show_every = max(1, round(fps / DISPLAY_FPS))
            last_jpg: bytes | None = None
            last_image = None
            busy: asyncio.Task | None = None

            async def show(image):
                nonlocal last_jpg, last_image
                ok, jpg = await asyncio.to_thread(cv2.imencode, ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                last_jpg, last_image = jpg.tobytes(), image
                async with send_lock:
                    await ws.send_bytes(last_jpg)

            async def analyse(image, t):
                result = await asyncio.to_thread(process, image, t)
                await send_json({"type": "result", **result})

            try:
                n = 0
                clock = time.monotonic()
                while True:
                    if not running.is_set():
                        # Show the frame we stopped on, then wait for the calibration.
                        if busy:
                            await busy
                        async with send_lock:
                            if last_jpg is not None:
                                await ws.send_bytes(last_jpg)
                            await ws.send_json({"type": "paused"})
                        await running.wait()
                        if anchor["pending"] and last_image is not None:
                            anchor["pending"] = False
                            await analyse(last_image, n / fps)
                        clock = time.monotonic() - n / fps
                    # Keep to real time: drop frames we are behind on (grab skips
                    # decoding), and wait when a file or VOD runs ahead of the clock.
                    behind = (time.monotonic() - clock) - n / fps
                    if behind > 2 / fps:
                        ok = await asyncio.to_thread(cap.grab)
                        if not ok:
                            await send_json({"type": "ended"})
                            return
                        n += 1
                        continue
                    if behind < 0:
                        await asyncio.sleep(-behind)
                    ok, image = await asyncio.to_thread(cap.read)
                    if not ok:
                        if busy:
                            await busy
                        await send_json({"type": "ended"})
                        return
                    n += 1
                    h, w = image.shape[:2]
                    if w > 1280:
                        image = cv2.resize(image, (1280, int(h * 1280 / w)))
                    if n % show_every == 0:
                        await show(image)
                    if n % every == 0 and (busy is None or busy.done()):
                        if busy is not None:
                            busy.result()  # surface an error from the last frame
                        busy = asyncio.create_task(analyse(image, n / fps))
            finally:
                if busy and not busy.done():
                    busy.cancel()
                cap.release()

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
                    elif kind == "resume":
                        running.set()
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
                        if data.get("video_id"):
                            folder, info = _video(str(data["video_id"]))
                            stream_task = asyncio.create_task(run_stream(
                                str(folder / info["file"]), max(1, int(data.get("every", 1))),
                                title=info.get("filename") or info["id"]))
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
