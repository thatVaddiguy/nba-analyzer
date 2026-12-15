"""HTTP API + static web viewer."""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import __version__, youtube
from .importers import import_csv, import_sportvu
from .stats import analyse
from .synthetic import synthetic_clip
from .tracking import Clip, TeamMeta, TrackingFormatError, data_dir

WEB = Path(__file__).parent / "web"
_ID = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_cache: dict[str, tuple[float, dict, bytes]] = {}
_cache_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_executor = ThreadPoolExecutor(max_workers=1)
_downloads = ThreadPoolExecutor(max_workers=2)
# Tests (or custom deployments) can swap in another detector factory for live mode.
LIVE_DETECTOR_FACTORY = None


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
    try:
        import rfdetr  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False, "The detector (torch + rfdetr) is not installed. Build the 'full' Docker target to extract footage."
    return True, ""


def create_app() -> FastAPI:
    app = FastAPI(title="court-replay", version=__version__)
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
                "youtube": yt_ok, "youtube_detail": yt_why, "version": __version__}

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
        info["autocal_job"] = _start_autocal_job(folder, info)["id"]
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
        job_id = uuid.uuid4().hex[:10]
        job = {"id": job_id, "kind": "youtube", "state": "queued", "progress": 0.0,
               "message": "Looking up the video", "video_id": None, "url": url, "title": None,
               "started": time.time()}
        _jobs[job_id] = job

        def run():
            from .extract.video import probe

            job["state"] = "running"
            vid = _new_id("youtube")
            folder = videos_root() / vid

            def progress(fraction: float, message: str):
                job["progress"], job["message"] = round(float(fraction), 3), message

            try:
                got = youtube.download(url, folder, lambda f, m: progress(0.75 * f, m))
                info = probe(got["path"])
                info.update({"id": vid, "filename": got["title"], "file": got["path"].name,
                             "source_url": got["webpage_url"], "source": "youtube"})
                (folder / "info.json").write_text(json.dumps(info))
                job["title"] = got["title"]
                # Calibration step: find the court so the video is ready to analyse.
                try:
                    result = _autocalibrate(folder, info, lambda f, m: progress(0.75 + 0.25 * f, m))
                except Exception:  # noqa: BLE001 - the download itself succeeded
                    traceback.print_exc()
                    result = None
                job.update(state="done", progress=1.0, video_id=vid, title=got["title"], calibration=result,
                           message="Downloaded and calibrated" if result and result["found"] else
                           "Downloaded (no court found automatically: calibrate by hand)")
            except Exception as exc:  # noqa: BLE001
                shutil.rmtree(folder, ignore_errors=True)
                if not isinstance(exc, youtube.YouTubeError):
                    traceback.print_exc()
                job.update(state="error", message=str(exc) or type(exc).__name__)

        _downloads.submit(run)
        return job

    def _autocalibrate(folder: Path, info: dict, progress, every_s: float = 4.0, start: float = 0.0,
                       end: float | None = None) -> dict:
        """Find the court in sampled frames and merge the keyframes into calibration.json.

        Clicked (manual) keyframes are kept and win over automatic ones within a second.
        """
        from .extract.autocal import calibrate_video
        from .extract.calibration import Calibration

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

    def _start_autocal_job(folder: Path, info: dict, body: dict | None = None) -> dict:
        body = body or {}
        job_id = uuid.uuid4().hex[:10]
        job = {"id": job_id, "kind": "autocalibrate", "state": "queued", "progress": 0.0,
               "message": "Waiting to find the court", "video_id": info["id"], "title": info.get("filename"),
               "started": time.time()}
        _jobs[job_id] = job

        def run():
            job["state"] = "running"

            def progress(fraction: float, message: str):
                job["progress"], job["message"] = round(float(fraction), 3), message

            try:
                result = _autocalibrate(folder, info, progress, float(body.get("every_s") or 4.0),
                                        float(body.get("start") or 0.0), body.get("end"))
                job.update(state="done", progress=1.0, result=result,
                           message=f"Court found in {result['found']} of {result['tried']} sampled frames")
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                job.update(state="error", message=f"{type(exc).__name__}: {exc}")

        _downloads.submit(run)
        return job

    @app.post("/api/videos/{vid}/autocalibrate")
    def autocalibrate_video(vid: str, body: dict = Body(default={})):
        """Find the court automatically in frames sampled every `every_s` seconds (a job)."""
        folder, info = _video(vid)
        return _start_autocal_job(folder, info, body)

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
        job_id = uuid.uuid4().hex[:10]
        job = {"id": job_id, "kind": "extract", "state": "queued", "progress": 0.0, "message": "Queued", "clip_id": None,
               "started": time.time()}
        _jobs[job_id] = job

        def run():
            from .extract.calibration import Calibration
            from .extract.pipeline import ExtractOptions, extract

            job["state"] = "running"

            def progress(fraction: float, message: str):
                job["progress"], job["message"] = round(float(fraction), 3), message

            try:
                path = folder / "calibration.json"
                cal = Calibration.from_json(json.loads(path.read_text())) if path.exists() else None
                opts = ExtractOptions(
                    start=float(body.get("start") or 0), end=body.get("end"),
                    stride=int(body.get("stride") or 1),
                    home_name=str(body.get("home_name") or "Home"),
                    away_name=str(body.get("away_name") or "Away"),
                    detector_size=str(body.get("detector") or "nano"),
                    home_attacks=body.get("home_attacks") or None,
                    auto_calibrate=auto,
                )
                clip_id = _new_id(Path(info.get("filename") or vid).stem)
                extract(folder / info["file"], cal, clips_root() / clip_id, opts, progress)
                job.update(state="done", progress=1.0, message="Done", clip_id=clip_id)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                job.update(state="error", message=f"{type(exc).__name__}: {exc}")

        _executor.submit(run)
        return job

    @app.get("/api/jobs")
    def list_jobs(kind: str | None = None, active: bool = False):
        jobs = [j for j in _jobs.values() if (kind is None or j.get("kind") == kind)
                and (not active or j["state"] in ("queued", "running") or time.time() - j["started"] < 30)]
        return sorted(jobs, key=lambda j: -j["started"])

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job

    # ----------------------------------------------------------------- live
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
        session = LiveSession(detector=LIVE_DETECTOR_FACTORY() if LIVE_DETECTOR_FACTORY else None)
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
            last_jpg: bytes | None = None
            last_image = None

            async def process_and_send(image):
                nonlocal last_jpg, last_image
                result = await asyncio.to_thread(session.process, image, n / fps)
                ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                last_jpg, last_image = jpg.tobytes(), image
                async with send_lock:
                    await ws.send_bytes(last_jpg)
                    await ws.send_json({"type": "result", **result})

            try:
                n = 0
                clock = time.monotonic()
                while True:
                    if not running.is_set():
                        # Show the frame we stopped on, then wait for the calibration.
                        async with send_lock:
                            if last_jpg is not None:
                                await ws.send_bytes(last_jpg)
                            await ws.send_json({"type": "paused"})
                        await running.wait()
                        if anchor["pending"] and last_image is not None:
                            anchor["pending"] = False
                            await process_and_send(last_image)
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
                        await send_json({"type": "ended"})
                        return
                    n += 1
                    if n % every:
                        continue
                    h, w = image.shape[:2]
                    if w > 1280:
                        image = cv2.resize(image, (1280, int(h * 1280 / w)))
                    await process_and_send(image)
            finally:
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
                    result = await asyncio.to_thread(session.process, image)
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
            if stream_task:
                stream_task.cancel()

    @app.exception_handler(TrackingFormatError)
    def _format_error(_, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app


app = create_app()
