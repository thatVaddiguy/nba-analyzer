"""YouTube links as a video source, through yt-dlp.

Two uses:
* ``resolve_stream(url)``: the direct media URL for a video or live stream, which
  OpenCV can read frame by frame for the live overlay without downloading.
* ``download(url, folder)``: save the video (no audio track: it isn't needed)
  so it can be calibrated and extracted into a full replay.

YouTube needs a JavaScript runtime for yt-dlp to read its formats: the ``deno``
package on PyPI provides one. YouTube may also ask servers (cloud machines
especially) to "sign in to confirm you're not a bot"; point
``COURT_REPLAY_YTDLP_COOKIES`` at a Netscape cookies.txt exported from a
browser to get past that.

Only analyse videos you have the rights to use: downloading is against
YouTube's terms of service unless the owner permits it.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path

# Prefer H.264 at ≤ 720p: OpenCV and every browser decode it, and 720p is plenty
# for detection. Video-only formats are a single file, so no ffmpeg merge step.
FORMAT = (
    "bestvideo[vcodec^=avc1][height<=720]/best[vcodec^=avc1][height<=720]"
    "/bestvideo[ext=mp4][height<=720]/best[ext=mp4][height<=720]"
    "/bestvideo[height<=720]/best[height<=720]/best"
)

_YOUTUBE = re.compile(
    r"^https?://(?:(?:www|m|music)\.)?(?:youtube\.com/(?:watch\?|shorts/|live/|embed/)|youtu\.be/)[^\s]+$",
    re.IGNORECASE,
)


class YouTubeError(RuntimeError):
    """A readable reason the link could not be used."""


def is_youtube_url(url: str) -> bool:
    return bool(_YOUTUBE.match((url or "").strip()))


def max_minutes() -> float:
    try:
        return float(os.environ.get("COURT_REPLAY_YOUTUBE_MAX_MINUTES", "240"))
    except ValueError:
        return 240.0


def available() -> tuple[bool, str]:
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        return False, "yt-dlp is not installed (pip install 'yt-dlp[default]' deno)."
    return True, ""


def _options(**extra) -> dict:
    opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "format": FORMAT,
        "socket_timeout": 20,
    }
    try:
        import deno

        opts["js_runtimes"] = {"deno": {"path": deno.find_deno_bin()}}
    except Exception:  # noqa: BLE001 - fall back to a deno on PATH, if any
        pass
    cookies = os.environ.get("COURT_REPLAY_YTDLP_COOKIES")
    if cookies and Path(cookies).is_file():
        opts["cookiefile"] = cookies
    opts.update(extra)
    return opts


def _friendly(exc: Exception) -> YouTubeError:
    text = re.sub(r"\x1b\[[0-9;]*m", "", str(exc)).replace("ERROR: ", "")
    if "confirm you" in text and "bot" in text:
        return YouTubeError(
            "YouTube asked this server to sign in to prove it isn't a bot. Export your "
            "browser's YouTube cookies to cookies.txt, put it in the data folder and set "
            "COURT_REPLAY_YTDLP_COOKIES=/data/cookies.txt, or use Live overlay → Screen / tab "
            "with the video playing in another tab.")
    if "not made this video available in your country" in text or "geo restriction" in text.lower():
        return YouTubeError("That video is blocked in the server's country. Download it on a machine where it "
                            "plays and upload the file with “Broadcast footage” instead.")
    if "Private video" in text or "members-only" in text.lower():
        return YouTubeError("That video is private or members-only.")
    if any(k in text for k in ("Failed to resolve", "Name or service not known", "timed out",
                               "Connection refused", "Unable to connect", "Network is unreachable")):
        return YouTubeError("Couldn't reach YouTube from the server: check its internet connection.")
    if "Unsupported URL" in text or "is not a valid URL" in text:
        return YouTubeError("That doesn't look like a YouTube video link.")
    return YouTubeError(text.split("\n")[0][:400] or type(exc).__name__)


def _extract(url: str, download: bool = False, **extra) -> dict:
    if not is_youtube_url(url):
        raise YouTubeError("That doesn't look like a YouTube video link.")
    ok, why = available()
    if not ok:
        raise YouTubeError(why)
    import yt_dlp

    try:
        with yt_dlp.YoutubeDL(_options(**extra)) as ydl:
            return ydl.extract_info(url.strip(), download=download) or {}
    except YouTubeError:
        raise
    except Exception as exc:  # noqa: BLE001 - yt-dlp raises many types
        raise _friendly(exc) from exc


def _media_url(info: dict) -> str | None:
    if info.get("url"):
        return info["url"]
    for f in info.get("requested_formats") or []:
        if f.get("vcodec") not in (None, "none") and f.get("url"):
            return f["url"]
    return None


def resolve_stream(url: str) -> dict:
    """Direct media URL plus title, duration, fps and whether it is live."""
    info = _extract(url)
    media = _media_url(info)
    if not media:
        raise YouTubeError("YouTube returned no playable video format for that link.")
    return {
        "url": media,
        "title": info.get("title") or "YouTube video",
        "is_live": bool(info.get("is_live")),
        "duration": info.get("duration"),
        "fps": info.get("fps"),
        "height": info.get("height"),
        "webpage_url": info.get("webpage_url") or url,
    }


def download(url: str, folder: Path, progress: Callable[[float, str], None] | None = None) -> dict:
    """Save the video into ``folder`` as ``source.<ext>``; returns title and path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meta = _extract(url)
    if meta.get("is_live"):
        raise YouTubeError("That is a live stream: open it in Live overlay instead of importing it.")
    duration = meta.get("duration") or 0
    if duration and duration > max_minutes() * 60:
        raise YouTubeError(
            f"The video is {duration / 60:.0f} minutes long; the limit is {max_minutes():.0f} "
            "(set COURT_REPLAY_YOUTUBE_MAX_MINUTES to change it).")

    def hook(d: dict):
        if progress is None:
            return
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            frac = done / total if total else 0.0
            mb = done / 1e6
            progress(min(0.99, frac), f"Downloading {mb:.0f} MB" + (f" of {total / 1e6:.0f}" if total else ""))
        elif d.get("status") == "finished":
            progress(0.99, "Download finished")

    info = _extract(url, download=True, outtmpl=str(folder / "source.%(ext)s"),
                    progress_hooks=[hook], overwrites=True)
    files = sorted(p for p in folder.glob("source.*") if p.suffix not in (".part", ".ytdl", ".json"))
    if not files:
        raise YouTubeError("The download finished but no video file was written.")
    return {
        "path": files[0],
        "title": info.get("title") or meta.get("title") or "YouTube video",
        "webpage_url": info.get("webpage_url") or url,
        "duration": info.get("duration") or duration,
    }
