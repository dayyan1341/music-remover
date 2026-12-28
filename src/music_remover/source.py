"""Finds the sound of a file, stream or YouTube video and reads it in 3 s pieces."""
import logging
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

import numpy as np

from .cleaner import PIECE, RATE

_BYTES = PIECE * 8  # two float32 channels
_SECONDS = PIECE // RATE
STALL_SECONDS = 25  # torrents can pause for a while without being dead


class SourceError(Exception):
    pass


@dataclass(frozen=True)
class Source:
    url: str
    stream: int = -1  # FFmpeg's stream index; -1 = the first sound track
    ffmpeg_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class YouTube:
    title: str
    duration: float
    video_url: str
    user_agent: str
    sound: Source


def is_youtube(url: str) -> bool:
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and (
        host in ("youtube.com", "youtu.be") or host.endswith(".youtube.com"))


def find_youtube(url: str) -> YouTube:
    import yt_dlp  # slow to import, and only YouTube needs it

    options = {
        "format": "bv*[height<=1080]+ba/b",
        "js_runtimes": {"node": {}},
        "noplaylist": True,
        # a channel or playlist must not be looked up video by video
        "extract_flat": "in_playlist",
        "playlist_items": "1",
        "logger": logging.getLogger("yt_dlp"),  # there is no console to print to
    }
    try:
        with yt_dlp.YoutubeDL(options) as y:
            info = y.extract_info(url, download=False)
        if "entries" in info:
            raise SourceError("this is a list of videos, open one of them")
        parts = info.get("requested_formats") or [info]
        video, sound = parts[0], parts[-1]
        # YouTube refuses the addresses until this moment
        time.sleep(max(0, max(p.get("available_at") or 0 for p in parts) - time.time()))
        headers = "".join(f"{k}: {v}\r\n" for k, v in sound["http_headers"].items())
        return YouTube(
            title=info["title"],
            duration=float(info["duration"]),
            video_url=video["url"],
            user_agent=video["http_headers"]["User-Agent"],
            # YouTube stalls or refuses when asked for a whole file at once
            sound=Source(sound["url"], ffmpeg_args=("-request_size", "1048576", "-headers", headers)),
        )
    except yt_dlp.utils.YoutubeDLError as e:
        raise SourceError(str(e).splitlines()[0]) from e
    except (KeyError, TypeError) as e:  # live or upcoming: no length or no plain address
        raise SourceError("this video can't be read") from e


class PieceReader:
    """read() from one thread at a time; interrupt() and close() from any."""

    def __init__(self, source: Source, duration: float, refresh: Callable[[], Source] | None = None):
        self._source, self._duration, self._refresh = source, duration, refresh
        self._ffmpeg = None
        self._next = 0  # the piece FFmpeg will deliver next
        self._kept: dict[int, np.ndarray] = {}
        self._stops = 0
        self._closed = False
        self._lock = threading.Lock()  # guards starting and killing FFmpeg

    def read(self, k: int) -> np.ndarray:
        """Piece k: [PIECE, 2] float32"""
        if k in self._kept:
            return self._kept[k]
        stops = self._stops
        for attempt in range(3):
            if attempt:
                time.sleep(0.3 * attempt)
            if attempt == 2 and self._refresh:
                self._source = self._refresh()
            ffmpeg = self._ffmpeg
            if ffmpeg is None or self._next != k:
                ffmpeg = self._start(k, stops)
            data = ffmpeg.stdout.read(_BYTES)
            if self._closed or self._stops != stops:
                self._stop()
                raise SourceError("interrupted")
            if len(data) == _BYTES or self._ended_normally(ffmpeg, k):
                self._next = k + 1
                piece = np.frombuffer(data.ljust(_BYTES, b"\0"), "f4").reshape(-1, 2)
                self._kept[k] = piece
                while len(self._kept) > 4:
                    del self._kept[next(iter(self._kept))]
                return piece
            self._stop()
        raise SourceError("no sound arrived")

    def interrupt(self) -> None:
        """Make a read that is waiting for data give up."""
        self._stops += 1
        self._stop()

    def close(self) -> None:
        self._closed = True
        self._stop()

    def _ended_normally(self, ffmpeg, k):
        # a sound track may end a little before its picture; much earlier means a dropped connection
        return ffmpeg.wait() == 0 and (k + 1) * _SECONDS > self._duration - 60

    def _start(self, k, stops):
        self._stop()
        # FFmpeg can lose part of the first block after a seek, so seek 1 s early and trim to the exact moment
        early, trim = (["-ss", str(k * _SECONDS - 1)], ["-ss", "1"]) if k else ([], [])
        # without a limit FFmpeg waits for ever on a connection that went quiet
        limit = ["-rw_timeout", str(STALL_SECONDS * 1_000_000)] if self._source.url.startswith("http") else []
        stream = f"0:{self._source.stream}" if self._source.stream >= 0 else "0:a:0"
        with self._lock:
            if self._closed or self._stops != stops:
                raise SourceError("interrupted")
            try:
                ffmpeg = self._ffmpeg = subprocess.Popen(
                    ["ffmpeg", "-v", "error", *limit, *self._source.ffmpeg_args, *early, "-i", self._source.url, *trim,
                     # silence where the track starts late or has a gap, so the rest keeps its place
                     "-map", stream, "-vn", "-af", "aresample=async=1:first_pts=0",
                     "-ac", "2", "-ar", str(RATE), "-f", "f32le", "-"],
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW)
            except OSError as e:
                raise SourceError(f"FFmpeg can't be started: {e}") from e
        self._next = k
        return ffmpeg

    def _stop(self):
        with self._lock:
            if self._ffmpeg:
                self._ffmpeg.kill()
                self._ffmpeg.wait()
                self._ffmpeg = None
