"""The player: mpv's window, with a cleaned sound track added to whatever it opens."""
import ctypes
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

from .cleaner import RATE, Cleaner, CleanerError
from .mpv import Mpv, MpvError
from .source import PieceReader, Source, SourceError, YouTube, find_youtube, is_youtube
from .track import Track

MODEL = Path(__file__).parents[2] / "vendor" / "tiger_music.onnx"
CLEANED, ORIGINAL = "Music removed", "Original"

OPTIONS = {
    "osc": "yes", "input_default_bindings": "yes", "input_vo_keyboard": "yes",
    "idle": "yes", "force_window": "yes", "title": "${media-title}",
    "ytdl": "no",  # mpv's own YouTube handling would take the link before ours
    "hr_seek": "yes", "cache": "yes", "cache_secs": 30,
    # our tracks are plain samples; without this mpv studies 30 s of them before playing
    "audio_demuxer": "+rawaudio", "demuxer_rawaudio_rate": RATE,
    "demuxer_rawaudio_channels": 2, "demuxer_rawaudio_format": "s16le",
}


@dataclass
class _Added:
    """One of our tracks inside mpv"""
    track: Track
    id: str  # mpv's number for it
    stream: int


class Player:
    def __init__(self, load_cleaner: Callable[[], Cleaner], **mpv_options):
        self._mpv = Mpv(**{**OPTIONS, **mpv_options})
        self._cleaner: Future = Future()
        threading.Thread(target=self._load, args=(load_cleaner,), daemon=True).start()
        self._clean: _Added | None = None
        self._original: _Added | None = None  # only YouTube needs one; files bring their own
        self._original_id: str | None = None  # the track that "original sound" means
        self._want_clean = True
        self._youtube: YouTube | None = None
        self._failed_to_find = False
        for hook in ("on_load", "on_preloaded"):
            self._mpv.add_hook(hook)
        self._mpv.observe("aid")
        self._mpv.command("keybind", "c", "script-message toggle")
        self._mpv.command("keybind", "ctrl+v", "script-message paste")

    def open(self, target: str) -> None:
        self._mpv.command("loadfile", target)

    def paste(self, text: str) -> None:
        text = text.strip().strip('"')
        if text.startswith(("http://", "https://")) or _is_file(text):
            self.open(text)
        else:
            self._say("Nothing to open in the clipboard")

    def run(self) -> None:
        """Until the window is closed"""
        try:
            for event, data in self._mpv.events():
                if event == "hook":
                    try:
                        (self._on_load if data["name"] == "on_load" else self._on_preloaded)()
                    finally:
                        self._mpv.continue_hook(data["id"])
                elif event == "property":
                    self._on_track_change()
                elif event == "message":
                    self._on_message(*data["args"])
                elif event == "end-file" and data["reason"] == "error" and not self._failed_to_find:
                    self._say("Can't open this")
        finally:
            self._close_tracks()
            self._mpv.close()

    def _load(self, load_cleaner):
        try:
            self._cleaner.set_result(load_cleaner())
        except CleanerError:
            self._cleaner.set_result(None)
        except BaseException as e:
            self._cleaner.set_exception(e)

    def _on_load(self):
        self._close_tracks()
        self._want_clean, self._youtube, self._failed_to_find = True, None, False
        url = self._mpv.get("path") or ""
        if not is_youtube(url):
            return
        self._say("Finding video...")
        try:
            v = self._youtube = find_youtube(url)
        except SourceError as e:
            self._failed_to_find = True
            self._say(f"Can't open this video: {e}")
            return
        self._mpv.set("stream-open-filename", v.video_url)
        for name, value in (("user-agent", v.user_agent), ("force-media-title", v.title),
                            ("stream-lavf-o", "request_size=10485760")):
            self._mpv.set("file-local-options/" + name, value)

    def _on_preloaded(self):
        own = self._own_sound_tracks()
        if self._youtube:
            duration, stream = self._youtube.duration, -1
        elif own:
            duration = float(self._mpv.get("duration") or 0)
            # the one mpv would pick by itself
            self._original_id, stream = next((t[:2] for t in own if t[2]), own[0][:2])
        else:
            return  # a video without sound
        if self._youtube:
            self._original = self._add(ORIGINAL, None, duration, stream, "auto")
            self._original_id = self._original.id
        if duration <= 0:
            self._say("Can't clean this stream, playing original sound")
        elif not self._cleaner.result():
            self._say("No usable graphics card, playing original sound")
        else:
            self._clean = self._add(CLEANED, self._cleaner.result(), duration, stream, "select")

    def _own_sound_tracks(self):
        """(mpv's number, FFmpeg's stream index, is default) of each sound track in the file itself"""
        found = []
        for i in range(int(self._mpv.get("track-list/count") or 0)):
            get = lambda name: self._mpv.get(f"track-list/{i}/{name}")
            if get("type") == "audio" and get("external") != "yes":
                found.append((get("id"), int(get("ff-index")), get("default") == "yes"))
        return found

    def _add(self, title, cleaner, duration, stream, flag):
        if self._youtube:
            link = self._mpv.get("path")
            reader = PieceReader(self._youtube.sound, duration, refresh=lambda: find_youtube(link).sound)
        else:
            reader = PieceReader(Source(self._mpv.get("path"), stream), duration)
        track = Track(reader, duration, cleaner,
                      lambda reason: self._send("failed", track.url))  # arrives on a server thread
        self._mpv.command("audio-add", track.url, flag, title)
        for i in range(int(self._mpv.get("track-list/count"))):
            if self._mpv.get(f"track-list/{i}/external-filename") == track.url:
                return _Added(track, self._mpv.get(f"track-list/{i}/id"), stream)
        raise MpvError("the added track is missing")

    def _replace_clean(self, stream):
        """Start a fresh cleaned track, for another language or after a failure"""
        old, duration = self._clean, float(self._mpv.get("duration") or 0)
        self._clean = self._add(CLEANED, self._cleaner.result(), duration, stream,
                                "select" if self._want_clean else "auto")
        self._mpv.command("audio-remove", old.id)
        old.track.close()

    def _on_track_change(self):
        now = self._mpv.get("aid")  # the event may be old news
        if not self._clean or now in (None, "no", "auto"):
            return
        if now == self._clean.id:
            self._want_clean = True
        elif now == self._original_id:
            self._want_clean = False
        else:
            stream = next((s for id, s, _ in self._own_sound_tracks() if id == now), None)
            if stream is not None:  # another language was chosen
                self._original_id = now
                self._replace_clean(stream)

    def _on_message(self, what, *args):
        if what == "toggle" and self._clean:
            self._want_clean = not self._want_clean
            self._mpv.set("aid", self._clean.id if self._want_clean else self._original_id)
            self._say(CLEANED if self._want_clean else "Original sound")
        elif what == "paste":
            self.paste(self._mpv.get("clipboard/text") or "")
        elif what == "failed":
            self._on_failed(args[0])

    def _on_failed(self, url):
        if self._clean and self._clean.track.url == url:
            self._want_clean = False
            self._mpv.set("aid", self._original_id)
            self._say("Cleaning failed, playing original sound")
            self._replace_clean(self._clean.stream)
        elif self._original and self._original.track.url == url:
            self._say("YouTube refused the sound. Paste the link again.")

    def _close_tracks(self):
        for added in (self._clean, self._original):
            if added:
                added.track.close()
        self._clean = self._original = self._original_id = None

    def _say(self, text):
        self._mpv.command("show-text", text, 3000)

    def _send(self, *message):
        try:
            self._mpv.command("script-message", *message)
        except MpvError:
            pass  # closing


def _is_file(text):
    try:
        return Path(text).is_file()
    except (OSError, ValueError):
        return False


def main() -> None:
    try:
        player = Player(lambda: Cleaner(MODEL))
        if len(sys.argv) > 1:
            player.open(sys.argv[1])
        player.run()
    except Exception as e:  # there is no console, so show it
        ctypes.windll.user32.MessageBoxW(None, f"{type(e).__name__}: {e}", "Music Remover", 0x10)
        raise
