"""The player: mpv's window, with a cleaned sound track added to whatever it opens."""
import ctypes
import sys
import threading
import time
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
FAILED = "Cleaning failed, playing original sound"
REFUSED = "YouTube refused the sound. Paste the link again."

OPTIONS = {
    "osc": "yes", "input_default_bindings": "yes", "input_vo_keyboard": "yes",
    "idle": "yes", "force_window": "yes", "title": "${media-title}",
    "ytdl": "no",  # mpv's own YouTube handling would take the link before ours
    "ordered_chapters": "no",  # FFmpeg plays such files straight through, so mpv must too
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


class Player:
    def __init__(self, load_cleaner: Callable[[], Cleaner], **mpv_options):
        self._mpv = Mpv(**{**OPTIONS, **mpv_options})
        self._cleaner = _in_background(load_cleaner)
        self._clean: _Added | None = None
        self._original: _Added | None = None  # only YouTube needs one; files bring their own
        self._forget_file()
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
                try:
                    self._on_event(event, data)
                except MpvError:  # usually the file was closed while we were adding to it
                    if self._mpv.get("playback-abort") != "yes":
                        self._say(FAILED)
        finally:
            self._forget_file()
            self._mpv.close()

    def _on_event(self, event, data):
        if event == "hook":
            try:
                (self._on_load if data["name"] == "on_load" else self._on_preloaded)()
            finally:
                self._mpv.continue_hook(data["id"])
        elif event == "property":
            self._on_track_change()
        elif event == "message":
            self._on_message(*data["args"])
        elif event == "end-file":
            if data["reason"] == "error" and not self._failed_to_find:
                self._say("Can't open this")
            self._forget_file()

    def _forget_file(self):
        for added in (self._clean, self._original):
            if added:
                added.track.close()
        self._clean = self._original = None
        self._stream: int | None = None  # the sound we clean, in FFmpeg's numbering; None = nothing to clean
        self._original_id: str | None = None  # the track that "original sound" means
        self._want_clean = True
        self._youtube: YouTube | None = None
        self._failed_to_find = False

    def _wait(self, future, text):
        """The future's result. mpv holds the file until we answer, so stop when it is closed."""
        if not future.done():
            self._say(text, 60)
            while not future.done():
                if self._mpv.get("playback-abort") == "yes":
                    raise MpvError("the file was closed")
                time.sleep(0.05)
            self._mpv.command("show-text", "")
        return future.result()

    def _on_load(self):
        url = self._mpv.get("path") or ""
        if not is_youtube(url):
            return
        try:
            v = self._youtube = self._wait(_in_background(lambda: find_youtube(url)), "Finding video...")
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
            stream = -1
            self._add_original()
        elif own:
            # the one mpv would pick by itself
            self._original_id, stream = next((t[:2] for t in own if t[2]), own[0][:2])
        else:
            return  # a video without sound
        if stream is None or self._duration() <= 0:
            self._say("Can't clean this stream, playing original sound")
        elif not self._get_cleaner():
            self._say("No usable graphics card, playing original sound")
        else:
            self._stream = stream
            self._clean = self._add(CLEANED, self._get_cleaner(), "select")

    def _get_cleaner(self):
        try:
            return self._wait(self._cleaner, "Loading...")
        except CleanerError:
            return None

    def _duration(self):
        return self._youtube.duration if self._youtube else float(self._mpv.get("duration") or 0)

    def _own_sound_tracks(self):
        """(mpv's number, FFmpeg's stream index if known, is default) of each sound track in the file itself"""
        found = []
        for i in range(int(self._mpv.get("track-list/count") or 0)):
            get = lambda name: self._mpv.get(f"track-list/{i}/{name}")
            if get("type") == "audio" and get("external") != "yes":
                index = get("ff-index")
                found.append((get("id"), None if index is None else int(index), get("default") == "yes"))
        return found

    def _add(self, title, cleaner, flag):
        duration = self._duration()
        if self._youtube:
            link = self._mpv.get("path")
            reader = PieceReader(self._youtube.sound, duration, refresh=lambda: find_youtube(link).sound)
        else:
            reader = PieceReader(Source(self._mpv.get("path"), self._stream), duration)
        track = Track(reader, duration, cleaner,
                      lambda reason: self._send("failed", track.url))  # arrives on a server thread
        try:
            self._mpv.command("audio-add", track.url, flag, title)
            for i in range(int(self._mpv.get("track-list/count") or 0)):
                if self._mpv.get(f"track-list/{i}/external-filename") == track.url:
                    return _Added(track, self._mpv.get(f"track-list/{i}/id"))
            raise MpvError("the added track is missing")
        except MpvError:
            track.close()
            raise

    def _add_original(self):
        self._original = self._add(ORIGINAL, None, "auto")
        self._original_id = self._original.id

    def _remove(self, added):
        added.track.close()
        self._mpv.command("audio-remove", added.id)

    def _on_track_change(self):
        now = self._mpv.get("aid")  # the event may be old news
        if self._stream is None or now in (None, "no", "auto"):
            return
        if self._clean and now == self._clean.id:
            self._want_clean = True
        elif now == self._original_id:
            self._want_clean = False
        else:
            stream = next((s for id, s, _ in self._own_sound_tracks() if id == now), None)
            if stream is not None:  # another language was chosen
                self._original_id, self._stream = now, stream
                if self._clean:
                    old = self._clean
                    self._clean = self._add(CLEANED, self._get_cleaner(), "select" if self._want_clean else "auto")
                    self._remove(old)

    def _on_message(self, what, *args):
        if what == "toggle" and self._stream is not None:
            self._toggle()
        elif what == "paste":
            self.paste(self._mpv.get("clipboard/text") or "")
        elif what == "failed":
            self._on_failed(args[0])

    def _toggle(self):
        self._want_clean = not self._want_clean
        self._say(CLEANED if self._want_clean else "Original sound")
        # a track that failed was removed, so asking for it again is a new try
        if self._want_clean and not self._clean:
            self._clean = self._add(CLEANED, self._get_cleaner(), "auto")
        elif not self._want_clean and self._youtube and not self._original:
            self._add_original()
        self._mpv.set("aid", self._clean.id if self._want_clean else self._original_id)

    def _on_failed(self, url):
        if self._mpv.get("playback-abort") == "yes":
            return  # the file is closing, so nobody is listening
        if self._clean and self._clean.track.url == url:
            failed, self._clean = self._clean, None
            if self._want_clean:
                self._want_clean = False
                if self._youtube and not self._original:
                    self._say(REFUSED)
                else:
                    self._mpv.set("aid", self._original_id)
                    self._say(FAILED)
        elif self._original and self._original.track.url == url:
            failed, self._original = self._original, None
            if not self._want_clean:
                self._say(REFUSED)
        else:
            return
        self._remove(failed)

    def _say(self, text, seconds=3):
        self._mpv.command("show-text", text, seconds * 1000)

    def _send(self, *message):
        try:
            self._mpv.command("script-message", *message)
        except MpvError:
            pass  # closing


def _in_background(work) -> Future:
    """Unlike a thread pool, this never keeps the program from closing."""
    future = Future()

    def run():
        try:
            future.set_result(work())
        except Exception as e:
            future.set_exception(e)

    threading.Thread(target=run, daemon=True).start()
    return future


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
