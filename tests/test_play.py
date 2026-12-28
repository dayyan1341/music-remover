import socket
import threading
import time
from urllib.parse import urlsplit

import numpy as np
import pytest

from music_remover.app import Player
from music_remover.cleaner import CleanerError
from music_remover.source import PieceReader, Source, SourceError, YouTube


class QuietCleaner:
    """Finds no music, so cleaned sound equals the original."""

    def music(self, window):
        return window * 0


def no_card():
    raise CleanerError("no usable graphics card")


class Running:
    """A player running in the background, with its messages written down."""

    def __init__(self, load):
        self.player = Player(load, vo="null", ao="null", force_window="no")
        self.said = []
        say = self.player._say
        self.player._say = lambda text, *more: (self.said.append(text), say(text, *more))
        self.thread = threading.Thread(target=self.player.run)
        self.thread.start()

    def __getattr__(self, name):
        return getattr(self.player, name)

    def get(self, name):
        return self.player._mpv.get(name)

    def key(self, key):
        self.player._mpv.command("keypress", key)

    def until(self, check, seconds=10):
        end = time.time() + seconds
        while not check():
            assert time.time() < end, f"said {self.said}, at {self.get('time-pos')}, track {self.title()}"
            time.sleep(0.02)

    def play(self, target):
        self.player.open(str(target))
        self.until(lambda: float(self.get("time-pos") or 0) > 0.2)

    def title(self):
        return self.get("current-tracks/audio/title")

    def cleaned(self):
        return self.title() == "Music removed"

    def keeps_moving(self, seconds=0.5):
        before = float(self.get("time-pos"))
        self.until(lambda: float(self.get("time-pos") or 0) > before + 0.1, seconds)

    def stop(self):
        if self.thread.is_alive():
            self.player._mpv.command("quit")
            self.thread.join(10)
        assert not self.thread.is_alive()


@pytest.fixture
def start():
    started = []

    def start(load=QuietCleaner):
        started.append(Running(load))
        return started[-1]

    yield start
    for r in started:
        r.stop()


def port_open(url):
    try:
        socket.create_connection(("127.0.0.1", urlsplit(url).port), 0.5).close()
        return True
    except OSError:
        return False


def test_starts_cleaned(start, media):
    p = start()
    p.play(media)
    assert p.cleaned()


def test_key_switches_both_ways(start, media):
    p = start()
    p.play(media)
    p.key("c")
    p.until(lambda: not p.cleaned())
    assert p.get("aid") == "1"
    p.keeps_moving()
    p.key("c")
    p.until(p.cleaned)
    p.keeps_moving()
    assert p.said[-2:] == ["Original sound", "Music removed"]


def test_two_quick_presses_end_where_they_started(start, media):
    p = start()
    p.play(media)
    p.key("c")
    p.key("c")
    time.sleep(0.5)
    assert p.cleaned()
    p.key("c")
    p.until(lambda: not p.cleaned())


def test_follows_language(start, media):
    p = start()
    p.play(media)
    p._mpv.set("aid", 2)
    p.until(lambda: p.cleaned() and p._stream == 2)
    p.key("c")
    p.until(lambda: p.get("aid") == "2")


def test_opening_another_closes_first(start, media, silent_video):
    p = start()
    p.play(media)
    first = p._clean.track
    ffmpeg = first._reader._ffmpeg
    p.open(str(silent_video))
    p.until(lambda: "silent" in (p.get("path") or "") and float(p.get("time-pos") or 0) > 0.2)
    assert not port_open(first.url)
    assert ffmpeg.poll() is not None


@pytest.mark.parametrize("what", ["cleaner", "reader"])
def test_failure_falls_back(start, media, monkeypatch, what):
    """Fails 9 s into the file, which mpv reads ahead within a moment"""
    cleaner, broken, read = QuietCleaner(), [True], PieceReader.read

    def failing_music(window):
        failing_music.calls += 1
        if what == "cleaner" and broken[0] and failing_music.calls > 3:
            raise CleanerError("card lost")
        return window * 0

    def failing_read(self, k):
        if what == "reader" and broken[0] and k == 3:
            raise SourceError("gone")
        return read(self, k)

    failing_music.calls = 0
    cleaner.music = failing_music
    monkeypatch.setattr(PieceReader, "read", failing_read)
    p = start(lambda: cleaner)
    p.open(str(media))
    p.until(lambda: "Cleaning failed, playing original sound" in p.said)
    p.until(lambda: p.get("aid") == "1" and p.get("time-pos"))
    p.keeps_moving(2)
    broken[0] = False  # and it can be tried again
    p.key("c")
    p.until(p.cleaned)
    p.keeps_moving(2)


def test_youtube_refusing_everything_is_explained(start, monkeypatch, silent_video):
    refused = Source("missing.mkv")
    monkeypatch.setattr("music_remover.app.find_youtube", lambda url: YouTube(
        "A title", 5.0, str(silent_video), "agent", refused))
    p = start()
    p.open("https://youtu.be/x")
    p.until(lambda: "YouTube refused the sound. Paste the link again." in p.said)
    assert p.get("media-title") == "A title"
    assert p.get("curl-max-request-size") == "10485760"  # without it YouTube slows the picture to a crawl


def test_failed_youtube_original_can_be_tried_again(start, monkeypatch, media, silent_video):
    monkeypatch.setattr("music_remover.app.find_youtube", lambda url: YouTube(
        "A title", 5.0, str(silent_video), "agent", Source(str(media))))
    p = start()
    p.play("https://youtu.be/x")
    p._send("failed", p._original.track.url)
    p.until(lambda: p._original is None)
    assert p.cleaned() and p.said == []  # nobody was listening to it
    p.key("c")
    p.until(lambda: p.title() == "Original")
    p.keeps_moving(2)


def test_unfindable_youtube_is_explained(start, monkeypatch):
    def refuse(url):
        raise SourceError("Video unavailable")

    monkeypatch.setattr("music_remover.app.find_youtube", refuse)
    p = start()
    p.open("https://youtu.be/x")
    p.until(lambda: "Can't open this video: Video unavailable" in p.said)
    time.sleep(0.5)
    assert p.said[-1] == "Can't open this video: Video unavailable"


def test_no_cleaner(start, media):
    p = start(no_card)
    p.play(media)
    assert p.get("aid") == "1"
    assert "No usable graphics card, playing original sound" in p.said
    p.key("c")
    p.keeps_moving()


def test_no_sound_track(start, silent_video):
    p = start()
    p.play(silent_video)
    p.key("c")
    p.keeps_moving()


def test_no_length(start, endless_stream):
    p = start()
    p.play(endless_stream)
    assert "Can't clean this stream, playing original sound" in p.said
    assert p.get("aid") == "1"


def test_missing_file_says_so(start):
    p = start()
    p.open("missing.mkv")
    p.until(lambda: "Can't open this" in p.said)


def test_paste_rejects_other_text(start):
    p = start()
    p.paste("hello")
    assert p.said == ["Nothing to open in the clipboard"]
    assert not p.get("path")


@pytest.mark.parametrize("wrap", ["{}", '"{}"', " {}\n"])  # Explorer's "Copy as path" adds quotes
def test_paste_opens_files(start, media, wrap):
    p = start()
    p.paste(wrap.format(media))
    p.until(p.cleaned)


def test_quit_leaves_nothing(start, media):
    p = start()
    p.play(media)
    url, ffmpeg = p._clean.track.url, p._clean.track._reader._ffmpeg
    p.key("q")
    p.thread.join(5)
    assert not p.thread.is_alive()
    assert not port_open(url)
    assert ffmpeg.poll() is not None


def slow_load():
    time.sleep(2)
    return QuietCleaner()


def test_waits_for_loading_and_says_so(start, media):
    p = start(slow_load)
    p.play(media)
    assert p.cleaned() and "Loading..." in p.said


def test_opening_another_while_loading(start, media, tmp_path):
    other = tmp_path / "other.mkv"
    other.write_bytes(media.read_bytes())
    p = start(slow_load)
    p.open(str(media))
    time.sleep(0.5)
    p.open(str(other))
    p.until(lambda: "other" in (p.get("path") or "") and float(p.get("time-pos") or 0) > 0.2)
    assert p.cleaned()


def test_closing_while_loading(start, media):
    p = start(slow_load)
    p.open(str(media))
    time.sleep(0.5)
    p.key("q")
    p.thread.join(1)
    assert not p.thread.is_alive()


def test_closing_while_finding_a_video(start, monkeypatch):
    monkeypatch.setattr("music_remover.app.find_youtube", lambda url: time.sleep(4))
    p = start()
    p.open("https://youtu.be/x")
    time.sleep(0.5)
    p.key("q")
    p.thread.join(1)
    assert not p.thread.is_alive()


@pytest.mark.parametrize("closed", [False, True])  # while mpv is closing the file, and after
def test_late_failure_after_the_file_ended(start, media, closed):
    p = start()
    p.play(media)
    url = p._clean.track.url
    p._mpv.command("stop")
    p.until(lambda: not closed or p._clean is None)
    p._send("failed", url)
    time.sleep(0.3)
    assert p.thread.is_alive() and p.said == []
    p.play(media)


def test_lasting_failure_is_said_once(start, media):
    class Dead:
        def music(self, window):
            raise CleanerError("card lost")

    p = start(Dead)
    p.open(str(media))
    p.until(lambda: p.said and p.get("aid") == "1")
    p.keeps_moving(2)
    time.sleep(1.5)
    assert p.said == ["Cleaning failed, playing original sound"]


def test_refused_youtube_is_not_asked_again_and_again(start, monkeypatch, silent_video):
    asked = []

    def find(url):
        asked.append(url)
        return YouTube("A title", 5.0, str(silent_video), "agent", Source("missing.mkv"))

    monkeypatch.setattr("music_remover.app.find_youtube", find)
    p = start()
    p.open("https://youtu.be/x")
    p.until(lambda: any("refused" in s for s in p.said))
    time.sleep(3)
    assert len(asked) <= 3  # once to open, once more for each of the two tracks
    assert p.said[-1] == "YouTube refused the sound. Paste the link again."


def test_ordered_chapters_are_off(start):
    p = start()
    assert p.get("ordered-chapters") == "no"  # mpv and FFmpeg must agree on what is where


def test_track_without_a_number_plays_original(start, media, monkeypatch):
    p = start()
    get = p.player._mpv.get
    monkeypatch.setattr(p.player._mpv, "get", lambda name: None if name.endswith("ff-index") else get(name))
    p.play(media)
    assert p.get("aid") == "1"
    assert "Can't clean this stream, playing original sound" in p.said


@pytest.mark.gpu
def test_jumps_stay_in_sync(start, cleaner, long_media):
    p = start(lambda: cleaner)
    p.play(long_media)
    for spot in (600, 1300, 200):
        p._mpv.command("seek", spot, "absolute")
        p.until(lambda: spot + 0.2 < float(p.get("time-pos") or 0) < spot + 6, 8)
        time.sleep(1)
        assert abs(float(p.get("avsync"))) < 0.05
        assert p.cleaned()


@pytest.mark.gpu
@pytest.mark.network
def test_youtube_start_and_jump(start, cleaner):
    p = start(lambda: cleaner)
    p.open("https://www.youtube.com/watch?v=l5f_8yfMPTA")
    p.until(lambda: float(p.get("time-pos") or 0) > 0.5, 30)
    assert p.cleaned() and "VALORANT" in p.get("media-title").upper()
    p._mpv.command("seek", 577, "absolute")
    p.until(lambda: 577.2 < float(p.get("time-pos") or 0) < 585, 12)
    assert np.abs(np.frombuffer(p._clean.track.piece(193), "<i2")).max() > 300
    p.key("c")
    p.until(lambda: p.title() == "Original")
    p.keeps_moving(5)
