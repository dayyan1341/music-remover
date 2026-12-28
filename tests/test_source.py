import subprocess
import threading
import time

import numpy as np
import pytest

from music_remover.cleaner import PIECE, RATE
from music_remover.source import PieceReader, Source, SourceError, find_youtube, is_youtube


def late_ms(want, got):
    """How late `got` is against `want`, in ms"""
    a, b = want[:, 0], got[:, 0]
    c = np.fft.irfft(np.fft.rfft(b, 2 * PIECE) * np.conj(np.fft.rfft(a, 2 * PIECE)))
    i = int(np.argmax(c))
    return (i if i < PIECE else i - 2 * PIECE) / RATE * 1000


@pytest.fixture
def open_reader():
    readers = []

    def make(*args, **kw):
        readers.append(PieceReader(*args, **kw))
        return readers[-1]

    yield make
    for r in readers:
        r.close()


def test_reads_any_piece_in_any_order(media, sweep, open_reader):
    r = open_reader(Source(str(media)), 20)
    for k in (5, 0, 1, 3):
        got = r.read(k)
        want = sweep[k * PIECE : (k + 1) * PIECE]
        assert got.shape == (PIECE, 2) and got.dtype == np.float32
        assert abs(late_ms(want, got)) < 2
        assert np.sqrt((got**2).mean()) == pytest.approx(np.sqrt((want**2).mean()), rel=0.02)


def test_reads_chosen_language(media, open_reader):
    got = open_reader(Source(str(media), stream=2), 20).read(1)
    assert np.argmax(np.abs(np.fft.rfft(got[:, 0]))) / 3 == pytest.approx(880, abs=1)


def test_last_piece_padded_with_silence(media, open_reader):
    got = open_reader(Source(str(media)), 20).read(6)  # 18 s to 21 s
    assert np.abs(got[: 2 * RATE - 100]).max() > 0.3
    assert not got[2 * RATE + 100 :].any()


def test_failure_is_an_error_not_silence(open_reader):
    with pytest.raises(SourceError):
        open_reader(Source("missing.mkv"), 20).read(0)


def test_sound_ending_far_too_early_is_an_error(media, open_reader):
    with pytest.raises(SourceError):
        open_reader(Source(str(media)), 3600).read(8)


def test_refresh_used_after_refusal(media, open_reader):
    r = open_reader(Source("missing.mkv"), 20, refresh=lambda: Source(str(media)))
    assert np.abs(r.read(0)).max() > 0.3


def test_close_ends_ffmpeg(media):
    r = PieceReader(Source(str(media)), 20)
    r.read(0)
    child = r._ffmpeg
    r.close()
    assert child.poll() is not None


def test_interrupt_frees_a_stuck_read(open_reader):
    """A stream that never delivers must not block a jump."""
    import socket

    with socket.create_server(("127.0.0.1", 0)) as s:
        r = open_reader(Source(f"http://127.0.0.1:{s.getsockname()[1]}/x"), 20)
        failed = []

        def read():
            try:
                r.read(0)
            except SourceError as e:
                failed.append(e)

        t = threading.Thread(target=read)
        t.start()
        time.sleep(1)
        r.interrupt()
        t.join(3)
        assert not t.is_alive() and failed


@pytest.mark.parametrize("url,yes", [
    ("https://www.youtube.com/watch?v=l5f_8yfMPTA", True),
    ("https://youtu.be/l5f_8yfMPTA", True),
    ("https://notyoutube.com/watch?v=x", False),
    ("http://127.0.0.1:11470/abc/1", False),
    (r"C:\a.mkv", False),
])
def test_is_youtube(url, yes):
    assert is_youtube(url) is yes


@pytest.mark.network
def test_find_youtube(open_reader):
    v = find_youtube("https://www.youtube.com/watch?v=l5f_8yfMPTA")
    assert v.duration == pytest.approx(1649, abs=2) and v.title and v.video_url.startswith("https")
    assert np.abs(open_reader(v.sound, v.duration).read(100)).max() > 0.01


@pytest.mark.network
def test_unknown_video_is_an_error():
    with pytest.raises(SourceError):
        find_youtube("https://www.youtube.com/watch?v=aaaaaaaaaaa")


@pytest.mark.parametrize("name,codec", [("a.mp4", "aac"), ("a.mkv", "aac"), ("a.webm", "libopus"), ("a.mp3", "mp3")])
def test_stays_in_step_after_jumps(tmp_path, media, sweep, open_reader, name, codec):
    f = tmp_path / name
    subprocess.run(["ffmpeg", "-v", "error", "-i", media, "-map", "0:1", "-c:a", codec, "-b:a", "192k", f], check=True)
    r = open_reader(Source(str(f)), 20)
    late = [late_ms(sweep[k * PIECE : (k + 1) * PIECE], r.read(k)) for k in (0, 5, 1, 3, 2)]
    assert np.abs(late).max() < 2, late
