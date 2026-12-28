import http.client
import re
import socket
import threading
import time
from urllib.parse import urlsplit

import numpy as np
import pytest

from music_remover.cleaner import PIECE, RATE, CleanerError
from music_remover.source import SourceError
from music_remover.track import Track

SECONDS = 60
SOUND = np.random.default_rng(1).uniform(-0.9, 0.9, (SECONDS * RATE, 2)).astype("f4")


class Reader:
    """Stands in for a file: 60 s of noise."""

    def __init__(self, fail_at=None):
        self.fail_at, self.closed, self.stuck = fail_at, False, None

    def read(self, k):
        if k == self.fail_at:
            raise SourceError("no sound arrived")
        if self.stuck and k < 5:
            self.stuck.wait()
            raise SourceError("interrupted")
        return SOUND[k * PIECE : (k + 1) * PIECE] if k < 20 else np.zeros((PIECE, 2), "f4")

    def interrupt(self):
        if self.stuck:
            self.stuck.set()

    def close(self):
        self.closed = True


class HalfIsMusic:
    delay = 0

    def music(self, window):
        time.sleep(self.delay)
        return window * 0.5


@pytest.fixture
def make():
    tracks = []

    def make(reader=None, duration=SECONDS, cleaner=HalfIsMusic(), on_error=lambda m: None):
        tracks.append(Track(reader or Reader(), duration, cleaner, on_error))
        return tracks[-1]

    yield make
    for t in tracks:
        t.close()


def samples(data):
    return np.frombuffer(data, "<i2").reshape(-1, 2) / 32767


def ask(track, first=None, last="", path=None):
    u = urlsplit(track.url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=20)
    c.request("GET", path or u.path, headers={"Range": f"bytes={first}-{last}"} if first is not None else {})
    return c.getresponse()


def test_piece_is_sound_minus_music(make):
    assert np.abs(samples(make().piece(2)) - 0.5 * SOUND[2 * PIECE : 3 * PIECE]).max() < 1e-4


def test_no_seam_between_pieces(make):
    t = make()
    joined = np.concatenate([samples(t.piece(k)) for k in range(4)])
    assert np.abs(joined - 0.5 * SOUND[: 4 * PIECE]).max() < 1e-4


def test_original_when_no_cleaner(make):
    assert np.abs(samples(make(cleaner=None).piece(1)) - SOUND[PIECE : 2 * PIECE]).max() < 1e-4


def test_loud_sound_does_not_wrap(make):
    class Doubler:
        def music(self, window):
            return -window

    assert np.abs(samples(make(cleaner=Doubler()).piece(1)) - np.clip(2 * SOUND[PIECE : 2 * PIECE], -1, 1)).max() < 1e-4


def test_range_request(make):
    t = make()
    r = ask(t, 1000, 1999)
    assert r.status == 206 and r.headers["Connection"] == "close"
    assert r.read() == t.piece(0)[1000:2000]


def test_range_across_pieces(make):
    t, edge = make(), PIECE * 4
    assert ask(t, edge - 10, edge + 9).read() == t.piece(0)[-10:] + t.piece(1)[:10]


def test_length_matches_duration(make):
    r = ask(make(duration=59.5), 0, 0)
    assert int(re.search(r"/(\d+)$", r.headers["Content-Range"])[1]) == int(59.5 * RATE) * 4


def test_past_the_end_is_refused(make):
    assert ask(make(), SECONDS * RATE * 4).status == 416


def test_wrong_address_refused(make):
    assert ask(make(), 0, 9, path="/a").status == 404


def test_new_request_stops_old_one(make):
    slow = HalfIsMusic()
    slow.delay = 0.3
    t = make(cleaner=slow)
    old = ask(t, 0)
    old.read(100)
    started = time.time()
    assert len(ask(t, 15 * PIECE * 4, 15 * PIECE * 4 + 99).read()) == 100
    assert time.time() - started < 3 * 0.6
    with pytest.raises(http.client.IncompleteRead):
        old.read()


def test_jump_away_from_a_stuck_source(make):
    reader = Reader()
    reader.stuck = threading.Event()
    errors = []
    t = make(reader, on_error=errors.append)
    threading.Thread(target=lambda: ask(t, 0), daemon=True).start()
    time.sleep(0.3)
    assert len(ask(t, 10 * PIECE * 4, 10 * PIECE * 4 + 99).read()) == 100
    assert not errors


def test_two_hours_stays_small(make):
    class Endless(Reader):
        def read(self, k):
            return SOUND[:PIECE]

    t = make(Endless(), duration=7200, cleaner=None)
    for k in range(2400):
        t.piece(k)
    assert len(t._pieces) <= 100


@pytest.mark.parametrize("reader,cleaner", [(Reader(fail_at=3), HalfIsMusic()), (Reader(), None)])
def test_error_reported_once(make, reader, cleaner):
    if cleaner is None:
        class cleaner:
            calls = 0

            def music(self, window):
                self.calls += 1
                if self.calls > 3:
                    raise CleanerError("card lost")
                return window * 0

        cleaner = cleaner()
    errors = []
    r = ask(make(reader, cleaner=cleaner, on_error=errors.append), 0)
    with pytest.raises(http.client.IncompleteRead) as e:
        r.read()
    assert len(errors) == 1
    assert np.abs(samples(e.value.partial[-4000:])).max() > 0.1  # ended with real sound, not filler


def test_close_frees_everything(make):
    reader = Reader()
    t = make(reader)
    port = urlsplit(t.url).port
    t.close()
    assert reader.closed
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), 1)


def test_unexpected_error_is_reported(make):
    class Odd(Reader):
        def read(self, k):
            raise FileNotFoundError("not a closed connection")

    errors = []
    with pytest.raises(http.client.IncompleteRead):
        ask(make(Odd(), on_error=errors.append), 0).read()
    assert len(errors) == 1
