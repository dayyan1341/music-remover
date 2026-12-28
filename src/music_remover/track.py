"""A sound track of full length whose pieces are cleaned only when the player asks for them."""
import re
import secrets
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from .cleaner import PIECE, RATE, Cleaner
from .source import PieceReader

_FRAME = 4  # bytes: two 16-bit channels
_BYTES = PIECE * _FRAME
_RISE = (np.arange(PIECE, dtype="f4") / PIECE)[:, None]


class _Dropped(Exception):
    """The player has moved on to another spot."""


def _keep(store, key, value, limit):
    store[key] = value
    while len(store) > limit:
        del store[next(iter(store))]


class Track:
    def __init__(self, reader: PieceReader, duration: float, cleaner: Cleaner | None,
                 on_error: Callable[[str], None]):
        """cleaner=None serves the original sound. on_error is called from a server thread."""
        self._reader, self._cleaner, self._on_error = reader, cleaner, on_error
        self._samples = int(duration * RATE)
        self._pieces: dict[int, bytes] = {}
        self._music: dict[int, np.ndarray] = {}
        self._work = threading.Lock()
        self._state = threading.Lock()
        self._request = 0  # only the newest request is served
        self._busy = 0
        self._closed = False
        path = "/" + secrets.token_urlsafe(16)
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler(path))
        self._server.daemon_threads = True
        self._server.block_on_close = False
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_port}{path}"

    def piece(self, k: int) -> bytes:
        return self._piece(k, None)

    def close(self) -> None:
        self._closed = True
        self._reader.close()
        self._server.shutdown()
        self._server.server_close()

    def _piece(self, k, request):
        with self._work:
            if k not in self._pieces:
                sound = self._sound(k, request)
                if self._cleaner:
                    sound = (sound - self._window(k - 1, request)[PIECE:] * (1 - _RISE)
                             - self._window(k, request)[:PIECE] * _RISE)
                _keep(self._pieces, k, (np.clip(sound, -1, 1) * 32767).astype("<i2").tobytes(), 100)
            return self._pieces[k]

    def _window(self, k, request):
        """The music in pieces k and k + 1"""
        if k not in self._music:
            both = np.concatenate([self._sound(k, request), self._sound(k + 1, request)])
            self._check(request)
            _keep(self._music, k, self._cleaner.music(both), 2)
        return self._music[k]

    def _sound(self, k, request):
        self._check(request)
        if k < 0 or k * PIECE >= self._samples:
            return np.zeros((PIECE, 2), "f4")
        return self._reader.read(k)

    def _check(self, request):
        if self._closed or request not in (None, self._request):
            raise _Dropped

    def _serve(self, first, last, write):
        with self._state:
            self._request += 1
            request, waiting = self._request, self._busy
            self._busy += 1
            if waiting:
                self._reader.interrupt()  # it may be stuck on a spot nobody wants any more
        try:
            while first <= last:
                k, skip = divmod(first, _BYTES)
                data = self._piece(k, request)[skip : skip + last + 1 - first]
                self._check(request)
                try:
                    write(data)
                except OSError:
                    return  # the player closed the connection
                first += len(data)
        except _Dropped:
            pass
        except Exception as e:  # whatever it is, silence without a word would be worse
            if not self._closed and request == self._request:
                self._on_error(str(e))
        finally:
            with self._state:
                self._busy -= 1

    def _handler(track, path):
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                if self.path != path:
                    return self._start(404, 0)
                total = track._samples * _FRAME
                asked = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
                first = int(asked[1]) if asked else 0
                last = min(int(asked[2]), total - 1) if asked and asked[2] else total - 1
                if first > last:
                    return self._start(416, 0, f"bytes */{total}")
                if asked:
                    self._start(206, last - first + 1, f"bytes {first}-{last}/{total}")
                else:
                    self._start(200, total)
                track._serve(first, last, self.wfile.write)

            def _start(self, status, length, where=None):
                self.send_response(status)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(length))
                self.send_header("Accept-Ranges", "bytes")
                if where:
                    self.send_header("Content-Range", where)
                self.send_header("Connection", "close")  # without this mpv's jumps hang
                self.end_headers()

            def log_message(self, *args):  # there is no console
                pass

        return Handler
