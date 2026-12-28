"""The part of libmpv this player needs."""
import ctypes as C
from collections.abc import Iterator
from pathlib import Path

DLL = Path(__file__).parents[2] / "vendor" / "libmpv-2.dll"


class MpvError(Exception):
    pass


class _Event(C.Structure):
    _fields_ = [("id", C.c_int), ("error", C.c_int), ("userdata", C.c_uint64), ("data", C.c_void_p)]


class _Hook(C.Structure):
    _fields_ = [("name", C.c_char_p), ("id", C.c_uint64)]


class _Message(C.Structure):
    _fields_ = [("count", C.c_int), ("args", C.POINTER(C.c_char_p))]


class _Property(C.Structure):
    _fields_ = [("name", C.c_char_p), ("format", C.c_int), ("data", C.c_void_p)]


class _EndFile(C.Structure):
    _fields_ = [("reason", C.c_int)]


_STRING = 1  # MPV_FORMAT_STRING
_REASONS = {0: "eof", 2: "stop", 3: "quit", 4: "error", 5: "redirect"}
_HANDLE, _TEXT, _INT = C.c_void_p, C.c_char_p, C.c_int
_FUNCTIONS = {
    "mpv_create": (_HANDLE,),
    "mpv_initialize": (_INT, _HANDLE),
    "mpv_terminate_destroy": (None, _HANDLE),
    "mpv_error_string": (_TEXT, _INT),
    "mpv_free": (None, C.c_void_p),
    "mpv_set_option_string": (_INT, _HANDLE, _TEXT, _TEXT),
    "mpv_command": (_INT, _HANDLE, C.POINTER(_TEXT)),
    "mpv_get_property_string": (C.c_void_p, _HANDLE, _TEXT),  # a pointer we must free
    "mpv_set_property_string": (_INT, _HANDLE, _TEXT, _TEXT),
    "mpv_observe_property": (_INT, _HANDLE, C.c_uint64, _TEXT, _INT),
    "mpv_hook_add": (_INT, _HANDLE, C.c_uint64, _TEXT, _INT),
    "mpv_hook_continue": (_INT, _HANDLE, C.c_uint64),
    "mpv_wait_event": (C.POINTER(_Event), _HANDLE, C.c_double),
}


def _load():
    lib = C.CDLL(str(DLL))
    for name, (result, *args) in _FUNCTIONS.items():
        f = getattr(lib, name)
        f.restype, f.argtypes = result, args
    return lib


def _data(event, kind):
    return C.cast(event.data, C.POINTER(kind)).contents


class Mpv:
    def __init__(self, **options):
        """Options as in mpv's manual, with _ for -."""
        self._lib = _load()
        self._handle = self._lib.mpv_create()
        try:
            for name, value in options.items():
                self._check(self._lib.mpv_set_option_string(
                    self._handle, name.replace("_", "-").encode(), str(value).encode()), name)
            self._check(self._lib.mpv_initialize(self._handle), "start")
        except MpvError:
            self.close()
            raise

    def command(self, *args) -> None:
        texts = [str(a).encode() for a in args]
        self._check(self._lib.mpv_command(self._handle, (_TEXT * (len(texts) + 1))(*texts, None)), args[0])

    def get(self, name: str) -> str | None:
        found = self._lib.mpv_get_property_string(self._handle, name.encode())
        if not found:
            return None
        try:
            return C.string_at(found).decode("utf-8", "replace")
        finally:
            self._lib.mpv_free(found)

    def set(self, name: str, value) -> None:
        self._check(self._lib.mpv_set_property_string(self._handle, name.encode(), str(value).encode()), name)

    def add_hook(self, name: str) -> None:
        self._check(self._lib.mpv_hook_add(self._handle, 0, name.encode(), 0), name)

    def continue_hook(self, id: int) -> None:
        self._check(self._lib.mpv_hook_continue(self._handle, id), "hook")

    def observe(self, name: str) -> None:
        self._check(self._lib.mpv_observe_property(self._handle, 0, name.encode(), _STRING), name)

    def events(self) -> Iterator[tuple[str, dict]]:
        """Waits for events; ends after "shutdown"."""
        while True:
            event = self._lib.mpv_wait_event(self._handle, -1).contents
            if event.id == 1:
                yield "shutdown", {}
                return
            if event.id == 7:
                yield "end-file", {"reason": _REASONS.get(_data(event, _EndFile).reason, "unknown")}
            elif event.id == 16:
                m = _data(event, _Message)
                yield "message", {"args": [m.args[i].decode("utf-8", "replace") for i in range(m.count)]}
            elif event.id == 22:
                p = _data(event, _Property)
                value = C.cast(p.data, C.POINTER(_TEXT))[0].decode("utf-8", "replace") if p.format else None
                yield "property", {"name": p.name.decode(), "value": value}
            elif event.id == 25:
                h = _data(event, _Hook)
                yield "hook", {"name": h.name.decode(), "id": h.id}

    def close(self) -> None:
        if self._handle:
            self._lib.mpv_terminate_destroy(self._handle)
            self._handle = None

    def _check(self, code, what):
        if code < 0:
            raise MpvError(f"{what}: {self._lib.mpv_error_string(code).decode()}")
