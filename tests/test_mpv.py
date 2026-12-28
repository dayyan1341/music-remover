import time

import pytest

from music_remover.mpv import Mpv, MpvError


@pytest.fixture
def mpv():
    m = Mpv(vo="null", ao="null")
    yield m
    m.close()


def wait_for(mpv, name, seconds=5):
    """The first event with this name; answers hooks on the way so mpv never waits for us."""
    end = time.time() + seconds
    for event, data in mpv.events():
        if event == name:
            return data
        if event == "hook":
            mpv.continue_hook(data["id"])
        assert time.time() < end, f"no {name} event"


def test_plays_file(mpv, media):
    mpv.command("loadfile", media)
    end = time.time() + 5
    while float(mpv.get("time-pos") or 0) < 0.3:
        assert time.time() < end
        time.sleep(0.05)


def test_preloaded_hook_knows_length(mpv, media):
    mpv.add_hook("on_preloaded")
    mpv.command("loadfile", media)
    hook = wait_for(mpv, "hook")
    assert hook["name"] == "on_preloaded"
    assert float(mpv.get("duration")) == pytest.approx(20, abs=0.1)
    mpv.continue_hook(hook["id"])


def test_key_sends_message(mpv):
    mpv.command("keybind", "c", "script-message toggle")
    mpv.command("keypress", "c")
    assert wait_for(mpv, "message")["args"] == ["toggle"]


def test_reports_changes(mpv):
    mpv.observe("volume")
    assert wait_for(mpv, "property") == {"name": "volume", "value": "100.000000"}
    mpv.set("volume", 50)
    assert wait_for(mpv, "property") == {"name": "volume", "value": "50.000000"}


def test_reports_why_a_file_ended(mpv):
    mpv.command("loadfile", "missing.mkv")
    assert wait_for(mpv, "end-file")["reason"] == "error"


def test_unknown_property_is_none(mpv):
    assert mpv.get("no-such-thing") is None


def test_bad_option_raises():
    with pytest.raises(MpvError):
        Mpv(no_such_option=1)


def test_bad_command_raises(mpv):
    with pytest.raises(MpvError):
        mpv.command("no-such-command")


def test_quit_ends_events(mpv):
    mpv.command("quit")
    assert "shutdown" in [name for name, _ in mpv.events()]
