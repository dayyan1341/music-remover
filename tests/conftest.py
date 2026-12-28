import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="session")
def cleaner():
    from music_remover.cleaner import Cleaner
    return Cleaner(ROOT / "vendor/tiger_music.onnx")


@pytest.fixture(scope="session")
def ref():
    return np.load(ROOT / "tests/data/ref.npz")


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


@pytest.fixture(scope="session")
def media(tmp_path_factory):
    """20 s, picture + two languages. Stream 1 is a rising sweep (so any delay shows), stream 2 an 880 Hz tone."""
    f = tmp_path_factory.mktemp("media") / "映画 & test.mkv"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=20",
            "-f", "lavfi", "-i", "aevalsrc='0.4*sin(2*PI*(200*t+50*t*t))|0.2*sin(2*PI*(200*t+50*t*t))':s=44100:d=20",
            "-f", "lavfi", "-i", "sine=880:r=44100:d=20",
            "-map", "0", "-map", "1", "-map", "2", "-c:v", "libx264", "-preset", "ultrafast", "-g", "24",
            "-c:a", "flac", "-metadata:s:a:0", "language=jpn", "-metadata:s:a:1", "language=eng", f)
    return f


@pytest.fixture(scope="session")
def sweep():
    t = np.arange(20 * 44100) / 44100
    s = np.sin(2 * np.pi * (200 * t + 50 * t * t))
    return np.stack([0.4 * s, 0.2 * s], 1).astype("f4")
