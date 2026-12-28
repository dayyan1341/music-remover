import sys
import time
from pathlib import Path

import numpy as np
import pytest

from music_remover.cleaner import Cleaner, CleanerError


@pytest.mark.gpu
def test_matches_pytorch(cleaner, ref):
    for clip in ("valo1", "anime1"):
        got, want = cleaner.music(ref[clip].T), ref[clip + "_m"].T
        assert 10 * np.log10(((got - want) ** 2).mean() / (want**2).mean()) < -35


@pytest.mark.gpu
def test_fast_enough(cleaner, ref):
    cleaner.music(ref["valo1"].T)
    t = time.perf_counter()
    cleaner.music(ref["valo1"].T)
    assert time.perf_counter() - t < 2.0  # live playback needs a window every 3 s


@pytest.mark.gpu
def test_no_torch(cleaner):
    assert "torch" not in sys.modules


def test_missing_model():
    with pytest.raises(CleanerError):
        Cleaner(Path("nope.onnx"))
