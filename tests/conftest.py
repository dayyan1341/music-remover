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
