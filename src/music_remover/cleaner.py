"""TIGER: 6 s of sound in, the music in it out. Runs on the graphics card without PyTorch."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
import onnxruntime_ep_webgpu as webgpu

RATE = 44100
PIECE = 132300  # 3 s
NVIDIA = 0x10DE

# TIGER's own spectrum settings: 2048-sample Hann window, step 512, centred.
_N, _HOP, _LEN = 2048, 512, 2 * PIECE
_WIN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(_N) / _N)).astype("f4")
_FRAMES = np.arange(_N) + _HOP * np.arange(_LEN // _HOP + 1)[:, None]


class CleanerError(Exception):
    pass


def _spectrum(x):
    """[2, _LEN] sound -> [2, (real, imaginary), 1025, frames]"""
    padded = np.pad(x, ((0, 0), (_N // 2, _N // 2)), mode="reflect")
    z = np.fft.rfft(padded[:, _FRAMES] * _WIN).transpose(0, 2, 1)
    return np.stack([z.real, z.imag], 1).astype("f4")


def _overlap_add(frames):
    out = np.zeros((len(frames), _LEN + _N + 4 * _HOP), "f4")
    for q in range(4):  # every 4th frame touches but never overlaps
        run = frames[:, q::4].reshape(len(frames), -1)
        out[:, q * _HOP : q * _HOP + run.shape[1]] += run
    return out[:, _N // 2 : _N // 2 + _LEN]


_NORM = np.maximum(_overlap_add(np.broadcast_to(_WIN**2, (1, *_FRAMES.shape))), 1e-8)


def _sound(s):
    frames = np.fft.irfft((s[:, 0] + 1j * s[:, 1]).transpose(0, 2, 1), _N) * _WIN
    return _overlap_add(frames.astype("f4")) / _NORM


def _gpu():
    name = webgpu.get_ep_name()
    if not any(d.ep_name == name for d in ort.get_ep_devices()):
        ort.register_execution_provider_library(name, webgpu.get_library_path())
    found = [d for d in ort.get_ep_devices() if d.ep_name == name]
    if not found:
        raise CleanerError("no usable graphics card")
    # shortcut: with two graphics chips WebGPU may ignore this choice; solve before a public release
    return max(found, key=lambda d: d.device.vendor_id == NVIDIA)


class Cleaner:
    def __init__(self, model: Path):
        try:
            options = ort.SessionOptions()
            options.log_severity_level = 3
            options.add_provider_for_devices([_gpu()], {})
            self._net = ort.InferenceSession(str(model), options)
        except CleanerError:
            raise
        except Exception as e:  # onnxruntime raises many unrelated types
            raise CleanerError(str(e)) from e
        self.music(np.zeros((_LEN, 2), "f4"))  # the first run is slow; get it over with

    def music(self, window: np.ndarray) -> np.ndarray:
        """[2 * PIECE, 2] float32 -> the music in it, same shape"""
        try:
            return _sound(self._net.run(None, {"mix": _spectrum(window.T)})[0]).T
        except Exception as e:
            raise CleanerError(str(e)) from e
