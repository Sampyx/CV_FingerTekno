from __future__ import annotations

import importlib
import sys
import types
import unittest
from types import SimpleNamespace


def _install_dependency_stubs() -> None:
    numpy_stub = types.ModuleType("numpy")
    numpy_stub.ndarray = object
    numpy_stub.float32 = object
    numpy_stub.zeros = lambda shape, dtype=None: [[0] * shape[1] for _ in range(shape[0])]
    numpy_stub.clip = lambda data, _min, _max: data
    numpy_stub.vstack = lambda parts: parts
    numpy_stub.repeat = lambda data, _repeats, axis=0: data
    sys.modules.setdefault("numpy", numpy_stub)

    class _OutputStream:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            return None

        def stop(self):
            return None

        def close(self):
            return None

    sounddevice_stub = types.ModuleType("sounddevice")
    sounddevice_stub.OutputStream = _OutputStream
    sys.modules.setdefault("sounddevice", sounddevice_stub)

    class _Effect:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _Pedalboard(list):
        def process(self, chunk, _sample_rate):
            return chunk

    pedalboard_stub = types.ModuleType("pedalboard")
    pedalboard_stub.Chorus = _Effect
    pedalboard_stub.Delay = _Effect
    pedalboard_stub.HighpassFilter = _Effect
    pedalboard_stub.LowpassFilter = _Effect
    pedalboard_stub.Pedalboard = _Pedalboard
    sys.modules.setdefault("pedalboard", pedalboard_stub)

    class _AudioFile:
        samplerate = 44100
        frames = 0

        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _frames):
            return []

    pedalboard_io_stub = types.ModuleType("pedalboard.io")
    pedalboard_io_stub.AudioFile = _AudioFile
    sys.modules.setdefault("pedalboard.io", pedalboard_io_stub)


_install_dependency_stubs()
mixing = importlib.import_module("Sounds.mixing")


def _effects():
    return [
        SimpleNamespace(feedback=0.0, mix=0.0),
        SimpleNamespace(depth=0.0, feedback=0.0, mix=0.0),
        SimpleNamespace(cutoff_frequency_hz=0.0),
        SimpleNamespace(cutoff_frequency_hz=20.0),
    ]


class MixingFilterControlsTests(unittest.TestCase):
    def test_filter_is_bypassed_when_horizontal_controls_are_zero(self):
        mixing.set_effect_controls(
            echo_up=0.0,
            flanger_down=0.0,
            filter_right=0.0,
            filter_left=0.0,
        )
        self.assertFalse(mixing._filter_enabled)
        effects = _effects()
        mixing._apply_controls(effects)
        self.assertEqual(effects[2].cutoff_frequency_hz, mixing.FILTER_MAX_HZ)

    def test_right_control_opens_filter_to_maximum_cutoff(self):
        mixing.set_effect_controls(
            echo_up=0.0,
            flanger_down=0.0,
            filter_right=1.0,
            filter_left=0.0,
        )
        self.assertTrue(mixing._filter_enabled)
        effects = _effects()
        mixing._apply_controls(effects)
        self.assertAlmostEqual(
            effects[2].cutoff_frequency_hz,
            mixing.FILTER_MAX_HZ,
            places=6,
        )

    def test_left_control_closes_filter_to_minimum_cutoff(self):
        mixing.set_effect_controls(
            echo_up=0.0,
            flanger_down=0.0,
            filter_right=0.0,
            filter_left=1.0,
        )
        self.assertTrue(mixing._filter_enabled)
        effects = _effects()
        mixing._apply_controls(effects)
        self.assertAlmostEqual(
            effects[2].cutoff_frequency_hz,
            mixing.FILTER_MIN_HZ,
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
