import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from src.inference.streaming import sounddevice_duplex


class FakeWorker:
    def __init__(self, **kwargs):
        self.inputs = []
        self.outputs = []
        self.input_overruns = 0
        self.output_overruns = 0
        self.error = None
        self.started = False
        self.stopped = False

    @property
    def pending_output_chunks(self):
        return len(self.outputs)

    def start(self):
        self.started = True

    def submit(self, samples):
        self.inputs.append(np.array(samples, copy=True))
        return True

    def read_output(self, timeout=0.0):
        return self.outputs.pop(0) if self.outputs else None

    def stop(self):
        self.stopped = True

class FakeStream:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


class FakeSoundDevice(types.ModuleType):
    def __init__(self):
        super().__init__("sounddevice")
        self.stream = None
        self.input_checks = []
        self.output_checks = []

    def check_input_settings(self, **kwargs):
        self.input_checks.append(kwargs)

    def check_output_settings(self, **kwargs):
        self.output_checks.append(kwargs)

    def Stream(self, **kwargs):
        self.stream = FakeStream(**kwargs)
        return self.stream

    def query_devices(self):
        return "fake devices"


class SoundDeviceBridgeTests(unittest.TestCase):
    def setUp(self):
        self.sd = FakeSoundDevice()
        self.modules = patch.dict(sys.modules, {"sounddevice": self.sd})
        self.modules.start()
        self.worker_patch = patch.object(sounddevice_duplex, "StreamingAudioWorker", FakeWorker)
        self.worker_patch.start()

    def tearDown(self):
        self.worker_patch.stop()
        self.modules.stop()

    def test_callback_enqueues_input_and_assembles_output_chunks(self):
        bridge = sounddevice_duplex.SoundDeviceDuplex()
        bridge.worker.outputs = [
            np.array([0.1, 0.2], dtype=np.float32),
            np.array([0.3, 0.4, 0.5], dtype=np.float32),
        ]
        bridge._accept_input.set()
        indata = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
        outdata = np.empty((4, 1), dtype=np.float32)
        bridge._callback(indata, outdata, 4, None, None)
        np.testing.assert_array_equal(bridge.worker.inputs[0], [1, 2, 3])
        np.testing.assert_allclose(outdata[:, 0], [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(len(bridge._pending), 1)
        self.assertEqual(bridge._pending_offset, 2)

    def test_callback_fills_underflow_with_silence(self):
        bridge = sounddevice_duplex.SoundDeviceDuplex()
        outdata = np.ones((5, 1), dtype=np.float32)
        bridge._callback(np.zeros((5, 1), dtype=np.float32), outdata, 5, None, None)
        np.testing.assert_array_equal(outdata[:, 0], np.zeros(5))
        self.assertEqual(bridge.output_callback_underflows, 1)

    def test_start_validates_devices_and_stop_closes_stream(self):
        bridge = sounddevice_duplex.SoundDeviceDuplex(input_device=1, output_device=2)
        bridge.start()
        self.assertTrue(bridge.worker.started)
        self.assertEqual(self.sd.input_checks[0]["device"], 1)
        self.assertEqual(self.sd.output_checks[0]["device"], 2)
        stream = self.sd.stream
        bridge.stop()
        self.assertTrue(bridge.worker.stopped)
        self.assertTrue(stream.stopped)
        self.assertTrue(stream.closed)

    def test_device_listing(self):
        self.assertEqual(sounddevice_duplex.SoundDeviceDuplex.list_devices(), "fake devices")


if __name__ == "__main__":
    unittest.main()
