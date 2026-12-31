import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from src.inference.streaming import audio_worker


class FakeBackend:
    instances = []

    def __init__(self, **kwargs):
        self.processed = []
        self.closed = False
        self.flushed = False
        self.__class__.instances.append(self)

    def process(self, samples):
        self.processed.append(np.array(samples, copy=True))
        return np.asarray(samples, dtype=np.float32) * 2

    def flush(self):
        self.flushed = True
        return np.array([99.0], dtype=np.float32)

    def close(self):
        self.closed = True


class BlockingBackend(FakeBackend):
    entered = threading.Event()
    release = threading.Event()

    def process(self, samples):
        self.entered.set()
        self.release.wait(2)
        return super().process(samples)


class FailingBackend(FakeBackend):
    def process(self, samples):
        raise ValueError("synthetic inference failure")


class StreamingWorkerTests(unittest.TestCase):
    def setUp(self):
        FakeBackend.instances.clear()

    def test_preserves_chunk_order_and_flushes_on_stop(self):
        with patch.object(audio_worker, "DFN2StreamingBackend", FakeBackend):
            worker = audio_worker.StreamingAudioWorker(input_queue_depth=4, output_queue_depth=4)
            worker.start()
            self.assertTrue(worker.submit(np.array([1, 2], dtype=np.float32)))
            self.assertTrue(worker.submit(np.array([3], dtype=np.float32)))
            worker.stop()
            outputs = [worker.read_output(), worker.read_output(), worker.read_output()]
            np.testing.assert_array_equal(outputs[0], [2, 4])
            np.testing.assert_array_equal(outputs[1], [6])
            np.testing.assert_array_equal(outputs[2], [99])
            backend = FakeBackend.instances[-1]
            self.assertTrue(backend.flushed)
            self.assertTrue(backend.closed)
            self.assertFalse(worker.is_running)

    def test_repeated_start_stop(self):
        with patch.object(audio_worker, "DFN2StreamingBackend", FakeBackend):
            worker = audio_worker.StreamingAudioWorker()
            for _ in range(2):
                worker.start()
                self.assertTrue(worker.submit(np.array([0.25], dtype=np.float32)))
                worker.stop()
                self.assertFalse(worker.is_running)
            self.assertEqual(len(FakeBackend.instances), 2)

    def test_output_overrun_keeps_newest_chunk(self):
        with patch.object(audio_worker, "DFN2StreamingBackend", FakeBackend):
            worker = audio_worker.StreamingAudioWorker(output_queue_depth=1)
            worker._publish(np.array([1], dtype=np.float32))
            worker._publish(np.array([2], dtype=np.float32))
            self.assertEqual(worker.output_overruns, 1)
            np.testing.assert_array_equal(worker.read_output(), [2])

    def test_invalid_audio_rejected(self):
        with patch.object(audio_worker, "DFN2StreamingBackend", FakeBackend):
            worker = audio_worker.StreamingAudioWorker()
            worker.start()
            with self.assertRaises(ValueError):
                worker.submit(np.zeros((2, 2), dtype=np.float32))
            with self.assertRaises(ValueError):
                worker.submit(np.array([np.nan], dtype=np.float32))
            worker.stop()

    def test_inference_error_propagates_and_backend_closes(self):
        with patch.object(audio_worker, "DFN2StreamingBackend", FailingBackend):
            worker = audio_worker.StreamingAudioWorker()
            worker.start()
            worker.submit(np.array([1], dtype=np.float32))
            deadline = time.monotonic() + 1
            while worker.is_running and time.monotonic() < deadline:
                time.sleep(0.005)
            with self.assertRaisesRegex(RuntimeError, "failed"):
                worker.stop()
            self.assertTrue(FailingBackend.instances[-1].closed)

    def test_stop_does_not_discard_audio_when_input_queue_is_full(self):
        BlockingBackend.entered.clear()
        BlockingBackend.release.clear()
        with patch.object(audio_worker, "DFN2StreamingBackend", BlockingBackend):
            worker = audio_worker.StreamingAudioWorker(input_queue_depth=1, output_queue_depth=4)
            worker.start()
            worker.submit(np.array([1], dtype=np.float32))
            self.assertTrue(BlockingBackend.entered.wait(1))
            worker.submit(np.array([2], dtype=np.float32))
            done = threading.Thread(target=worker.stop)
            done.start()
            time.sleep(0.05)
            self.assertTrue(done.is_alive(), "stop should wait for the busy worker instead of dropping queued audio")
            BlockingBackend.release.set()
            done.join(2)
            self.assertFalse(done.is_alive())
            self.assertEqual(len(BlockingBackend.instances[-1].processed), 2)


if __name__ == "__main__":
    unittest.main()
