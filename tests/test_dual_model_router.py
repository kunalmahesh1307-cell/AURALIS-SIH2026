import unittest
import numpy as np

from src.inference.model_router import DualModelEnhancer


class FakeBackend:
    def __init__(self, sample_rate=16000, fail=False, gain=1.0):
        self.sample_rate = sample_rate
        self.fail = fail
        self.gain = gain
        self.calls = 0

    def enhance(self, audio, sample_rate):
        self.calls += 1
        if self.fail:
            raise RuntimeError("simulated backend failure")
        return (audio * self.gain).astype(np.float32)


class DualModelRouterTests(unittest.TestCase):
    def test_selects_requested_model(self):
        dfn = FakeBackend(48000, gain=0.5)
        gt = FakeBackend(16000, gain=0.25)
        router = DualModelEnhancer(dfn, gt)
        audio = np.ones(4800, dtype=np.float32)
        result = router.enhance(audio, 48000, model="dfn2", fallback=False)
        self.assertEqual(result.used_model, "dfn2")
        self.assertFalse(result.fallback_used)
        self.assertEqual(result.audio.shape, audio.shape)
        self.assertEqual(dfn.calls, 1)
        self.assertEqual(gt.calls, 0)

    def test_falls_back_when_primary_fails(self):
        dfn = FakeBackend(48000, fail=True)
        gt = FakeBackend(16000, gain=0.5)
        router = DualModelEnhancer(dfn, gt)
        audio = np.ones(4800, dtype=np.float32)
        result = router.enhance(audio, 48000, model="dfn2", fallback=True)
        self.assertEqual(result.used_model, "gtcrn")
        self.assertTrue(result.fallback_used)
        self.assertEqual(result.audio.shape, audio.shape)
        self.assertEqual(gt.calls, 1)

    def test_no_fallback_propagates_failure(self):
        router = DualModelEnhancer(FakeBackend(48000, fail=True), FakeBackend(16000))
        with self.assertRaises(RuntimeError):
            router.enhance(np.ones(480, dtype=np.float32), 48000, fallback=False)

    def test_rejects_unknown_model(self):
        router = DualModelEnhancer(FakeBackend(), FakeBackend())
        with self.assertRaises(ValueError):
            router.enhance(np.ones(10, dtype=np.float32), 16000, model="other")


if __name__ == "__main__":
    unittest.main()
