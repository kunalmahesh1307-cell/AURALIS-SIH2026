import unittest
import numpy as np

from src.inference.dual_model import (
    DualModelEnhancer, EnhancementFailedError,
)


class FakeBackend:
    def __init__(self, name, output=None, error=None):
        self.name = name
        self.output = output
        self.error = error
        self.calls = 0

    def enhance(self, audio, sample_rate):
        self.calls += 1
        if self.error:
            raise self.error
        return np.asarray(self.output if self.output is not None else audio, dtype=np.float32)


class DualModelTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)

    def test_primary_dfn2_selected_without_fallback(self):
        dfn2 = FakeBackend("dfn2", self.audio * 0.5)
        gtcrn = FakeBackend("gtcrn", self.audio * 0.25)
        result = DualModelEnhancer(dfn2, gtcrn).enhance(self.audio, 16000)
        self.assertEqual(result.requested_model, "dfn2")
        self.assertEqual(result.used_model, "dfn2")
        self.assertFalse(result.fallback_used)
        self.assertEqual(gtcrn.calls, 0)
        np.testing.assert_allclose(result.audio, self.audio * 0.5)

    def test_falls_back_to_gtcrn_when_primary_fails(self):
        dfn2 = FakeBackend("dfn2", error=RuntimeError("DFN2 unavailable"))
        gtcrn = FakeBackend("gtcrn", self.audio * 0.25)
        result = DualModelEnhancer(dfn2, gtcrn).enhance(self.audio, 16000)
        self.assertEqual(result.used_model, "gtcrn")
        self.assertTrue(result.fallback_used)
        self.assertEqual(gtcrn.calls, 1)

    def test_gtcrn_can_be_selected_as_primary(self):
        dfn2 = FakeBackend("dfn2", self.audio)
        gtcrn = FakeBackend("gtcrn", self.audio * 0.75)
        result = DualModelEnhancer(dfn2, gtcrn, primary="gtcrn").enhance(self.audio, 16000)
        self.assertEqual(result.used_model, "gtcrn")
        self.assertEqual(dfn2.calls, 0)

    def test_disabled_fallback_propagates_primary_error(self):
        dfn2 = FakeBackend("dfn2", error=RuntimeError("primary failure"))
        gtcrn = FakeBackend("gtcrn", self.audio)
        with self.assertRaisesRegex(RuntimeError, "primary failure"):
            DualModelEnhancer(dfn2, gtcrn, fallback_enabled=False).enhance(self.audio, 16000)
        self.assertEqual(gtcrn.calls, 0)

    def test_both_backends_failing_reports_both(self):
        dfn2 = FakeBackend("dfn2", error=RuntimeError("DFN2 error"))
        gtcrn = FakeBackend("gtcrn", error=RuntimeError("GTCRN error"))
        with self.assertRaises(EnhancementFailedError) as caught:
            DualModelEnhancer(dfn2, gtcrn).enhance(self.audio, 16000)
        self.assertIn("DFN2 error", str(caught.exception))
        self.assertIn("GTCRN error", str(caught.exception))

    def test_invalid_audio_is_rejected(self):
        engine = DualModelEnhancer(FakeBackend("dfn2"), FakeBackend("gtcrn"))
        with self.assertRaises(ValueError):
            engine.enhance(np.zeros((10, 2), dtype=np.float32), 16000)
        with self.assertRaises(ValueError):
            engine.enhance(np.array([0.0, np.nan], dtype=np.float32), 16000)

    def test_unknown_primary_is_rejected(self):
        with self.assertRaises(ValueError):
            DualModelEnhancer(primary="gtcrn-v2")


if __name__ == "__main__":
    unittest.main()
