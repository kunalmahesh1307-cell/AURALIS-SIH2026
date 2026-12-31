"""Runtime smoke test for the optional GTCRN ONNX backend."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from src.inference.dual_model import GtcrnBackend

def main():
    sample_rate = 16000
    duration = 1.5
    time_axis = np.arange(int(sample_rate * duration), dtype=np.float32) / sample_rate
    rng = np.random.default_rng(2026)
    speech_like = (
        0.18 * np.sin(2 * np.pi * 180 * time_axis)
        + 0.08 * np.sin(2 * np.pi * 360 * time_axis)
        + 0.025 * rng.standard_normal(time_axis.size).astype(np.float32)
    ).astype(np.float32)
    output = GtcrnBackend().enhance(speech_like, sample_rate)
    if output.shape != speech_like.shape:
        raise AssertionError(f"GTCRN shape mismatch: {output.shape} vs {speech_like.shape}")
    if output.dtype != np.float32 or not np.isfinite(output).all():
        raise AssertionError("GTCRN output must be finite float32 audio")
    print(f"GTCRN runtime smoke passed: {output.size} samples at {sample_rate} Hz")

if __name__ == "__main__":
    main()
