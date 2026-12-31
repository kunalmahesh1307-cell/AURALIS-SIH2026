"""Common model routing for AURALIS DFN2 primary and GTCRN backup."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass
class EnhancementResult:
    audio: np.ndarray
    requested_model: str
    used_model: str
    fallback_used: bool


class DualModelEnhancer:
    """Select DFN2 or GTCRN and optionally fall back on inference failure.

    Backends must expose enhance(mono_float32, sample_rate) and sample_rate.
    Fallback is failure-based, never an unmeasured quality-based model switch.
    """

    def __init__(self, dfn2_backend, gtcrn_backend):
        self.backends = {
            "dfn2": dfn2_backend,
            "gtcrn": gtcrn_backend,
        }

    @staticmethod
    def _resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
        if source_rate == target_rate:
            return audio
        try:
            from scipy.signal import resample_poly
        except ImportError as exc:
            raise RuntimeError("Changing model sample rates requires scipy (optional audio dependency).") from exc
        from math import gcd
        common = gcd(source_rate, target_rate)
        return resample_poly(audio, target_rate // common, source_rate // common).astype(np.float32)

    def enhance(self, samples, sample_rate: int, model: str = "dfn2", fallback: bool = True) -> EnhancementResult:
        requested = model.lower()
        if requested not in self.backends:
            raise ValueError("model must be 'dfn2' or 'gtcrn'")
        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
            raise ValueError("Input must be a non-empty, finite mono float32 waveform.")

        order = [requested]
        other = "gtcrn" if requested == "dfn2" else "dfn2"
        if fallback:
            order.append(other)

        errors = []
        for name in order:
            backend = self.backends[name]
            native_rate = int(backend.sample_rate)
            model_input = self._resample(audio, int(sample_rate), native_rate)
            try:
                enhanced = np.asarray(backend.enhance(model_input, native_rate), dtype=np.float32)
                if enhanced.ndim != 1 or enhanced.shape != model_input.shape or not np.isfinite(enhanced).all():
                    raise RuntimeError(f"{name} backend returned invalid audio.")
                restored = self._resample(enhanced, native_rate, int(sample_rate))
                if restored.shape[0] != audio.shape[0]:
                    restored = restored[:audio.shape[0]]
                    if restored.shape[0] < audio.shape[0]:
                        restored = np.pad(restored, (0, audio.shape[0] - restored.shape[0]))
                return EnhancementResult(restored, requested, name, name != requested)
            except Exception as exc:
                errors.append(f"{name}: {exc}")
                if name == order[-1]:
                    break
        raise RuntimeError("All requested enhancement paths failed: " + " | ".join(errors))
