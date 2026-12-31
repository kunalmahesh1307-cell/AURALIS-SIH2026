"""Model-neutral inference interface for AURALIS.

DFN2 remains primary; GTCRN is an independently loaded backup.
Optional runtimes are imported only when their backend is selected.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from math import gcd
import os
import numpy as np


class EnhancementBackend(Protocol):
    name: str
    def enhance(self, audio: np.ndarray, sample_rate: int) -> np.ndarray: ...


class BackendUnavailableError(RuntimeError):
    pass


class EnhancementFailedError(RuntimeError):
    pass


@dataclass(frozen=True)
class EnhancementResult:
    audio: np.ndarray
    sample_rate: int
    requested_model: str
    used_model: str
    fallback_used: bool


def _validate_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError(f"Expected mono 1-D audio, got shape {samples.shape}")
    if samples.size == 0:
        raise ValueError("Audio is empty")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not np.isfinite(samples).all():
        raise ValueError("Audio contains NaN or infinite samples")
    return np.ascontiguousarray(samples)


def _resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return np.ascontiguousarray(audio, dtype=np.float32)
    try:
        from scipy.signal import resample_poly
    except ImportError as exc:
        raise BackendUnavailableError("scipy is required for sample-rate conversion") from exc
    divisor = gcd(source_rate, target_rate)
    converted = resample_poly(audio, target_rate // divisor, source_rate // divisor)
    return np.ascontiguousarray(converted, dtype=np.float32)


class Dfn2Backend:
    """Existing DeepFilterNet2 inference path behind the common interface."""
    name = "dfn2"

    def enhance(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        samples = _validate_audio(audio, sample_rate)
        try:
            import torch
            from df.enhance import enhance, init_df
        except ImportError as exc:
            raise BackendUnavailableError("DFN2 runtime unavailable; install requirements.txt") from exc
        model, state, _ = init_df("DeepFilterNet2")
        expected_rate = int(state.sr())
        if sample_rate != expected_rate:
            samples = _resample(samples, sample_rate, expected_rate)
        waveform = torch.from_numpy(samples).float().unsqueeze(0)
        model.eval()
        with torch.no_grad():
            output = enhance(model, state, waveform, pad=True)
        if isinstance(output, torch.Tensor):
            output = output.detach().cpu().numpy()
        result = np.asarray(output, dtype=np.float32).squeeze()
        if result.ndim != 1 or not np.isfinite(result).all():
            raise RuntimeError(f"DFN2 returned invalid audio with shape {result.shape}")
        if expected_rate != sample_rate:
            result = _resample(result, expected_rate, sample_rate)
        return np.ascontiguousarray(result, dtype=np.float32)


class GtcrnBackend:
    """GTCRN ONNX backend using sherpa-onnx's maintained denoiser API."""
    name = "gtcrn"
    MODEL_SAMPLE_RATE = 16000

    def __init__(self, model_path: str | Path | None = None, num_threads: int = 1):
        default_path = Path(__file__).resolve().parents[2] / "models" / "gtcrn" / "gtcrn_simple.onnx"
        self.model_path = Path(model_path or os.environ.get("AURALIS_GTCRN_MODEL", default_path))
        self.num_threads = max(1, int(num_threads))
        self._denoiser = None

    def _load(self):
        if self._denoiser is not None:
            return self._denoiser
        if not self.model_path.is_file():
            raise BackendUnavailableError(
                f"GTCRN model file not found: {self.model_path}. "
                "Place gtcrn_simple.onnx there or set AURALIS_GTCRN_MODEL."
            )
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise BackendUnavailableError(
                "GTCRN runtime unavailable. Install requirements-gtcrn.txt."
            ) from exc
        config = sherpa_onnx.OfflineSpeechDenoiserConfig(
            model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(
                    model=str(self.model_path)
                ),
                debug=False, num_threads=self.num_threads, provider="cpu",
            )
        )
        if not config.validate():
            raise BackendUnavailableError("sherpa-onnx rejected the GTCRN model configuration")
        self._denoiser = sherpa_onnx.OfflineSpeechDenoiser(config)
        return self._denoiser

    def enhance(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        samples = _validate_audio(audio, sample_rate)
        model_input = _resample(samples, sample_rate, self.MODEL_SAMPLE_RATE)
        denoised = self._load()(model_input, self.MODEL_SAMPLE_RATE)
        output = np.asarray(denoised.samples, dtype=np.float32).reshape(-1)
        output_rate = int(denoised.sample_rate)
        if output_rate != self.MODEL_SAMPLE_RATE:
            raise RuntimeError(f"GTCRN returned unexpected sample rate {output_rate} Hz")
        if not np.isfinite(output).all():
            raise RuntimeError("GTCRN returned NaN or infinite samples")
        output = _resample(output, output_rate, sample_rate)
        if output.size > samples.size:
            output = output[:samples.size]
        elif output.size < samples.size:
            output = np.pad(output, (0, samples.size - output.size))
        return np.ascontiguousarray(output, dtype=np.float32)


class DualModelEnhancer:
    """Select a backend and optionally fall back to the other model."""
    def __init__(
        self, dfn2: EnhancementBackend | None = None,
        gtcrn: EnhancementBackend | None = None,
        primary: str = "dfn2", fallback_enabled: bool = True,
    ):
        if primary not in {"dfn2", "gtcrn"}:
            raise ValueError("primary must be 'dfn2' or 'gtcrn'")
        self.backends = {
            "dfn2": dfn2 if dfn2 is not None else Dfn2Backend(),
            "gtcrn": gtcrn if gtcrn is not None else GtcrnBackend(),
        }
        self.primary = primary
        self.fallback_enabled = bool(fallback_enabled)

    def enhance(self, audio: np.ndarray, sample_rate: int) -> EnhancementResult:
        samples = _validate_audio(audio, sample_rate)
        requested = self.primary
        secondary = "gtcrn" if requested == "dfn2" else "dfn2"
        try:
            output = self.backends[requested].enhance(samples, sample_rate)
            used, fallback_used = requested, False
        except Exception as primary_error:
            if not self.fallback_enabled:
                raise
            try:
                output = self.backends[secondary].enhance(samples, sample_rate)
                used, fallback_used = secondary, True
            except Exception as fallback_error:
                raise EnhancementFailedError(
                    f"{requested} failed ({primary_error}); "
                    f"fallback {secondary} also failed ({fallback_error})"
                ) from fallback_error
        output = _validate_audio(output, sample_rate)
        return EnhancementResult(output, sample_rate, requested, used, fallback_used)
