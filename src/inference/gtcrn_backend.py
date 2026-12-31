"""GTCRN offline inference backend (official 16 kHz model).

The checkpoint is intentionally not committed. Download the DNS3 checkpoint
from the upstream GTCRN repository and pass its path to GTCRNBackend.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


class GTCRNBackend:
    """Run the official GTCRN PyTorch model on mono 16 kHz float audio."""

    sample_rate = 16000
    model_name = "GTCRN"

    def __init__(self, checkpoint_path: str | Path, device: str = "cpu", model=None):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("GTCRN requires PyTorch. Install the optional GTCRN dependencies.") from exc

        self._torch = torch
        self.device = torch.device(device)
        checkpoint = Path(checkpoint_path)
        if model is None:
            try:
                from src.models.gtcrn_reference import GTCRN
            except ImportError as exc:
                raise RuntimeError("Could not import the vendored GTCRN architecture.") from exc
            model = GTCRN()

        if not checkpoint.is_file() and model is not None:
            # Dependency-injected models are useful for tests and controlled embedding.
            if checkpoint_path:
                raise FileNotFoundError(f"GTCRN checkpoint not found: {checkpoint}")

        if checkpoint.is_file():
            try:
                state = torch.load(str(checkpoint), map_location=self.device, weights_only=False)
            except TypeError:  # PyTorch versions before weights_only was introduced
                state = torch.load(str(checkpoint), map_location=self.device)
            if isinstance(state, dict) and "model" in state:
                state = state["model"]
            model.load_state_dict(state)

        self.model = model.to(self.device).eval()
        self.window = torch.hann_window(512, device=self.device).pow(0.5)

    def enhance(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        if sample_rate != self.sample_rate:
            raise ValueError(f"GTCRN expects {self.sample_rate} Hz audio; got {sample_rate} Hz.")
        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError("GTCRN accepts mono audio only.")
        if audio.size == 0:
            raise ValueError("Audio input is empty.")
        if not np.isfinite(audio).all():
            raise ValueError("Audio contains NaN or infinite values.")

        torch = self._torch
        waveform = torch.from_numpy(audio).to(self.device)
        # GTCRN's reference network consumes a real/imaginary pair, while
        # torch.istft requires a complex tensor. Convert explicitly at both
        # boundaries; passing the real-pair tensor straight to istft raises
        # "istft requires a complex-valued input tensor".
        spectrum_complex = torch.stft(
            waveform, n_fft=512, hop_length=256, win_length=512,
            window=self.window, return_complex=True, pad_mode="constant",
        )
        spectrum_ri = torch.view_as_real(spectrum_complex).contiguous()
        with torch.no_grad():
            enhanced_ri = self.model(spectrum_ri.unsqueeze(0))[0].contiguous()
            enhanced_spectrum = torch.view_as_complex(enhanced_ri)
            enhanced = torch.istft(
                enhanced_spectrum, n_fft=512, hop_length=256, win_length=512,
                window=self.window, length=audio.shape[0],
            )
        result = enhanced.detach().cpu().numpy().astype(np.float32, copy=False)
        if result.shape != audio.shape or not np.isfinite(result).all():
            raise RuntimeError("GTCRN produced an invalid output waveform.")
        return result
