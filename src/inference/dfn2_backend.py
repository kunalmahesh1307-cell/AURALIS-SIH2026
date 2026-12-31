"""Segment-based DFN2 adapter matching the common AURALIS backend contract."""
from __future__ import annotations

import numpy as np


class DFN2Backend:
    sample_rate = 48000
    model_name = "DFN2"

    def __init__(self, device: str | None = None):
        try:
            import torch
            from df.enhance import init_df
        except ImportError as exc:
            raise RuntimeError("DFN2 requires the existing DeepFilterNet environment.") from exc
        self._torch = torch
        self.device = device
        self.model, _, self.suffix = init_df("DeepFilterNet2")
        self.model.eval()
        if device:
            self.model.to(torch.device(device))
        try:
            self._device = next(self.model.parameters()).device
        except StopIteration:
            self._device = torch.device(device or "cpu")

    def enhance(self, samples: np.ndarray, sample_rate: int = 48000) -> np.ndarray:
        if sample_rate != self.sample_rate:
            raise ValueError(f"DFN2 expects {self.sample_rate} Hz audio; got {sample_rate} Hz.")
        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
            raise ValueError("DFN2 accepts non-empty finite mono float32 audio.")
        from df.enhance import enhance
        _, state, _ = __import__("df.enhance", fromlist=["init_df"]).init_df("DeepFilterNet2")
        try:
            state = state.to(self._device)
        except AttributeError:
            pass
        waveform = self._torch.from_numpy(audio).unsqueeze(0).to(self._device)
        with self._torch.no_grad():
            output = enhance(self.model, state, waveform, pad=True)
        result = output.detach().cpu().numpy().squeeze().astype(np.float32, copy=False)
        if result.ndim != 1 or not np.isfinite(result).all():
            raise RuntimeError("DFN2 produced an invalid output waveform.")
        if result.shape != audio.shape:
            result = result[:audio.shape[0]]
            if result.shape[0] < audio.shape[0]:
                result = np.pad(result, (0, audio.shape[0] - result.shape[0]))
        return result
