"""Explicit DeepFilterNet2 streaming adapter for the optional dfnstream-py runtime.

This backend is deliberately separate from the existing df.enhance() segment path.
It selects the packaged DFN2 ONNX streaming archive explicitly; it never relies on
 dfnstream-py's default model (which currently selects a DFN3 low-latency archive).
"""
from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Optional

import numpy as np


class DFN2StreamingBackend:
    """Stateful 48 kHz mono DFN2 stream processor.

    Install the optional runtime with:
        python -m pip install "dfnstream-py==0.2.1"

    The upstream package must ship its Linux native library and the
    DeepFilterNet2_onnx.tar.gz model archive for the current platform.
    """

    SAMPLE_RATE = 48_000

    def __init__(
        self,
        model_archive: Optional[Path] = None,
        attenuation_limit_db: Optional[float] = None,
    ) -> None:
        if find_spec("dfnstream_py") is None:
            raise RuntimeError(
                "DFN2 streaming dependency missing. Install "
                "dfnstream-py==0.2.1 in the active environment."
            )

        from dfnstream_py import DeepFilterNetStreaming

        package_root = Path(__import__("dfnstream_py").__file__).resolve().parent
        default_archive = (
            package_root / "models" / "DeepFilterNet2_onnx.tar.gz"
        )
        self.model_archive = Path(model_archive or default_archive).expanduser().resolve()
        if not self.model_archive.is_file():
            raise FileNotFoundError(
                "DFN2 streaming model archive not found: "
                f"{self.model_archive}. Expected the upstream "
                "DeepFilterNet2_onnx.tar.gz asset."
            )

        self._processor = DeepFilterNetStreaming(
            model_path=str(self.model_archive),
            atten_lim=attenuation_limit_db,
            log_level="warn",
            compensate_delay=True,
        )
        self.frame_length = int(self._processor.frame_length)
        self.sample_rate = int(self._processor.sample_rate)
        if self.sample_rate != self.SAMPLE_RATE:
            self.close()
            raise RuntimeError(
                f"DFN2 runtime expects {self.SAMPLE_RATE} Hz, "
                f"but reports {self.sample_rate} Hz."
            )
        if self.frame_length <= 0:
            self.close()
            raise RuntimeError("DFN2 runtime returned an invalid frame length.")
        self._closed = False

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Process arbitrary-sized mono float32 chunks while retaining model state."""
        if self._closed:
            raise RuntimeError("DFN2 streaming backend is closed.")
        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError(f"Expected mono 1-D audio; got shape {audio.shape}.")
        if not np.isfinite(audio).all():
            raise ValueError("Audio chunk contains NaN or infinite samples.")
        if audio.size == 0:
            return np.empty(0, dtype=np.float32)
        return np.asarray(self._processor.process_chunk(audio), dtype=np.float32).reshape(-1)

    def flush(self) -> np.ndarray:
        """Flush the final partial frame and the runtime's delay-compensation buffer."""
        if self._closed:
            return np.empty(0, dtype=np.float32)
        tail = self._processor.finalize()
        return np.asarray(tail, dtype=np.float32).reshape(-1)

    def close(self) -> None:
        if not getattr(self, "_closed", True):
            self._processor.close()
            self._closed = True

    def __enter__(self) -> "DFN2StreamingBackend":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
