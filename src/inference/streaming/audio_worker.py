"""Bounded worker thread for stateful AURALIS streaming inference.

Audio callbacks should call submit() and read_output() only. Model inference and
runtime initialization/finalization stay on this worker thread.
"""
from __future__ import annotations

import queue
import threading
from typing import Optional

import numpy as np

from .dfn2_backend import DFN2StreamingBackend


class StreamingAudioWorker:
    """Runs DFN2 inference off the audio callback using bounded queues."""

    def __init__(
        self,
        input_queue_depth: int = 8,
        output_queue_depth: int = 8,
        backend_options: Optional[dict] = None,
    ) -> None:
        if input_queue_depth < 1 or output_queue_depth < 1:
            raise ValueError("Queue depths must both be at least one.")
        self._input: queue.Queue[object] = queue.Queue(maxsize=input_queue_depth)
        self._output: queue.Queue[np.ndarray] = queue.Queue(maxsize=output_queue_depth)
        self._backend_options = backend_options or {}
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._error: Optional[BaseException] = None
        self.input_overruns = 0
        self.output_overruns = 0

    @property
    def error(self) -> Optional[BaseException]:
        return self._error

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, ready_timeout: float = 30.0) -> None:
        if self.is_running:
            raise RuntimeError("Streaming worker is already running.")
        self._stop.clear()
        self._ready.clear()
        self._error = None
        self._thread = threading.Thread(
            target=self._run, name="AURALIS-DFN2-inference", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(timeout=ready_timeout):
            self.stop(timeout=1.0)
            raise TimeoutError("Timed out while initializing the DFN2 streaming runtime.")
        if self._error is not None:
            raise RuntimeError("DFN2 streaming worker failed to initialize.") from self._error

    def submit(self, samples: np.ndarray) -> bool:
        """Non-blocking callback-safe enqueue. False means input queue was full."""
        if not self.is_running or self._stop.is_set():
            return False
        chunk = np.asarray(samples, dtype=np.float32)
        if chunk.ndim != 1:
            raise ValueError(f"Expected mono 1-D audio; got shape {chunk.shape}.")
        if not np.isfinite(chunk).all():
            raise ValueError("Audio chunk contains NaN or infinite samples.")
        try:
            self._input.put_nowait(chunk.copy())
            return True
        except queue.Full:
            self.input_overruns += 1
            return False

    @property
    def pending_output_chunks(self) -> int:
        """Number of processed chunks waiting for the audio callback."""
        return self._output.qsize()

    def read_output(self, timeout: float = 0.0) -> Optional[np.ndarray]:
        """Read one processed chunk; timeout=0 keeps output callbacks non-blocking."""
        try:
            return self._output.get(timeout=timeout)
        except queue.Empty:
            return None

    def _publish(self, chunk: np.ndarray) -> None:
        if chunk.size == 0:
            return
        try:
            self._output.put_nowait(chunk)
        except queue.Full:
            # Keep the newest audio rather than allowing latency to grow without bound.
            try:
                self._output.get_nowait()
            except queue.Empty:
                pass
            try:
                self._output.put_nowait(chunk)
                self.output_overruns += 1
            except queue.Full:
                self.output_overruns += 1

    def _run(self) -> None:
        backend = None
        try:
            backend = DFN2StreamingBackend(**self._backend_options)
            self._ready.set()
            while True:
                try:
                    item = self._input.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is None:
                    break
                self._publish(backend.process(item))
            self._publish(backend.flush())
        except BaseException as exc:
            self._error = exc
            self._ready.set()
        finally:
            if backend is not None:
                backend.close()

    def stop(self, timeout: float = 10.0) -> None:
        """Stop accepting work, drain queued chunks, flush the model and join."""
        if self._thread is None:
            return
        self._stop.set()
        # Shutdown runs on the control thread, not the audio callback. Wait for
        # queue capacity rather than silently discarding a captured audio chunk.
        if self._thread.is_alive():
            try:
                self._input.put(None, timeout=timeout)
            except queue.Full as exc:
                raise TimeoutError(
                    "Timed out waiting to enqueue the streaming stop marker."
                ) from exc
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            raise TimeoutError("DFN2 streaming worker did not stop within the timeout.")
        self._thread = None
        if self._error is not None:
            raise RuntimeError("DFN2 streaming worker failed.") from self._error
