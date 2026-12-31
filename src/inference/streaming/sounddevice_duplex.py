"""Full-duplex sounddevice bridge for the optional DFN2 streaming runtime.

The PortAudio callback only copies mono input into the bounded worker queue and
copies already-processed samples to the output buffer. Model inference remains
on StreamingAudioWorker's dedicated thread.
"""
from __future__ import annotations

import argparse
import collections
import threading
import time
from typing import Optional, Union

import numpy as np

from .audio_worker import StreamingAudioWorker

SAMPLE_RATE = 48_000
Device = Optional[Union[int, str]]


class SoundDeviceDuplex:
    """Connect one mono microphone and one mono speaker at 48 kHz."""

    def __init__(
        self,
        input_device: Device = None,
        output_device: Device = None,
        blocksize: int = 480,
        queue_depth: int = 12,
        backend_options: Optional[dict] = None,
    ) -> None:
        if blocksize < 0:
            raise ValueError("blocksize must be zero (host optimal) or positive.")
        self.input_device = input_device
        self.output_device = output_device
        self.blocksize = blocksize
        self.worker = StreamingAudioWorker(
            input_queue_depth=queue_depth,
            output_queue_depth=queue_depth,
            backend_options=backend_options,
        )
        self._pending: collections.deque[np.ndarray] = collections.deque()
        self._pending_offset = 0
        self._pending_lock = threading.Lock()
        self.input_callback_overflows = 0
        self.output_callback_underflows = 0
        self.callback_status_events = 0
        self._stream = None
        self._accept_input = threading.Event()
        self._sounddevice = None

    @staticmethod
    def list_devices() -> str:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "sounddevice is missing. Install the project's audio requirements."
            ) from exc
        return str(sd.query_devices())

    def _callback(self, indata, outdata, frames, time_info, status) -> None:
        # Keep this callback non-blocking: never run inference or wait on a queue.
        if status:
            self.callback_status_events += 1
        if self._accept_input.is_set() and not self.worker.submit(indata[:, 0]):
            self.input_callback_overflows += 1

        outdata.fill(0.0)
        written = 0
        with self._pending_lock:
            while written < frames:
                if not self._pending:
                    chunk = self.worker.read_output(timeout=0.0)
                    if chunk is None:
                        break
                    if chunk.size:
                        self._pending.append(chunk)
                    else:
                        continue

                current = self._pending[0]
                available = current.size - self._pending_offset
                take = min(frames - written, available)
                outdata[written : written + take, 0] = current[
                    self._pending_offset : self._pending_offset + take
                ]
                written += take
                self._pending_offset += take
                if self._pending_offset >= current.size:
                    self._pending.popleft()
                    self._pending_offset = 0

        if written < frames:
            self.output_callback_underflows += 1
        # Remaining output samples stay zero (silence) rather than blocking.

    def start(self) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "sounddevice is missing. Install the project's audio requirements."
            ) from exc
        if self._stream is not None:
            raise RuntimeError("Audio bridge is already started.")

        device = (self.input_device, self.output_device)
        sd.check_input_settings(
            device=self.input_device, channels=1,
            samplerate=SAMPLE_RATE, dtype="float32"
        )
        sd.check_output_settings(
            device=self.output_device, channels=1,
            samplerate=SAMPLE_RATE, dtype="float32"
        )

        self.worker.start()
        self._accept_input.set()
        try:
            self._stream = sd.Stream(
                samplerate=SAMPLE_RATE,
                blocksize=self.blocksize,
                device=device,
                channels=(1, 1),
                dtype="float32",
                callback=self._callback,
                latency="low",
            )
            self._stream.start()
            self._sounddevice = sd
        except BaseException:
            try:
                self.worker.stop()
            finally:
                if self._stream is not None:
                    self._stream.close()
                    self._stream = None
            raise

    def stop(self) -> None:
        """Stop capture, flush inference while playback remains active, then close I/O."""
        stream = self._stream
        self._accept_input.clear()
        try:
            # Keep the output callback alive while the worker drains input and
            # publishes DFN2's delayed tail, so the final samples can be played.
            self.worker.stop()
            if stream is not None:
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    with self._pending_lock:
                        local_pending = bool(self._pending)
                    if not local_pending and self.worker.pending_output_chunks == 0:
                        break
                    time.sleep(0.01)
        finally:
            self._stream = None
            if stream is not None:
                try:
                    stream.stop()
                finally:
                    stream.close()

    def stats(self) -> dict:
        return {
            "sample_rate": SAMPLE_RATE,
            "input_queue_overruns": self.worker.input_overruns,
            "output_queue_overruns": self.worker.output_overruns,
            "input_callback_overflows": self.input_callback_overflows,
            "output_callback_underflows": self.output_callback_underflows,
            "callback_status_events": self.callback_status_events,
            "worker_error": repr(self.worker.error) if self.worker.error else None,
        }

    def __enter__(self) -> "SoundDeviceDuplex":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run AURALIS stateful DFN2 microphone-to-speaker streaming."
    )
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--input-device", default=None)
    parser.add_argument("--output-device", default=None)
    parser.add_argument("--blocksize", type=int, default=480)
    parser.add_argument("--queue-depth", type=int, default=12)
    args = parser.parse_args()

    if args.list_devices:
        print(SoundDeviceDuplex.list_devices())
        return 0

    def parse_device(value):
        if value is None:
            return None
        try:
            return int(value)
        except ValueError:
            return value

    bridge = SoundDeviceDuplex(
        input_device=parse_device(args.input_device),
        output_device=parse_device(args.output_device),
        blocksize=args.blocksize,
        queue_depth=args.queue_depth,
    )
    try:
        bridge.start()
        print("AURALIS DFN2 streaming active. Press Ctrl+C to stop.")
        while True:
            threading.Event().wait(1.0)
    except KeyboardInterrupt:
        print("\\nStopping AURALIS audio stream...")
    finally:
        bridge.stop()
        print("Audio statistics:", bridge.stats())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
