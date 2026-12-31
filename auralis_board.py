#!/usr/bin/env python3
"""AURALIS headless dual-model runner for Radxa ZERO 3W/3E (Linux ARM64).

This is a record/load -> enhance -> save workflow. It is not causal live streaming.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models" / "checkpoints" / "model_trained_on_dns3.tar"
RESULTS = ROOT / "results" / "auralis_run"


def build_enhancer():
    from src.inference.streaming.dfn2_backend import DFN2StreamingBackend
    from src.inference.gtcrn_backend import GTCRNBackend
    from src.inference.model_router import DualModelEnhancer

    class LazyBackend:
        def __init__(self, factory, sample_rate):
            self.factory = factory
            self.sample_rate = sample_rate
            self.instance = None

        def enhance(self, samples, sample_rate):
            if self.instance is None:
                self.instance = self.factory()
            return self.instance.enhance(samples, sample_rate)

    class DFN2BoardBackend:
        sample_rate = 48000

        def enhance(self, samples, sample_rate):
            if sample_rate != self.sample_rate:
                raise ValueError("DFN2 board streaming backend expects 48 kHz audio.")
            processor = DFN2StreamingBackend()
            try:
                first = processor.process(samples)
                tail = processor.flush()
                output = np.concatenate((first, tail)).astype(np.float32, copy=False)
            finally:
                processor.close()
            if output.shape[0] < len(samples):
                output = np.pad(output, (0, len(samples) - output.shape[0]))
            return output[:len(samples)]

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"GTCRN checkpoint missing: {CHECKPOINT}. Run deploy/radxa/install_debian12.sh."
        )
    import torch
    torch.set_num_threads(2)
    return DualModelEnhancer(
        dfn2_backend=LazyBackend(DFN2BoardBackend, DFN2BoardBackend.sample_rate),
        gtcrn_backend=LazyBackend(lambda: GTCRNBackend(CHECKPOINT, device="cpu"), GTCRNBackend.sample_rate),
    )


def enhance_file(args):
    source = Path(args.input).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    audio, rate = sf.read(str(source), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("Input audio is empty or contains invalid samples.")
    enhancer = build_enhancer()
    start = time.perf_counter()
    result = enhancer.enhance(audio, int(rate), model=args.model, fallback=not args.no_fallback)
    elapsed = time.perf_counter() - start
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output), np.clip(result.audio, -1.0, 1.0), int(rate), subtype="PCM_16")
    duration = len(result.audio) / float(rate)
    print(f"[AURALIS] Requested model: {result.requested_model}")
    print(f"[AURALIS] Actual model used: {result.used_model}")
    print(f"[AURALIS] Fallback used: {result.fallback_used}")
    print(f"[AURALIS] Output: {output}")
    print(f"[AURALIS] Processing: {elapsed:.3f}s | Audio: {duration:.3f}s | RTF: {elapsed/max(duration, 1e-9):.4f}")


def record_and_enhance(args):
    device = args.input_device
    info = sd.query_devices(device, "input")
    rate = int(round(float(info["default_samplerate"])))
    if rate <= 0:
        raise RuntimeError("Could not determine microphone sample rate.")
    print(f"[AURALIS] Recording {args.seconds:.1f}s at {rate}Hz. Speak now...")
    audio = sd.rec(int(args.seconds * rate), samplerate=rate, channels=1,
                   dtype="float32", device=device)
    sd.wait()
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise RuntimeError("Microphone capture returned empty/invalid audio.")
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    raw = RESULTS / f"radxa_mic_{stamp}.wav"
    out = RESULTS / f"radxa_enhanced_{stamp}.wav"
    sf.write(str(raw), audio, rate, subtype="PCM_16")
    args.input, args.output = str(raw), str(out)
    enhance_file(args)
    if args.play:
        enhanced, out_rate = sf.read(str(out), dtype="float32")
        sd.play(enhanced, int(out_rate), device=args.output_device)
        sd.wait()


def main():
    parser = argparse.ArgumentParser(description="AURALIS dual-model Radxa CPU runner")
    sub = parser.add_subparsers(dest="command", required=True)
    wav = sub.add_parser("enhance", help="Enhance an input WAV file")
    wav.add_argument("input")
    wav.add_argument("-o", "--output", default="results/auralis_run/enhanced.wav")
    wav.add_argument("--model", choices=("dfn2", "gtcrn"), default="dfn2")
    wav.add_argument("--no-fallback", action="store_true")
    wav.set_defaults(func=enhance_file)
    mic = sub.add_parser("mic", help="Record a segment, enhance it, and optionally play it")
    mic.add_argument("--seconds", type=float, default=5.0)
    mic.add_argument("--input-device", type=int, default=None)
    mic.add_argument("--output-device", type=int, default=None)
    mic.add_argument("--model", choices=("dfn2", "gtcrn"), default="dfn2")
    mic.add_argument("--no-fallback", action="store_true")
    mic.add_argument("--play", action="store_true")
    mic.set_defaults(func=record_and_enhance)
    args = parser.parse_args()
    if hasattr(args, "seconds") and not 0 < args.seconds <= 300:
        parser.error("--seconds must be >0 and <=300")
    args.func(args)


if __name__ == "__main__":
    main()
