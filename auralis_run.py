#!/usr/bin/env python3
"""AURALIS: portable DeepFilterNet2 WAV and microphone-segment runner.

This is segment-based enhancement, not zero-latency streaming ANC.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from df.enhance import enhance, init_df, load_audio

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "auralis_run"


def as_numpy(audio):
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    if audio.ndim != 1:
        raise ValueError(f"Expected mono audio after processing; got shape {audio.shape}")
    return np.clip(audio, -1.0, 1.0)


def process_wav(input_path: Path, output_path: Path, model, state):
    input_path = input_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input WAV does not exist: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[AURALIS] Input: {input_path}")
    print(f"[AURALIS] Model sample rate: {state.sr()} Hz")
    start = time.perf_counter()
    audio, _ = load_audio(str(input_path), sr=state.sr())
    enhanced = enhance(model, state, audio)
    elapsed = time.perf_counter() - start
    output = as_numpy(enhanced)
    sf.write(str(output_path), output, int(state.sr()), subtype="PCM_16")
    duration = len(output) / float(state.sr())
    print(f"[AURALIS] Saved: {output_path}")
    print(f"[AURALIS] Output duration: {duration:.2f} s")
    print(f"[AURALIS] Processing time: {elapsed:.3f} s")
    if duration > 0:
        print(f"[AURALIS] Segment RTF: {elapsed / duration:.4f} (below 1 is faster than audio duration)")
    return output_path


def process_dual_wav(input_path: Path, output_path: Path, primary: str, fallback_enabled: bool):
    """Enhance a WAV through the common DFN2/GTCRN interface."""
    from src.inference.dual_model import DualModelEnhancer

    input_path = input_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input WAV does not exist: {input_path}")
    audio, sample_rate = sf.read(str(input_path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1, dtype=np.float32)
    engine = DualModelEnhancer(primary=primary, fallback_enabled=fallback_enabled)
    started = time.perf_counter()
    result = engine.enhance(audio, int(sample_rate))
    elapsed = time.perf_counter() - started
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), result.audio, result.sample_rate, subtype="PCM_16")
    duration = len(result.audio) / float(result.sample_rate)
    print(f"[AURALIS] Requested model: {result.requested_model}")
    print(f"[AURALIS] Model used: {result.used_model}")
    print(f"[AURALIS] Fallback used: {result.fallback_used}")
    print(f"[AURALIS] Saved: {output_path}")
    print(f"[AURALIS] Processing time: {elapsed:.3f} s")
    if duration > 0:
        print(f"[AURALIS] Segment RTF: {elapsed / duration:.4f}")
    return output_path


def record_segment(seconds: float, device: int | None, output_path: Path):
    if seconds <= 0 or seconds > 300:
        raise ValueError("--seconds must be greater than 0 and no more than 300")
    info = sd.query_devices(device, "input")
    sample_rate = int(round(float(info["default_samplerate"])))
    if sample_rate <= 0:
        raise RuntimeError("Could not determine the microphone sample rate")
    frames = int(seconds * sample_rate)
    print(f"[AURALIS] Recording {seconds:.1f} s at {sample_rate} Hz")
    print("[AURALIS] Speak into the selected microphone now...")
    recording = sd.rec(
        frames,
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        device=device,
    )
    sd.wait()
    recording = np.asarray(recording, dtype=np.float32).reshape(-1)
    if recording.size == 0 or not np.isfinite(recording).all():
        raise RuntimeError("Microphone returned empty or invalid audio")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), recording, sample_rate, subtype="PCM_16")
    print(f"[AURALIS] Raw microphone recording saved: {output_path}")
    return output_path


def list_devices():
    print(sd.query_devices())


def main():
    parser = argparse.ArgumentParser(
        description="AURALIS DeepFilterNet2 segment-based speech enhancement"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    wav_cmd = sub.add_parser("enhance", help="Enhance an existing WAV file")
    wav_cmd.add_argument("input", type=Path, help="Input WAV file")
    wav_cmd.add_argument("-o", "--output", type=Path, default=None, help="Output WAV path")
    wav_cmd.add_argument("--play", action="store_true", help="Play enhanced output")
    wav_cmd.add_argument("--model", choices=("dfn2", "gtcrn"), default="dfn2", help="Requested enhancement model")
    wav_cmd.add_argument("--fallback", action="store_true", help="Try the other model if the requested model fails")

    mic_cmd = sub.add_parser("mic", help="Record a microphone segment and enhance it")
    mic_cmd.add_argument("--seconds", type=float, default=5.0, help="Recording duration (default: 5 seconds)")
    mic_cmd.add_argument("--input-device", type=int, default=None, help="sounddevice input device index")
    mic_cmd.add_argument("--output-device", type=int, default=None, help="sounddevice output device index for --play")
    mic_cmd.add_argument("-o", "--output", type=Path, default=None, help="Enhanced output WAV path")
    mic_cmd.add_argument("--play", action="store_true", help="Play enhanced output")
    mic_cmd.add_argument("--model", choices=("dfn2", "gtcrn"), default="dfn2", help="Requested enhancement model")
    mic_cmd.add_argument("--fallback", action="store_true", help="Try the other model if the requested model fails")

    sub.add_parser("devices", help="List audio input/output devices")

    args = parser.parse_args()
    if args.command == "devices":
        list_devices()
        return

    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.command == "enhance":
        output = args.output or (RESULTS / f"{args.input.stem}_enhanced.wav")
        raw_input = args.input
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        raw_input = RESULTS / f"mic_input_{stamp}.wav"
        output = args.output or (RESULTS / f"mic_enhanced_{stamp}.wav")

    if args.command == "mic":
        raw_input = record_segment(args.seconds, args.input_device, raw_input)

    if args.model != "dfn2" or args.fallback:
        print(f"[AURALIS] Requested model: {args.model}; fallback: {args.fallback}")
        output = process_dual_wav(raw_input, output, args.model, args.fallback)
    else:
        # Preserve the existing, user-confirmed DFN2 desktop/CLI path by default.
        print("[AURALIS] Loading DeepFilterNet2 (first run may download model assets)...")
        model, state, _ = init_df("DeepFilterNet2")
        print("[AURALIS] Model loaded.")
        output = process_wav(raw_input, output, model, state)

    if args.play:
        enhanced_audio, sr = sf.read(str(output), dtype="float32")
        if enhanced_audio.ndim > 1:
            enhanced_audio = enhanced_audio.mean(axis=1)
        print("[AURALIS] Playing enhanced output...")
        sd.play(enhanced_audio, int(sr), device=getattr(args, "output_device", None))
        sd.wait()
        print("[AURALIS] Playback finished.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[AURALIS] Interrupted by user.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"\n[AURALIS] ERROR: {exc}")
        print("Tip: run python auralis_run.py devices to check audio devices.")
        raise SystemExit(1)
