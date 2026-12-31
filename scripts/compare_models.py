"""Run matched DFN2 vs GTCRN inference and optional objective metrics."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
from src.inference.dual_model import DualModelEnhancer, _resample


def read_mono(path: Path):
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return np.ascontiguousarray(audio.mean(axis=1, dtype=np.float32)), int(rate)


def snr_db(reference, estimate):
    reference = np.asarray(reference, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    length = min(reference.size, estimate.size)
    reference, estimate = reference[:length], estimate[:length]
    noise = reference - estimate
    signal_power = float(np.mean(reference * reference))
    noise_power = float(np.mean(noise * noise))
    if noise_power <= 1e-15:
        return float("inf")
    if signal_power <= 1e-15:
        return float("-inf")
    return 10.0 * np.log10(signal_power / noise_power)


def optional_quality_metrics(clean, noisy, enhanced, sample_rate):
    metrics = {}
    try:
        clean16 = _resample(clean, sample_rate, 16000)
        noisy16 = _resample(noisy, sample_rate, 16000)
        enhanced16 = _resample(enhanced, sample_rate, 16000)
        length = min(clean16.size, noisy16.size, enhanced16.size)
        clean16, noisy16, enhanced16 = clean16[:length], noisy16[:length], enhanced16[:length]
        from pesq import pesq
        metrics["pesq_noisy"] = float(pesq(16000, clean16, noisy16, "wb"))
        metrics["pesq_enhanced"] = float(pesq(16000, clean16, enhanced16, "wb"))
    except Exception as exc:
        metrics["pesq_error"] = str(exc)
    try:
        from pystoi import stoi
        length = min(clean.size, noisy.size, enhanced.size)
        metrics["stoi_noisy"] = float(stoi(clean[:length], noisy[:length], sample_rate, extended=False))
        metrics["stoi_enhanced"] = float(stoi(clean[:length], enhanced[:length], sample_rate, extended=False))
    except Exception as exc:
        metrics["stoi_error"] = str(exc)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Noisy mono/stereo WAV")
    parser.add_argument("--clean", type=Path, help="Optional aligned clean-reference WAV for PESQ/STOI/SNR")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "model_comparison")
    args = parser.parse_args()

    noisy, rate = read_mono(args.input)
    clean = None
    if args.clean:
        clean, clean_rate = read_mono(args.clean)
        if clean_rate != rate:
            clean = _resample(clean, clean_rate, rate)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"input": str(args.input), "sample_rate": rate, "models": {}}
    if args.clean:
        report["clean_reference"] = str(args.clean)
        report["snr_noisy_db"] = snr_db(clean, noisy)

    for model_name in ("dfn2", "gtcrn"):
        started = time.perf_counter()
        result = DualModelEnhancer(primary=model_name, fallback_enabled=False).enhance(noisy, rate)
        elapsed = time.perf_counter() - started
        output_path = args.output_dir / f"{args.input.stem}_{model_name}.wav"
        sf.write(str(output_path), result.audio, rate, subtype="PCM_16")
        duration = len(noisy) / float(rate)
        entry = {
            "output": str(output_path),
            "processing_seconds": elapsed,
            "audio_duration_seconds": duration,
            "rtf": elapsed / duration if duration else None,
            "fallback_used": result.fallback_used,
        }
        if clean is not None:
            entry["snr_enhanced_db"] = snr_db(clean, result.audio)
            entry["snr_improvement_db"] = entry["snr_enhanced_db"] - report["snr_noisy_db"]
            entry.update(optional_quality_metrics(clean, noisy, result.audio, rate))
        report["models"][model_name] = entry
        print(f"{model_name}: {elapsed:.3f}s, RTF={entry['rtf']:.4f}, output={output_path}")

    report_path = args.output_dir / f"{args.input.stem}_comparison.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Comparison report: {report_path}")


if __name__ == "__main__":
    main()
