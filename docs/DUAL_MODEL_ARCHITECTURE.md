# AURALIS Dual-Model Inference

## Model roles

- Primary: DeepFilterNet2 (DFN2), preserving the validated AURALIS path.
- Backup: GTCRN using the official gtcrn_simple ONNX artifact through sherpa-onnx.
- Both are independent backends behind DualModelEnhancer.
- The result reports requested model, actual model used, and whether fallback occurred.

## GTCRN model artifact

Download the published model automatically with:

python scripts/download_gtcrn_model.py

The default destination is models/gtcrn/gtcrn_simple.onnx. You can override it with --output or set AURALIS_GTCRN_MODEL. The binary is not committed to Git.

Install the optional runtime:

pip install -r requirements-gtcrn.txt

GTCRN operates at 16 kHz mono. The adapter resamples the caller's audio to 16 kHz, invokes sherpa-onnx, converts output back to the caller's original sample rate, and aligns duration. DFN2's existing 48 kHz model path remains unchanged.

## Python API

    import soundfile as sf
    from src.inference.dual_model import DualModelEnhancer

    audio, sample_rate = sf.read("noisy.wav", dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    engine = DualModelEnhancer(primary="dfn2", fallback_enabled=True)
    result = engine.enhance(audio, sample_rate)
    sf.write("enhanced.wav", result.audio, result.sample_rate)
    print(result.requested_model, result.used_model, result.fallback_used)

Select GTCRN as requested model with primary="gtcrn". Set fallback_enabled=False to disable automatic fallback.

## CLI usage

- GTCRN: python auralis_run.py enhance input.wav --model gtcrn -o enhanced_gtcrn.wav
- DFN2 with GTCRN fallback: python auralis_run.py enhance input.wav --model dfn2 --fallback -o enhanced.wav
- The same --model and --fallback options are available for microphone segment capture.
- The existing default command remains the original DFN2-only path for backwards compatibility.

## Matched model comparison

Run both models on the same noisy WAV with no automatic fallback so the comparison measures each model independently:

python scripts/compare_models.py noisy.wav --clean clean_reference.wav

The script saves separate enhanced WAVs and a JSON report with processing time, RTF, SNR and optional PESQ/STOI (when pystoi and pesq are installed). The clean reference must be time-aligned with the noisy mixture. Without --clean, it still reports per-model inference time and RTF.

## Streaming boundary

The GTCRN backend currently uses sherpa-onnx OfflineSpeechDenoiser for complete WAV/microphone segments. It is not yet wired into the existing causal streaming worker. The official GTCRN project publishes a separate stateful streaming ONNX graph with convolution/TRA/inter-RNN caches; integrating that graph requires its own frame/STFT overlap-add adapter and state-reset/flush tests. Do not claim GTCRN live streaming until that work is completed.

## Validation gates

The model-selection and fallback policy unit tests pass. Actual GTCRN ONNX inference smoke test also passed on Ubuntu x86_64 in GitHub Actions using sherpa-onnx 2.0.4 and the downloaded model. Windows and ARM64 deployment still require separate validation. ARM64 deployment, true live streaming, and objective quality parity are separate validation gates and are not claimed complete.
