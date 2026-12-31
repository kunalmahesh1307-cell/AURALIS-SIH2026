# AURALIS Dual-Model Inference

## Model roles

- Primary: DeepFilterNet2 (DFN2), preserving the validated AURALIS path.
- Backup: GTCRN using the official gtcrn_simple ONNX artifact through sherpa-onnx.
- Both are independent backends behind DualModelEnhancer.
- The result reports requested model, actual model used, and whether fallback occurred.

## GTCRN model artifact

Download the published model:

https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx

Place it at models/gtcrn/gtcrn_simple.onnx, or set AURALIS_GTCRN_MODEL to its path. The binary is not committed to Git.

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

## Validation gates

The model-selection and fallback policy can be unit-tested without neural runtimes. Actual GTCRN inference requires the optional sherpa-onnx package and model artifact. ARM64 deployment, true live streaming, and objective quality parity are separate validation gates and are not claimed complete.
