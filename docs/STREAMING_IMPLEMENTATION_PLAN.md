# AURALIS Streaming Implementation Plan

## Current stable baseline

The Windows desktop application on `auralis-software-completion` is a segment-based DFN2 workflow:

`Microphone/WAV -> capture or load -> Stop (for microphone) -> DFN2 enhance() -> WAV output -> playback`

This workflow is working on the developer's Windows machine and must be preserved. It is not a causal streaming pipeline.

## Streaming target

The next runtime target is Linux ARM64 on the planned Radxa ZERO 3W. The intended data path is:

`ALSA/PulseAudio input -> fixed-size audio frames -> stateful DFN2 streaming processor -> bounded output queue -> ALSA/PulseAudio output`

The audio callback must only copy samples into/out of bounded queues. Model inference must run on a dedicated worker thread. Queue overflow/underflow, device loss, shutdown, and model initialization errors must be handled without blocking the audio callback.

## Runtime decision

### Compatibility investigation result (2026-12-31)

The upstream `outspeed-ai/dfnstream-py` 0.2.1 source was inspected directly:

- Its low-level C-API streaming class defaults to `DeepFilterNet3_ll_onnx.tar.gz`; AURALIS must never use that default.
- The package source includes explicit `DeepFilterNet2_onnx.tar.gz` and `DeepFilterNet2_onnx_ll.tar.gz` model archives.
- The Python wrapper accepts a custom `model_path`, and its C API loads that archive. This provides a concrete DFN2-specific integration route, rather than an assumed compatibility claim.
- AURALIS now has an isolated adapter at `src/inference/streaming/dfn2_backend.py` that explicitly selects `DeepFilterNet2_onnx.tar.gz`, checks for mono finite float32 audio, exposes arbitrary chunk processing and finalization, and verifies the runtime sample rate.
- A bounded worker at `src/inference/streaming/audio_worker.py` now owns runtime initialization, inference, queueing, finalization, and cleanup off the audio callback thread. Input/output queues have fixed capacities and overrun counters.
- Optional dependency pin is in `requirements-streaming.txt`; the existing Windows `requirements.txt` is unchanged.

This is an implementation integration point, not yet a verified runtime result. The package's native ARM64 library/model archive must still be installed and exercised on the target Linux image. The DFN2 ONNX streaming archive is an upstream converted asset, not the same file as the project's PyTorch checkpoint; output parity and quality against the existing DFN2 segment baseline must be measured before claiming equivalent quality.


- Keep the existing `DeepFilterNet==0.5.6` Python `init_df()/enhance()` path for Windows WAV and record-then-enhance mode.
- Do not simulate streaming by repeatedly calling whole-segment `enhance()` on arbitrary chunks. That would reset/lose temporal model state and may introduce boundary artefacts.
- The selected candidate is `dfnstream-py==0.2.1`. Its default is DFN3, so AURALIS explicitly supplies the bundled `DeepFilterNet2_onnx.tar.gz` archive through the native streaming API. This must remain explicit; never rely on the upstream default.
- If the candidate cannot load the project's DFN2 model, use a version-pinned native libDF/DeepFilterNet2 streaming runtime or export a stateful DFN2 ONNX model with explicit recurrent state. Do not silently switch to DFN3.

## Audio device bridge (added 2026-12-31)\n\n`src/inference/streaming/sounddevice_duplex.py` connects a mono 48 kHz input and output through `sounddevice.Stream`. The PortAudio callback only enqueues captured samples and drains already-processed samples; inference stays on the worker thread. Output callback underflow is filled with silence, queues remain bounded, and counters are exposed through `stats()`. Shutdown stops capture first, keeps playback alive while the worker drains and flushes, then closes the stream.\n\nOn Linux ARM64 after installing the optional runtime and project audio requirements:\n\n```bash\npython -m src.inference.streaming.sounddevice_duplex --list-devices\npython -m src.inference.streaming.sounddevice_duplex --input-device 0 --output-device 0\n```\n\nUse the device indices/names reported by the first command. The default device can be selected by omitting both device arguments. Both selected devices must support mono 48 kHz float32. This command is a hardware smoke test, not a performance or quality certification.\n\n## Required implementation modules

1. `audio_io`: device enumeration, mono conversion, sample-rate negotiation, bounded input/output queues.
2. `streaming_engine`: one persistent DFN2 processor instance; frame/chunk processing; delay compensation and flush.
3. `audio_worker`: dedicated inference thread, queue telemetry, graceful stop.
4. `device_adapter`: Linux ARM64 ALSA integration; Windows GUI remains compatible with the existing segment workflow.
5. `runtime_config`: model path, sample rate, frame/hop size, queue depth, attenuation and device selection.

## Completion criteria

- The same DFN2 model family is used; no implicit DFN3 substitution.
- Model state persists across consecutive chunks.
- Input and output audio run concurrently; Stop flushes delayed samples cleanly.
- No unbounded queue growth; callback does not run model inference.
- Output sample rate and channel layout are explicit.
- Startup, missing model, device errors, underrun/overrun, and shutdown are handled.
- Latency/RTF and audio-quality metrics are recorded on the target board before claiming real-time operation.

## Current status

DFN2 adapter and optional dependency pin are committed. The Windows segment-based desktop workflow remains unchanged. Native runtime execution on Linux ARM64, sounddevice/ALSA device integration, GUI integration, and Radxa deployment are not yet validated. The worker/backend modules are committed but have not been run against the native package in this environment.
