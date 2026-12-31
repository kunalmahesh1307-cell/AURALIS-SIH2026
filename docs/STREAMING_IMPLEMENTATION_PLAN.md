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

- Keep the existing `DeepFilterNet==0.5.6` Python `init_df()/enhance()` path for Windows WAV and record-then-enhance mode.
- Do not simulate streaming by repeatedly calling whole-segment `enhance()` on arbitrary chunks. That would reset/lose temporal model state and may introduce boundary artefacts.
- A candidate streaming runtime is `dfnstream-py`, which exposes `process_chunk()`, `process_frame()`, `finalize()`, and `close()`, and documents Linux ARM64 support. Its public README does not establish that the default bundled model is specifically DeepFilterNet2 or that the user's DFN2 checkpoint/config can be loaded unchanged. Therefore, do not wire it into AURALIS or claim DFN2 streaming until model compatibility and licensing/assets are confirmed.
- If the candidate cannot load the project's DFN2 model, use a version-pinned native libDF/DeepFilterNet2 streaming runtime or export a stateful DFN2 ONNX model with explicit recurrent state. Do not silently switch to DFN3.

## Required implementation modules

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

Planning/compatibility gate only. The Windows segment-based desktop workflow is working. Stateful streaming and Radxa deployment are not yet implemented or validated.
