# AURALIS software completion status

## Available desktop workflow
- GUI for WAV-file enhancement with DeepFilterNet2.
- GUI microphone capture until Stop, followed by segment enhancement.
- Selectable input and output audio devices.
- Original and enhanced WAV playback.
- Timestamped output files under results/auralis_run/.
- Background model loading and inference.

## Model availability
DeepFilterNet2 is the configured primary backend. GTCRN is not exposed as an active backup because a complete tracked GTCRN model, preprocessing path, and inference adapter were not present in the inspected software-freeze branch. The application does not pretend that an unavailable model is installed.

## Processing boundary
Microphone audio is captured until Stop, then enhanced as a complete segment using the repository df.enhance API. This is not causal chunk-by-chunk streaming, zero-latency communication, or physical acoustic ANC.

## Hardware boundary
This is the laptop/Windows workflow. Radxa ZERO 3W deployment still requires an ARM64 runtime, board audio integration, and on-board inference/latency measurements. No board compatibility or real-time performance claim is made.
