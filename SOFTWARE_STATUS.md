# AURALIS software and deployment status

## Windows desktop verification
- GUI opens successfully on the user's Windows environment.
- WAV/microphone capture and playback are part of the existing workflow.
- User confirmed selecting **GTCRN (Backup)** in the GUI and completing Enhance without an error.
- DFN2 remains the primary/default model; GTCRN is the independent selectable backup.
- The torchaudio AudioMetaData message seen during launch is a warning, not an inference failure.
- Microphone capture is record-until-Stop then whole-segment enhancement; not zero-latency streaming.

## Dual-model evidence and boundary
- Both model paths have been integrated into the desktop workflow.
- Existing matched offline evaluation reported 90/90 inference success for each model. The supplied aggregate quality comparison favoured DFN2; GTCRN is retained as a genuine backup. These are offline dataset results, not board measurements.
- Fallback is failure-based and the application reports the model actually used.
- Do not claim end-to-end embedded real-time performance without target-board measurements.

## Radxa ZERO 3W / 3E software package
Prepared on `feature/dual-model-gtcrn`:
- `auralis_board.py`: headless dual-model WAV and microphone-segment runner.
- `requirements-radxa.txt`: pinned ARM64 runtime set (Debian 12 / Python 3.11).
- `deploy/radxa/install_debian12.sh`: ARM64 environment setup and GTCRN checkpoint download.
- `deploy/radxa/run_board.sh`: board runner.
- `docs/RADXA_DEPLOYMENT.md`: OS, board, audio and run instructions.
- Existing `src/inference/streaming/` path is optional and DFN2-specific; it explicitly selects DFN2 ONNX rather than the upstream DFN3 default.

## Not yet hardware-verified
No Radxa board is available in this development session. The installer, ARM64 package resolution, USB audio enumeration, both real model inferences, thermal behaviour and sustained RTF have not been run on a physical ZERO 3W/3E. The Tkinter Windows GUI is not the board UI; the prepared board entry point is headless CLI. GTCRN is not yet a causal streaming backend.

## Completion definition
The software repository now contains a prepared board installation and inference path. Final hardware acceptance still requires booting Radxa OS, running the installer, testing one WAV with each model and checking the chosen USB audio devices. Do not label the board deployment as verified until those steps pass.
