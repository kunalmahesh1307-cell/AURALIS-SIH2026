# AURALIS software completion status

## Available desktop workflow
- GUI for WAV-file enhancement and microphone capture until Stop, followed by segment enhancement.
- Selectable input and output audio devices.
- Original and enhanced WAV playback.
- Timestamped output files under results/auralis_run/.
- DFN2/GTCRN model selector and optional fallback checkbox are implemented on branch dual-model-gtcrn-integration.
- The portable CLI accepts --model dfn2|gtcrn and --fallback. The default command preserves the original DFN2-only path for backwards compatibility.

## Model architecture
- Primary: DeepFilterNet2, preserving the existing validated 48 kHz workflow.
- Backup: GTCRN through sherpa-onnx using the published gtcrn_simple ONNX model at 16 kHz.
- Common interface: src/inference/dual_model.py; reports requested model, actual model used, and whether fallback occurred.
- GTCRN model downloader: python scripts/download_gtcrn_model.py.
- Optional dependency: requirements-gtcrn.txt. It is intentionally separate from requirements.txt so the known Windows DFN2 setup remains unaffected.

## Validation status
- Unit tests for backend selection, GTCRN fallback, explicit GTCRN primary selection, disabled fallback, both-backend failure, and invalid input have been added.
- Unit-test CI completed successfully on an earlier dual-model branch commit.
- GitHub Actions run #31 passed a real GTCRN inference smoke test on Ubuntu x86_64 using sherpa-onnx 2.0.4 and the official downloaded ONNX artifact. Windows and ARM64 runtime/audio validation remain open.
- User's Windows GUI baseline must be rechecked after pulling the branch.
- No matched DFN2-vs-GTCRN PESQ/STOI/SNR/RTF comparison has been completed yet.

## Processing boundary
Microphone capture is still record-until-Stop followed by segment enhancement. It is not true causal chunk-by-chunk live streaming, zero-latency communication, or physical acoustic ANC.

## Hardware boundary
This is the laptop/software workflow. ARM64 package support, Radxa audio integration, and on-board inference/latency remain separate validation gates. No board compatibility or embedded real-time performance claim is made.
