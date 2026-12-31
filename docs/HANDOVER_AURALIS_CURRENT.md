# AURALIS SIH 2026 — Project Handover
Last updated: 31 December 2026 (dual-model scope clarified)
Repository: https://github.com/kunalmahesh1307-cell/AURALIS-SIH2026
Problem statement: SIH26052 — AI/ML adaptive digital speech enhancement / noise suppression for defence environments.

## How to resume in a new ChatGPT chat
1. Attach this file: `docs/HANDOVER_AURALIS_CURRENT.md`.
2. If the new chat cannot access GitHub, also attach a ZIP of the repository's latest `main` branch. Do not attach an old local ZIP or an old branch snapshot.
3. Paste the prompt below.

### Handover prompt (copy/paste)
You are continuing my existing AURALIS SIH 2026 project. Do NOT restart it or redesign it from scratch. Read the attached HANDOVER_AURALIS_CURRENT.md first, then inspect the latest GitHub repository and its current main branch before making changes. Preserve all existing functionality and files. Work directly on the existing repository, make actual code changes rather than only giving plans, and after every meaningful step update this handover Markdown with the new commit/branch/status, tests, limitations, and exactly what I need to do. Speak to me in Hinglish. Keep answers concise and practical. Never claim a test passed unless it was actually run. The project is AI/ML digital speech enhancement, not physical closed-loop ANC. DeepFilterNet2 (DFN2) is primary AND GTCRN must be integrated as a genuine independent backup/base model. Do not substitute DFN3. Neither model may be silently dropped. No hardware board has been purchased yet. First verify the current repo and the latest project state; do not assume this handover is newer than GitHub.

## User preferences and constraints
- Hinglish only; direct, concise, practical.
- User wants actual implementation, not another investigation/planning cycle.
- Existing code must be preserved; no restart/rewrite.
- No Raspberry Pi preference; choose the cheapest genuinely compatible board, but do not buy a board until price/stock and compatibility are verified.
- Hardware budget target approximately ₹8,000–₹10,000 all-in.
- No SBC purchased as of 31 Dec 2026.
- User wants this handover updated after every meaningful step, and wants the exact list of attachments plus a ready-to-paste prompt for a new chat.

## Project and model scope
- SIH 2026, PS ID SIH26052.
- AI/ML digital speech enhancement/noise suppression for stationary, non-stationary and impulsive defence noises.
- Target examples: gunshots, artillery, helicopter rotor, armored vehicle and emergency sirens.
- Dual-model requirement: DeepFilterNet2 (DFN2) is primary; GTCRN is a required independent backup/base model.
- Both models must have real inference paths, consistent input/output contracts, tests, and matched-case evaluation.
- Do not substitute DeepFilterNet3. Do not claim GTCRN integration is implemented until assets, runtime and tests are verified.
- Metrics to measure: PESQ, STOI, SNR; embedded latency/real-time factor (RTF).
- This is NOT physical closed-loop active noise cancellation.

## Confirmed Windows baseline
User confirmed the Windows GUI launches and works:
- GUI opens.
- Microphone recording works.
- DFN2 enhancement works.
- Original and enhanced playback works.
This is record-until-Stop followed by segment enhancement, not true causal live streaming.
Do not break this baseline.

Environment previously reported:
- Windows 11 Home 25H2.
- Intel Core Ultra 7 155U, 16 GB RAM.
- Python 3.12.10 benchmark environment.
- torch 2.2.0+cpu.
- DeepFilterNet 0.5.6 / DeepFilterLib 0.5.6.
- Existing local repo path: `C:\Users\kunal\AURALIS`.
- User previously had an issue where `torchaudio.load()` failed in a streaming benchmark; do not assume it is fixed.

## GitHub state
Repository: https://github.com/kunalmahesh1307-cell/AURALIS-SIH2026

At last verified state:
- Branch: `auralis-software-completion`.
- Latest branch commit: `7df9ebb5152398ed8f162ad3196106bc76575ba5`.
- PR #2: https://github.com/kunalmahesh1307-cell/AURALIS-SIH2026/pull/2
- PR base: `main`.
- PR contains desktop app/launcher and optional streaming components.
- Compare at last check: branch 31 commits ahead of main, 0 behind; changed files were 16; only README was modified, other files were additions. No existing main files were deleted or overwritten in the PR diff.
- GitHub Actions Python syntax smoke check completed successfully for latest commit, compiling `auralis_run.py` and `src/`.
- PR body updated to accurately distinguish tested Windows segment workflow from unvalidated streaming.
- Check live GitHub state before relying on this; PR/branch may have advanced or been merged since this handover.

## Existing desktop application
Files on branch:
- `auralis_app.py`
- `auralis_run.py`
- `run_auralis.ps1`
- `run_auralis.bat`
- `RUN_AURALIS.bat`
- `setup_and_run_auralis.ps1`
- `QUICKSTART.md`
- `SOFTWARE_STATUS.md`
The existing Windows workflow uses `df.enhance.init_df("DeepFilterNet2")` and whole-segment `enhance()`.

## Streaming implementation status
Optional streaming components were added under `src/inference/streaming/`:
- `dfn2_backend.py`: explicitly selects the upstream `DeepFilterNet2_onnx.tar.gz` archive; does not rely on dfnstream-py's DFN3 default.
- `audio_worker.py`: bounded queues and dedicated inference thread.
- `sounddevice_duplex.py`: mono 48 kHz full-duplex mic/speaker bridge; callbacks enqueue/dequeue only; silence on output underflow; stats and graceful drain/flush shutdown.
- `__init__.py`: exports streaming components.
- `requirements-streaming.txt`: optional `dfnstream-py==0.2.1`; kept separate from Windows requirements.
- `docs/STREAMING_IMPLEMENTATION_PLAN.md`: implementation notes and limitations.
- GitHub Actions syntax check compiles all `src`.

Important limitations:
- Native `dfnstream-py` runtime not executed in this session.
- Linux ARM64 native package and model archive not validated on physical board.
- sounddevice/ALSA device I/O not tested on hardware.
- DFN2 ONNX streaming output parity against current PyTorch segment baseline not measured.
- Live latency/RTF and PESQ/STOI/SNR not yet measured.
- Do not claim real-time performance until measurements exist.
- Windows segment GUI remains the known working baseline; optional streaming dependencies must not be added to normal `requirements.txt`.

## Hardware recommendation — no purchase yet
Current research supports Radxa ZERO 3E / ZERO 3W as the most compatible family to evaluate:
- Both use Rockchip RK3566, quad-core Cortex-A55 up to 1.6 GHz, and 1/2/4/8 GB RAM variants.
- Radxa docs list Debian 11/12 support for both ZERO 3E and ZERO 3W.
- `dfnstream-py==0.2.1` advertises Linux ARM64 (aarch64) support.
- Current retail listings surfaced:
  - ZERO 3E 4GB around ₹3,635, but one product page explicitly showed out of stock; it has Ethernet and no built-in Wi-Fi.
  - ZERO 3W 4GB around ₹4,575 in one listing; has Wi-Fi/Bluetooth.
  - ZERO 3E 2GB around ₹2,575, but 2GB is not the preferred configuration for this audio ML workload.
- Prices/stock are dynamic and must be rechecked before purchase.
- Initial value recommendation: **Radxa ZERO 3E 4GB if actually in stock and wired Ethernet is acceptable**; otherwise compare ZERO 3W 4GB. Prefer 4GB RAM over 2GB. Do not buy a 1GB variant for this project.
- The cheapest board is not automatically the most compatible. Verify OS image availability, ARM64 wheels/native libraries, audio interface support, USB host capability, power and thermal needs.
- Required accessories still to cost: reliable 5V power supply, microSD/eMMC storage, cooling/heatsink, USB audio input/output device if onboard audio is unsuitable, cables and enclosure.
- Do not purchase until final compatibility and all-in cost are checked.


## Dual-model integration update — 31 Dec 2026

User requirement: AURALIS must not be DFN2-only. DFN2 is primary; GTCRN is a genuine independent backup model and must be selectable, benchmarked, and available for controlled fallback.

Implementation branch: dual-model-gtcrn-integration (based on main commit 9a05160013c67b49a041208d2f7d1e879ec27d75).

Changes currently on the branch:
- src/inference/dual_model.py: common EnhancementBackend protocol, DFN2 adapter, GTCRN adapter via sherpa-onnx, sample-rate conversion, output validation, explicit selection and fallback reporting.
- requirements-gtcrn.txt: optional sherpa-onnx runtime; normal requirements remain unchanged.
- tests/test_dual_model.py: fake-backend tests for model selection, GTCRN fallback, explicit GTCRN primary, disabled fallback, dual failure, invalid input.
- docs/DUAL_MODEL_ARCHITECTURE.md: setup and architecture notes.\n- scripts/download_gtcrn_model.py: downloads the published ONNX artifact into models/gtcrn.\n- scripts/gtcrn_smoke.py: actual runtime inference smoke test using generated audio.\n- scripts/compare_models.py: matched DFN2/GTCRN WAV comparison with RTF and optional PESQ/STOI/SNR metrics.\n- CI has a separate gtcrn-runtime job that installs sherpa-onnx, downloads the ONNX model, and runs actual inference.
- auralis_run.py: optional --model dfn2|gtcrn and --fallback CLI switches; default DFN2 legacy path is retained.
- auralis_app.py: model selector and fallback checkbox added to the GUI.
- CI workflow updated to run on dual-model-integration branch.

GTCRN artifact source:
https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx
Expected path: models/gtcrn/gtcrn_simple.onnx, or set AURALIS_GTCRN_MODEL.
The official sherpa-onnx example uses OfflineSpeechDenoiser with OfflineSpeechDenoiserGtcrnModelConfig. GTCRN model sample rate is 16 kHz; adapter resamples input/output around the runtime.

CI debug note: first runtime attempt exposed a smoke-script import-path issue; fixed in commit 65e127c61512847e3954ece60fdd910191ed6a43. The subsequent full CI run #46 (run ID 52943828093, commit f2df0c386d7ee01f03ab16955e2989fc273847b3) passed both jobs: syntax/unit tests and actual GTCRN model download + inference smoke test.

Validation still required:
- Latest confirmed CI run #46 passed both syntax/unit tests and real GTCRN inference on Ubuntu x86_64. Recheck latest head after further commits.
- Download/install the optional GTCRN model/runtime and execute a real WAV inference.
- Run the existing DFN2 GUI baseline after the GUI selector change.
- Run scripts/compare_models.py across the existing 90-case set with clean references; inspect PESQ, STOI, SNR/SI-SDR and RTF results. The comparison runner is now present.
- Windows sherpa-onnx runtime smoke test is CI-verified. Still verify the user's complete Windows GUI/audio workflow and ARM64 sherpa-onnx wheel/runtime plus real audio on the selected SBC.
The GTCRN adapter has passed real ONNX inference smoke testing on Ubuntu x86_64 with sherpa-onnx 2.0.4 and the downloaded 535,638-byte ONNX artifact. Windows-specific and ARM64 runtime/audio validation remain open.

New CLI examples:
- Existing stable path: python auralis_run.py enhance input.wav -o enhanced.wav
- GTCRN: python auralis_run.py enhance input.wav --model gtcrn -o enhanced_gtcrn.wav
- DFN2 with GTCRN fallback: python auralis_run.py enhance input.wav --model dfn2 --fallback -o enhanced.wav
- Microphone segment accepts the same --model and --fallback options.

## Current next engineering task
Before hardware purchase, improve confidence in the streaming software on the user's Windows PC without disturbing the stable GUI:
1. Add unit tests with a fake DFN2 backend for worker queueing, chunk order, queue overflow, flush-on-stop, error propagation and repeated start/stop.
2. Add sounddevice bridge tests with mocked sounddevice callbacks/streams for output chunk assembly, silence underflow, input enqueue, device validation and graceful shutdown.
3. Run tests in CI without installing the native dfnstream package; use dependency injection/fake backend where appropriate.
4. Review callback thread safety and shutdown edge cases; do not silently drop queued input during a normal Stop.
5. Keep native ARM64 runtime/audio integration as a hardware validation gate, not something to claim complete now.
6. Update this handover after each implementation step.

## User actions currently required
None for code work. The user has not purchased hardware. Before a future hardware test, ask them to confirm purchase only after a verified shortlist and full cost estimate. If a Windows-only test requires a command, provide the exact command and ask them to paste the complete output.

## Sources checked in last hardware/runtime review
- Radxa ZERO 3E/3W product overview and specs: https://docs.radxa.com/en/zero/zero3
- Radxa Rockchip OS support matrix: https://docs.radxa.com/en/software-support-matrix/rockchip
- dfnstream-py 0.2.1 platform/API support: https://pypi.org/project/dfnstream-py/0.2.1/
- Upstream dfnstream-py source: https://github.com/outspeed-ai/dfnstream-py
- ZERO 3E listing: https://hubtronics.in/single-board-computers/radxa-zero-3e-4gb-ram
- Hubtronics SBC listings: https://hubtronics.in/development-boards/single-board-computers

## Update log
- 2026-12-31: Added optional DFN2 streaming backend, bounded inference worker, sounddevice full-duplex audio bridge, graceful output drain, and unit tests. Latest main CI run #27 completed successfully, including streaming unit tests. Native streaming remains unverified.\n- 2026-12-31: Started dual-model implementation on branch dual-model-gtcrn-integration: common DFN2/GTCRN interface, sherpa-onnx GTCRN adapter, optional dependency, fake-backend tests, CLI and GUI model selection, fallback option. Branch unit-test CI passed on commit d3c134f7aa086fbcfec6f01dbc36d9c420e31198. A separate actual GTCRN runtime CI job has now been added; its latest run is pending. GTCRN runtime has not yet been confirmed.


## Dual-model requirement and current verified inventory (31 Dec 2026)
The user explicitly reaffirmed that AURALIS must NOT be DFN2-only. Required strategy: DFN2 is the primary model; GTCRN is an independent base backup/fallback model. Both need real inference paths behind a common enhancement interface, model-specific preprocessing/resampling and output handling, explicit selection/fallback behaviour, tests, and matched-case evaluation. Preserve the existing DFN2 Windows GUI and streaming work. Do not replace DFN2 with GTCRN or DFN3.

### Current repository inventory checked on main
- Current tracked inference code includes src/inference/enhance_wav.py and src/inference/streaming/ with the DFN2 streaming backend, worker and duplex bridge.
- Current tracked model benchmark runner is src/models/run_dfn2_benchmark.py.
- Current tracked models/README.md documents DFN2 only (48 kHz, FFT 960, hop 480, ERB 32, DF bins 96, DF order 5, lookahead 2).
- Current tracked benchmark evidence is DFN2 and RNNoise. No GTCRN adapter, GTCRN benchmark runner, GTCRN model asset, or GTCRN-specific result file appeared in the latest main tree.
- Historical project context records earlier GTCRN benchmark work and a 16 kHz pipeline (N=512, hop=256 / 16 ms framing). Treat these as leads to recover and verify, not proof that GTCRN is currently integrated or its artifacts exist on main.
- Do not rebuild GTCRN blindly: first inspect accessible local files, older commits and benchmark artifacts; preserve existing 90-case benchmark IDs and dataset conventions.

### Next software implementation sequence
1. Recover and inspect existing GTCRN source, checkpoints/ONNX assets, preprocessing/postprocessing code, benchmark outputs and dependency pins from accessible project history/local artifacts.
2. Add a GTCRN inference adapter using the verified model sample rate/configuration (historical record indicates 16 kHz; confirm from actual artifacts). Normalize both model outputs to the same downstream audio contract.
3. Introduce a model registry/common interface with explicit DFN2, GTCRN and controlled fallback selection. Keep DFN2 as default primary; make GTCRN selectable and testable.
4. Add tests for model availability, sample-rate conversion, channel/shape handling, output length, exceptions and fallback behaviour, using fake models where heavyweight runtimes are unavailable.
5. Run both models against the same matched benchmark case IDs; report per-noise-class PESQ/STOI/SNR and latency/RTF, documenting timing scopes. Do not compare incomparable timing scopes.
6. Only after parity/quality/performance evidence, connect the dual-model path to desktop/streaming and later validate ARM64 hardware.

### Current verified status
- Confirmed: Windows segment-based DFN2 GUI; optional streaming worker/bridge unit tests; latest CI run #27 success.
- Not confirmed: GTCRN working integration on current main; native DFN2 streaming runtime; live audio-device operation; embedded board deployment.
- No hardware board purchased; dual-model software work is the immediate priority.

## Update log (additional)
- 2026-12-31: Verified latest Actions run #27 success, including streaming unit tests with fake backend and mocked audio devices.
- 2026-12-31: Re-inspected latest main tree and confirmed tracked model/inference/benchmark paths are DFN2-centric; no GTCRN adapter/assets/results found in current tree. Updated mandatory scope to DFN2 primary + GTCRN independent backup and set recovery/verification as next task.

## Windows dual-model validation update — 31 Dec 2026 (user-provided terminal evidence)

Selected working implementation branch: `dual-model-gtcrn-integration` (PR #3), head `52ac479e587e8b962648f20e4bd9d8b1fe07b7a8`. This is the sherpa-onnx GTCRN implementation, not the later PyTorch-reference experiment in PR #4.

User ran the following on Windows 11 / Python 3.12.10 / torch 2.2.0+cpu:
- `pip install -r requirements-gtcrn.txt`: sherpa-onnx 2.0.4 installed successfully.
- `python scripts/download_gtcrn_model.py`: downloaded `models/gtcrn/gtcrn_simple.onnx` (535,638 bytes).
- `python scripts/gtcrn_smoke.py`: actual GTCRN runtime smoke passed for 24,000 samples at 16 kHz.
- `python auralis_app.py`: GUI processed a microphone segment through DFN2 and GTCRN. Console reported requested=DFN2 / used=DFN2 / fallback=False and requested=GTCRN / used=GTCRN / fallback=False. Outputs were saved for both.
- `python scripts/compare_models.py "C:\\Users\\kunal\\SIH26\\noisy_input.wav" --clean "C:\\Users\\kunal\\SIH26\\reference_official.wav"`: both independent backends completed on the same input. DFN2 processing 1.548 s (RTF 0.7740); GTCRN processing 0.165 s (RTF 0.0827). JSON report was written to `results/model_comparison/noisy_input_comparison.json`. The report contents have not yet been inspected in this chat, so no PESQ/STOI/SNR result is claimed here.
- Separate GUI segment timings in the supplied log: DFN2 8.204 s / segment RTF 0.6319; GTCRN 0.603 s / segment RTF 0.0464. These timings are from a different captured segment and must not be mixed with the comparison WAV timings.

GitHub verification at this update:
- `main` remains at `9a05160013c67b49a041208d2f7d1e879ec27d75`.
- PR #3 branch head is `52ac479e587e8b962648f20e4bd9d8b1fe07b7a8`; it is 31 commits ahead and 0 behind main.
- GitHub Actions push run #62 and PR run #63 for that head both completed successfully.
- PR #4 (`feature/dual-model-gtcrn`) is a separate PyTorch-reference GTCRN experiment. Its adapter uses `torch.stft(..., return_complex=False)` and passes the real-pair tensor directly to `torch.istft`; the user's supplied log records an ISTFT complex-input error and a fallback. Do not combine this backend with the working sherpa-onnx implementation without fixing and independently validating it.
- PR #3 remains draft pending inspection of the generated comparison JSON, matched 90-case evaluation, and review of the complete Windows GUI regression. Do not merge solely on the one-WAV runtime result.

### Immediate next actions
1. Stay on `dual-model-gtcrn-integration` for the validated ONNX implementation; preserve local modifications before switching away from `feature/dual-model-gtcrn`.
2. Inspect `results/model_comparison/noisy_input_comparison.json` and confirm PESQ/STOI/SNR values and metric errors.
3. Run the full existing 90-case set through both models with identical case IDs; produce per-noise-class/per-SNR results and aggregate metrics. Do not change dataset IDs or silently skip failures.
4. Keep GTCRN's current verified scope as offline segment/WAV enhancement. Do not claim GTCRN streaming or ARM64 deployment.
5. Continue preserving the original DFN2 GUI/CLI behaviour and DFN2 default.

## Single-WAV objective-metric report inspected — 31 Dec 2026

User supplied the full contents of `results/model_comparison/noisy_input_comparison.json` for a 2.0-second, 48 kHz input. Both models report `fallback_used: false`.

Observed values (one sample only; not a benchmark conclusion):
- Noisy reference SNR: 36.1198 dB.
- DFN2: enhanced SNR 64.8002 dB; reported SNR improvement +28.6804 dB; PESQ 4.6439 vs noisy 4.6187; STOI 1.0000 vs noisy 0.99977; processing 1.5481 s; RTF 0.7740.
- GTCRN: enhanced SNR 25.2088 dB; reported SNR improvement -10.9110 dB; PESQ 4.3818 vs noisy 4.6187; STOI 0.99856 vs noisy 0.99977; processing 0.1654 s; RTF 0.0827.
- On this single file GTCRN is about 9.35x faster by the script's measured wall time, but quality metrics are lower than DFN2 and lower than the already-high noisy baseline. This is not evidence of GTCRN quality across the target dataset.

Metric implementation caveats discovered by inspecting `scripts/compare_models.py`:
- PESQ/STOI/SNR calculations compare the clean/noisy/enhanced arrays by truncating them to the shortest length; there is no explicit delay/cross-correlation alignment or gain alignment.
- The SNR calculation is plain reference-to-estimate error power, not SI-SDR; it can be strongly affected by delay, gain and output alignment.
- The 2-second sample already has PESQ 4.6187 and STOI 0.99977, close to their upper limits. It is a weak stress case for speech enhancement.
- Therefore retain these values as an exploratory single-file observation only. Before the 90-case run, validate the noisy/clean pairing, sample rate, duration, leading/trailing alignment, clipping and metric implementation. Add SI-SDR (with scale-invariant alignment) alongside explicitly named SNR, and report metric errors rather than silently dropping failed cases.

Local Windows working-tree state reported by user (branch not yet re-confirmed):
- Modified tracked file: `RUN_AURALIS.bat`.
- Untracked review files: `benchmark_review.txt`, `gtcrn_review2.txt`.
- Untracked model checkpoint directory: `models/checkpoints/`.
- Untracked result directories: `results/benchmark_gtcrn/`, `results/model_comparison/`, `results/quality_evaluation/`.
- Untracked scripts: `src/models/benchmark_gtcrn.py`, `src/models/evaluate_dfn2_quality.py`, `src/models/test_gtcrn_streaming.py`.
These local artifacts may contain important benchmark work. Do not clean, reset, checkout-overwrite or delete them. Inspect and preserve them before branch switching or merging.

GitHub main was rechecked after the report: still at `9a05160013c67b49a041208d2f7d1e879ec27d75` at the time of inspection. No main-branch changes were made. The report review and this handover note are committed only to `dual-model-gtcrn-integration`.

### Next Windows inspection commands
Before any branch switch, create a safety copy of the modified/untracked worktree files and report the active branch:
```powershell
git branch --show-current
git status --short
New-Item -ItemType Directory -Force .\_local_backup_20261231 | Out-Null
Copy-Item .\RUN_AURALIS.bat .\_local_backup_20261231\ -Force
Copy-Item .\benchmark_review.txt, .\gtcrn_review2.txt .\_local_backup_20261231\ -Force
Copy-Item .\src\models\benchmark_gtcrn.py, .\src\models\evaluate_dfn2_quality.py, .\src\models\test_gtcrn_streaming.py .\_local_backup_20261231\ -Force
Copy-Item .\results\benchmark_gtcrn, .\results\model_comparison, .\results\quality_evaluation, .\models\checkpoints .\_local_backup_20261231\ -Recurse -Force
```
Then inspect the local review notes and script diffs:
```powershell
Get-Content .\benchmark_review.txt
Get-Content .\gtcrn_review2.txt
Get-Content .\src\models\benchmark_gtcrn.py
Get-Content .\src\models\evaluate_dfn2_quality.py
Get-Content .\src\models\test_gtcrn_streaming.py
```
Do not run the full 90-case benchmark until the case manifest, clean-reference pairing and metric alignment have been audited. Do not discard any local changes.
