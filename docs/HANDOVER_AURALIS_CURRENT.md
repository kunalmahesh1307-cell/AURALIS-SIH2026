# AURALIS SIH 2026 — Project Handover
Last updated: 31 December 2026 (dual-model GUI integration + CI verified)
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

At dual-model implementation start (31 Dec 2026):
- `main` head was `9a05160013c67b49a041208d2f7d1e879ec27d75`.
- Active implementation branch: `feature/dual-model-gtcrn`.
- PR #2 remains the merged baseline; all new dual-model work is isolated on the feature branch until CI and review.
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

## Current engineering task (dual-model integration)
The immediate goal is to integrate DFN2 primary + GTCRN backup without disturbing the stable Windows GUI. The new work on `feature/dual-model-gtcrn` currently includes:
1. `src/models/gtcrn_reference.py`: official GTCRN architecture vendored from Xiaobin-Rong/gtcrn, with upstream MIT license in `src/models/GTCRN_LICENSE.txt`.
2. `src/inference/gtcrn_backend.py`: mono 16 kHz PyTorch inference adapter; checkpoint is intentionally external/not committed.
3. `src/inference/dfn2_backend.py`: adapter for the existing DFN2 48 kHz path.
4. `src/inference/model_router.py`: common router with requested-model selection, native-rate resampling, output-length restoration and explicit failure-based fallback.
5. `tests/test_dual_model_router.py`: fake-backend tests for model selection, fallback, disabled fallback and invalid model.
6. `requirements-gtcrn.txt` and `docs/DUAL_MODEL_ARCHITECTURE.md` document optional dependencies, upstream source and runtime contract.
7. CI workflow now installs SciPy, compiles code and runs the router tests plus existing tests.

### Immediate remaining work
- Run CI on this feature branch and fix failures.
- Add/verify a real GTCRN checkpoint download/setup route; then execute a real WAV inference on Windows.
- Verify DFN2 adapter behaviour against the already-working GUI and avoid double model loads.
- Connect model selection into the GUI only after backend tests and real checkpoint inference pass.
- Run the same AURALIS 90-case set through both models and produce per-noise/per-SNR metrics.
- Add live streaming GTCRN only after offline inference and matched evaluation are stable.
- Keep ARM64 board integration as a later hardware validation gate; do not claim it complete.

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
- 2026-12-31: Added optional DFN2 streaming backend, bounded inference worker, sounddevice full-duplex audio bridge, graceful output drain, expanded CI Python syntax check. Syntax check passed. Native streaming remains unverified.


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


## Dual-model implementation update — 31 Dec 2026 (feature branch)
- Main branch baseline inspected at `9a05160013c67b49a041208d2f7d1e879ec27d75`.
- Created branch: `feature/dual-model-gtcrn`.
- Confirmed no GTCRN runtime/model integration existed in the main tree.
- Upstream official GTCRN implementation inspected: https://github.com/Xiaobin-Rong/gtcrn (MIT). Its reference inference uses mono 16 kHz audio, STFT n_fft=512, hop=256, sqrt-Hann window and an external pretrained checkpoint.
- Added official model architecture source and its MIT license.
- Added GTCRN and DFN2 backend adapters, a common dual-model router, optional requirements, architecture documentation and fake-backend tests.
- CI workflow updated to install SciPy and run the new tests on this feature branch.
- Status: code has been authored but has NOT yet been run locally or in CI at the time of this update. Do not describe GTCRN as runtime-verified. A real checkpoint is not included and real WAV inference is still a gate.
- External GTCRN reference: https://github.com/Xiaobin-Rong/gtcrn/blob/main/infer.py
- External GTCRN license: https://github.com/Xiaobin-Rong/gtcrn/blob/main/LICENSE


### Additional implementation progress (31 Dec 2026, evening)
- Added `DFN2Backend` so the existing DeepFilterNet2 model can use the common adapter contract without reloading its model on each segment.
- Updated the Windows desktop GUI with a model selector: **DFN2 (Primary)** and **GTCRN (Backup)**. DFN2 remains the default and its existing processing function remains the normal primary path. If the selected model fails, the GUI attempts the other model; GTCRN requires its checkpoint.
- Added PowerShell setup commands to `QUICKSTART.md` for installing `requirements-gtcrn.txt` and downloading the official DNS3 checkpoint to `models/checkpoints/model_trained_on_dns3.tar`.
- Updated `models/README.md` with GTCRN's 16 kHz mono / 512 FFT / 256 hop settings and license attribution.
- CI workflow now quotes the SciPy version specifier correctly and compiles `auralis_app.py` as well as the runner, source and tests.
- GitHub PR opened: https://github.com/kunalmahesh1307-cell/AURALIS-SIH2026/pull/4 (draft; do not merge until latest CI and review).
- Latest known branch head at this handover edit: `977930eb7df61a26d5039c52f0798912f36c3183`.
- CI on the GUI + workflow implementation commit `f1ffb622c56050fd50c388e741b8667dbe727676` completed successfully; the job log shows compile passed and all 14 unit tests passed.
- Real GTCRN checkpoint execution, Windows GUI click-through, model quality comparison and end-to-end fallback on actual model failure remain unverified. User must download checkpoint and run the exact local validation command once supplied.


### CI result update — 31 Dec 2026
- Latest feature branch head: `f1ffb622c56050fd50c388e741b8667dbe727676`.
- GitHub Actions run #76 (push) and run #77 (pull request) both completed successfully.
- Verified steps on implementation commit `f1ffb622c56050fd50c388e741b8667dbe727676`: install NumPy + SciPy, compile `auralis_app.py`, `auralis_run.py`, `src`, and `tests`; execute `python -m unittest discover -s tests -v`.
- Job log confirms **14 tests passed** (4 dual-model router, 4 mocked sounddevice bridge, 6 streaming worker). A pre-existing `SyntaxWarning` in `src/evaluation/evaluate_dfn2.py` about an invalid `\\m` escape was non-fatal.
- This confirms syntax and the current automated unit-test suite only. It does NOT prove real GTCRN checkpoint inference, Windows GUI runtime, audio device behaviour, speech-quality metrics or ARM64 deployment.
- PR #4 remains open as draft: https://github.com/kunalmahesh1307-cell/AURALIS-SIH2026/pull/4. Do not merge until the local Windows smoke test and real GTCRN inference have been performed.

### Exact local Windows validation requested
Run from `C:\Users\kunal\AURALIS` after pulling branch `feature/dual-model-gtcrn`:
```powershell
git fetch origin
git checkout feature/dual-model-gtcrn
git pull
.\setup_gtcrn.ps1
python -m compileall -q auralis_app.py auralis_run.py src tests
python -m unittest discover -s tests -v
.\run_auralis.ps1
```
Then test once with DFN2 selected and once with GTCRN selected using the same WAV. Confirm the status line reports the model actually used. Send the complete terminal output and any GUI error. Do not merge PR #4 until this real-model test is confirmed.

### Current implementation boundary
- The Windows GUI has a DFN2/GTCRN selector and attempts the other model if the selected model fails.
- DFN2 remains default and the existing DFN2 `process_wav` path is preserved.
- GTCRN uses official reference PyTorch architecture and DNS3 pretrained checkpoint, at 16 kHz. Checkpoint is external and must be downloaded locally.
- The common router has fake-backend tests; GUI currently performs its fallback orchestration directly so it can preserve the old DFN2 processing path.
- Still pending: real checkpoint inference, local GUI verification, objective matched-case comparison, and embedded live audio validation.

- Handover-only latest commit after the verified CI run: `594f3f199be13c9e8af3e59f8cc9cdcb3c39d7ba`; it changes documentation only. Its own CI run is queued, while the immediately preceding code commit is green.

- Added `setup_gtcrn.ps1` to install optional dependencies into `.venv` when present (otherwise active Python) and download/size-check the official DNS3 checkpoint. This script is authored but not yet executed on the user's Windows PC.

## Local Windows benchmark artifacts preserved — 31 Dec 2026 evening

User supplied the complete PowerShell output from the local backup and review commands.
- Active local branch at time of capture: `feature/dual-model-gtcrn` (NOT `dual-model-gtcrn-integration`). Do not switch branches yet; preserve this worktree.
- Local changes remain: modified `RUN_AURALIS.bat`; untracked `benchmark_review.txt`, `gtcrn_review2.txt`, `models/checkpoints/`, `results/benchmark_gtcrn/`, `results/model_comparison/`, `results/quality_evaluation/`, `src/models/benchmark_gtcrn.py`, `src/models/evaluate_dfn2_quality.py`, `src/models/test_gtcrn_streaming.py`.
- Backup destination: `C:\\Users\\kunal\\AURALIS_LOCAL_BACKUP_20261231`.
- Robocopy completed for the results tree: 31 directories, 370 files, 164.06 MB copied, 0 failed. Checkpoint copy completed: `model_trained_on_dns3.tar`, 579,819 bytes, 0 failed.
- The backup commands copied `RUN_AURALIS.bat`, both review notes and all three added Python scripts; no copy error appears in the supplied output.
- Existing results inventory includes DFN2 outputs under `results/benchmark_dfn2/`, GTCRN outputs under `results/benchmark_gtcrn/`, matched evaluation JSON/CSV under `results/quality_evaluation/`, and historical DFN2/RNNoise evaluation reports. File presence does NOT establish that all 90 cases succeeded or that metrics are valid.

### Code review observations from supplied local source
- `src/models/benchmark_gtcrn.py` is a separate frame-by-frame GTCRN streaming ONNX benchmark using 16 kHz, FFT 512, hop 256 and recurrent ONNX caches. It expects `third_party/gtcrn/stream/onnx_models/gtcrn_simple.onnx` with inputs `mix`, `conv_cache`, `tra_cache`, `inter_cache`. This is distinct from the sherpa-onnx model downloaded by `scripts/download_gtcrn_model.py` to `models/gtcrn/gtcrn_simple.onnx`; do not assume the two ONNX artifacts are interchangeable.
- The local matched-quality evaluator explicitly documents truncation to the shortest signal and no time-shift search. Its results are exploratory until alignment and clean/noisy/output pairing are validated.
- The DFN2 benchmark runner expects exactly 48 kHz input and reads the shared 90-case metadata. It initializes a fresh DF state for each independent case; preserve the existing runner/results until audited.
- The pasted terminal output contains the scripts and file-copy inventory, but not the contents of `gtcrn_inference_results.json` or `matched_quality_results.json`; aggregate success counts and metrics remain unknown.

### Next action (no branch switch / no rerun yet)
Read summary fields from:
1. `results/benchmark_dfn2/metadata/dfn2_inference_results.json`
2. `results/benchmark_gtcrn/metadata/gtcrn_inference_results.json`
3. `results/quality_evaluation/matched_quality_results.json`

Report total/success/failure counts, aggregate RTF, metric improvement means, per-class/SNR counts and failures. Then audit case-ID parity and signal alignment before deciding whether to rerun any case. Do not rerun 90 cases or overwrite existing result files until these existing outputs are examined.

## 90-case dual-model benchmark results — 31 Dec 2026

User supplied the PowerShell output from the existing result JSON files. No inference was rerun for this review.

### Existing benchmark execution
- DFN2: 90/90 successful, 0 failed. Aggregate RTF 0.1086349; mean per-case RTF 0.1109393; total processing 68.4400 s for 630.0006 s audio.
- GTCRN: 90/90 successful, 0 failed. The first and last records both report per-case pipeline RTF approximately 0.0486. The displayed JSON summary did not include an aggregate GTCRN RTF, so do not state a full-set aggregate value.
- Matched quality evaluation: 90 matched cases, 90 successful, 0 failed.
- Dataset: 10 clean speech files × 3 noise classes (stationary, non-stationary, impulsive) × 3 SNR levels (+5, 0, -5 dB) = 90 mixtures.

### Mean matched quality improvements
| Metric | DFN2 | GTCRN |
| SNR improvement | +12.4529 dB | +10.5292 dB |
| SI-SDR improvement | +13.7386 dB | +11.9180 dB |
| STOI improvement | +0.06789 | +0.03981 |
| PESQ improvement | +0.92588 | +0.71967 |

DFN2 leads GTCRN on all four mean quality-improvement metrics in this existing matched evaluation. GTCRN is a viable independent backup inference path and has lower per-case RTF in the shown records. Keep DFN2 as default primary and GTCRN as selectable backup; do not silently switch or drop either model.

### Important scope note
The matched evaluator truncates signals to the shortest length and does not search for time shifts. Results are the project's existing controlled offline benchmark evidence, not a claim of end-to-end live microphone latency, embedded real-time performance, or hardware deployment. Do not rerun the 90-case inference suite merely to repeat these results.

### GitHub state checked
- Latest `main`: `9a05160013c67b49a041208d2f7d1e879ec27d75`.
- Active feature branch `feature/dual-model-gtcrn`: `decdc7aaeae36bb1964303aaf8895c8edff40156`.
- Open draft PR #4: `feature/dual-model-gtcrn` → `main`.
- Open draft PR #3: `dual-model-gtcrn-integration` → `main`.
- Open PR #1: `software-freeze` → `main`.
- No changes have been made to `main`.

### Completion focus (avoid unnecessary revalidation)
The existing 90-case model inference and matched quality evaluation are complete according to the supplied result files. Do not ask the user to rerun them. Remaining work should focus only on consolidating one working dual-model implementation into the existing Windows app, preserving DFN2 default + independent GTCRN selection/fallback, resolving the known GTCRN streaming adapter incompatibility if that path is actually used, updating the launcher/Quick Start, and producing the final software handover. Hardware purchase/deployment is out of scope until a board is selected.

## GTCRN inference fix — 31 Dec 2026

Implemented directly on `feature/dual-model-gtcrn`:
- Fixed the confirmed GTCRN PyTorch adapter failure where `torch.stft(return_complex=False)` produced a real/imaginary tensor that was passed directly to `torch.istft`.
- Backend now obtains a complex STFT, converts it to the real/imaginary pair required by the official GTCRN network with `torch.view_as_real`, then converts the network output back with `torch.view_as_complex` before `torch.istft`.
- Preserves the official GTCRN 16 kHz / FFT 512 / hop 256 model interface, checkpoint format, DFN2 path, GUI selection and failure-based fallback.
- Updated Quick Start opening description to state the dual-model architecture.

Commits:
- Code fix: `8bcf2b7e8d68cbf231aa44d1371579f4287f1f0e`
- Quick Start: `eff542919741cfe8cc21e98752f1217a459a4961`

No local Windows inference or GUI run was performed by the assistant. GitHub Actions for the code-fix commit `8bcf2b7e8d68cbf231aa44d1371579f4287f1f0e` completed successfully (run `52967403943`). This verifies compile + the repository's existing unit-test suite at that code commit; it does not verify real GTCRN checkpoint inference on Windows. Follow-up documentation commits triggered additional runs that were still in progress at the time of this note. The user's previously supplied Windows log contains one actual ISTFT failure; this code change directly addresses that specific exception, but it is not yet re-verified on the user's machine.

### User's only immediate action
From the existing local `feature/dual-model-gtcrn` worktree (after preserving the untracked benchmark files as already backed up):
```powershell
git pull
python auralis_app.py
``
Select **GTCRN (Backup)** and run the same short WAV once. If it succeeds, the GUI should report `Enhancement complete using GTCRN`. If it fails, send only the terminal traceback. Do not rerun the 90-case suite.


## 2026-12-31 — Radxa deployment preparation
User confirmed the Windows GUI opened and completed enhancement with **GTCRN selected**, with no reported error. This confirms the user's GUI-level GTCRN run; it does not replace board testing.

### New deployment files on `feature/dual-model-gtcrn`
- `auralis_board.py`: headless dual-model WAV and record-then-enhance CLI. DFN2 is default; GTCRN selectable; fallback is failure-based and reports requested/actual model. Model backends are lazy-loaded to avoid loading both models into RAM at startup. CPU threads limited to 2.
- `requirements-radxa.txt`: pinned minimal ARM64 dependencies (NumPy 1.26.4, SciPy 1.13.1, PyTorch 2.5.0, DeepFilterNet 0.5.6, GTCRN einops and dfnstream-py 0.2.1).
- `deploy/radxa/install_debian12.sh`: ARM64 / Debian 12 installation, audio system packages, venv, runtime dependencies and official GTCRN DNS3 checkpoint download.
- `deploy/radxa/run_board.sh`: board CLI launcher.
- `docs/RADXA_DEPLOYMENT.md`: complete board preparation, OS, audio assumptions, commands and validation boundary.
- Updated README, QUICKSTART, SOFTWARE_STATUS, hardware README and deployment roadmap to remove stale statements that GTCRN is unavailable or that Raspberry Pi CM5 is the target.
- CI syntax workflow now compiles `auralis_board.py` and checks both Radxa shell scripts with `bash -n`.

### Board selection
ZERO 3W and ZERO 3E share RK3566 / Cortex-A55 compute; software path is intended to be identical. Prefer 4 GB RAM. Select 3W for onboard Wi-Fi/BT, or 3E for Gigabit Ethernet. USB audio is the assumed microphone/speaker interface. Use Radxa OS / Debian 12 64-bit, reliable 32 GB microSD, and stable 5V/2A or better supply. Exact SKU and included eMMC/header options must be checked before purchase.

### Commands after flashing Radxa OS
```bash
git clone https://github.com/kunalmahesh1307-cell/AURALIS-SIH2026.git
cd AURALIS-SIH2026
git checkout feature/dual-model-gtcrn
bash deploy/radxa/install_debian12.sh
bash deploy/radxa/run_board.sh --help
```

### Verification status and limits
- User-confirmed: Windows GUI launch and GTCRN-selected Enhance completed without error.
- Previously reported offline matched dataset: 90/90 inference success for both models; DFN2 better mean quality metrics, GTCRN retained as independent backup. These are not hardware measurements.
- CI workflow changes have been committed; check the latest GitHub Actions run before claiming pass.
- Not run here: physical Radxa installation, ARM64 dependency resolution, USB audio, board WAV inference, sustained thermal test, or board RTF. No board is currently available.
- The board CLI is headless and segment-based. The optional stateful streaming bridge remains DFN2-specific; GTCRN is not a causal streaming fallback. Do not claim zero-latency or on-board real-time performance.
- Installer expects Debian/Radxa OS ARM64 and Python 3.11 (Debian 12 default). If a dependency lacks a wheel for the selected OS/Python combination, this must be resolved on the board; do not represent that as pre-verified.
