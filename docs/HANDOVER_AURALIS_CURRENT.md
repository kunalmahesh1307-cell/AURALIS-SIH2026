# AURALIS SIH 2026 — Project Handover
Last updated: 31 December 2026
Repository: https://github.com/kunalmahesh1307-cell/AURALIS-SIH2026
Problem statement: SIH26052 — AI/ML adaptive digital speech enhancement / noise suppression for defence environments.

## How to resume in a new ChatGPT chat
1. Attach this file: `docs/HANDOVER_AURALIS_CURRENT.md`.
2. If the new chat cannot access GitHub, also attach a ZIP of the repository's latest `main` branch. Do not attach an old local ZIP or an old branch snapshot.
3. Paste the prompt below.

### Handover prompt (copy/paste)
You are continuing my existing AURALIS SIH 2026 project. Do NOT restart it or redesign it from scratch. Read the attached HANDOVER_AURALIS_CURRENT.md first, then inspect the latest GitHub repository and its current main branch before making changes. Preserve all existing functionality and files. Work directly on the existing repository, make actual code changes rather than only giving plans, and after every meaningful step update this handover Markdown with the new commit/branch/status, tests, limitations, and exactly what I need to do. Speak to me in Hinglish. Keep answers concise and practical. Never claim a test passed unless it was actually run. The project is AI/ML digital speech enhancement, not physical closed-loop ANC. DeepFilterNet2 is primary; do not silently switch to DFN3 or GTCRN. No hardware board has been purchased yet. First verify the current repo and the latest project state; do not assume this handover is newer than GitHub.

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
- Primary model: DeepFilterNet2 (DFN2).
- Do not substitute DeepFilterNet3 or claim GTCRN backup is implemented.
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
- 2026-12-31: Added optional DFN2 streaming backend, bounded inference worker, sounddevice full-duplex audio bridge, graceful output drain, expanded CI Python syntax check. Syntax check passed. Native streaming remains unverified.
