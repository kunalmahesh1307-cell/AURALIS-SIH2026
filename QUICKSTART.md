# AURALIS Quick Start

AURALIS is an AI-based digital speech-enhancement prototype with DeepFilterNet2 (primary) and GTCRN (independent backup).

## Windows desktop application

Open PowerShell in the repository root and run:

```powershell
.\run_auralis.ps1
```

The launcher uses the repository .venv when present; otherwise it uses the active python command. The environment must have requirements.txt installed. Python 3.12 is the intended Windows environment for the existing project.

If PowerShell blocks local scripts, use:

```powershell
.\run_auralis.bat
```

## Application workflow

1. Select a WAV file, or select the microphone and press Start microphone.
2. For microphone input, press Stop & use recording when finished.
3. Select DFN2 (Primary) or GTCRN (Backup), then press Enhance.
4. Play the original and enhanced audio. Generated WAV files are saved under results/auralis_run/.

The first model load may download DeepFilterNet2 model assets and take longer.

## Command-line alternatives

Enhance a WAV:

```powershell
python auralis_run.py enhance "C:\path\to\input.wav" -o "results\enhanced.wav" --play
```

Record a fixed-duration microphone segment:

```powershell
python auralis_run.py mic --seconds 5 --play
```

List audio devices:

```powershell
python auralis_run.py devices
```

## Optional GTCRN backup setup

The GUI defaults to DFN2. To enable GTCRN and cross-model fallback, install the optional dependencies in the same Python environment:

```powershell
.\setup_gtcrn.ps1
```

The checkpoint is external and is not committed to this repository. The GUI will attempt the selected model and fall back to the other model if inference fails. If GTCRN is not installed or its checkpoint is missing, DFN2 remains usable and GTCRN selection falls back to DFN2.

## Model and processing status

- Primary: DeepFilterNet2 at 48 kHz.
- Backup: official GTCRN reference model at 16 kHz; requires the optional checkpoint and dependencies above.
- Microphone: capture-until-stop followed by whole-segment enhancement, not zero-latency streaming.
- Physical ANC: not implemented; AURALIS is digital speech enhancement.
- Embedded: Radxa ZERO 3W deployment remains a separate integration and validation stage.


## Radxa ZERO 3W / 3E (Linux ARM64)

The board deployment path targets Radxa OS / Debian 12 on a 4 GB ZERO 3W or ZERO 3E. Use the same RK3566 software path on both variants.

After flashing Radxa OS and booting the board:

```bash
sudo apt-get update && sudo apt-get upgrade -y
sudo apt-get install -y git
git clone https://github.com/kunalmahesh1307-cell/AURALIS-SIH2026.git
cd AURALIS-SIH2026
git checkout feature/dual-model-gtcrn
bash deploy/radxa/install_debian12.sh
bash deploy/radxa/run_board.sh --help
```

Enhance a WAV with either model:

```bash
bash deploy/radxa/run_board.sh enhance input.wav -o results/auralis_run/dfn2.wav --model dfn2
bash deploy/radxa/run_board.sh enhance input.wav -o results/auralis_run/gtcrn.wav --model gtcrn
```

Record and enhance a microphone segment:

```bash
bash deploy/radxa/run_board.sh mic --seconds 5 --model dfn2 --play
```

Full hardware preparation, USB audio assumptions and validation limits: [docs/RADXA_DEPLOYMENT.md](docs/RADXA_DEPLOYMENT.md). The headless board workflow is segment-based. The optional stateful streaming implementation is DFN2-only and must be separately exercised on the board.
