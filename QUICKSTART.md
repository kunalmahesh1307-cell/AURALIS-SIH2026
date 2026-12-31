# AURALIS Quick Start

AURALIS is an AI-based digital speech-enhancement prototype using DeepFilterNet2.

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
python -m pip install -r requirements-gtcrn.txt
New-Item -ItemType Directory -Force models\checkpoints
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/main/checkpoints/model_trained_on_dns3.tar" -OutFile "models\checkpoints\model_trained_on_dns3.tar"
```

The checkpoint is external and is not committed to this repository. The GUI will attempt the selected model and fall back to the other model if inference fails. If GTCRN is not installed or its checkpoint is missing, DFN2 remains usable and GTCRN selection falls back to DFN2.

## Model and processing status

- Primary: DeepFilterNet2 at 48 kHz.
- Backup: official GTCRN reference model at 16 kHz; requires the optional checkpoint and dependencies above.
- Microphone: capture-until-stop followed by whole-segment enhancement, not zero-latency streaming.
- Physical ANC: not implemented; AURALIS is digital speech enhancement.
- Embedded: Radxa ZERO 3W deployment remains a separate integration and validation stage.
