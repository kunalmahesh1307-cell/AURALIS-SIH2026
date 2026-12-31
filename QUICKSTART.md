# AURALIS Quick Start

AURALIS is an AI-based digital speech-enhancement prototype with DFN2 as primary and GTCRN as an independent backup model.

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
3. Select DFN2 (primary) or GTCRN (backup), optionally enable fallback, then press Enhance Audio.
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

## Model setup

DFN2 remains the default path. To enable GTCRN, run:

```powershell
python -m pip install -r requirements-gtcrn.txt
python scripts/download_gtcrn_model.py
```

The GUI offers DFN2/GTCRN selection and optional fallback. CLI examples:

```powershell
python auralis_run.py enhance input.wav --model gtcrn -o results/gtcrn.wav
python auralis_run.py enhance input.wav --model dfn2 --fallback -o results/fallback.wav
```

- Primary: DeepFilterNet2.
- Backup: GTCRN through the optional sherpa-onnx runtime and published ONNX model. Runtime availability depends on installing the optional package and model artifact.
- Microphone: capture-until-stop followed by whole-segment enhancement, not zero-latency streaming.
- Physical ANC: not implemented; AURALIS is digital speech enhancement.
- Embedded: Radxa ZERO 3W deployment remains a separate integration and validation stage.
