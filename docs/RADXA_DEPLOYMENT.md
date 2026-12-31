# Radxa ZERO 3W / ZERO 3E deployment

## Target profile
- Supported target family: Radxa ZERO 3W or ZERO 3E, RK3566, ARM64.
- Recommended SKU: **4 GB RAM**. The 3W/3E have the same compute class; choose 3W for onboard Wi-Fi 6/BT, or 3E for Gigabit Ethernet. The 3E has no onboard Wi-Fi.
- OS target: Radxa OS / Debian 12 (Bookworm), 64-bit.
- Audio: USB audio interface or USB microphone + USB speaker/headset. Both boards expose USB 3.0 host Type-C; use a suitable hub if simultaneous devices need separate ports.
- Power: stable 5V/2A minimum as specified by Radxa; a quality supply with headroom is preferred.
- Storage: microSD at least 8 GB is the documented boot minimum; use a reliable 32 GB card for OS, Python/PyTorch and model assets.

Official references:
- Board specs: https://docs.radxa.com/en/zero/zero3
- Preparation / boot media / power: https://docs.radxa.com/en/zero/zero3/getting-started/preparation
- Audio / hardware interfaces: https://docs.radxa.com/en/zero/zero3/hardware-design/hardware-interface

## What is prepared in this repository
- `auralis_board.py`: headless WAV and record-then-enhance runner. DFN2 is default; GTCRN is selectable; failure-based fallback is explicit and actual model used is printed.
- `deploy/radxa/install_debian12.sh`: ARM64 / Debian 12 environment setup, project dependencies, GTCRN checkpoint download and import checks.
- `deploy/radxa/run_board.sh`: venv launcher.
- `requirements-radxa.txt`: reduced board runtime dependency set (does not install evaluation/dashboard packages).
- Existing DFN2 stateful streaming implementation remains separate at `python -m src.inference.streaming.sounddevice_duplex`; it explicitly requests the DFN2 ONNX archive, never the dfnstream-py default DFN3 archive.

## First-time board procedure
After flashing the official Radxa OS Debian 12 image and booting the board:
```bash
sudo apt-get update && sudo apt-get upgrade -y
sudo apt-get install -y git
git clone https://github.com/kunalmahesh1307-cell/AURALIS-SIH2026.git
cd AURALIS-SIH2026
git checkout feature/dual-model-gtcrn
bash deploy/radxa/install_debian12.sh
bash deploy/radxa/run_board.sh --help
```

WAV inference:
```bash
bash deploy/radxa/run_board.sh enhance input.wav -o results/auralis_run/output.wav --model dfn2
bash deploy/radxa/run_board.sh enhance input.wav -o results/auralis_run/output_gtcrn.wav --model gtcrn
```

Microphone segment:
```bash
bash deploy/radxa/run_board.sh mic --seconds 5 --model dfn2 --play
```

List audio devices:
```bash
.venv/bin/python -c "import sounddevice as sd; print(sd.query_devices())"
```

## Honest deployment boundary
This is a prepared ARM64 installation and headless inference path, **not a hardware-verified image**. The repository cannot pre-flash the board OS or pre-validate its particular USB audio interface without the physical board. On-board first boot must still confirm package installation, audio device enumeration, one WAV inference per model, microphone capture/playback, sustained temperature and RTF. The 3W/3E share RK3566 compute, so the same software path is intended for both; only network setup and exact SKU/storage differ.

The desktop Tk GUI is not the board interface. The board path is terminal/headless. Current GTCRN is an offline segment backend; the existing optional stateful streaming bridge is DFN2-specific. Do not describe GTCRN as a streaming fallback or claim zero-latency operation. The USB audio route is the assumed default; onboard I2S codec wiring is not configured here.
