# AURALIS Deployment Roadmap

## Prepared target
Radxa ZERO 3W / ZERO 3E, RK3566, ARM64, Debian 12, 4 GB RAM recommended.

## Repository deployment package
- Headless dual-model inference entry point: `auralis_board.py`
- Pinned board dependencies: `requirements-radxa.txt`
- Installer and launcher: `deploy/radxa/`
- Full instructions: [RADXA_DEPLOYMENT.md](RADXA_DEPLOYMENT.md)

## Runtime roles
- DFN2: primary/default; optional stateful streaming adapter is DFN2-specific.
- GTCRN: independent backup; currently offline segment inference, not a causal streaming fallback.

## Hardware acceptance gate
The software path is prepared, not physically validated. After the board is acquired, verify Debian 12 ARM64 boot, dependency installation, one WAV inference per model, USB audio capture/playback, sustained temperature and RTF. Only then claim board deployment or real-time embedded performance.
