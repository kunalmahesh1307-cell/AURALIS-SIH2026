#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

echo "[AURALIS] Checking Radxa ZERO 3W/3E Linux ARM64 environment..."
ARCH="$(dpkg --print-architecture)"
if [[ "$ARCH" != "arm64" ]]; then
  echo "ERROR: Expected Debian/Ubuntu ARM64 (dpkg architecture arm64); found: $ARCH" >&2
  exit 2
fi
if ! grep -qiE 'Debian GNU/Linux 12|bookworm|Radxa OS' /etc/os-release; then
  echo "WARNING: This installer is prepared for Radxa OS / Debian 12. Continuing on the detected OS."
fi

sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip python3-dev build-essential \
  libportaudio2 portaudio19-dev libasound2-dev libsndfile1 ffmpeg git

PYTHON_BIN="$(command -v python3)"
PY_MINOR="$($PYTHON_BIN -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "$PY_MINOR" != "3.11" && "$PY_MINOR" != "3.12" ]]; then
  echo "ERROR: Use Python 3.11 or 3.12 on the board; detected $PY_MINOR." >&2
  exit 3
fi

if [[ ! -d .venv ]]; then
  "$PYTHON_BIN" -m venv .venv
fi
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools

echo "[AURALIS] Installing project dependencies (CPU inference)..."
python -m pip install -r requirements.txt
python -m pip install torch einops
python -m pip install -r requirements-gtcrn.txt
python -m pip install -r requirements-streaming.txt

mkdir -p models/checkpoints results/auralis_run
CHECKPOINT="models/checkpoints/model_trained_on_dns3.tar"
if [[ ! -s "$CHECKPOINT" ]]; then
  echo "[AURALIS] Downloading official GTCRN DNS3 checkpoint..."
  curl -fL --retry 3 \
    "https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/main/checkpoints/model_trained_on_dns3.tar" \
    -o "$CHECKPOINT"
fi
if [[ ! -s "$CHECKPOINT" ]]; then
  echo "ERROR: GTCRN checkpoint download failed or is empty." >&2
  exit 4
fi

echo "[AURALIS] Running import/runtime checks..."
python - <<'PY'
import platform, sys, numpy, scipy, torch, sounddevice, soundfile
print("Python:", sys.version.split()[0])
print("Machine:", platform.machine())
print("NumPy:", numpy.__version__)
print("SciPy:", scipy.__version__)
print("PyTorch:", torch.__version__)
print("sounddevice:", sounddevice.__version__)
print("soundfile:", soundfile.__version__)
assert platform.machine() in ("aarch64", "arm64")
assert torch.backends.quantized.engine
PY

echo "[AURALIS] Installer finished. Run ./deploy/radxa/run_board.sh --help"
