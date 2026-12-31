#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
if [[ ! -x .venv/bin/python ]]; then
  echo "AURALIS environment missing. Run ./deploy/radxa/install_debian12.sh first." >&2
  exit 2
fi
exec .venv/bin/python auralis_board.py "$@"
