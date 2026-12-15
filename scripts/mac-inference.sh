#!/usr/bin/env bash
# Run the detector on an Apple Silicon Mac's GPU (Metal / MPS).
#
# Docker on macOS runs Linux in a virtual machine that cannot reach the
# Mac's GPU, so the detector runs natively here and the containers send it
# frames (see compose.mac.yml and docs/apple-silicon.md).
#
#   scripts/mac-inference.sh             # set up once, then serve on 127.0.0.1:7000
#   PORT=7001 scripts/mac-inference.sh
#   DETECTOR_CHECK=0 scripts/mac-inference.sh   # skip the speed check
set -euo pipefail

cd "$(dirname "$0")/.."
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-7000}"
VENV="${VENV:-.venv-mac}"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "This script is for Apple Silicon Macs (M1 or later). On Linux with an NVIDIA GPU use compose.gpu.yml." >&2
  exit 1
fi

if [[ ! -x "$VENV/bin/court-replay" ]]; then
  echo "Setting up $VENV (once)..." >&2
  if command -v uv >/dev/null; then
    uv venv --python 3.12 "$VENV"
    uv pip install --python "$VENV/bin/python" -e ".[extract]" torch torchvision
  else
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install --upgrade pip
    "$VENV/bin/pip" install -e ".[extract]" torch torchvision
  fi
fi

# PyTorch's macOS wheels include Metal support; check that it is usable.
if ! "$VENV/bin/court-replay" device --device mps; then
  echo "PyTorch can't use the GPU (needs macOS 12.3+ on Apple Silicon); the detector will run on the CPU." >&2
  DEVICE=cpu
else
  DEVICE=mps
fi
if [[ "${DETECTOR_CHECK:-1}" != "0" ]]; then
  "$VENV/bin/court-replay" device --device "$DEVICE" --bench 24 || true
fi

echo "Serving the detector on http://$HOST:$PORT ($DEVICE). Containers reach it at http://host.docker.internal:$PORT" >&2
export COURT_REPLAY_WEIGHTS="${COURT_REPLAY_WEIGHTS:-$PWD/data/weights}"
exec "$VENV/bin/court-replay" inference --host "$HOST" --port "$PORT" --device "$DEVICE"
