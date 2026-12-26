#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$WORKSPACE_DIR"

PROJECT_HASH="$(pwd -P | sha1sum | cut -c1-8)"
PROJECT_CACHE_DIR="$HOME/.cache/projects/$(basename "$PWD")-$PROJECT_HASH"
export PYTHONPYCACHEPREFIX="$PROJECT_CACHE_DIR/pycache"
export PYTHONPATH="$WORKSPACE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

mkdir -p "$PROJECT_CACHE_DIR/pycache"

if [[ -x "$HOME/.cache/boltzmann_venv/bin/python" ]]; then
    PYTHON_BIN="$HOME/.cache/boltzmann_venv/bin/python"
else
    PYTHON_BIN="python3"
fi

if [[ "${1:-}" == "--test" ]]; then
    shift
    exec "$PYTHON_BIN" -m unittest discover -s "$WORKSPACE_DIR/tests" -v "$@"
fi

if [[ $# -eq 0 ]]; then
    echo "Usage:"
    echo "  ./scripts/run.sh <script.py> [args...]"
    echo "  ./scripts/run.sh --test"
    exit 1
fi

exec "$PYTHON_BIN" "$@"
