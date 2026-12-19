#!/usr/bin/env bash
# Run the tests in the project's Windows environment (torch, sounddevice, audio live there).
# Usage: ./run_tests.sh [pytest arguments]
set -euo pipefail
PY=/mnt/c/Users/wmi0w/AppData/Local/sub-reader/venv/Scripts/python.exe
ROOT='\\wsl.localhost\Ubuntu-24.04\home\andrew\projects\sub-reader'
cd /mnt/c
WSLENV=PYTHONIOENCODING PYTHONIOENCODING=utf-8 "$PY" -m pytest --rootdir "$ROOT" -c "$ROOT\\pyproject.toml" "$ROOT\\tests" "$@" </dev/null
