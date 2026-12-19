#!/usr/bin/env bash
# Запуск тестов в Windows-окружении проекта (там torch, sounddevice, звук).
# Использование: ./run_tests.sh [аргументы pytest]
set -euo pipefail
PY=/mnt/c/Users/wmi0w/AppData/Local/sub-reader/venv/Scripts/python.exe
ROOT='\\wsl.localhost\Ubuntu-24.04\home\andrew\projects\sub-reader'
cd /mnt/c
WSLENV=PYTHONIOENCODING PYTHONIOENCODING=utf-8 "$PY" -m pytest --rootdir "$ROOT" -c "$ROOT\\pyproject.toml" "$ROOT\\tests" "$@" </dev/null
