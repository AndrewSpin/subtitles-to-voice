@echo off
chcp 65001 >nul
rem sub-reader: Qwen3-TTS playground (all voice settings, cloning, picks -> voice_picks.yaml). Opens the browser.
set PYTHONIOENCODING=utf-8
pushd "%~dp0"
"%LOCALAPPDATA%\sub-reader\venv\Scripts\python.exe" -m subreader.qwenlab %*
popd
pause
