@echo off
chcp 65001 >nul
rem sub-reader: voices page (listen to Qwen voices, set character voice and manner). Opens the browser.
set PYTHONIOENCODING=utf-8
pushd "%~dp0"
"%LOCALAPPDATA%\sub-reader\venv\Scripts\python.exe" -m subreader.voicelab %*
popd
pause
