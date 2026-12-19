@echo off
chcp 65001 >nul
"%LOCALAPPDATA%\sub-reader\venv\Scripts\python.exe" "%~dp0tts_play.py"
pause
