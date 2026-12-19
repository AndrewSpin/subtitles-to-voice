@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
set CRISP=%LOCALAPPDATA%\sub-reader\crispasr\crispasr-windows-x86_64-cuda126
rem Сервер CrispASR (Qwen3-TTS 0.6B CustomVoice, q8_0, видеокарта) в отдельном окне, если ещё не запущен
tasklist /FI "IMAGENAME eq crispasr.exe" | find /I "crispasr.exe" >nul || start "crispasr-tts" /MIN "%CRISP%\crispasr.exe" --backend qwen3-tts-customvoice -m auto -l ru --speaker-identity synthetic --server --port 8091
"%LOCALAPPDATA%\sub-reader\venv\Scripts\python.exe" "%~dp0crisp_play.py" 8091
pause
