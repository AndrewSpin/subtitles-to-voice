@echo off
chcp 65001 >nul
rem sub-reader from HDMI capture card (phone camera: python -m subreader.app ipcam --show). Extra args are passed on, e.g. run_app.bat --roi x0,y0,x1,y1
set PYTHONIOENCODING=utf-8
rem Lock GPU clock (asks for admin rights): after idle the GPU drops to 300 MHz and the first Qwen phrase is ~250 ms late.
rem Stays until reboot or "nvidia-smi -rgc" (admin). Declined - the program runs anyway.
powershell -NoProfile -Command "try { Start-Process nvidia-smi -ArgumentList '-lgc 1500,2100' -Verb RunAs -WindowStyle Hidden -Wait -ErrorAction Stop; 'GPU clock locked 1500-2100 MHz' } catch { 'GPU clock not locked (no admin rights)' }"
pushd "%~dp0"
"%LOCALAPPDATA%\sub-reader\venv\Scripts\python.exe" -m subreader.app capture --show %*
popd
pause
