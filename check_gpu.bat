@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
chcp 65001 >nul
nvidia-smi
if not exist ".venv\Scripts\python.exe" (
    echo Python environment is missing. Run install.bat first.
    pause
    popd
    exit /b 1
)
".venv\Scripts\python.exe" -m scripts.check_gpu
set "status=%ERRORLEVEL%"
echo.
pause
popd
exit /b %status%
