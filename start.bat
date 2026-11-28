@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
chcp 65001 >nul
if not exist ".venv\studio-installed" (
    echo Installation is incomplete. Run install.bat first.
    pause
    popd
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    echo Python environment is missing. Run install.bat first.
    pause
    popd
    exit /b 1
)
".venv\Scripts\python.exe" app.py
set "status=%ERRORLEVEL%"
if not "%status%"=="0" (
    echo.
    echo See logs\studio.log and docs\TROUBLESHOOTING.md.
    pause
)
popd
exit /b %status%
