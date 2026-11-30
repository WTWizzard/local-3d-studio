@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
chcp 65001 >nul
set "runtime=%LOCALAPPDATA%\Local3DStudio\Pixal3D"
if not exist "%runtime%\windows-installed" goto missing
if not exist "%runtime%\venv\Scripts\python.exe" goto missing
"%runtime%\venv\Scripts\python.exe" app.py --backend pixal3d
set "status=%ERRORLEVEL%"
if not "%status%"=="0" (
    echo See docs\PIXAL3D_WINDOWS.md and logs\studio.log.
    pause
)
popd
exit /b %status%

:missing
echo Run install_pixal3d_windows.bat first. See docs\PIXAL3D_WINDOWS.md.
pause
popd
exit /b 1
