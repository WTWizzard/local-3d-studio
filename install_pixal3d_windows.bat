@echo off
setlocal
pushd "%~dp0" || exit /b 1
chcp 65001 >nul
set "login="
if /i "%~1"=="--login" set "login=-Login"
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install_pixal3d_windows.ps1" %login%
set "status=%ERRORLEVEL%"
echo.
pause
popd
exit /b %status%
