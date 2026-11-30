@echo off
setlocal
pushd "%~dp0" || exit /b 1
wsl.exe --distribution Ubuntu-22.04 --cd "%CD%" --exec bash scripts/install_pixal3d.sh %*
set "status=%ERRORLEVEL%"
if not "%status%"=="0" echo See docs\PIXAL3D.md for WSL setup and troubleshooting.
pause
popd
exit /b %status%
