@echo off
setlocal
pushd "%~dp0" || exit /b 1
echo Open http://127.0.0.1:7860 when the server is ready.
wsl.exe --distribution Ubuntu-22.04 --cd "%CD%" --exec bash scripts/start_pixal3d.sh
set "status=%ERRORLEVEL%"
if not "%status%"=="0" (
    echo See docs\PIXAL3D.md and logs\studio.log.
    pause
)
popd
exit /b %status%
