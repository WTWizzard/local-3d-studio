@echo off
setlocal
pushd "%~dp0" || exit /b 1
where git.exe >nul 2>&1
if errorlevel 1 goto zip_update
if not exist ".git" goto zip_update
git diff --quiet
if errorlevel 1 goto dirty
git diff --cached --quiet
if errorlevel 1 goto dirty
git pull --ff-only
if errorlevel 1 goto pull_error
echo Source update complete. Read README.md for any installation changes before running install.bat.
goto success

:zip_update
echo For a ZIP installation, follow the side-by-side update steps in docs\INSTALLATION.md.
goto success

:dirty
echo Local Git changes are present. Save them before updating.
goto failure

:pull_error
echo Git could not fast-forward the application. See the Git error above and docs\INSTALLATION.md.
goto failure

:success
pause
popd
exit /b 0

:failure
pause
popd
exit /b 1
