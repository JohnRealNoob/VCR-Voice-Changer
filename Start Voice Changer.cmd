@echo off
setlocal
pushd "%~dp0" || exit /b 1

if not exist "target\release\vc-rust.exe" if not exist "vc-rust.exe" (
    cargo build --release --locked
    if errorlevel 1 goto failed
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run-cuda.ps1"
if errorlevel 1 goto failed
popd
exit /b 0

:failed
set "launch_exit=%errorlevel%"
echo.
echo Voice Changer could not start. See the error above.
pause
popd
exit /b %launch_exit%
