@echo off
setlocal
pushd "%~dp0" || exit /b 1

where colab >nul 2>&1
if errorlevel 1 (
    echo [VC-RUST] Google Colab CLI ("colab") was not found on PATH.
    where uv >nul 2>&1
    if not errorlevel 1 (
        echo [VC-RUST] Installing google-colab-cli via uv...
        uv tool install google-colab-cli
    ) else (
        where pip >nul 2>&1
        if not errorlevel 1 (
            echo [VC-RUST] Installing google-colab-cli via pip...
            pip install --user google-colab-cli
        ) else (
            echo [VC-RUST] Install Python/uv and run: uv tool install google-colab-cli
            pause
            exit /b 1
        )
    )
)

set "BIN=%~dp0vc-rust.exe"
if not exist "%BIN%" set "BIN=%~dp0target\release\vc-rust.exe"
if not exist "%BIN%" (
    echo [VC-RUST] Could not find vc-rust.exe beside this launcher.
    pause
    exit /b 1
)

start "" "%BIN%" --backend colab-t4 %*
popd
exit /b 0
