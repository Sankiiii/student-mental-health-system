@echo off
setlocal
cd /d "%~dp0"

echo ==============================================================
echo  Campus MindCare - Student Mental Health Detection System
echo ==============================================================
echo.

where py >nul 2>nul
if %errorlevel%==0 (
    set PYTHON_CMD=py -3
) else (
    where python >nul 2>nul
    if %errorlevel%==0 (
        set PYTHON_CMD=python
    ) else (
        echo [ERROR] Python 3.9 or higher was not found on this PC.
        echo.
        echo How to fix:
        echo   1. Download Python from https://www.python.org/downloads/
        echo   2. Open the installer and CHECK "Add python.exe to PATH" at the bottom.
        echo   3. Click "Install Now", wait until finished, then double-click run_windows.bat again.
        echo.
        pause
        exit /b 1
    )
)

REM If a macOS/Linux .venv folder was copied over by mistake, replace it with a clean Windows venv
if exist ".venv" (
    if not exist ".venv\Scripts\python.exe" (
        echo [INFO] Removing non-Windows virtual environment folder...
        rmdir /s /q ".venv"
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating local Python virtual environment...
    %PYTHON_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo [2/4] Installing required Python libraries ^(one-time setup, takes ~1 minute^)...
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Package installation failed. Check internet connection and try again.
        pause
        exit /b 1
    )
) else (
    echo [OK] Local Python environment is already ready.
)

echo [3/4] Preparing AI models and local database ^(first run takes ~5 seconds^)...
.venv\Scripts\python.exe -c "from core.kernel_hilbert import load_model_bundle; from backend.database import init_database; load_model_bundle(); init_database(seed=True)"
if errorlevel 1 (
    echo [ERROR] Failed to initialize AI model or database.
    pause
    exit /b 1
)

echo [4/4] Starting Campus MindCare at http://127.0.0.1:5000 ...
echo       Your web browser will open automatically in 3 seconds.
echo       Keep this window open while using the app. Press Ctrl+C or close it to stop.
echo.
start "" /min cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:5000"
.venv\Scripts\python.exe app.py
pause
