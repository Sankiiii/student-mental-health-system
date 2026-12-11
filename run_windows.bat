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
        echo [ERROR] Python 3.9+ was not found on this PC.
        echo Please install Python from https://www.python.org/downloads/
        echo Make sure to check "Add Python to PATH" during installation.
        echo.
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating local Python virtual environment...
    %PYTHON_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo [2/3] Installing required packages...
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Package installation failed. Check internet connection and retry.
        pause
        exit /b 1
    )
) else (
    echo [OK] Virtual environment already configured.
)

echo [3/3] Starting application server at http://127.0.0.1:5000 ...
echo Press Ctrl+C in this window to stop the server.
echo.
start "" http://127.0.0.1:5000
.venv\Scripts\python.exe app.py
pause
