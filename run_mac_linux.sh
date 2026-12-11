#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "=============================================================="
echo " Campus MindCare - Student Mental Health Detection System"
echo "=============================================================="

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] python3 was not found. Please install Python 3.9 or higher."
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "[1/3] Creating local Python virtual environment..."
  python3 -m venv .venv
  echo "[2/3] Installing required packages..."
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
else
  echo "[OK] Virtual environment already configured."
fi

echo "[3/3] Starting server at http://127.0.0.1:5000"
echo "Press Ctrl+C to stop."
exec .venv/bin/python app.py
