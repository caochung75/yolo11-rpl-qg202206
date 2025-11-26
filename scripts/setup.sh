#!/usr/bin/env bash
set -e

echo "[setup] Creating virtual environment (optional)..."
python -m venv .venv || echo "venv creation failed or already exists, continuing..."

if [ -d ".venv" ]; then
  source .venv/bin/activate
fi

echo "[setup] Installing requirements..."
pip install --upgrade pip
pip install -r requirements.txt

echo "[setup] Done."
