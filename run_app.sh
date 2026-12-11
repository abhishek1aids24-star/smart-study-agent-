#!/usr/bin/env bash
set -euo pipefail
if [ ! -d ".venv" ]; then
  echo "Virtual environment not found. Running setup_mac.sh first..."
  bash setup_mac.sh
fi
source .venv/bin/activate
streamlit run app.py
