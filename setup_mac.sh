#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "  Personalized Study & Quiz Assistant - Mac M2 Air Setup"
echo "============================================================"

# Locate Python 3.10+ (supports Homebrew / Apple Silicon arm64 or python3)
if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  echo "Error: python3 not found. Install Python 3.11+ via Homebrew: brew install python"
  exit 1
fi

echo "Using Python: $PYTHON_BIN ($($PYTHON_BIN --version))"
echo "Architecture: $(uname -m)"

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment (.venv)..."
  "$PYTHON_BIN" -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
  echo "Created .env from .env.example (default: LLM_PROVIDER=offline)."
fi

echo ""
echo "Setup complete! Next steps:"
echo "  1. Run all 4 rubric demo tests : bash run_demo.sh"
echo "  2. Launch Streamlit Web UI     : bash run_app.sh"
