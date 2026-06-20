#!/usr/bin/env bash
# =============================================================================
# setup_ubuntu.sh — Conbini Robot: Ubuntu setup (22.04 / 24.04)
# Run once on a fresh machine:
#   chmod +x setup_ubuntu.sh && ./setup_ubuntu.sh
# =============================================================================
set -euo pipefail

PYTHON=${PYTHON:-python3}
VENV_DIR="$(pwd)/venv"

echo ""
echo "========================================"
echo "  Conbini Robot — Ubuntu Setup"
echo "========================================"
echo ""

# ── 1. System packages ────────────────────────────────────────────────────────
echo "[1/5] Installing system packages..."
sudo apt-get update -qq
sudo apt-get install -y \
    python3 python3-pip python3-venv python3-dev \
    portaudio19-dev \
    libzbar0 libzbar-dev \
    libgl1 libglib2.0-0 \
    ffmpeg \
    espeak-ng \
    curl git build-essential

# ── 2. Python virtual environment ─────────────────────────────────────────────
echo ""
echo "[2/5] Creating Python virtual environment at $VENV_DIR..."
$PYTHON -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

pip install --upgrade pip wheel setuptools -q

# Install project dependencies.
# tensorflow is heavy and optional (YAMNet sound events) — skip for demo.
echo "Installing Python dependencies (this takes a few minutes)..."
pip install \
    ultralytics \
    "opencv-python>=4.9" \
    mediapipe \
    pyzbar \
    pillow \
    faster-whisper \
    silero-vad \
    sounddevice \
    soundfile \
    pyaudio \
    gTTS \
    pygame \
    "torch>=2.2" \
    "transformers>=4.40" \
    "anthropic>=0.40.0" \
    python-dotenv \
    numpy pandas pyyaml rich \
    -q

# Install the project package in editable mode
pip install -e . -q

echo ""
echo "Dependencies installed."

# ── 3. Ollama + LLM model ─────────────────────────────────────────────────────
echo ""
echo "[3/5] Installing Ollama..."
if command -v ollama &>/dev/null; then
    echo "Ollama already installed: $(ollama --version)"
else
    curl -fsSL https://ollama.com/install.sh | sh
fi

# Start Ollama in background if not already running
if ! pgrep -x ollama &>/dev/null; then
    echo "Starting Ollama server..."
    ollama serve &>/tmp/ollama.log &
    sleep 3
fi

echo "Pulling LLM model (qwen2.5:3b — ~2 GB, please wait)..."
ollama pull qwen2.5:3b-instruct-q4_K_M

# ── 4. .env file ──────────────────────────────────────────────────────────────
echo ""
echo "[4/5] Checking .env..."
if [ ! -f .env ]; then
    cat > .env <<'EOF'
# Anthropic API key — only needed if Ollama is unavailable (fallback mode)
# ANTHROPIC_API_KEY=sk-ant-...
EOF
    echo ".env created. Add your ANTHROPIC_API_KEY if you want Claude as fallback."
else
    echo ".env already exists, skipping."
fi

# ── 5. Camera / microphone permissions ────────────────────────────────────────
echo ""
echo "[5/5] Adding user to audio/video groups..."
sudo usermod -aG audio,video "$USER" 2>/dev/null || true

# ── Done ──────────────────────────────────────────────────────────────────────
echo ""
echo "========================================"
echo "  Setup complete!"
echo "========================================"
echo ""
echo "To run the demo:"
echo "  source venv/bin/activate"
echo "  python scripts/run_sensor_demo.py"
echo ""
echo "NOTE: Log out and back in (or run 'newgrp audio') if mic/camera"
echo "      permission errors appear on first run."
echo ""
