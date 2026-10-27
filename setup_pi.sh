#!/usr/bin/env bash
# ==============================================================================
# setup_pi.sh — Complete One-Step Setup Script for ReflectAI on Raspberry Pi
# ==============================================================================
# Sets up system packages, audio/video permissions, Python venv, AI models,
# and hardware serial access for the smart mirror.
#
# Run on Raspberry Pi:
#     chmod +x setup_pi.sh
#     ./setup_pi.sh
# ==============================================================================

set -e

GREEN='\033[0;32m'
CYAN='\033[0;36m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${CYAN}====================================================${NC}"
echo -e "${CYAN}     ReflectAI (AAINA) — Raspberry Pi Setup         ${NC}"
echo -e "${CYAN}====================================================${NC}"
echo ""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 1. System packages
echo -e "${GREEN}[1/6] Installing required system libraries...${NC}"
sudo apt update -y
sudo apt install -y \
    python3-pip \
    python3-venv \
    python3-dev \
    build-essential \
    libasound2-dev \
    alsa-utils \
    portaudio19-dev \
    libgl1 \
    libglib2.0-0 \
    espeak-ng \
    chromium-browser \
    unclutter \
    curl \
    tar

# 2. Hardware permissions
echo -e "${GREEN}[2/6] Configuring hardware permissions (USB serial, camera, audio)...${NC}"
sudo usermod -a -G dialout,video,audio "$USER" || true
echo -e "  User $USER added to dialout, video, and audio groups."

# 3. Virtual environment
echo -e "${GREEN}[3/6] Setting up Python virtual environment (.venv)...${NC}"
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    echo -e "  Created fresh .venv"
fi

source .venv/bin/activate
pip install --upgrade pip setuptools wheel

# 4. Install Python dependencies
echo -e "${GREEN}[4/6] Installing Python dependencies...${NC}"
pip install -r requirements.txt
pip install --upgrade openwakeword onnxruntime

# 5. Download AI Face Models (YuNet + SFace)
echo -e "${GREEN}[5/6] Verifying and downloading OpenCV Face Models (~37 MB)...${NC}"
python face_engine/download_face_models.py

# 6. Configure .env for real hardware
echo -e "${GREEN}[6/6] Configuring .env for real Raspberry Pi hardware...${NC}"
if [ ! -f ".env" ]; then
    cp .env.example .env 2>/dev/null || touch .env
fi

# Ensure real hardware modes are enabled (disable mock)
sed -i 's/ESP32_MOCK_MODE=true/ESP32_MOCK_MODE=false/g' .env 2>/dev/null || true
sed -i 's/CAMERA_MOCK_MODE=true/CAMERA_MOCK_MODE=false/g' .env 2>/dev/null || true

# If not present in .env, append them
grep -q "ESP32_MOCK_MODE" .env || echo "ESP32_MOCK_MODE=false" >> .env
grep -q "CAMERA_MOCK_MODE" .env || echo "CAMERA_MOCK_MODE=false" >> .env

echo ""
echo -e "${CYAN}====================================================${NC}"
echo -e "${GREEN}✓ Setup Complete! All dependencies and models ready.${NC}"
echo -e "${CYAN}====================================================${NC}"
echo ""
echo -e "To start ReflectAI right now, run:"
echo -e "    ${YELLOW}./start_reflectai.sh${NC}"
echo -e "or:"
echo -e "    ${YELLOW}source .venv/bin/activate && python run.py --kiosk${NC}"
echo ""
