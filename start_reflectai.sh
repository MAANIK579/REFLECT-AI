#!/usr/bin/env bash
# ==============================================================================
# start_reflectai.sh — Single-Command Launcher for ReflectAI on Raspberry Pi
# ==============================================================================
# Starts:
#   1. Flask Dashboard server on http://localhost:5000
#   2. ESP32 USB Serial bridge (temperature, humidity, motion, buttons)
#   3. Face Recognition camera service (YuNet detection + SFace recognition)
#   4. Offline Voice Assistant (wake word, Vosk STT, Piper TTS)
#   5. Chromium fullscreen kiosk on the mirror display
#
# Usage:
#     ./start_reflectai.sh            # Run everything with fullscreen kiosk display
#     ./start_reflectai.sh --no-kiosk # Run in terminal without auto-opening browser
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

GREEN='\033[0;32m'
CYAN='\033[0;36m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${CYAN}====================================================${NC}"
echo -e "${CYAN}      ReflectAI (AAINA) Smart Mirror Starting       ${NC}"
echo -e "${CYAN}====================================================${NC}"

# Check virtual environment
if [ ! -d ".venv" ]; then
    echo -e "${YELLOW}[!] Python virtual environment not found. Running setup_pi.sh first...${NC}"
    ./setup_pi.sh
fi

source .venv/bin/activate

# Check if face models exist
if [ ! -f "face_engine/models/face_detection_yunet_2023mar.onnx" ] || [ ! -f "face_engine/models/face_recognition_sface_2021dec.onnx" ]; then
    echo -e "${YELLOW}[!] Downloading required face models...${NC}"
    python face_engine/download_face_models.py
fi

# Ensure display variables are available for Chromium kiosk
export DISPLAY="${DISPLAY:-:0}"
if [ -z "$WAYLAND_DISPLAY" ] && [ -e "/run/user/1000/wayland-0" ]; then
    export WAYLAND_DISPLAY="wayland-0"
fi
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/1000}"

# Clean up Chromium crash recovery / stale singleton locks for unattended mirror
rm -f "$HOME/.config/chromium/SingletonLock" "$HOME/.config/chromium/SingletonSocket" 2>/dev/null || true
# Prevent broken empty --load-extension flag in Debian trixie chromium.d
[ -f /etc/chromium.d/extensions ] && sudo rm -f /etc/chromium.d/extensions 2>/dev/null || true
CHROMIUM_PREFS="$HOME/.config/chromium/Default/Preferences"
if [ -f "$CHROMIUM_PREFS" ]; then
    sed -i 's/"exit_type":"Crashed"/"exit_type":"Normal"/' "$CHROMIUM_PREFS" 2>/dev/null || true
    sed -i 's/"exited_cleanly":false/"exited_cleanly":true/' "$CHROMIUM_PREFS" 2>/dev/null || true
fi

# Check if ReflectAI supervisor is already running (prevents port 5000 collision)
CURRENT_PID=$$
EXISTING_PID=$(pgrep -u "$USER" -f "[p]ython run.py" | head -n 1 || true)
if [ -n "$EXISTING_PID" ] && [ "$EXISTING_PID" != "$CURRENT_PID" ]; then
    echo -e "${YELLOW}[*] ReflectAI supervisor is already active (PID $EXISTING_PID).${NC}"
    # If kiosk flag explicitly requested and chromium is not yet open on screen, launch browser
    if [ "$1" == "--kiosk" ] && ! pgrep -u "$USER" -f "chromium.*kiosk" >/dev/null 2>&1; then
        echo -e "${GREEN}[*] Opening Chromium kiosk on mirror display...${NC}"
        python -c 'from run import launch_kiosk_browser; launch_kiosk_browser("http://localhost:5000")'
    fi
    exit 0
fi

# Dynamic soundcard auto-detection (USB Sound Device -> 3.5mm Headphones -> Default)
echo -e "${CYAN}[*] Detecting soundcard for mic and speaker...${NC}"
SOUND_CARD=""
if command -v aplay >/dev/null 2>&1; then
    # Look for any USB sound device in aplay
    SOUND_CARD=$(aplay -l 2>/dev/null | grep -iE "card [0-9]+:.*(usb|sound|dongle|codec)" | head -n 1 | sed -E 's/card ([0-9]+):.*/\1/' || true)
fi

# Fallback: check /proc/asound/cards
if [ -z "$SOUND_CARD" ] && [ -f "/proc/asound/cards" ]; then
    SOUND_CARD=$(grep -iE "usb|sound|dongle|codec" /proc/asound/cards 2>/dev/null | head -n 1 | awk '{print $1}' || true)
fi

# Fallback to 3.5mm Headphones jack (bcm2835) if no USB card is found
if [ -z "$SOUND_CARD" ] && [ -f "/proc/asound/cards" ]; then
    SOUND_CARD=$(grep -i "headphones" /proc/asound/cards 2>/dev/null | head -n 1 | awk '{print $1}' || true)
fi

if [ -n "$SOUND_CARD" ]; then
    echo -e "  ${GREEN}✓ Active soundcard identified: Card ${SOUND_CARD}${NC}"

    # Configure ALSA default to always route to the detected hardware soundcard (prevents HDMI sink blackhole)
    cat << EOF > "$HOME/.asoundrc"
pcm.!default {
    type asym
    playback.pcm {
        type plug
        slave.pcm "hw:${SOUND_CARD},0"
    }
    capture.pcm {
        type plug
        slave.pcm "hw:${SOUND_CARD},0"
    }
}
ctl.!default {
    type hw
    card ${SOUND_CARD}
}
EOF

    # Unmute and set volume on the detected soundcard
    amixer -c "$SOUND_CARD" sset 'Speaker' 100% unmute >/dev/null 2>&1 || true
    amixer -c "$SOUND_CARD" sset 'Master' 100% unmute >/dev/null 2>&1 || true
    amixer -c "$SOUND_CARD" sset 'Capture' 100% unmute >/dev/null 2>&1 || true
    amixer -c "$SOUND_CARD" cset iface=MIXER,name='Auto Gain Control' off >/dev/null 2>&1 || true

    # Mute hardware mic playback (sidetone loopback) to prevent your own voice echoing out of the speaker
    amixer -c "$SOUND_CARD" cset iface=MIXER,name='Mic Playback Switch' off >/dev/null 2>&1 || true
    amixer -c "$SOUND_CARD" cset iface=MIXER,name='Mic Playback Volume' 0 >/dev/null 2>&1 || true
    amixer -c "$SOUND_CARD" cset iface=MIXER,name='Mic Capture Switch' on >/dev/null 2>&1 || true
    amixer -c "$SOUND_CARD" cset iface=MIXER,name='Mic Capture Volume' 16 >/dev/null 2>&1 || true
else
    echo -e "  ${YELLOW}[!] No specific soundcard detected; using system default ALSA routing.${NC}"
fi

# Also ensure built-in headphone jack is unmuted as secondary fallback
amixer -c 2 sset 'PCM' 100% unmute >/dev/null 2>&1 || true

# Parse flags - DEFAULT IS NO KIOSK (desktop is fully visible and interactive)
EXTRA_ARGS="--no-kiosk"
if [ "$1" == "--kiosk" ]; then
    EXTRA_ARGS="--kiosk"
    shift || true
elif [ "$1" == "--no-kiosk" ]; then
    EXTRA_ARGS="--no-kiosk"
    shift || true
fi

# Hide cursor on HDMI mirror screen ONLY if kiosk mode is enabled
if [ "$EXTRA_ARGS" == "--kiosk" ] && [ -n "$DISPLAY" ] && command -v unclutter >/dev/null 2>&1; then
    killall unclutter 2>/dev/null || true
    unclutter -idle 0.5 -root >/dev/null 2>&1 &
else
    killall unclutter 2>/dev/null || true
fi

echo -e "${GREEN}✓ Launching ReflectAI Supervisor (Dashboard + Face + Voice + Kiosk)...${NC}"
echo -e "Press ${YELLOW}Ctrl+C${NC} anytime to stop all services cleanly."
echo ""

exec python run.py $EXTRA_ARGS "$@"
