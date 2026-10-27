#!/usr/bin/env bash
# ==============================================================================
# systemd/install_service.sh — Installs ReflectAI as an auto-starting user service
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_FILE="$SCRIPT_DIR/reflectai.service"

echo "Installing ReflectAI systemd user service..."

# Create user systemd directory
mkdir -p "$HOME/.config/systemd/user"
cp "$SERVICE_FILE" "$HOME/.config/systemd/user/reflectai.service"

# Reload systemd user daemon and enable service
systemctl --user daemon-reload
systemctl --user enable reflectai.service

# Enable lingering so user services run at boot without requiring manual login
loginctl enable-linger "$USER" 2>/dev/null || true

# Update desktop autostart entry as secondary redundancy
mkdir -p "$HOME/.config/autostart"
cat << 'EOF' > "$HOME/.config/autostart/reflectai-kiosk.desktop"
[Desktop Entry]
Type=Application
Name=ReflectAI Smart Mirror
Comment=Auto-starts ReflectAI dashboard and kiosk display
Exec=/home/reflectai/ReflectAI/start_reflectai.sh
Terminal=false
X-GNOME-Autostart-enabled=true
EOF

echo ""
echo "✓ ReflectAI service enabled on boot!"
echo ""
echo "Commands to manage the service (no sudo required):"
echo "    systemctl --user start reflectai     # Start mirror service"
echo "    systemctl --user stop reflectai      # Stop mirror service"
echo "    systemctl --user restart reflectai   # Restart mirror service"
echo "    systemctl --user status reflectai    # View live status"
echo "    journalctl --user -u reflectai -f    # View live mirror logs"
echo ""
