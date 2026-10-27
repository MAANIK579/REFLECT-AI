"""
run.py — ReflectAI (AAINA) Unified Supervisor & Entry Point.

Runs the complete Smart Mirror system in a single command:
1. Bootstraps database, config, and settings.
2. Starts the Voice Assistant Engine (wake word, Vosk STT, Piper TTS) in a managed process.
3. Starts the Dashboard Web Server (Flask, ESP32 USB serial bridge, Face Recognition camera).
4. Handles graceful shutdown (Ctrl+C terminates all services cleanly).

Usage:
    python run.py                 # Run everything (Dashboard + Face + ESP32 + Voice)
    python run.py --no-voice      # Run Dashboard + Face + ESP32 only
    python run.py --kiosk         # Run everything and open fullscreen Chromium on mirror display
"""

import argparse
import logging
import os
import signal
import subprocess
import sys
import threading
import time

from app.config.logging_config import setup_logging
from app.config.settings import settings
from app.dashboard.dashboard import run_dashboard
from app.main import bootstrap

logger = logging.getLogger("reflectai.supervisor")


def start_voice_assistant(port: int = 5000):
    """Starts voice_engine/assistant.py as a managed subprocess."""
    assistant_script = settings.PROJECT_ROOT / "voice_engine" / "assistant.py"
    if not assistant_script.exists():
        logger.warning(f"Voice assistant script not found at {assistant_script}. Skipping.")
        return None

    python_bin = sys.executable
    cmd = [python_bin, str(assistant_script)]
    logger.info(f"🎙️ Starting Voice Assistant engine (targeting port {port})...")

    try:
        env = os.environ.copy()
        env["DASHBOARD_PORT"] = str(port)
        proc = subprocess.Popen(
            cmd,
            cwd=str(settings.PROJECT_ROOT),
            stdout=sys.stdout,
            stderr=sys.stderr,
            env=env,
        )
        return proc
    except Exception as e:
        logger.error(f"Failed to start voice assistant: {e}")
        return None


def launch_kiosk_browser(url: str = "http://localhost:5000"):
    """Launches Chromium in fullscreen kiosk mode on Linux / Raspberry Pi."""
    if not sys.platform.startswith("linux"):
        logger.info(f"Kiosk browser launch skipped on {sys.platform} (Linux only).")
        return None

    display = os.getenv("DISPLAY", ":0")
    env = os.environ.copy()
    env["DISPLAY"] = display
    if "WAYLAND_DISPLAY" not in env and os.path.exists("/run/user/1000/wayland-0"):
        env["WAYLAND_DISPLAY"] = "wayland-0"
    if "XDG_RUNTIME_DIR" not in env:
        env["XDG_RUNTIME_DIR"] = "/run/user/1000"

    # Candidates for Chromium binary on Raspberry Pi OS
    candidates = ["chromium-browser", "chromium"]
    chosen_bin = None
    import shutil
    for c in candidates:
        if shutil.which(c):
            chosen_bin = c
            break

    if not chosen_bin:
        logger.warning("Chromium browser not found. Install with: sudo apt install -y chromium-browser")
        return None

    is_wayland = bool(env.get("WAYLAND_DISPLAY") or os.path.exists("/run/user/1000/wayland-0"))
    cmd = [
        chosen_bin,
        "--kiosk",
        "--no-gl-override",
        "--default-background-color=000000",
        "--password-store=basic",
        "--disable-session-crashed-bubble",
        "--check-for-update-interval=31536000",
        "--noerrdialogs",
        "--disable-infobars",
        "--no-first-run",
        "--fast",
        "--fast-start",
        "--disable-features=TranslateUI",
        "--disable-dev-shm-usage",
        "--autoplay-policy=no-user-gesture-required",
        "--disk-cache-dir=/tmp/chromium-cache",
    ]
    if is_wayland:
        cmd.extend([
            "--ozone-platform=wayland",
            "--enable-features=OverlayScrollbar",
        ])
    cmd.append(url)
    logger.info(f"🖥️ Launching Chromium Kiosk on {display} -> {url}")
    try:
        return subprocess.Popen(cmd, env=env)
    except Exception as e:
        logger.warning(f"Could not launch kiosk browser: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="ReflectAI Smart Mirror Supervisor")
    parser.add_argument("--host", default="0.0.0.0", help="HTTP host to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=5000, help="HTTP port to bind (default: 5000)")
    parser.add_argument("--no-voice", action="store_true", help="Disable the background voice assistant process")
    parser.add_argument("--kiosk", action="store_true", help="Launch fullscreen Chromium kiosk on Pi display")
    parser.add_argument("--no-kiosk", action="store_true", help="Explicitly disable fullscreen Chromium kiosk")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    args = parser.parse_args()

    # 1. Initialize DB and base settings
    setup_logging()
    bootstrap()

    voice_proc = None
    kiosk_proc = None
    shutdown_event = threading.Event()

    # Handle clean termination on Ctrl+C or kill
    def shutdown_handler(signum, frame):
        logger.info("\n🛑 Shutting down ReflectAI services gracefully...")
        shutdown_event.set()
        if voice_proc and voice_proc.poll() is None:
            voice_proc.terminate()
            try:
                voice_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                voice_proc.kill()
        if kiosk_proc and kiosk_proc.poll() is None:
            kiosk_proc.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    # 2. Start Voice Assistant in background process
    if not args.no_voice:
        # Give Flask a second to bind before voice assistant starts querying API
        def delayed_voice():
            time.sleep(2.0)
            nonlocal voice_proc
            voice_proc = start_voice_assistant(args.port)
        threading.Thread(target=delayed_voice, daemon=True).start()

    # 3. Optionally launch kiosk browser with persistent watchdog
    if args.kiosk and not args.no_kiosk:
        def delayed_kiosk():
            # 1. Wait for display server (Wayland or X11) to be available
            for _ in range(40):
                time.sleep(0.5)
                if os.path.exists("/run/user/1000/wayland-0") or os.path.exists("/tmp/.X11-unix/X0") or os.getenv("DISPLAY"):
                    break

            # 2. Wait until Flask dashboard HTTP endpoint is actively responding
            # This completely eliminates white startup flashes caused by loading before the server is ready
            import urllib.request
            for _ in range(60):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/api/status", timeout=1.0) as resp:
                        if resp.status == 200:
                            break
                except Exception:
                    time.sleep(0.5)

            time.sleep(0.5)
            nonlocal kiosk_proc
            while not shutdown_event.is_set():
                if not kiosk_proc or kiosk_proc.poll() is not None:
                    kiosk_proc = launch_kiosk_browser(f"http://localhost:{args.port}")
                time.sleep(5.0)
        threading.Thread(target=delayed_kiosk, daemon=True).start()

    # 4. Start Dashboard server in the foreground
    try:
        logger.info(f"✨ ReflectAI Dashboard starting on http://{args.host}:{args.port}")
        run_dashboard(host=args.host, port=args.port, debug=args.debug)
    except (KeyboardInterrupt, SystemExit):
        shutdown_handler(None, None)


if __name__ == "__main__":
    main()
