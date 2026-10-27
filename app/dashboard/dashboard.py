"""
app/dashboard/dashboard.py — Full-screen smart mirror dashboard application.

Coordinates modular Flask blueprints for voice, face recognition, wardrobe,
sensors, and widgets. Manages background hardware service lifecycle.
"""

import logging
import os
import re
import time
from typing import Optional

from flask import Flask, render_template, Response

from app.assistant import VoiceBrain, VoiceConciergeService
from app.config.settings import settings
from app.database.repositories import SettingsRepository, UserRepository
from app.esp32 import ESP32SerialBridge
from face_engine import load_registered_embeddings, load_profiles

# Import blueprints
from app.dashboard.blueprints import (
    voice_bp,
    face_bp,
    wardrobe_bp,
    sensors_bp,
    widgets_bp,
)

# Import shared state, constants, and utilities
from app.dashboard.state import (
    WARDROBE_IMAGE_DIR,
    EMBEDDINGS_DIR,
    PROFILES_FILE,
    FACE_MODELS_DIR,
    YUNET_MODEL,
    SFACE_MODEL,
    _live_stylist_state,
    _live_stylist_last_updated,
    _clothing_history,
    _live_grooming_state,
    _last_stylist_speak_time,
    _last_spoken_stylist_outfit,
    _esp32_state,
    _last_esp32_user,
    _last_esp32_privacy,
    _last_camera_seen,
    _last_motion_time,
    _qr_register_state,
    QR_DISPLAY_DURATION,
    QR_COOLDOWN,
    _pending_face_enrollment,
    _voice_state,
    _voice_history_lock,
    _last_voice_exchange,
    _last_assistant_reply,
    _gesture_state,
    _last_user_greet_time,
    GREETING_COOLDOWN_SECONDS,
    _load_profiles_json,
    _save_profiles_json,
    _mobile_registration_url,
    _voice_history_path,
    _read_voice_history,
    _write_voice_history,
    _record_voice_exchange,
    _flag_latest_voice_exchange,
    _get_fresh_stylist_state,
    _trigger_auto_greeting_if_eligible,
    _preprocess_and_detect_faces,
    _enroll_face,
    _match_face_embedding,
)

logger = logging.getLogger("reflectai.dashboard")

# Hardware services singletons
_esp32_serial_bridge: Optional[ESP32SerialBridge] = None
_face_camera_service = None

# Initialize Flask App
app = Flask(
    __name__,
    template_folder="templates",
    static_folder="assets",
    static_url_path="/assets",
)

# Register Blueprints
app.register_blueprint(voice_bp)
app.register_blueprint(face_bp)
app.register_blueprint(wardrobe_bp)
app.register_blueprint(sensors_bp)
app.register_blueprint(widgets_bp)


# ── Core Page Views ──────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/app")
@app.route("/wardrobe")
def wardrobe_page():
    return render_template("wardrobe.html")


@app.route("/api/camera/stream")
def camera_preview_stream():
    """MJPEG live camera stream downscaled for mirror UI preview widget."""
    def generate():
        last_id = -1
        # Send initial boundary frame immediately so browser headers are flushed
        try:
            while True:
                frame_bytes = None
                frame_id = -1
                if _face_camera_service:
                    frame_bytes, frame_id = _face_camera_service.get_latest_frame_with_id()

                if frame_bytes is None or frame_id == last_id:
                    time.sleep(0.02)
                    continue

                last_id = frame_id
                length = len(frame_bytes)
                part = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(length).encode() + b"\r\n\r\n"
                    + frame_bytes + b"\r\n"
                )
                yield part
        except (GeneratorExit, ConnectionResetError, BrokenPipeError):
            pass

    response = Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, pre-check=0, post-check=0, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    response.headers["Connection"] = "close"
    return response


@app.route("/api/camera/frame")
def camera_preview_frame():
    """Returns single latest camera frame JPEG with anti-cache headers."""
    if _face_camera_service:
        frame_bytes = _face_camera_service.get_latest_frame_jpeg()
        if frame_bytes:
            response = Response(frame_bytes, mimetype="image/jpeg")
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
            return response
    return Response(status=204)


# ── Hardware & Telemetry Lifecycle ────────────────────────────

def process_esp32_payload(data: dict) -> dict:
    """
    Processes incoming ESP32 telemetry packet (via USB Serial or Wi-Fi HTTP POST):
    - User selection button (User 1, User 2, Guest)
    - Privacy mode toggle
    - Sensors: DHT22 (temp, humidity), LDR (light), PIR (motion)
    """
    global _last_esp32_user, _last_esp32_privacy, _last_motion_time
    if not isinstance(data, dict):
        return _esp32_state

    # 1. Update active user ONLY when an ESP32 physical button is actually pressed
    raw_user = data.get("user")
    if raw_user:
        if _last_esp32_user is None:
            _last_esp32_user = raw_user
        elif raw_user != _last_esp32_user:
            _last_esp32_user = raw_user
            user_id = raw_user.strip().lower().replace(" ", "")
            if UserRepository.get(user_id) is None and user_id != "guest":
                registered = UserRepository.list_all()
                if user_id in ("user1", "1") and len(registered) > 0:
                    user_id = registered[0]["id"]
                elif user_id in ("user2", "2") and len(registered) > 1:
                    user_id = registered[1]["id"]

            if UserRepository.get(user_id) is not None or user_id == "guest":
                SettingsRepository.set("active_user", user_id)
                logger.info(f"ESP32 physical button switched active user to: {user_id}")

    # 2. Update privacy mode ONLY when the privacy button state changes on ESP32
    if "privacy" in data:
        raw_privacy = bool(data.get("privacy"))
        if _last_esp32_privacy is None:
            _last_esp32_privacy = raw_privacy
        elif raw_privacy != _last_esp32_privacy:
            _last_esp32_privacy = raw_privacy
            privacy_val = "true" if raw_privacy else "false"
            SettingsRepository.set("privacy_mode", privacy_val)
            logger.info(f"ESP32 physical button changed privacy mode to: {privacy_val}")

    # 3. Save telemetry data (preserving existing values when partial packets arrive)
    _esp32_state["device"] = data.get("device", "esp32")
    _esp32_state["status"] = data.get("status", "online")
    if "temperature" in data and data["temperature"] is not None:
        _esp32_state["temperature"] = data["temperature"]
    if "humidity" in data and data["humidity"] is not None:
        _esp32_state["humidity"] = data["humidity"]
    if "light" in data and data["light"] is not None:
        _esp32_state["light"] = data["light"]
    if "motion" in data:
        motion_val = bool(data["motion"])
        _esp32_state["motion"] = motion_val
        if motion_val:
            from app.dashboard import state as st
            st._last_motion_time = time.time()
            if _face_camera_service:
                _face_camera_service.on_motion_detected()
    _esp32_state["last_seen"] = time.time()

    return _esp32_state


def _complete_enrollment_internal(raw_name: str) -> dict:
    """Internal helper to persist facial embedding, SQLite user, and profiles.json."""
    import numpy as np

    clean_name = VoiceBrain.extract_spoken_name(raw_name) or raw_name.strip().title()
    if not clean_name:
        clean_name = "Friend"

    base_user_id = re.sub(r"[^a-z0-9_]", "", clean_name.lower().replace(" ", "_"))
    if not base_user_id:
        base_user_id = f"user_{int(time.time())}"

    candidate_id = base_user_id
    idx = 2
    while UserRepository.get(candidate_id) is not None:
        candidate_id = f"{base_user_id}_{idx}"
        idx += 1
    user_id = candidate_id

    emb_dir = settings.DATA_DIR / "embeddings"
    emb_data = _pending_face_enrollment.get("embedding")
    if emb_data is not None:
        emb_arr = np.array(emb_data, dtype=np.float32)
        norm = np.linalg.norm(emb_arr)
        if norm > 0:
            emb_arr = emb_arr / norm
        emb_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(emb_dir / f"{user_id}.npy"), emb_arr)

    crop_bytes = _pending_face_enrollment.get("crop_bytes")
    if crop_bytes:
        emb_dir.mkdir(parents=True, exist_ok=True)
        with open(str(emb_dir / f"{user_id}.jpg"), "wb") as f:
            f.write(crop_bytes)

    UserRepository.create_or_update(user_id, clean_name)

    profiles = _load_profiles_json()
    if user_id not in profiles:
        profiles[user_id] = {
            "name": clean_name,
            "style": "Casual",
            "hair": "Natural",
            "outfit": [],
        }
        _save_profiles_json(profiles)

    SettingsRepository.set("active_user", user_id)
    logger.info(f"✨ Successfully enrolled new user via voice: {clean_name} (id={user_id})")

    if _face_camera_service:
        _face_camera_service.registered = load_registered_embeddings(str(EMBEDDINGS_DIR))
        _face_camera_service.profiles = load_profiles(str(PROFILES_FILE))
        _face_camera_service.current_user = user_id

    _pending_face_enrollment["status"] = "completed"
    _pending_face_enrollment["embedding"] = None
    _pending_face_enrollment["crop_bytes"] = None

    return {
        "user_id": user_id,
        "name": clean_name,
    }


def start_esp32_serial_bridge():
    global _esp32_serial_bridge
    if app.debug and os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        return
    if _esp32_serial_bridge is None and not settings.ESP32_MOCK_MODE:
        try:
            _esp32_serial_bridge = ESP32SerialBridge(callback=process_esp32_payload)
            _esp32_serial_bridge.start()
        except Exception as e:
            logger.warning(f"Could not start ESP32 serial bridge: {e}")


def start_face_camera_service(port: Optional[int] = None):
    global _face_camera_service
    if app.debug and os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        return
    if _face_camera_service is None and not settings.CAMERA_MOCK_MODE:
        try:
            from face_engine import FaceRecognitionService
            from app.database.repositories import SettingsRepository, UserRepository
            from app.dashboard.state import _voice_state
            from app.assistant.concierge import VoiceConciergeService
            import threading

            srv_port = port or int(os.getenv("DASHBOARD_PORT", "5000"))
            enable_motion_standby = not settings.ESP32_MOCK_MODE and os.getenv("ENABLE_MOTION_STANDBY", "0").lower() in ("1", "true", "yes")

            def _handle_recognized(uid: str, uname: str):
                disp_name = uname or uid.replace("_", " ").title()
                UserRepository.create_or_update(uid, disp_name)
                prev_user = SettingsRepository.get("active_user", default="guest")
                SettingsRepository.set("active_user", uid)
                logger.info(f"✨ Face Recognition synchronized active user to: {disp_name} ({uid})")

                if prev_user != uid and uid != "guest":
                    greeting_prefix = VoiceConciergeService.get_time_greeting()
                    concierge_text = f"{greeting_prefix}, {disp_name}. ReflectAI is ready."
                    _voice_state.update(state="speaking", text=f"Welcome, {disp_name}", reply=concierge_text)
                    def _clear():
                        time.sleep(5.0)
                        if _voice_state.get("reply") == concierge_text:
                            _voice_state.update(state="idle", text="", reply="")
                    threading.Thread(target=_clear, daemon=True).start()

            def _handle_lost():
                prev_user = SettingsRepository.get("active_user", default="guest")
                if prev_user != "guest":
                    SettingsRepository.set("active_user", "guest")
                    logger.info("👤 Face left mirror area — reverted active user to Guest.")

            _face_camera_service = FaceRecognitionService(
                show_preview=False,
                api_host=f"127.0.0.1:{srv_port}",
                enable_motion_standby=enable_motion_standby,
                confirm_frames=2,
                no_face_timeout=15.0,
                cosine_threshold=0.42,
                on_user_recognized=_handle_recognized,
                on_user_lost=_handle_lost,
            )
            _face_camera_service.start()
            logger.info(f"✓ Face Recognition camera service started (connected to port {srv_port}).")
        except Exception as e:
            logger.warning(f"Could not start FaceRecognitionService: {e}")


@app.before_request
def _ensure_hardware_services_started():
    import sys
    if app.testing or "unittest" in sys.modules or "pytest" in sys.modules:
        return
    start_esp32_serial_bridge()
    start_face_camera_service()


def run_dashboard(host: str = "0.0.0.0", port: int = 5000, debug: bool = False) -> None:
    app.debug = debug
    os.environ["DASHBOARD_PORT"] = str(port)
    start_esp32_serial_bridge()
    start_face_camera_service(port=port)
    VoiceConciergeService.prewarm_and_cache_greetings()
    logger.info(f"Starting dashboard server on {host}:{port}")
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    from app.config.logging_config import setup_logging
    setup_logging()
    run_dashboard(debug=True)
