"""
app/dashboard/blueprints/sensors_api.py — Sensor telemetry, privacy mode, gestures & status API blueprint.
"""

import logging
import time
from flask import Blueprint, jsonify, request

from app.assistant import VoiceConciergeService
from app.config.settings import settings
from app.database.repositories import SettingsRepository, UserRepository
from app.dashboard.state import (
    _esp32_state,
    _gesture_state,
    _voice_state,
    _last_assistant_reply,
    _mobile_registration_url,
    _get_fresh_stylist_state,
    _live_grooming_state,
    _live_stylist_state,
    _clothing_history,
)

logger = logging.getLogger("reflectai.dashboard.sensors")

sensors_bp = Blueprint("sensors_api", __name__)


@sensors_bp.route("/api/esp32/state", methods=["POST"])
def esp32_state():
    """Receives JSON telemetry and physical button interactions from ESP32."""
    from app.dashboard.dashboard import process_esp32_payload

    data = request.get_json(force=True, silent=True) or {}
    state = process_esp32_payload(data)
    current_active = SettingsRepository.get("active_user", default="guest")
    return jsonify({
        "status": "ok",
        "active_user": current_active,
        "message": "ESP32 state updated",
        "data": state
    })


@sensors_bp.route("/api/status")
def status():
    from app.dashboard.dashboard import _esp32_serial_bridge, _face_camera_service
    from app.dashboard import state as st

    active_user_id = SettingsRepository.get("active_user", default="guest")
    user = UserRepository.get(active_user_id) or {"name": "Guest"}
    privacy_mode = SettingsRepository.get("privacy_mode", default="false") == "true"

    now = time.time()
    esp32_online = (
        _esp32_state["last_seen"] is not None and
        (now - _esp32_state["last_seen"]) < 15
    )
    bridge_diag = _esp32_serial_bridge.get_diagnostics() if _esp32_serial_bridge else None

    if esp32_online:
        esp32_status_str = "online"
    elif settings.ESP32_MOCK_MODE:
        esp32_status_str = "mock mode"
    elif bridge_diag:
        b_status = bridge_diag.get("status")
        if b_status == "permission_denied":
            esp32_status_str = "permission denied (dialout)"
        elif b_status == "port_busy":
            esp32_status_str = "port busy"
        elif b_status == "pyserial_missing":
            esp32_status_str = "pyserial missing"
        elif b_status == "no_port_found":
            esp32_status_str = "no usb port found"
        elif b_status == "connected":
            esp32_status_str = "connected (waiting data)"
        else:
            esp32_status_str = "disconnected"
    else:
        esp32_status_str = "disconnected"

    camera_diag = _face_camera_service.get_status() if _face_camera_service else None
    camera_online = (
        st._last_camera_seen is not None and
        (now - st._last_camera_seen) < 25
    )

    if _face_camera_service and _face_camera_service.running:
        camera_online = True
        camera_status_str = _face_camera_service.camera_status
        camera_mock = False
    elif camera_online:
        camera_status_str = "online"
        camera_mock = False
    elif settings.CAMERA_MOCK_MODE:
        camera_status_str = "mock mode"
        camera_mock = True
    else:
        camera_status_str = "disconnected"
        camera_mock = False

    fresh_stylist = _get_fresh_stylist_state(active_user_id)
    wearing_name = None
    if fresh_stylist and fresh_stylist.get("detected"):
        wearing_name = fresh_stylist["detected"].get("name")

    return jsonify({
        "server_time": int(st.get_real_timestamp() * 1000),
        "user": {
            "id": active_user_id,
            "name": user["name"],
        },
        "privacy_mode": privacy_mode,
        "voice": _voice_state,
        "gesture": dict(_gesture_state),
        "stylist": fresh_stylist,
        "wearing": wearing_name,
        "wardrobe_wearing": wearing_name,
        "current_clothing": wearing_name,
        "grooming": _live_grooming_state.get(active_user_id),
        "qr_register": {
            "show": False,
            "url": None,
            "expires_in": 0,
        },
        "sensors": _esp32_state,
        "system": {
            "esp32_mock_mode": settings.ESP32_MOCK_MODE,
            "camera_mock_mode": camera_mock,
            "esp32_status": esp32_status_str,
            "camera_status": camera_status_str,
            "esp32_bridge": bridge_diag,
            "camera_diag": camera_diag,
        },
    })


@sensors_bp.route("/api/mirror/gesture", methods=["POST"])
def mirror_gesture():
    data = request.get_json(force=True, silent=True) or {}
    if SettingsRepository.get("privacy_mode", default="false") == "true":
        return jsonify({"status": "error", "message": "Gestures are disabled in privacy mode."}), 403
    action = data.get("action")
    if action not in {"dismiss", "hear_more", "switch_view"}:
        return jsonify({"status": "error", "message": "Unknown gesture action."}), 400

    _gesture_state.update(action=action, sequence=_gesture_state["sequence"] + 1)
    if action == "dismiss":
        VoiceConciergeService.stop_playback()
        _voice_state.update(state="idle", text="", reply="")
    elif action == "hear_more":
        reply = _last_assistant_reply or _voice_state.get("reply")
        if reply:
            VoiceConciergeService.play_on_mirror_async(reply, user_id=SettingsRepository.get("active_user", default="guest"))
    return jsonify({"status": "ok", "gesture": _gesture_state})


@sensors_bp.route("/api/mirror/privacy/toggle", methods=["POST"])
def toggle_privacy():
    current = SettingsRepository.get("privacy_mode", default="false") == "true"
    new_val = "false" if current else "true"
    SettingsRepository.set("privacy_mode", new_val)
    if new_val == "true":
        _live_stylist_state.clear()
        _live_grooming_state.clear()
        _clothing_history.clear()
    logger.info(f"Privacy mode toggled from remote to: {new_val}")
    return jsonify({"status": "ok", "privacy_mode": new_val == "true"})


@sensors_bp.route("/api/privacy/status", methods=["GET"])
def api_privacy_status():
    return jsonify({"privacy_mode": SettingsRepository.get("privacy_mode", default="false") == "true"})
