"""
app/dashboard/blueprints/voice_api.py — Voice concierge & interactive speech API blueprint.
"""

import logging
import re
import threading
import time
from flask import Blueprint, jsonify, request, Response

from app.assistant import VoiceConciergeService, VoiceBrain
from app.config.settings import settings
from app.database.repositories import SettingsRepository, UserRepository
from app.dashboard.state import (
    _voice_state,
    _voice_history_lock,
    _last_voice_exchange,
    _last_assistant_reply,
    _last_user_greet_time,
    _esp32_state,
    _get_fresh_stylist_state,
    _live_grooming_state,
    _pending_face_enrollment,
    _record_voice_exchange,
    _read_voice_history,
    _write_voice_history,
    _flag_latest_voice_exchange,
    _mobile_registration_url,
)

logger = logging.getLogger("reflectai.dashboard.voice")

voice_bp = Blueprint("voice_api", __name__)


@voice_bp.route("/api/voice/greeting/reset", methods=["POST", "GET"])
def reset_greeting_cooldown():
    """Resets the face recognition auto-greeting cooldown for immediate testing."""
    _last_user_greet_time.clear()
    return jsonify({"status": "ok", "message": "Greeting cooldown reset"})


@voice_bp.route("/api/voice/event", methods=["POST"])
def voice_event():
    data = request.get_json(force=True, silent=True) or {}
    _voice_state["state"] = data.get("state", "idle")
    _voice_state["text"] = data.get("text", "")
    _voice_state["reply"] = data.get("reply", "")
    return jsonify({"status": "ok"})


@voice_bp.route("/api/voice/state", methods=["GET"])
def get_voice_state():
    """Ultra-lightweight endpoint for sub-200ms real-time UI concierge responsiveness."""
    return jsonify({
        "status": "ok",
        "voice": _voice_state,
    })


@voice_bp.route("/api/voice/briefing")
def voice_briefing():
    """Generates a personalized daily briefing for the specified or active user."""
    user_id = request.args.get("user_id") or SettingsRepository.get("active_user", default="guest")
    briefing = VoiceConciergeService.build_briefing(
        user_id=user_id,
        esp32_data=_esp32_state,
        stylist_data=_get_fresh_stylist_state(user_id),
        grooming_data=_live_grooming_state.get(user_id),
    )
    return jsonify(briefing)


@voice_bp.route("/api/voice/briefing/play", methods=["POST"])
def voice_briefing_play():
    """Triggers briefing playback on the Smart Mirror speakers, or updates state for phone stream."""
    data = request.get_json(force=True, silent=True) or {}
    user_id = data.get("user_id") or SettingsRepository.get("active_user", default="guest")
    target = data.get("target", "mirror")

    briefing = VoiceConciergeService.build_briefing(
        user_id=user_id,
        esp32_data=_esp32_state,
        stylist_data=_get_fresh_stylist_state(user_id),
        grooming_data=_live_grooming_state.get(user_id),
    )
    text = briefing.get("full_text", "")

    if target == "mirror":
        def on_start(t):
            _voice_state["state"] = "speaking"
            _voice_state["text"] = "Voice Concierge Briefing"
            _voice_state["reply"] = t

        def on_finish():
            _voice_state["state"] = "idle"
            _voice_state["text"] = ""
            _voice_state["reply"] = ""

        VoiceConciergeService.play_on_mirror_async(
            text, user_id=user_id, on_start=on_start, on_finish=on_finish
        )
        return jsonify({"status": "ok", "target": "mirror", "briefing": briefing})
    else:
        return jsonify({"status": "ok", "target": "phone", "briefing": briefing})


@voice_bp.route("/api/voice/briefing/audio")
def voice_briefing_audio():
    """Synthesizes and streams WAV audio of the daily briefing for in-browser phone playback."""
    user_id = request.args.get("user_id") or SettingsRepository.get("active_user", default="guest")
    briefing = VoiceConciergeService.build_briefing(
        user_id=user_id,
        esp32_data=_esp32_state,
        stylist_data=_get_fresh_stylist_state(user_id),
        grooming_data=_live_grooming_state.get(user_id),
    )
    text = briefing.get("full_text", "Welcome to ReflectAI.")
    wav_bytes = VoiceConciergeService.synthesize_to_wav(text)

    return Response(
        wav_bytes,
        mimetype="audio/wav",
        headers={
            "Content-Disposition": "inline; filename=briefing.wav",
            "Content-Length": str(len(wav_bytes)),
            "Cache-Control": "no-cache, no-store, must-revalidate",
        },
    )


@voice_bp.route("/api/voice/stop", methods=["POST"])
def voice_stop():
    """Halts any active audio playback on mirror speakers and resets voice state."""
    VoiceConciergeService.stop_playback()
    _voice_state["state"] = "idle"
    _voice_state["text"] = ""
    _voice_state["reply"] = ""
    return jsonify({"status": "ok", "message": "Voice playback stopped"})


@voice_bp.route("/api/voice/ask", methods=["POST"])
def voice_ask():
    """Unified voice assistant query endpoint connected to database, sensors, and LLM."""
    from app.dashboard.dashboard import _complete_enrollment_internal

    data = request.get_json(force=True, silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"status": "error", "message": "Query parameter cannot be empty"}), 400

    user_id = data.get("user_id") or SettingsRepository.get("active_user", default="guest")
    speak_raw = data.get("speak_mirror")
    # Default speak_mirror to True for all valet/concierge queries unless explicitly false
    speak_mirror = True if speak_raw is None else (speak_raw in (True, "true", "True", "1", 1))

    logger.info(f"🗣️ Valet query received: '{query}' (user={user_id}, speak_mirror={speak_mirror})")

    if re.search(r"\b(?:that was wrong|wrong answer|you were wrong|report (?:this|that))\b", query, re.IGNORECASE):
        flagged = _flag_latest_voice_exchange()
        reply_text = "Thanks. I flagged my previous answer for review." if flagged else "I couldn't find a previous answer to flag."
        _voice_state.update(state="speaking", text=query, reply=reply_text)
        _record_voice_exchange(query, reply_text, "voice_feedback", user_id)
        if speak_mirror:
            VoiceConciergeService.play_on_mirror_async(reply_text, user_id=user_id)
        return jsonify({"status": "ok", "query": query, "reply": reply_text, "action": "voice_feedback", "user_id": user_id})

    if re.search(r"\b(?:add|register|create)\s+(?:a\s+)?(?:new\s+)?user\b", query, re.IGNORECASE):
        if SettingsRepository.get("privacy_mode", default="false") == "true":
            reply_text = "Privacy mode is currently active. Please disable privacy mode before adding a new user."
        else:
            app_url = _mobile_registration_url()
            reply_text = f"You can register a new face profile anytime in the AAINA web app at {app_url}."
            logger.info(f"User registration guidance triggered via voice -> {app_url}")

        _voice_state["state"] = "speaking"
        _voice_state["text"] = query
        _voice_state["reply"] = reply_text
        _record_voice_exchange(query, reply_text, "voice_command", user_id)
        if speak_mirror:
            VoiceConciergeService.play_on_mirror_async(reply_text, user_id=user_id)
        return jsonify({
            "status": "ok",
            "query": query,
            "reply": reply_text,
            "action": "register_user",
            "user_id": user_id,
        })

    is_pending = _pending_face_enrollment.get("status") in ("pending", "in_dialogue")
    spoken_name = VoiceBrain.extract_spoken_name(query) if is_pending else None

    if is_pending and spoken_name:
        logger.info(f"🗣️ Voice onboarding name identified from STT: '{spoken_name}'")
        enrollment_result = _complete_enrollment_internal(spoken_name)
        new_uid = enrollment_result["user_id"]
        display_name = enrollment_result["name"]

        reply_text = f"Welcome to ReflectAI, {display_name}! I have registered your face and set up your personal profile."
        _voice_state["state"] = "speaking"
        _voice_state["text"] = f"Enrollment: {display_name}"
        _voice_state["reply"] = reply_text
        _record_voice_exchange(query, reply_text, "voice_enrollment", new_uid)

        if speak_mirror:
            def on_enrollment_finish():
                _voice_state["state"] = "idle"
                _voice_state["text"] = ""
                _voice_state["reply"] = ""
                briefing = VoiceConciergeService.build_briefing(
                    user_id=new_uid,
                    esp32_data=_esp32_state,
                    stylist_data=_get_fresh_stylist_state(new_uid),
                    grooming_data=_live_grooming_state.get(new_uid),
                )
                b_text = briefing.get("full_text", "")
                if b_text:
                    time.sleep(0.5)
                    VoiceConciergeService.play_on_mirror_async(b_text, user_id=new_uid)

            VoiceConciergeService.play_on_mirror_async(
                reply_text, user_id=new_uid, on_finish=on_enrollment_finish
            )

        return jsonify({
            "status": "ok",
            "query": query,
            "reply": reply_text,
            "action": "face_enrollment",
            "user_id": new_uid,
            "name": display_name,
        })

    result = VoiceBrain.process_query(
        query=query,
        user_id=user_id,
        esp32_data=_esp32_state,
        stylist_data=_get_fresh_stylist_state(user_id),
        grooming_data=_live_grooming_state.get(user_id),
    )

    reply_text = result.get("reply", "")

    _voice_state["state"] = "speaking"
    _voice_state["text"] = query
    _voice_state["reply"] = reply_text
    _record_voice_exchange(query, reply_text, result.get("source"), user_id)

    if speak_mirror and reply_text:
        logger.info(f"🔊 Playing valet response on mirror speaker: {reply_text[:80]}...")
        def on_finish():
            _voice_state["state"] = "idle"
            _voice_state["text"] = ""
            _voice_state["reply"] = ""

        VoiceConciergeService.play_on_mirror_async(
            reply_text, user_id=user_id, on_finish=on_finish
        )
    else:
        def _clear_hud():
            time.sleep(6)
            if _voice_state["reply"] == reply_text:
                _voice_state["state"] = "idle"
                _voice_state["text"] = ""
                _voice_state["reply"] = ""
        threading.Thread(target=_clear_hud, daemon=True).start()

    return jsonify({
        "status": "ok",
        "query": query,
        "reply": reply_text,
        "action": result.get("action"),
        "data": result.get("data"),
        "source": result.get("source"),
        "user_id": user_id,
    })


@voice_bp.route("/api/voice/history", methods=["GET", "POST"])
def api_voice_history():
    from app.database.repositories import VoiceLogRepository

    if request.method == "GET":
        enabled = SettingsRepository.get("voice_history_enabled", default="true") == "true"
        if enabled:
            # Query from SQLite database
            db_logs = VoiceLogRepository.get_recent(limit=30)
            if db_logs:
                records = [
                    {
                        "query": r["query"],
                        "reply": r["reply"],
                        "source": r.get("intent", "voice_command"),
                        "user_id": r.get("user_id", "guest"),
                        "timestamp": r.get("created_at"),
                        "feedback": "reported_wrong" if r.get("flagged") else None,
                    }
                    for r in db_logs
                ]
            else:
                with _voice_history_lock:
                    records = _read_voice_history()[-20:]
        else:
            records = []
        return jsonify({"enabled": enabled, "history": records})

    data = request.get_json(force=True, silent=True) or {}
    action = data.get("action")
    if action == "set_enabled":
        enabled = bool(data.get("enabled"))
        SettingsRepository.set("voice_history_enabled", "true" if enabled else "false")
        return jsonify({"status": "ok", "enabled": enabled})
    if action == "clear":
        VoiceLogRepository.clear()
        with _voice_history_lock:
            _write_voice_history([])
            log_path = settings.LOGS_DIR / "reflectai.log"
            if log_path.exists():
                retained_lines = [
                    line for line in log_path.read_text(encoding="utf-8").splitlines(keepends=True)
                    if "VOICE_EXCHANGE" not in line
                ]
                log_path.write_text("".join(retained_lines), encoding="utf-8")
        return jsonify({"status": "ok", "cleared": True})
    if action == "report":
        if not _flag_latest_voice_exchange():
            return jsonify({"status": "error", "message": "No recent exchange to report."}), 404
        return jsonify({"status": "ok", "reported": True})
    return jsonify({"status": "error", "message": "Unknown history action."}), 400


@voice_bp.route("/api/voice/preferences", methods=["GET", "POST"])
def api_voice_preferences():
    allowed_modes = {"auto", "english"}
    if request.method == "GET":
        mode = SettingsRepository.get("voice_language_mode", default="english")
        return jsonify({"language_mode": mode if mode in allowed_modes else "english"})
    data = request.get_json(force=True, silent=True) or {}
    mode = data.get("language_mode")
    if mode not in allowed_modes:
        return jsonify({"status": "error", "message": "Choose auto or english."}), 400
    SettingsRepository.set("voice_language_mode", mode)
    return jsonify({"status": "ok", "language_mode": mode})


@voice_bp.route("/api/voice/context")
def voice_context():
    """Returns the comprehensive real-time knowledge snapshot."""
    user_id = request.args.get("user_id") or SettingsRepository.get("active_user", default="guest")
    snapshot = VoiceBrain.get_knowledge_snapshot(
        user_id=user_id,
        esp32_data=_esp32_state,
        stylist_data=_get_fresh_stylist_state(user_id),
        grooming_data=_live_grooming_state.get(user_id),
    )
    return jsonify({"status": "ok", "context": snapshot})
