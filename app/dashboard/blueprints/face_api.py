"""
app/dashboard/blueprints/face_api.py — Face recognition, active profile & user management API blueprint.
"""

import logging
import os
import re
import shutil
import time
import uuid
from flask import Blueprint, jsonify, request, Response, send_from_directory

from app.assistant import VoiceConciergeService
from app.config.settings import settings
from app.database.repositories import SettingsRepository, UserRepository, WardrobeRepository
from app.dashboard.state import (
    _last_camera_seen,
    _last_spoken_stylist_outfit,
    _last_stylist_speak_time,
    _user_style_check_spoken,
    _session_style_check_pending,
    _pending_face_enrollment,
    _voice_state,
    _mobile_registration_url,
    _trigger_auto_greeting_if_eligible,
    _preprocess_and_detect_faces,
    _match_face_embedding,
    _enroll_face,
    _load_profiles_json,
    _save_profiles_json,
    EMBEDDINGS_DIR,
    WARDROBE_IMAGE_DIR,
    SFACE_MODEL,
)

logger = logging.getLogger("reflectai.dashboard.face")

face_bp = Blueprint("face_api", __name__)


@face_bp.route("/api/user/active", methods=["POST", "GET"])
def set_active_user():
    """Called by face_service whenever it confirms someone's identity or reverts to guest."""
    from app.dashboard.state import _last_camera_seen

    if request.method == "GET":
        current_active = SettingsRepository.get("active_user", default="guest")
        user = UserRepository.get(current_active) or {"name": current_active.replace("_", " ").title()}
        return jsonify({
            "status": "ok",
            "active_user": current_active,
            "user": {
                "id": current_active,
                "name": user.get("name", current_active.replace("_", " ").title()),
                "preferred_style": user.get("preferred_style", "Casual"),
            }
        })

    data = request.get_json(force=True, silent=True) or {}
    user_id = data.get("userId") or data.get("user_id")
    name = data.get("name")
    unknown_face = data.get("unknown_face", False)

    if not user_id:
        return jsonify({"error": "userId is required"}), 400

    from app.dashboard import state as st
    st._last_camera_seen = time.time()

    current_active = SettingsRepository.get("active_user", default="guest")
    just_triggered_style_check = False
    if current_active != user_id:
        _last_spoken_stylist_outfit.pop(user_id, None)
        _last_stylist_speak_time.pop(user_id, None)
        if user_id == "guest":
            _last_spoken_stylist_outfit.clear()
            _last_stylist_speak_time.clear()
            _session_style_check_pending.clear()
            _session_style_check_pending["guest"] = True
        else:
            now = time.time()
            if (now - _user_style_check_spoken.get(user_id, 0.0)) > 90.0:
                _session_style_check_pending[user_id] = True
                just_triggered_style_check = True
                logger.info(f"Marked direct style check pending for recognized user: {user_id}")
    elif user_id != "guest":
        now = time.time()
        if (now - _user_style_check_spoken.get(user_id, 0.0)) > 90.0:
            _session_style_check_pending[user_id] = True
    else:
        _session_style_check_pending["guest"] = True

    existing_user = UserRepository.get(user_id)
    display_name = name or (existing_user.get("name") if existing_user else None) or user_id.replace("_", " ").title()
    UserRepository.create_or_update(user_id, display_name)
    SettingsRepository.set("active_user", user_id)
    logger.info(f"Active user switched to: {display_name} ({user_id})")

    from app.dashboard.dashboard import _face_camera_service
    if _face_camera_service:
        _face_camera_service.current_user = user_id
        if user_id != "guest":
            _face_camera_service.last_face_time = time.time() + 45.0

    if current_active != user_id:
        from app.assistant.concierge import VoiceConciergeService
        import threading
        if user_id != "guest":
            greeting_prefix = VoiceConciergeService.get_time_greeting()
            concierge_msg = f"{greeting_prefix}, {display_name}. ReflectAI is ready."
            _voice_state.update(state="speaking", text=f"Active Profile: {display_name}", reply=concierge_msg)

            def _clear():
                time.sleep(5.0)
                if _voice_state.get("reply") == concierge_msg:
                    _voice_state.update(state="idle", text="", reply="")
            threading.Thread(target=_clear, daemon=True).start()
        else:
            _voice_state.update(state="idle", text="", reply="")

    greeted = _trigger_auto_greeting_if_eligible(user_id, trigger_source="face_recognition")
    return jsonify({
        "status": "ok",
        "active_user": user_id,
        "name": display_name,
        "greeted": greeted,
        "style_check_pending": just_triggered_style_check,
    })


@face_bp.route("/api/face/pending-enrollment", methods=["GET", "POST"])
def api_face_pending_enrollment():
    now = time.time()
    if request.method == "GET":
        is_valid = (
            _pending_face_enrollment.get("embedding") is not None
            and _pending_face_enrollment.get("status") in ("pending", "in_dialogue")
            and (now - _pending_face_enrollment.get("timestamp", 0)) < 60.0
        )
        if not is_valid and _pending_face_enrollment.get("status") == "pending":
            _pending_face_enrollment["status"] = "idle"
            _pending_face_enrollment["embedding"] = None
            _pending_face_enrollment["crop_bytes"] = None

        return jsonify({
            "has_pending": is_valid,
            "status": _pending_face_enrollment.get("status", "idle") if is_valid else "idle",
            "age_seconds": max(0.0, round(now - _pending_face_enrollment.get("timestamp", 0), 1)) if is_valid else 0.0,
        })

    privacy_mode = SettingsRepository.get("privacy_mode", default="false") == "true"
    if privacy_mode:
        return jsonify({"status": "ignored", "reason": "privacy_mode"}), 200

    if now < _pending_face_enrollment.get("cooldown_until", 0.0):
        return jsonify({"status": "cooldown", "remaining": round(_pending_face_enrollment["cooldown_until"] - now, 1)}), 200

    data = request.get_json(force=True, silent=True) or {}
    embedding = data.get("embedding")
    crop_bytes = None

    if not embedding and "embedding_json" in request.form:
        try:
            import json
            embedding = json.loads(request.form["embedding_json"])
        except Exception:
            pass

    if "face_crop" in request.files:
        crop_bytes = request.files["face_crop"].read()
    elif "face_crop_b64" in data:
        import base64
        try:
            crop_bytes = base64.b64decode(data["face_crop_b64"])
        except Exception:
            pass

    if not embedding:
        return jsonify({"status": "error", "error": "No embedding provided"}), 400

    _pending_face_enrollment["embedding"] = embedding
    _pending_face_enrollment["crop_bytes"] = crop_bytes
    _pending_face_enrollment["timestamp"] = now
    _pending_face_enrollment["status"] = "pending"
    _pending_face_enrollment["cooldown_until"] = now + 45.0

    logger.info("👤 Unknown face buffered for voice enrollment — initiating spoken name prompt.")

    greeting_prompt = "Hello! Welcome to ReflectAI. I don't believe we've met yet. What is your name?"
    _voice_state["state"] = "speaking"
    _voice_state["text"] = "Unknown Person Detected"
    _voice_state["reply"] = greeting_prompt

    def _after_prompt():
        _voice_state["state"] = "listening"
        _voice_state["reply"] = "Listening for your name..."
    VoiceConciergeService.play_on_mirror_async(greeting_prompt, on_finish=_after_prompt)

    return jsonify({
        "status": "ok",
        "enrollment_ready": True,
        "message": "Pending enrollment registered and voice dialogue initiated."
    })


@face_bp.route("/api/face/complete-enrollment", methods=["POST"])
def api_face_complete_enrollment():
    from app.dashboard.dashboard import _complete_enrollment_internal

    data = request.get_json(force=True, silent=True) or {}
    raw_name = data.get("name") or data.get("transcript") or ""
    if not raw_name:
        return jsonify({"status": "error", "error": "Name or transcript is required"}), 400

    enroll_info = _complete_enrollment_internal(raw_name)

    confirm_text = (
        f"Nice to meet you, {enroll_info['name']}! Your profile and face are all set up. "
        f"You can also scan your face on the mobile app anytime to add clothes to your wardrobe."
    )
    _voice_state["state"] = "speaking"
    _voice_state["text"] = f"Enrolled: {enroll_info['name']}"
    _voice_state["reply"] = confirm_text

    def _done():
        _voice_state["state"] = "idle"
        _voice_state["text"] = ""
        _voice_state["reply"] = ""
    VoiceConciergeService.play_on_mirror_async(confirm_text, user_id=enroll_info["user_id"], on_finish=_done)

    return jsonify({
        "status": "ok",
        "user_id": enroll_info["user_id"],
        "name": enroll_info["name"],
        "message": f"User {enroll_info['name']} successfully enrolled.",
    })


@face_bp.route("/api/auth/face-login", methods=["POST"])
def api_face_login():
    """Authenticates a user via face scan from their phone or mobile app."""
    if SettingsRepository.get("privacy_mode", default="false") == "true":
        return jsonify({"status": "ignored", "reason": "privacy_mode"}), 200

    import cv2
    import numpy as np

    image_file = request.files.get("photo") or request.files.get("image")
    if not image_file or not image_file.filename:
        return jsonify({"status": "no_face", "error": "No face image provided"}), 400

    img_bytes = image_file.read()
    img_bgr, faces = _preprocess_and_detect_faces(img_bytes)

    if img_bgr is None:
        return jsonify({"status": "no_face", "error": "Could not process image"}), 400

    if faces is None or len(faces) == 0:
        return jsonify({
            "status": "no_face",
            "message": "No face detected in photo. Please ensure good lighting, look directly into the camera, and try again."
        }), 200

    if not SFACE_MODEL.exists():
        return jsonify({
            "status": "error",
            "error": "Face recognition models not found on server"
        }), 500

    try:
        recognizer = cv2.FaceRecognizerSF.create(model=str(SFACE_MODEL), config="")
        face = faces[0]
        aligned = recognizer.alignCrop(img_bgr, face)
        feat = recognizer.feature(aligned)
        norm = np.linalg.norm(feat)
        if norm > 0:
            feat = feat / norm

        matched_user_id, match_score = _match_face_embedding(feat)

        if matched_user_id:
            user = UserRepository.get(matched_user_id) or {"name": matched_user_id.replace("_", " ").title()}
            SettingsRepository.set("active_user", matched_user_id)
            logger.info(f"Face ID login successful for: {matched_user_id} (score={match_score:.3f})")

            now = time.time()
            if (now - _user_style_check_spoken.get(matched_user_id, 0.0)) > 90.0:
                _session_style_check_pending[matched_user_id] = True
                logger.info(f"Marked direct style check pending for face login: {matched_user_id}")

            return jsonify({
                "status": "ok",
                "user": {
                    "id": matched_user_id,
                    "name": user["name"],
                    "preferred_style": user.get("preferred_style") or "Casual",
                    "avatar_url": f"/avatar/{matched_user_id}",
                },
                "score": float(match_score),
                "message": f"Welcome back, {user['name']}!"
            }), 200
        else:
            logger.info(f"Face login: face detected but not recognized as any registered profile (best match score={match_score:.3f})")
            return jsonify({
                "status": "not_registered",
                "message": "Face detected, but you are not registered in ReflectAI yet. Please register your profile first."
            }), 200

    except Exception as e:
        logger.error(f"Face login error: {e}")
        return jsonify({"status": "error", "error": f"Face recognition failed: {str(e)}"}), 500


@face_bp.route("/api/users")
def api_users_list():
    active_user_id = SettingsRepository.get("active_user", default="guest")
    all_users = UserRepository.list_all()
    user_list = []
    for u in all_users:
        uid = u["id"]
        has_face = (EMBEDDINGS_DIR / f"{uid}.npy").exists()
        has_avatar = (EMBEDDINGS_DIR / f"{uid}.jpg").exists()
        items = WardrobeRepository.list_for_user(uid)
        user_list.append({
            "id": uid,
            "name": u["name"],
            "preferred_style": u.get("preferred_style") or "Casual",
            "hair_preference": u.get("hair_preference") or "Natural",
            "temperature_unit": u.get("temperature_unit") or "C",
            "avatar_url": f"/avatar/{uid}",
            "has_face": has_face,
            "has_avatar": has_avatar,
            "wardrobe_count": len(items),
            "is_active": (uid == active_user_id),
        })
    return jsonify({"active_user": active_user_id, "users": user_list})


@face_bp.route("/api/user/register", methods=["POST"])
def api_user_register():
    name = request.form.get("name", "").strip()
    if not name:
        return jsonify({"error": "Name is required"}), 400

    preferred_style = request.form.get("preferred_style", "Casual").strip()
    hair_preference = request.form.get("hair_preference", "Natural").strip()
    switch_now = request.form.get("switch_now", "true").lower() in ("true", "1", "yes")

    user_id = re.sub(r'[^a-z0-9_]', '', name.lower().replace(" ", "_"))
    if not user_id:
        user_id = f"user_{uuid.uuid4().hex[:6]}"

    UserRepository.create_or_update(
        user_id=user_id,
        name=name,
        preferred_style=preferred_style,
        hair_preference=hair_preference,
    )

    photo_file = request.files.get("photo")
    photo_bytes = None
    if photo_file and photo_file.filename:
        photo_bytes = photo_file.read()
    elif "photo_b64" in request.form:
        import base64
        try:
            b64_str = request.form["photo_b64"]
            if "," in b64_str:
                b64_str = b64_str.split(",", 1)[1]
            photo_bytes = base64.b64decode(b64_str)
        except Exception:
            photo_bytes = None

    has_face = False
    detected_clothing = None
    advice_text = None

    if photo_bytes:
        has_face = _enroll_face(user_id, photo_bytes)
        if not has_face:
            return jsonify({
                "status": "error",
                "error": "No clear face detected in the scan. Please ensure your face is well-lit and looking directly at the camera."
            }), 400

        # Scan clothing right then and there from the registration photo
        try:
            from app.recommendations import MirrorStylist, ClothingClassifier
            from app.dashboard.state import (
                _live_stylist_state,
                _live_stylist_last_updated,
                _clothing_history,
                _session_style_check_pending,
                _user_style_check_spoken,
                _voice_state,
            )
            from collections import deque

            # Seed starter wardrobe first if user's closet is empty
            WardrobeRepository.seed_starter_wardrobe(user_id)

            assessment = MirrorStylist.assess_clothing(user_id=user_id, image_top_bytes=photo_bytes)
            detected_obj = assessment.get("detected") or {}
            det_name = detected_obj.get("name")
            det_cat = (detected_obj.get("category") or "top").lower()
            det_color = (detected_obj.get("color") or "Neutral").title()

            if det_name and det_name not in ("Clothing not detected", "Detection uncertain", "Clothing unclear"):
                detected_clothing = det_name
                advice_text = assessment.get("advice")

                # Save scanned garment photo into user's wardrobe folder
                garment_img_fn = None
                try:
                    user_dir = WARDROBE_IMAGE_DIR / user_id
                    user_dir.mkdir(parents=True, exist_ok=True)
                    garment_img_fn = f"scanned_{uuid.uuid4().hex[:8]}.jpg"
                    with open(str(user_dir / garment_img_fn), "wb") as f_g:
                        f_g.write(photo_bytes)
                except Exception as e_w:
                    logger.warning(f"Could not save scanned garment photo: {e_w}")

                WardrobeRepository.add_item(
                    user_id=user_id,
                    name=det_name,
                    category=det_cat if det_cat in ("top", "bottom", "outerwear", "footwear", "accessory") else "top",
                    color=det_color,
                    weather="any",
                    occasion="casual",
                    image_filename=garment_img_fn,
                )
                logger.info(f"Registered user's scanned garment added to wardrobe: {det_name}")

                # Update live stylist state in memory so mirror and app both show it immediately
                _live_stylist_state[user_id] = assessment
                _live_stylist_last_updated[user_id] = time.time()
                if user_id not in _clothing_history:
                    _clothing_history[user_id] = deque(maxlen=4)
                _clothing_history[user_id].append(detected_obj)
        except Exception as e_stylist:
            logger.warning(f"Clothing scan during registration failed: {e_stylist}")
    else:
        WardrobeRepository.seed_starter_wardrobe(user_id)

    profiles = _load_profiles_json()
    profiles[user_id] = {
        "id": user_id,
        "name": name.upper(),
        "greeting_name": name.upper(),
        "outfit": [detected_clothing or "Black T-Shirt", "Blue Jeans", "White Sneakers"],
        "hair": hair_preference,
        "calendar": [],
        "news": [
            "Tech updates & innovations",
            "Local weather outlook",
        ],
    }
    _save_profiles_json(profiles)

    # Immediately reload recognizer embeddings in active face service if running
    from app.dashboard.dashboard import _face_camera_service
    if _face_camera_service:
        try:
            from face_engine.face_service import load_registered_embeddings, load_profiles
            _face_camera_service.registered = load_registered_embeddings()
            _face_camera_service.profiles = load_profiles()
            logger.info(f"Dynamically updated FaceRecognitionService with new face for {user_id}")
        except Exception as e:
            logger.debug(f"Could not immediately update FaceRecognitionService: {e}")

    if switch_now:
        SettingsRepository.set("active_user", user_id)
        logger.info(f"Active user switched to newly registered user: {user_id}")

        if _face_camera_service:
            _face_camera_service.current_user = user_id
            _face_camera_service.last_face_time = time.time() + 45.0

        # Trigger voice concierge greeting on mirror speaker if clothing was detected
        if detected_clothing:
            try:
                from app.assistant import VoiceConciergeService
                from app.dashboard.state import _voice_state, _user_style_check_spoken, _session_style_check_pending

                garment = detected_clothing.strip()
                lower_g = garment.lower()
                if lower_g.endswith("s") and not lower_g.endswith("ss") and not lower_g.endswith("is"):
                    clothing_phrase = garment
                elif lower_g and lower_g[0] in "aeiou":
                    clothing_phrase = f"an {garment}"
                else:
                    clothing_phrase = f"a {garment}"

                advice_suffix = f" {advice_text}" if advice_text else ""
                spoken_script = f"Welcome to AAINA, {name}! I see you are wearing {clothing_phrase}.{advice_suffix}"

                def on_start(t):
                    _voice_state["state"] = "speaking"
                    _voice_state["text"] = "Live Stylist Advice"
                    _voice_state["reply"] = t

                def on_finish():
                    _voice_state["state"] = "idle"
                    _voice_state["text"] = ""
                    _voice_state["reply"] = ""

                VoiceConciergeService.play_on_mirror_async(
                    spoken_script,
                    user_id=user_id,
                    on_start=on_start,
                    on_finish=on_finish,
                )
                _session_style_check_pending[user_id] = False
                _user_style_check_spoken[user_id] = time.time()
            except Exception as e_v:
                logger.warning(f"Failed to play registered stylist speech: {e_v}")

    return jsonify({
        "status": "ok",
        "user_id": user_id,
        "name": name,
        "has_face": has_face,
        "active": switch_now,
        "detected_clothing": detected_clothing,
        "advice": advice_text,
        "message": f"User '{name}' registered! Scanned clothing: {detected_clothing or 'analyzed'}."
    })


@face_bp.route("/api/user/delete/<user_id>", methods=["POST", "DELETE"])
def api_user_delete(user_id):
    if user_id.lower() == "guest":
        return jsonify({"error": "Cannot delete default guest profile"}), 400

    UserRepository.delete(user_id)

    for ext in (".npy", ".jpg"):
        f = EMBEDDINGS_DIR / f"{user_id}{ext}"
        if f.exists():
            try:
                f.unlink()
            except Exception:
                pass

    user_wardrobe_dir = WARDROBE_IMAGE_DIR / user_id
    if user_wardrobe_dir.exists():
        try:
            shutil.rmtree(user_wardrobe_dir, ignore_errors=True)
        except Exception:
            pass

    profiles = _load_profiles_json()
    if user_id in profiles:
        del profiles[user_id]
        _save_profiles_json(profiles)

    from app.dashboard.dashboard import _face_camera_service
    if _face_camera_service:
        try:
            from face_engine.face_service import load_registered_embeddings, load_profiles
            _face_camera_service.registered = load_registered_embeddings()
            _face_camera_service.profiles = load_profiles()
        except Exception:
            pass

    current_active = SettingsRepository.get("active_user", default="guest")
    if current_active == user_id:
        SettingsRepository.set("active_user", "guest")

    return jsonify({"status": "ok", "message": f"User {user_id} deleted"})


@face_bp.route("/avatar/<user_id>")
def user_avatar(user_id):
    avatar_file = EMBEDDINGS_DIR / f"{user_id}.jpg"
    if avatar_file.exists():
        return send_from_directory(str(EMBEDDINGS_DIR), f"{user_id}.jpg", mimetype="image/jpeg")

    user = UserRepository.get(user_id)
    initial = (user["name"][0] if user and user.get("name") else user_id[0]).upper()
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="120" height="120" viewBox="0 0 120 120">
      <defs>
        <linearGradient id="g_{user_id}" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#e8b76d" />
          <stop offset="100%" stop-color="#b45309" />
        </linearGradient>
      </defs>
      <rect width="120" height="120" rx="60" fill="url(#g_{user_id})" />
      <text x="50%" y="54%" font-family="system-ui, -apple-system, sans-serif" font-size="52" font-weight="600" fill="#0a0a0a" text-anchor="middle" dominant-baseline="middle">{initial}</text>
    </svg>"""
    return Response(svg, mimetype="image/svg+xml")
