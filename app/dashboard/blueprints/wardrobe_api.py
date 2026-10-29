"""
app/dashboard/blueprints/wardrobe_api.py — Wardrobe management, outfit recommendations & mirror stylist blueprint.
"""

from collections import deque
from datetime import date
import logging
import os
import time
import uuid
from flask import Blueprint, jsonify, request, send_from_directory

from app.assistant import VoiceConciergeService
from app.database.repositories import (
    SettingsRepository,
    UserRepository,
    WardrobeRepository,
    OutfitLogRepository,
    StyleMemoryRepository,
)
from app.recommendations import ClothingClassifier, OutfitEngine, MirrorStylist, GroomingClassifier
from app.dashboard.state import (
    _live_stylist_state,
    _live_stylist_last_updated,
    _clothing_history,
    _live_grooming_state,
    _last_stylist_speak_time,
    _last_spoken_stylist_outfit,
    _user_style_check_spoken,
    _session_style_check_pending,
    _voice_state,
    _get_fresh_stylist_state,
    WARDROBE_IMAGE_DIR,
    WARDROBE_CATALOG_DIR,
)
from app.config.settings import settings

logger = logging.getLogger("reflectai.dashboard.wardrobe")

wardrobe_bp = Blueprint("wardrobe_api", __name__)


def _owned_active_wardrobe_items(user_id, item_ids):
    if not isinstance(item_ids, list) or not item_ids or len(item_ids) > 12:
        return None
    items = []
    for item_id in item_ids:
        try:
            item = WardrobeRepository.get_item(int(item_id))
        except (TypeError, ValueError):
            return None
        if not item or item.get("user_id") != user_id or not item.get("active"):
            return None
        items.append(item)
    return items


@wardrobe_bp.route("/api/wardrobe")
def api_wardrobe_list():
    user_id = request.args.get("user_id") or SettingsRepository.get("active_user", default="guest")
    items = WardrobeRepository.list_for_user(user_id)
    from app.recommendations.outfit_engine import get_garment_image_filename
    for it in items:
        fn = it.get("image_filename")
        if not fn:
            fn = get_garment_image_filename(it.get("name"), it.get("category"), it.get("color"))
            it["image_filename"] = fn
        it["image_url"] = f"/wardrobe-images/{it['user_id']}/{fn}"
    return jsonify({"user_id": user_id, "items": items})


@wardrobe_bp.route("/api/wardrobe/seed", methods=["POST"])
def api_wardrobe_seed():
    data = request.get_json(force=True, silent=True) or {}
    user_id = data.get("user_id") or SettingsRepository.get("active_user", default="guest")
    count = WardrobeRepository.seed_starter_wardrobe(user_id)
    return jsonify({"status": "ok", "user_id": user_id, "seeded_count": count})


@wardrobe_bp.route("/api/wardrobe/classify", methods=["POST"])
def api_wardrobe_classify():
    image_file = request.files.get("image")
    if not image_file or not image_file.filename:
        return jsonify({"error": "No image provided"}), 400

    img_bytes = image_file.read()
    prediction = ClothingClassifier.classify(img_bytes)
    if not prediction:
        return jsonify({"error": "Could not classify image"}), 500

    return jsonify({"status": "ok", "prediction": prediction})


@wardrobe_bp.route("/api/wardrobe", methods=["POST"])
def api_wardrobe_add():
    user_id = request.form.get("user_id") or SettingsRepository.get("active_user", default="guest")
    name = request.form.get("name", "").strip()
    category = request.form.get("category", "").strip().lower()
    color = request.form.get("color", "").strip() or None
    weather_tag = request.form.get("weather", "any").strip().lower()
    occasion = request.form.get("occasion", "casual").strip().lower()

    image_filename = None
    image_file = request.files.get("image")
    if image_file and image_file.filename:
        img_bytes = image_file.read()

        if not category or not color or not name:
            pred = ClothingClassifier.classify(img_bytes)
            if pred:
                category = category or pred.get("category", "top")
                color = color or pred.get("color")
                if not name:
                    name = pred.get("suggested_name", "Clothing Item")

        user_dir = WARDROBE_IMAGE_DIR / user_id
        user_dir.mkdir(parents=True, exist_ok=True)
        ext = os.path.splitext(image_file.filename)[1] or ".jpg"
        image_filename = f"{uuid.uuid4().hex[:12]}{ext}"
        with open(str(user_dir / image_filename), "wb") as f:
            f.write(img_bytes)

    if not name:
        return jsonify({"error": "name is required"}), 400
    if not category:
        category = "top"
    if category not in ("top", "bottom", "footwear", "outerwear", "accessory"):
        return jsonify({"error": "Invalid category"}), 400

    item_id = WardrobeRepository.add_item(
        user_id=user_id,
        name=name,
        category=category,
        color=color,
        weather=weather_tag,
        occasion=occasion,
        image_filename=image_filename,
    )
    logger.info(f"Added wardrobe item '{name}' (id={item_id}) for user {user_id}")
    return jsonify({"status": "ok", "item_id": item_id})


@wardrobe_bp.route("/api/wardrobe/<int:item_id>", methods=["DELETE"])
def api_wardrobe_delete(item_id):
    item = WardrobeRepository.get_item(item_id)
    if not item:
        return jsonify({"error": "Item not found"}), 404
    WardrobeRepository.delete_item(item_id)
    if item.get("image_filename"):
        img_path = WARDROBE_IMAGE_DIR / item["user_id"] / item["image_filename"]
        if img_path.exists():
            img_path.unlink()
    return jsonify({"status": "ok"})


@wardrobe_bp.route("/api/outfit")
def api_outfit():
    user_id = request.args.get("user_id") or SettingsRepository.get("active_user", default="guest")
    result = OutfitEngine.recommend(user_id)
    return jsonify(result)


@wardrobe_bp.route("/api/outfit/worn", methods=["POST"])
def api_outfit_worn():
    data = request.get_json(force=True, silent=True) or {}
    user_id = data.get("user_id") or SettingsRepository.get("active_user", default="guest")
    items = _owned_active_wardrobe_items(user_id, data.get("item_ids"))
    if items is None:
        return jsonify({"status": "error", "message": "Choose clothes from this user's active wardrobe."}), 400

    item_ids = [item["id"] for item in items]
    outfit_fields = {
        "top_id": None,
        "bottom_id": None,
        "footwear_id": None,
        "outerwear_id": None,
    }
    for item in items:
        category = (item.get("category") or "").lower()
        field = f"{category}_id" if category in {"top", "bottom", "footwear", "outerwear"} else None
        if field:
            outfit_fields[field] = item["id"]

    StyleMemoryRepository.record(user_id, "worn", item_ids)
    OutfitLogRepository.log_outfit(user_id, date.today().isoformat(), **outfit_fields)
    for item_id in item_ids:
        WardrobeRepository.mark_worn(item_id, date.today().isoformat())
    return jsonify({"status": "ok", "message": "Saved as an outfit you actually wore."})


@wardrobe_bp.route("/api/outfit/feedback", methods=["POST"])
def api_outfit_feedback():
    data = request.get_json(force=True, silent=True) or {}
    user_id = data.get("user_id") or SettingsRepository.get("active_user", default="guest")
    event_type = data.get("feedback")
    if event_type not in {"liked", "disliked"}:
        return jsonify({"status": "error", "message": "Feedback must be liked or disliked."}), 400
    items = _owned_active_wardrobe_items(user_id, data.get("item_ids"))
    if items is None:
        return jsonify({"status": "error", "message": "Choose clothes from this user's active wardrobe."}), 400
    StyleMemoryRepository.record(user_id, event_type, [item["id"] for item in items])
    return jsonify({"status": "ok", "style": StyleMemoryRepository.get_evolution(user_id)})


@wardrobe_bp.route("/api/style/evolution")
def api_style_evolution():
    user_id = request.args.get("user_id") or SettingsRepository.get("active_user", default="guest")
    return jsonify(StyleMemoryRepository.get_evolution(user_id))


@wardrobe_bp.route("/api/mirror/clothing/live", methods=["POST"])
def api_mirror_clothing_live():
    """Called by face_service when a user is recognized. Receives torso crop JPEG and runs MirrorStylist."""
    if SettingsRepository.get("privacy_mode", default="false") == "true":
        return jsonify({"status": "ignored", "reason": "privacy_mode"}), 200

    user_id = request.form.get("userId") or request.args.get("userId") or SettingsRepository.get("active_user", default="guest")

    if request.form.get("is_new_presence") == "1":
        _session_style_check_pending[user_id] = True

    image_file = request.files.get("image") or request.files.get("image_top")
    img_top_bytes = image_file.read() if image_file else None
    if img_top_bytes:
        try:
            with open("/tmp/torso_debug.jpg", "wb") as f_deb:
                f_deb.write(img_top_bytes)
        except Exception:
            pass

    image_bottom_file = request.files.get("image_bottom")
    img_bottom_bytes = image_bottom_file.read() if image_bottom_file else None

    image_head_file = request.files.get("image_head")
    if image_head_file:
        try:
            head_bytes = image_head_file.read()
            grooming_res = GroomingClassifier.analyze(head_bytes)
            if grooming_res:
                _live_grooming_state[user_id] = grooming_res
        except Exception as e:
            logger.warning(f"Grooming analysis failed: {e}")

    assessment = MirrorStylist.assess_clothing(
        user_id=user_id,
        image_top_bytes=img_top_bytes,
        image_bottom_bytes=img_bottom_bytes,
    )

    if user_id not in _clothing_history:
        _clothing_history[user_id] = deque(maxlen=4)

    detected_obj = assessment.get("detected", {})
    top_dict = detected_obj.get("top") or {}
    det_conf = float(detected_obj.get("confidence") or top_dict.get("confidence", 0.0))
    detected_obj["confidence"] = det_conf
    det_name = detected_obj.get("name", "")

    if det_conf >= 0.40 and det_name and det_name not in ("Clothing not detected", "Detection uncertain", "Clothing unclear"):
        _clothing_history[user_id].append(detected_obj)
        assessment["detected"] = detected_obj
    else:
        recent = _live_stylist_state.get(user_id, {}).get("detected")
        if recent and recent.get("confidence", 0.0) >= 0.40 and recent.get("name") not in ("Clothing unclear", "Detection uncertain", "Clothing not detected"):
            assessment["detected"] = recent

    _live_stylist_state[user_id] = assessment
    _live_stylist_last_updated[user_id] = time.time()
    logger.info(f"Live clothing assessment for {user_id}: {assessment.get('detected', {}).get('name')} (conf={det_conf:.2f})")

    now = time.time()
    detected_name = assessment.get("detected", {}).get("name", "outfit")
    privacy_mode = SettingsRepository.get("privacy_mode", default="false") == "true"
    auto_speak = SettingsRepository.get("auto_stylist_speak", default="true") == "true"
    is_new = request.form.get("is_new_presence") == "1"
    is_pending = _session_style_check_pending.get(user_id, False) or (user_id not in _user_style_check_spoken)
    time_since_last = now - _user_style_check_spoken.get(user_id, 0.0)

    cooldown = 8.0 if is_new else (35.0 if user_id == "guest" else 90.0)
    is_actively_speaking = _voice_state.get("state") == "speaking" and not _voice_state.get("text", "").startswith("Active Profile")
    if (
        not privacy_mode
        and auto_speak
        and is_pending
        and time_since_last >= cooldown
        and detected_name not in {"Clothing unclear", "Clothing not detected", "Detection uncertain"}
        and not is_actively_speaking
    ):
        _session_style_check_pending[user_id] = False
        _user_style_check_spoken[user_id] = now
        _last_spoken_stylist_outfit[user_id] = detected_name
        _last_stylist_speak_time[user_id] = now
        user_obj = UserRepository.get(user_id) or {}

        garment = detected_name.strip()
        lower_g = garment.lower()
        if lower_g.endswith("s") and not lower_g.endswith("ss") and not lower_g.endswith("is"):
            clothing_phrase = garment
        elif lower_g and lower_g[0] in "aeiou":
            clothing_phrase = f"an {garment}"
        else:
            clothing_phrase = f"a {garment}"

        advice_text = assessment.get("advice") or ""
        advice_suffix = f" {advice_text}" if advice_text else ""

        if user_id == "guest":
            spoken_script = f"Welcome to AAINA! I see you are wearing {clothing_phrase}.{advice_suffix}"
        else:
            user_display = user_obj.get("name", user_id.replace("_", " ").title())
            spoken_script = f"Welcome to AAINA, {user_display}! I see you are wearing {clothing_phrase}.{advice_suffix}"

        logger.info(f"📢 Speaking one-time direct style check for {user_id}: {spoken_script}")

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

    return jsonify({
        "status": "ok",
        "assessment": assessment,
        "grooming": _live_grooming_state.get(user_id),
    })


@wardrobe_bp.route("/api/mirror/clothing/status")
def api_mirror_clothing_status():
    user_id = request.args.get("user_id") or SettingsRepository.get("active_user", default="guest")
    state = _get_fresh_stylist_state(user_id)
    if not state:
        state = MirrorStylist.assess_clothing(user_id=user_id)
    return jsonify(state)


@wardrobe_bp.route("/api/mirror/grooming/live", methods=["POST"])
def api_mirror_grooming_live():
    if SettingsRepository.get("privacy_mode", default="false") == "true":
        return jsonify({"status": "ignored", "reason": "privacy_mode"}), 200

    user_id = request.form.get("userId") or request.args.get("userId") or SettingsRepository.get("active_user", default="guest")
    image_file = request.files.get("image") or request.files.get("image_head")
    if not image_file:
        return jsonify({"error": "No head crop image provided"}), 400

    img_bytes = image_file.read()
    analysis = GroomingClassifier.analyze(img_bytes)
    if not analysis:
        return jsonify({"error": "Analysis failed"}), 500

    _live_grooming_state[user_id] = analysis
    return jsonify({"status": "ok", "grooming": analysis})


@wardrobe_bp.route("/api/mirror/grooming/status")
def api_mirror_grooming_status():
    user_id = request.args.get("user_id") or SettingsRepository.get("active_user", default="guest")
    state = _live_grooming_state.get(user_id)
    return jsonify(state or {"status": "idle"})


def _resolve_garment_file(user_id: str, filename: str):
    """Resolve a garment image file from user storage, catalog, or assets."""
    # 1. User specific storage
    user_file = WARDROBE_IMAGE_DIR / user_id / filename
    if user_file.exists():
        return str(WARDROBE_IMAGE_DIR / user_id), filename
        
    # 2. General catalog directory
    catalog_file = WARDROBE_CATALOG_DIR / filename
    if catalog_file.exists():
        return str(WARDROBE_CATALOG_DIR), filename

    # 3. Assets garments directory
    asset_dir = settings.PROJECT_ROOT / "app" / "dashboard" / "assets" / "garments"
    if (asset_dir / filename).exists():
        return str(asset_dir), filename

    # 4. Check if replacing extension with .svg works
    base_name = os.path.splitext(filename)[0]
    svg_candidate = f"{base_name}.svg"
    if (WARDROBE_CATALOG_DIR / svg_candidate).exists():
        return str(WARDROBE_CATALOG_DIR), svg_candidate
    if (asset_dir / svg_candidate).exists():
        return str(asset_dir), svg_candidate

    # 5. Fallback placeholder
    if (WARDROBE_CATALOG_DIR / "garment_placeholder.svg").exists():
        return str(WARDROBE_CATALOG_DIR), "garment_placeholder.svg"
    if (asset_dir / "garment_placeholder.svg").exists():
        return str(asset_dir), "garment_placeholder.svg"
    return str(WARDROBE_IMAGE_DIR / user_id), filename


@wardrobe_bp.route("/wardrobe-images/<user_id>/<filename>")
def wardrobe_image(user_id, filename):
    folder, file_to_serve = _resolve_garment_file(user_id, filename)
    return send_from_directory(folder, file_to_serve)


@wardrobe_bp.route("/wardrobe-images/catalog/<filename>")
def wardrobe_catalog_image(filename):
    folder, file_to_serve = _resolve_garment_file("catalog", filename)
    return send_from_directory(folder, file_to_serve)


@wardrobe_bp.route("/wardrobe-images/placeholder")
@wardrobe_bp.route("/static/img/garment_placeholder.png")
def wardrobe_placeholder_image():
    category = request.args.get("category", "")
    name = request.args.get("name", "")
    color = request.args.get("color", "")
    from app.recommendations.outfit_engine import get_garment_image_filename
    fn = get_garment_image_filename(name, category, color)
    folder, file_to_serve = _resolve_garment_file("catalog", fn)
    return send_from_directory(folder, file_to_serve, mimetype="image/svg+xml" if file_to_serve.endswith(".svg") else None)
