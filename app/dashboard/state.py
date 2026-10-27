"""
app/dashboard/state.py — Shared state, constants, and utilities for ReflectAI dashboard.
"""

import io
import json
import logging
import os
import re
import socket
import threading
import time
import email.utils
import urllib.request
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, Optional, Tuple

from flask import request

from app.assistant import VoiceConciergeService
from app.config.settings import settings
from app.database.repositories import SettingsRepository, UserRepository

logger = logging.getLogger("reflectai.dashboard.state")

# Network time synchronization state (compensates for Pi RTC absence and blocked NTP)
_network_time_offset: float = 0.0
_network_time_last_sync: float = 0.0

def sync_network_time():
    global _network_time_offset, _network_time_last_sync
    # Use 204 endpoints (zero body bytes) where GET is permitted (HEAD is forbidden by Google CDN)
    candidates = [
        "http://connectivitycheck.gstatic.com/generate_204",
        "http://clients3.google.com/generate_204",
        "http://www.google.com"
    ]
    for url in candidates:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ReflectAI/1.0"})
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                date_str = resp.headers.get("Date")
                if date_str:
                    dt = email.utils.parsedate_to_datetime(date_str)
                    real_epoch = dt.timestamp()
                    _network_time_offset = real_epoch - time.time()
                    _network_time_last_sync = time.time()
                    logger.info(f"Network time synchronized via {url}. Offset: {_network_time_offset:+.1f}s")
                    return
        except Exception as e:
            logger.debug(f"Time sync attempt failed for {url}: {e}")

def get_real_timestamp() -> float:
    global _network_time_offset, _network_time_last_sync
    if time.time() - _network_time_last_sync > 180:
        sync_network_time()
    return time.time() + _network_time_offset

def get_real_datetime() -> datetime:
    epoch = get_real_timestamp()
    ist = timezone(timedelta(hours=5, minutes=30))
    return datetime.fromtimestamp(epoch, tz=ist)

# Paths and model locations
WARDROBE_IMAGE_DIR = settings.DATA_DIR / "wardrobe"
WARDROBE_CATALOG_DIR = settings.DATA_DIR / "wardrobe" / "catalog"
EMBEDDINGS_DIR = settings.DATA_DIR / "embeddings"
PROFILES_FILE = settings.DATA_DIR / "profiles.json"
FACE_MODELS_DIR = settings.PROJECT_ROOT / "face_engine" / "models"
YUNET_MODEL = FACE_MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = FACE_MODELS_DIR / "face_recognition_sface_2021dec.onnx"

# Stylist and grooming state
_live_stylist_state: Dict[str, Any] = {}
_live_stylist_last_updated: Dict[str, float] = {}
_clothing_history: Dict[str, Any] = {}
_live_grooming_state: Dict[str, Any] = {}
_last_stylist_speak_time: Dict[str, float] = {}
_last_spoken_stylist_outfit: Dict[str, str] = {}
_user_style_check_spoken: Dict[str, float] = {}
_session_style_check_pending: Dict[str, bool] = {}

# ESP32 and sensor telemetry state
_esp32_state: Dict[str, Any] = {
    "device": "esp32",
    "status": "offline",
    "temperature": None,
    "humidity": None,
    "light": None,
    "motion": False,
    "last_seen": None,
}
_last_esp32_user: Optional[str] = None
_last_esp32_privacy: Optional[bool] = None
_last_camera_seen: Optional[float] = None
_last_motion_time: Optional[float] = None

# QR registration state
_qr_register_state: Dict[str, float] = {
    "show_until": 0.0,
    "cooldown_until": 0.0,
}
QR_DISPLAY_DURATION = 60
QR_COOLDOWN = 30

# Pending face enrollment state
_pending_face_enrollment: Dict[str, Any] = {
    "embedding": None,
    "crop_bytes": None,
    "timestamp": 0.0,
    "status": "idle",
    "cooldown_until": 0.0,
}

# Voice and gesture state
_voice_state: Dict[str, str] = {
    "state": "idle",
    "text": "",
    "reply": "",
}
_voice_history_lock = threading.Lock()
_last_voice_exchange: Optional[Dict[str, Any]] = None
_last_assistant_reply: str = ""
_gesture_state: Dict[str, Any] = {"action": None, "sequence": 0}

_last_user_greet_time: Dict[str, float] = {}
GREETING_COOLDOWN_SECONDS = 90


def _load_profiles_json() -> Dict[str, Any]:
    prof_file = settings.DATA_DIR / "profiles.json"
    if prof_file.exists():
        try:
            with open(prof_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_profiles_json(profiles: Dict[str, Any]) -> None:
    prof_file = settings.DATA_DIR / "profiles.json"
    prof_file.parent.mkdir(parents=True, exist_ok=True)
    with open(prof_file, "w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2)


def _mobile_registration_url() -> str:
    """Build a URL a phone on the same Wi-Fi can reach, not its own localhost."""
    port = request.environ.get("SERVER_PORT", "5000")
    host = request.host.split(":", 1)[0]
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route_socket:
            route_socket.connect(("8.8.8.8", 80))
            lan_host = route_socket.getsockname()[0]
        if lan_host and not lan_host.startswith("127."):
            host = lan_host
    except OSError:
        pass
    return f"http://{host}:{port}/app"


def _voice_history_path():
    return settings.LOGS_DIR / "voice_history.jsonl"


def _read_voice_history():
    path = _voice_history_path()
    if not path.exists():
        return []
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError):
        logger.exception("Could not read voice history")
        return []


def _write_voice_history(records):
    path = _voice_history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _record_voice_exchange(query, reply, source, user_id):
    global _last_voice_exchange, _last_assistant_reply
    record = {
        "query": query,
        "reply": reply,
        "source": source,
        "user_id": user_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    _last_voice_exchange = record
    _last_assistant_reply = reply

    # Sync with SQLite database
    try:
        from app.database.repositories import VoiceLogRepository
        VoiceLogRepository.add(
            user_id=user_id or "guest",
            query=query,
            reply=reply,
            intent=source or "voice_command",
        )
    except Exception as e:
        logger.warning(f"Failed to sync voice log to database: {e}")

    if SettingsRepository.get("voice_history_enabled", default="true") != "true":
        return
    with _voice_history_lock:
        records = _read_voice_history()
        records.append(record)
        _write_voice_history(records[-100:])


def _flag_latest_voice_exchange():
    global _last_voice_exchange
    try:
        from app.database.repositories import VoiceLogRepository
        VoiceLogRepository.flag_latest()
    except Exception:
        pass

    with _voice_history_lock:
        records = _read_voice_history()
        for record in reversed(records):
            if record.get("source") != "voice_feedback":
                record["feedback"] = "reported_wrong"
                _last_voice_exchange = record
                _write_voice_history(records)
                return True
        if _last_voice_exchange:
            _last_voice_exchange["feedback"] = "reported_wrong"
            return True
    return False


def _get_fresh_stylist_state(user_id: str, max_age_seconds: float = 90.0):
    state = _live_stylist_state.get(user_id)
    updated_at = _live_stylist_last_updated.get(user_id, 0.0)
    if state is None or time.time() - updated_at > max_age_seconds:
        return None
    return state


def _trigger_auto_greeting_if_eligible(user_id: str, trigger_source: str = "camera") -> bool:
    # Direct style check handles one-time recognition speech; separate generic greeting is suppressed
    return False


def _preprocess_and_detect_faces(img_bytes: bytes):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    if not YUNET_MODEL.exists():
        return None, None

    try:
        pil_img = Image.open(io.BytesIO(img_bytes))
        try:
            pil_img = ImageOps.exif_transpose(pil_img)
        except Exception:
            pass
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        w_orig, h_orig = pil_img.size

        for max_d in [640, 480, 800]:
            scale = max_d / float(max(w_orig, h_orig)) if max(w_orig, h_orig) > max_d else 1.0
            resized = pil_img.resize((int(w_orig * scale), int(h_orig * scale)), Image.Resampling.BILINEAR) if scale < 1.0 else pil_img
            base_bgr = cv2.cvtColor(np.array(resized), cv2.COLOR_RGB2BGR)

            rotations = [
                ("orig", base_bgr),
                ("90_cw", cv2.rotate(base_bgr, cv2.ROTATE_90_CLOCKWISE)),
                ("90_ccw", cv2.rotate(base_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)),
                ("180", cv2.rotate(base_bgr, cv2.ROTATE_180)),
            ]

            best_upright = None
            best_upright_score = -1.0
            best_any = None
            best_any_score = -1.0

            for rot_label, candidate in rotations:
                ch, cw = candidate.shape[:2]
                det = cv2.FaceDetectorYN.create(
                    model=str(YUNET_MODEL),
                    config="",
                    input_size=(cw, ch),
                    score_threshold=0.20,
                    nms_threshold=0.3,
                    top_k=5000,
                )
                _, faces = det.detect(candidate)
                if faces is not None and len(faces) > 0:
                    faces_sorted = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
                    top_face = faces_sorted[0]
                    score = float(top_face[14])
                    eyes_y = (top_face[5] + top_face[7]) / 2.0
                    mouth_y = (top_face[11] + top_face[13]) / 2.0
                    if mouth_y > eyes_y and score > best_upright_score:
                        best_upright_score = score
                        best_upright = (candidate, faces_sorted, rot_label, score)
                    if score > best_any_score:
                        best_any_score = score
                        best_any = (candidate, faces_sorted, rot_label, score)

            if best_upright is not None:
                cand, f_list, rot, sc = best_upright
                logger.info(f"YuNet face detected: {len(f_list)} faces (top score={sc:.3f}, rot={rot}, scale={max_d})")
                return cand, f_list

        if best_any is not None:
            cand, f_list, rot, sc = best_any
            logger.info(f"YuNet face detected (fallback): {len(f_list)} faces (top score={sc:.3f}, rot={rot})")
            return cand, f_list

        logger.warning("YuNet face detection: no face found across any scale or rotation")
        return base_bgr, None
    except Exception as e:
        logger.error(f"Error in _preprocess_and_detect_faces: {e}")
        return None, None


def _enroll_face(user_id: str, img_bytes: bytes) -> bool:
    import cv2
    import numpy as np

    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    img_bgr, faces = _preprocess_and_detect_faces(img_bytes)

    if img_bgr is None:
        return False

    if not SFACE_MODEL.exists() or faces is None or len(faces) == 0:
        cv2.imwrite(str(EMBEDDINGS_DIR / f"{user_id}.jpg"), img_bgr)
        return False

    try:
        recognizer = cv2.FaceRecognizerSF.create(model=str(SFACE_MODEL), config="")
        face = faces[0]
        aligned = recognizer.alignCrop(img_bgr, face)
        feat = recognizer.feature(aligned)
        norm = np.linalg.norm(feat)
        if norm > 0:
            feat = feat / norm
        np.save(str(EMBEDDINGS_DIR / f"{user_id}.npy"), feat)
        cv2.imwrite(str(EMBEDDINGS_DIR / f"{user_id}.jpg"), aligned)
        return True
    except Exception as e:
        logger.error(f"Error enrolling face for {user_id}: {e}")
        try:
            cv2.imwrite(str(EMBEDDINGS_DIR / f"{user_id}.jpg"), img_bgr)
        except Exception:
            pass
        return False


def _match_face_embedding(feat) -> Tuple[Optional[str], float]:
    import cv2
    import numpy as np

    if not EMBEDDINGS_DIR.exists():
        return None, 0.0

    recognizer = None
    if SFACE_MODEL.exists():
        try:
            recognizer = cv2.FaceRecognizerSF.create(model=str(SFACE_MODEL), config="")
        except Exception:
            recognizer = None

    matches = []
    COSINE_THRESHOLD = 0.50

    for fname in os.listdir(EMBEDDINGS_DIR):
        if fname.endswith(".npy"):
            uid = fname[:-4]
            try:
                ref_emb = np.load(str(EMBEDDINGS_DIR / fname))
                if recognizer is not None:
                    score = float(recognizer.match(feat, ref_emb, cv2.FaceRecognizerSF_FR_COSINE))
                else:
                    norm_q = np.linalg.norm(feat)
                    norm_r = np.linalg.norm(ref_emb)
                    if norm_q > 0 and norm_r > 0:
                        score = float(np.dot(feat.flatten(), ref_emb.flatten()) / (norm_q * norm_r))
                    else:
                        score = 0.0

                if score >= COSINE_THRESHOLD:
                    matches.append((uid, score))
            except Exception as e:
                logger.warning(f"Error matching embedding {fname}: {e}")

    if not matches:
        return None, 0.0

    matches.sort(key=lambda x: x[1], reverse=True)
    best_id, best_score = matches[0]
    if len(matches) > 1 and (best_score - matches[1][1]) < 0.03:
        return None, best_score

    return best_id, best_score
