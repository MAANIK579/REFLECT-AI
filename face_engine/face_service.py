"""
face_engine/face_service.py — Automatic Face Recognition Service for ReflectAI.

Features:
  - Wake-on-Motion: Enters low-power standby (~0% CPU) when room is idle.
  - Automatically wakes up and starts scanning when ESP32 PIR motion sensor trips.
  - Detects faces with YuNet and recognizes registered profiles with SFace.
  - Automatically switches dashboard profile and loads personal data (calendar, reminders, styling).
  - Triggers personalized morning briefings and outfit recommendations.
  - Gracefully reverts to Guest mode when no face is present.
  - Supports both embedded dashboard operation and standalone CLI execution.
"""

import json
import logging
import os
import sys
import threading
import time
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np
import requests

logger = logging.getLogger("reflectai.face_service")

# ── Paths ──────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")
DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "data")  # -> ReflectAI/data
EMBEDDINGS_DIR = os.path.join(DATA_DIR, "embeddings")
PROFILES_FILE = os.path.join(DATA_DIR, "profiles.json")

YUNET_MODEL = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_MODEL = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")

FALLBACK_USER_ID = "guest"
DEFAULT_COSINE_THRESHOLD = 0.363


def load_registered_embeddings(embeddings_dir: str = EMBEDDINGS_DIR) -> Dict[str, np.ndarray]:
    """Load all registered face embeddings from data/embeddings/*.npy"""
    embeddings = {}
    if not os.path.isdir(embeddings_dir):
        return embeddings

    for filename in os.listdir(embeddings_dir):
        if filename.endswith(".npy"):
            user_id = filename[:-4]
            path = os.path.join(embeddings_dir, filename)
            try:
                emb = np.load(path)
                embeddings[user_id] = emb
            except Exception as e:
                logger.warning(f"Failed to load embedding {filename}: {e}")

    return embeddings


def load_profiles(profiles_file: str = PROFILES_FILE) -> Dict[str, dict]:
    """Load user profiles from profiles.json"""
    if os.path.exists(profiles_file):
        try:
            with open(profiles_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def extract_body_crops(frame: np.ndarray, face_box: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract upper-body (topwear), lower-body (bottomwear), and head (grooming) regions."""
    try:
        frame_h, frame_w = frame.shape[:2]
        x, y, w_box, h_box = map(int, face_box[:4])

        # 1. Topwear (chest and torso down towards waist)
        # Width focused on chest & shoulders (2.0x face width)
        torso_y1 = max(0, min(frame_h - 20, y + int(h_box * 0.85)))
        torso_y2 = max(torso_y1 + 30, min(frame_h, y + int(h_box * 3.2)))
        torso_cx = x + w_box / 2
        torso_half_w = (w_box * 2.0) / 2
        torso_x1 = max(0, min(frame_w, int(torso_cx - torso_half_w)))
        torso_x2 = max(0, min(frame_w, int(torso_cx + torso_half_w)))

        torso_crop = None
        if (torso_y2 - torso_y1) >= 30 and (torso_x2 - torso_x1) >= 30:
            torso_crop = frame[torso_y1:torso_y2, torso_x1:torso_x2]

        # 2. Bottomwear (waist down towards legs/thighs)
        # Only extract if lower body is genuinely visible inside the frame (at least 60px height)
        legs_y1 = y + int(h_box * 3.2)
        legs_y2 = min(frame_h, y + int(h_box * 7.5))
        legs_cx = x + w_box / 2
        legs_half_w = (w_box * 2.2) / 2
        legs_x1 = max(0, min(frame_w, int(legs_cx - legs_half_w)))
        legs_x2 = max(0, min(frame_w, int(legs_cx + legs_half_w)))

        legs_crop = None
        if legs_y1 < frame_h - 60 and (legs_y2 - legs_y1) >= 60 and (legs_x2 - legs_x1) >= 40:
            legs_crop = frame[legs_y1:legs_y2, legs_x1:legs_x2]

        # 3. Head & Face (for Grooming Classifier: hair, beard, skin)
        head_y1 = max(0, min(frame_h, y - int(h_box * 0.45)))
        head_y2 = max(0, min(frame_h, y + int(h_box * 1.35)))
        head_cx = x + w_box / 2
        head_half_w = (w_box * 1.5) / 2
        head_x1 = max(0, min(frame_w, int(head_cx - head_half_w)))
        head_x2 = max(0, min(frame_w, int(head_cx + head_half_w)))

        head_crop = None
        if head_y2 > head_y1 + 40 and head_x2 > head_x1 + 40:
            head_crop = frame[head_y1:head_y2, head_x1:head_x2]

        return torso_crop, legs_crop, head_crop
    except Exception:
        pass
    return None, None, None


def match_face(
    query_embedding: np.ndarray,
    registered_embeddings: Dict[str, np.ndarray],
    recognizer: cv2.FaceRecognizerSF,
    threshold: float = DEFAULT_COSINE_THRESHOLD,
    margin: float = 0.025,
) -> Tuple[Optional[str], float]:
    """
    Compare query embedding against all registered embeddings.
    Requires the best match score to exceed the threshold AND lead any second-best match
    by a confidence margin, preventing borderline false switches between users.
    Returns (best_user_id, best_score) or (None, 0.0) if no unambiguous match.
    """
    matches = []
    for user_id, ref_emb in registered_embeddings.items():
        score = float(recognizer.match(query_embedding, ref_emb, cv2.FaceRecognizerSF_FR_COSINE))
        if score >= threshold:
            matches.append((user_id, score))

    if not matches:
        return None, 0.0

    matches.sort(key=lambda x: x[1], reverse=True)
    best_id, best_score = matches[0]

    # If another registered face is also close (ambiguous / borderline frame), require margin
    if len(matches) > 1:
        second_score = matches[1][1]
        if (best_score - second_score) < margin:
            return None, best_score

    return best_id, best_score


def is_standing_and_facing_camera(face: np.ndarray, frame_w: int, frame_h: int) -> bool:
    """
    Checks if a detected face belongs to a person standing in front of the camera
    and facing towards the camera (not turned away, looking down, or far in the background).
    Uses the 5 facial landmarks from YuNet (right eye, left eye, nose, right mouth, left mouth).
    """
    if face is None or len(face) < 14:
        return False

    fx, fy, fw, fh = float(face[0]), float(face[1]), float(face[2]), float(face[3])

    # 1. Size check: must be standing in front of the camera (not far background)
    min_face_size = min(frame_w, frame_h) * 0.08
    if fw < min_face_size or fh < min_face_size:
        return False

    # 2. Position check: must be in the central region in front of mirror
    cx = fx + fw / 2.0
    cy = fy + fh / 2.0
    if cx < frame_w * 0.10 or cx > frame_w * 0.90 or cy < frame_h * 0.05 or cy > frame_h * 0.95:
        return False

    # 3. Facial landmarks for orientation / pose:
    rex, rey = float(face[4]), float(face[5])
    lex, ley = float(face[6]), float(face[7])
    nx, ny = float(face[8]), float(face[9])
    rmx, rmy = float(face[10]), float(face[11])
    lmx, lmy = float(face[12]), float(face[13])

    # Eye separation:
    min_eye_x = min(rex, lex)
    max_eye_x = max(rex, lex)
    eye_dist = max_eye_x - min_eye_x
    if eye_dist <= (fw * 0.16):
        return False

    # Roll angle: head should not be tilted sideways > ~30 degrees
    eye_tilt = abs(ley - rey)
    if (eye_tilt / eye_dist) > 0.55:
        return False

    # Yaw angle: horizontal nose position between eyes
    nose_ratio = (nx - min_eye_x) / eye_dist
    if nose_ratio < 0.18 or nose_ratio > 0.82:
        return False

    # Pitch angle: eyes above nose, nose above mouth
    avg_eye_y = (rey + ley) / 2.0
    avg_mouth_y = (rmy + lmy) / 2.0
    if not (avg_eye_y < ny < avg_mouth_y):
        return False

    return True


class FaceRecognitionService:
    """
    Motion-Aware Face Recognition Service for ReflectAI.
    Automatically sleeps when room is idle and wakes up to scan and identify users on motion.
    """

    def __init__(
        self,
        camera_index: int = 0,
        detection_fps: int = 6,
        cosine_threshold: float = 0.42,
        confirm_frames: int = 2,
        no_face_timeout: float = 15.0,
        motion_timeout: float = 45.0,
        show_preview: bool = False,
        api_host: str = "localhost:5000",
        on_user_recognized: Optional[Callable[[str, str], None]] = None,
        on_user_lost: Optional[Callable[[], None]] = None,
        enable_motion_standby: Optional[bool] = None,
    ):
        self.camera_index = camera_index
        self.detection_fps = detection_fps
        self.cosine_threshold = cosine_threshold
        self.confirm_frames = confirm_frames
        self.no_face_timeout = no_face_timeout
        self.motion_timeout = motion_timeout
        self.show_preview = show_preview
        self.api_host = api_host
        self.on_user_recognized = on_user_recognized
        self.on_user_lost = on_user_lost

        if enable_motion_standby is not None:
            self.enable_motion_standby = enable_motion_standby
        else:
            self.enable_motion_standby = os.getenv("ENABLE_MOTION_STANDBY", "1" if not show_preview else "0").lower() in ("1", "true", "yes")

        self.running = False
        self.thread: Optional[threading.Thread] = None
        self._motion_event = threading.Event()
        self._motion_event.set()  # Start awake initially

        self.last_motion_time = time.time()
        self.is_motion_detected = True
        self.last_face_time = time.time()
        self.last_active_user_seen_time = time.time()
        self.current_user = FALLBACK_USER_ID
        self.camera_status = "stopped"
        self.last_error: Optional[str] = None
        self.registered = {}
        self.profiles = {}
        self._clothing_in_progress = False

        self.latest_frame_jpeg: Optional[bytes] = None
        self.frame_id: int = 0
        self._frame_lock = threading.Lock()

        self.latest_raw_frame: Optional[np.ndarray] = None
        self.latest_frame_time: float = 0.0
        self._raw_frame_lock = threading.Lock()

        self._tracked_face: Optional[dict] = None
        self._ai_thread: Optional[threading.Thread] = None

    def get_latest_frame_jpeg(self) -> Optional[bytes]:
        with self._frame_lock:
            return self.latest_frame_jpeg

    def get_latest_frame_with_id(self) -> Tuple[Optional[bytes], int]:
        with self._frame_lock:
            return self.latest_frame_jpeg, self.frame_id

    def start(self):
        if self.running:
            return
        self.running = True
        self.camera_status = "starting"
        self.thread = threading.Thread(target=self._run_loop, daemon=True, name="FaceRecognitionService")
        self.thread.start()
        logger.info("Face recognition camera service started.")

    def stop(self):
        self.running = False
        self._motion_event.set()
        if self._ai_thread and self._ai_thread.is_alive():
            self._ai_thread.join(timeout=1.5)
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.camera_status = "stopped"
        logger.info("Face recognition camera service stopped.")

    def on_motion_detected(self):
        """Called whenever the ESP32 PIR motion sensor detects motion."""
        self.last_motion_time = time.time()
        self.is_motion_detected = True
        self._motion_event.set()
        if "standby" in self.camera_status:
            self.camera_status = "scanning for faces"
            logger.info("Motion sensor triggered! Camera awakened from standby to scan for faces.")

    def get_status(self) -> dict:
        now = time.time()
        motion_recent = (now - self.last_motion_time) < self.motion_timeout
        return {
            "running": self.running,
            "camera_status": self.camera_status,
            "active_user": self.current_user,
            "motion_active": motion_recent,
            "registered_users": list(self.registered.keys()),
            "last_error": self.last_error,
        }

    def _open_camera(self):
        """Attempts to open USB webcam (OpenCV with DSHOW/V4L2 backends) with fallback to Picamera2."""
        logger.info(f"Opening camera (index {self.camera_index})...")

        def _try_open(idx: int):
            try:
                cap = cv2.VideoCapture(idx)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        return cap
                    cap.release()
            except Exception:
                pass

            # Windows: try DirectShow backend
            if sys.platform.startswith("win"):
                try:
                    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                    if cap.isOpened():
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            return cap
                        cap.release()
                except Exception:
                    pass
            # Linux: try V4L2 backend
            elif sys.platform.startswith("linux"):
                try:
                    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
                    if cap.isOpened():
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        ret, frame = cap.read()
                        if ret and frame is not None:
                            return cap
                        cap.release()
                except Exception:
                    pass
            return None

        # Try requested camera index
        cap = _try_open(self.camera_index)
        if cap is not None:
            return cap

        # If requested was not 0, try default index 0
        if self.camera_index != 0:
            cap = _try_open(0)
            if cap is not None:
                return cap

        # Fallback to Raspberry Pi Picamera2 (Linux / RPi only)
        if sys.platform.startswith("linux"):
            try:
                from picamera2 import Picamera2
                logger.info("Attempting connection via Raspberry Pi Picamera2...")

                class PiCameraStream:
                    def __init__(self, width=640, height=480):
                        self.picam2 = Picamera2()
                        config = self.picam2.create_preview_configuration(
                            main={"size": (width, height), "format": "RGB888"},
                            controls={
                                "AeEnable": True,
                                "AwbEnable": True,
                                "ExposureValue": 0.0,
                                "Contrast": 1.25,
                                "Saturation": 1.25,
                                "Sharpness": 1.2,
                                "FrameDurationLimits": (33333, 40000)
                            }
                        )
                        self.picam2.configure(config)
                        self.picam2.start()
                        self._is_opened = True
                        time.sleep(0.3)

                    def read(self):
                        try:
                            if not self._is_opened:
                                return False, None
                            f = self.picam2.capture_array()
                            if f is not None and f.size > 0:
                                if f.ndim == 3 and f.shape[2] >= 3:
                                    # Picamera2 capture_array() for RGB888 yields native OpenCV BGR memory layout
                                    return True, f[:, :, :3]
                                return True, f
                        except Exception as e:
                            logger.error(f"[CAMERA_ERROR] {e}")
                        return False, None

                    def isOpened(self):
                        return self._is_opened

                    def release(self):
                        self._is_opened = False
                        try:
                            self.picam2.stop()
                            self.picam2.close()
                        except Exception:
                            pass

                pi_cam = PiCameraStream(640, 480)
                ret, frame = pi_cam.read()
                if ret and frame is not None:
                    logger.info("Successfully connected to Raspberry Pi Camera via Picamera2!")
                    return pi_cam
                pi_cam.release()
            except Exception as e:
                logger.debug(f"Picamera2 init failed: {e}")

        return None

    def _notify_mirror(self, user_id: str, name: Optional[str] = None):
        """Notifies ReflectAI dashboard to switch active profile."""
        if self.on_user_recognized and user_id != FALLBACK_USER_ID:
            try:
                self.on_user_recognized(user_id, name or user_id)
            except Exception as e:
                logger.debug(f"Direct callback failed: {e}")

        if self.on_user_lost and user_id == FALLBACK_USER_ID:
            try:
                self.on_user_lost()
            except Exception as e:
                logger.debug(f"User lost callback failed: {e}")

        # Also post via HTTP for dashboard & mobile API sync
        def _post():
            try:
                url = f"http://{self.api_host}/api/user/active"
                payload = {"userId": user_id}
                if name:
                    payload["name"] = name
                requests.post(url, json=payload, timeout=2)
            except Exception:
                pass

        threading.Thread(target=_post, daemon=True).start()

    def _notify_unknown_face(self):
        """Notifies the dashboard that an unregistered face is in front of the mirror."""
        def _post():
            try:
                url = f"http://{self.api_host}/api/user/active"
                requests.post(url, json={"userId": "guest", "unknown_face": True}, timeout=2)
            except Exception:
                pass

        threading.Thread(target=_post, daemon=True).start()
        logger.info("👤 Unknown face detected — signaling dashboard to show registration QR.")

    def _notify_unknown_face_enrollment(self, embedding: np.ndarray, face_crop: Optional[np.ndarray]):
        """Buffers unknown face embedding and crop on the dashboard for interactive voice onboarding."""
        def _post():
            try:
                url = f"http://{self.api_host}/api/face/pending-enrollment"
                files = {}
                if face_crop is not None and face_crop.size > 0:
                    s, b = cv2.imencode(".jpg", face_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    if s:
                        files["face_crop"] = ("face.jpg", b.tobytes(), "image/jpeg")

                emb_list = embedding.tolist() if isinstance(embedding, np.ndarray) else list(embedding)
                if files:
                    requests.post(url, data={"embedding_json": json.dumps(emb_list)}, files=files, timeout=3)
                else:
                    requests.post(url, json={"embedding": emb_list}, timeout=3)
            except Exception as e:
                logger.debug(f"Failed to post pending enrollment: {e}")

        threading.Thread(target=_post, daemon=True).start()
        logger.info("👤 Unknown face detected — buffered embedding and triggered voice onboarding prompt.")


    def _notify_clothing(self, user_id: str, torso_crop, legs_crop, head_crop, is_new_presence: bool = False):
        """Sends extracted body crops to MirrorStylist for live outfit classification."""
        if torso_crop is None and legs_crop is None and head_crop is None:
            return

        if getattr(self, "_clothing_in_progress", False):
            return
        self._clothing_in_progress = True

        def _post():
            try:
                files = {}
                if head_crop is not None and head_crop.size > 0:
                    s0, b0 = cv2.imencode(".jpg", head_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if s0:
                        files["image_head"] = ("head.jpg", b0.tobytes(), "image/jpeg")
                if torso_crop is not None and torso_crop.size > 0:
                    s1, b1 = cv2.imencode(".jpg", torso_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if s1:
                        files["image_top"] = ("torso.jpg", b1.tobytes(), "image/jpeg")
                if legs_crop is not None and legs_crop.size > 0:
                    s2, b2 = cv2.imencode(".jpg", legs_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if s2:
                        files["image_bottom"] = ("legs.jpg", b2.tobytes(), "image/jpeg")

                if files:
                    url = f"http://{self.api_host}/api/mirror/clothing/live"
                    post_data = {"userId": user_id}
                    if is_new_presence:
                        post_data["is_new_presence"] = "1"
                    requests.post(url, data=post_data, files=files, timeout=15)
            except Exception as e:
                logger.debug(f"Failed to post live clothing crops: {e}")
            finally:
                self._clothing_in_progress = False

        threading.Thread(target=_post, daemon=True).start()

    def _run_loop(self):
        # Validate models
        if not os.path.exists(YUNET_MODEL) or not os.path.exists(SFACE_MODEL):
            self.running = False
            self.camera_status = "model_missing"
            self.last_error = f"Models missing in {MODELS_DIR}. Run download_face_models.py."
            logger.error(self.last_error)
            return

        self.registered = load_registered_embeddings()
        self.profiles = load_profiles()
        logger.info(f"Loaded {len(self.registered)} registered faces: {list(self.registered.keys())}")

        while self.running and self._privacy_mode_enabled():
            self.camera_status = "privacy mode"
            time.sleep(0.5)

        # Open camera with retry loop in case hardware is plugged in or initializing
        cap = None
        has_warned_no_camera = False
        while self.running and cap is None:
            for attempt in range(2):
                if not self.running:
                    return
                cap = self._open_camera()
                if cap:
                    break
                time.sleep(0.5)

            if not cap:
                self.camera_status = "no_camera"
                self.last_error = "No camera hardware detected (check USB or CSI cable)."
                if not has_warned_no_camera:
                    logger.warning(f"[FaceService] {self.last_error} Waiting for camera connection...")
                    has_warned_no_camera = True
                for _ in range(20):
                    if not self.running:
                        return
                    time.sleep(0.5)

        if not self.running or not cap:
            return

        # Start asynchronous AI worker thread
        self._ai_thread = threading.Thread(target=self._ai_worker_loop, daemon=True, name="FaceAIWorker")
        self._ai_thread.start()
        logger.info("✓ Camera face engine and live 30 FPS stream active.")

        try:
            self._camera_capture_loop(cap)
        except Exception as e:
            logger.error(f"Error in camera capture loop: {e}")
            self.last_error = str(e)
        finally:
            self.running = False
            if cap:
                try:
                    cap.release()
                except Exception:
                    pass
            if self.show_preview:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass
            if self._ai_thread and self._ai_thread.is_alive():
                self._ai_thread.join(timeout=1.5)
            self._notify_mirror(FALLBACK_USER_ID)
            self.camera_status = "stopped"
            logger.info("Camera released cleanly.")

    def _camera_capture_loop(self, cap):
        """Dedicated high-speed camera frame capture and preview streamer (~25-30 FPS)."""
        last_privacy_check = 0.0
        privacy_mode = False

        while self.running:
            now = time.time()

            if now - last_privacy_check >= 0.5:
                privacy_mode = self._privacy_mode_enabled()
                last_privacy_check = now

            if privacy_mode:
                self.camera_status = "privacy mode"
                time.sleep(0.2)
                continue

            if self.enable_motion_standby:
                motion_recent = (now - self.last_motion_time) < self.motion_timeout
                if not motion_recent and self.current_user == FALLBACK_USER_ID:
                    self.camera_status = "standby (waiting for motion)"
                    self._motion_event.clear()
                    self._motion_event.wait(timeout=1.5)
                    continue

            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            # Publish raw frame for asynchronous AI worker
            with self._raw_frame_lock:
                self.latest_raw_frame = frame
                self.latest_frame_time = now

            # Lightweight live preview (320x240)
            pw, ph = 320, 240
            preview_frame = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_LINEAR)

            # Smooth tracked face bounding box overlay
            tf = self._tracked_face
            if tf and (now - tf.get("time", 0.0) < 0.75):
                px, py, pw_box, ph_box = tf["box"]
                color = tf["color"]
                label = tf["label"]
                cv2.rectangle(preview_frame, (px, py), (px + pw_box, py + ph_box), color, 2)
                cv2.putText(preview_frame, label, (px, max(14, py - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            success, encoded = cv2.imencode(".jpg", preview_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            if success:
                with self._frame_lock:
                    self.latest_frame_jpeg = encoded.tobytes()
                    self.frame_id += 1

            if self.show_preview:
                try:
                    cv2.imshow("ReflectAI — Face Recognition", preview_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        self.running = False
                        break
                except Exception:
                    self.show_preview = False

            # Frame pacing to lock ~25-30 FPS smoothly
            elapsed = time.time() - now
            sleep_time = 0.033 - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                time.sleep(0.002)

    def _ai_worker_loop(self):
        """Asynchronous AI worker for YuNet detection, SFace recognition, and gestures."""
        det_w, det_h = 320, 240
        detector = cv2.FaceDetectorYN.create(
            model=YUNET_MODEL,
            config="",
            input_size=(det_w, det_h),
            score_threshold=0.35,
            nms_threshold=0.3,
            top_k=5000,
        )
        recognizer = cv2.FaceRecognizerSF.create(model=SFACE_MODEL, config="")

        candidate_user = None
        candidate_count = 0
        unregistered_face_frames = 0
        unknown_face_first_seen = None
        unknown_face_notified_time = 0.0
        UNKNOWN_FACE_TRIGGER_SECONDS = 60.0
        UNKNOWN_FACE_COOLDOWN = 60.0
        last_clothing_check_time = 0.0
        last_embedding_reload = time.time()

        gesture_controller = None
        try:
            from face_engine.gesture_controller import HandGestureController
            gesture_controller = HandGestureController(
                self.api_host,
                os.path.join(MODELS_DIR, "hand_landmarker.task"),
            )
        except Exception as error:
            logger.info("Hand gestures disabled: %s", error)

        gesture_counter = 0

        while self.running:
            now = time.time()

            with self._raw_frame_lock:
                frame = self.latest_raw_frame
                frame_time = self.latest_frame_time

            if frame is None or (now - frame_time > 1.0):
                time.sleep(0.08)
                continue

            if now - last_embedding_reload > 10.0:
                last_embedding_reload = now
                self.registered = load_registered_embeddings()
                self.profiles = load_profiles()

            fh, fw = frame.shape[:2]
            small_frame = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_LINEAR)

            if gesture_controller:
                gesture_counter += 1
                if gesture_counter % 4 == 0:
                    try:
                        gesture_controller.process(small_frame)
                    except Exception:
                        pass

            # High-speed YuNet face detection on 320x240 image
            _, faces = detector.detect(small_frame)

            detected_user = None
            best_score = 0.0
            feat = None
            aligned = None
            valid_faces = []
            face = None
            facing_camera = False

            scale_x = fw / float(det_w)
            scale_y = fh / float(det_h)

            if faces is not None and len(faces) > 0:
                valid_faces = [f for f in faces if f[2] >= 25 and f[3] >= 25]
                if valid_faces:
                    self.last_face_time = now
                    faces_sorted = sorted(valid_faces, key=lambda f: f[2] * f[3], reverse=True)
                    small_face = faces_sorted[0]

                    # Scale face back to full resolution for SFace and clothing extraction
                    face = small_face.copy()
                    face[0] *= scale_x
                    face[1] *= scale_y
                    face[2] *= scale_x
                    face[3] *= scale_y
                    for lk in range(4, 14, 2):
                        face[lk] *= scale_x
                        face[lk + 1] *= scale_y

                    facing_camera = is_standing_and_facing_camera(face, fw, fh)

                    try:
                        aligned = recognizer.alignCrop(frame, face)
                        feat = recognizer.feature(aligned)
                        detected_user, best_score = match_face(
                            feat, self.registered, recognizer, threshold=self.cosine_threshold
                        )
                    except Exception:
                        pass

                    px = int(small_face[0])
                    py = int(small_face[1])
                    pw_box = int(small_face[2])
                    ph_box = int(small_face[3])
                    if detected_user:
                        box_color = (0, 230, 115)
                    elif facing_camera:
                        box_color = (50, 180, 240)
                    else:
                        box_color = (120, 120, 120)
                    label = (self.profiles.get(detected_user, {}).get("name", detected_user) if detected_user else ("Guest" if facing_camera else "Scanning")).title()
                    self._tracked_face = {
                        "box": (px, py, pw_box, ph_box),
                        "color": box_color,
                        "label": label,
                        "time": now
                    }
            else:
                self._tracked_face = None

            # State Machine: Stickiness, Switching, and Guest Mode
            if not valid_faces:
                candidate_user = None
                candidate_count = 0
                unregistered_face_frames = 0
                if (now - self.last_face_time) > 4.0:
                    unknown_face_first_seen = None
                    last_clothing_check_time = 0.0

                if (
                    self.current_user != FALLBACK_USER_ID
                    and (now - self.last_face_time) > self.no_face_timeout
                ):
                    logger.info(
                        f"No face detected in front of mirror for {self.no_face_timeout:.1f}s "
                        f"— switching active user from '{self.current_user}' to Guest."
                    )
                    self.current_user = FALLBACK_USER_ID
                    self.camera_status = "scanning for faces"
                    self._notify_mirror(FALLBACK_USER_ID, name="Guest")
            else:
                self.last_face_time = now

                if self.current_user == FALLBACK_USER_ID:
                    if detected_user is not None:
                        if facing_camera:
                            if detected_user == candidate_user:
                                candidate_count += 1
                            else:
                                candidate_user = detected_user
                                candidate_count = 1

                            if candidate_count >= self.confirm_frames:
                                self.current_user = candidate_user
                                self.last_active_user_seen_time = now
                                candidate_user = None
                                candidate_count = 0
                                unregistered_face_frames = 0
                                unknown_face_first_seen = None

                                profile_name = self.profiles.get(self.current_user, {}).get("name", self.current_user.title())
                                logger.info(f"✨ Face Recognized: {profile_name} (score={best_score:.3f}) — Loading user data!")
                                self.camera_status = f"recognized: {profile_name}"
                                self._notify_mirror(self.current_user, name=profile_name)

                                last_clothing_check_time = now
                                torso_crop, legs_crop, head_crop = extract_body_crops(frame, face)
                                self._notify_clothing(self.current_user, torso_crop, legs_crop, head_crop, is_new_presence=True)
                        else:
                            candidate_user = None
                            candidate_count = 0
                    else:
                        candidate_user = None
                        candidate_count = 0

                        # Greet ONLY when someone is standing in front facing towards the camera!
                        if facing_camera:
                            unregistered_face_frames += 1
                        else:
                            unregistered_face_frames = 0

                        # Require at least 3 consecutive frames (~0.5s) of standing in front and facing camera
                        if unregistered_face_frames >= 3:
                            if unknown_face_first_seen is None:
                                unknown_face_first_seen = now
                                last_clothing_check_time = now
                                torso_crop, legs_crop, head_crop = extract_body_crops(frame, face)
                                logger.info("👕 Guest standing in front facing camera — clothing scan triggered!")
                                self._notify_clothing(FALLBACK_USER_ID, torso_crop, legs_crop, head_crop, is_new_presence=True)
                            elif (now - last_clothing_check_time > 15.0) and not getattr(self, "_clothing_in_progress", False):
                                last_clothing_check_time = now
                                torso_crop, legs_crop, head_crop = extract_body_crops(frame, face)
                                self._notify_clothing(FALLBACK_USER_ID, torso_crop, legs_crop, head_crop)

                        unknown_duration = (now - unknown_face_first_seen) if unknown_face_first_seen else 0.0
                        if (
                            unknown_duration >= UNKNOWN_FACE_TRIGGER_SECONDS
                            and (now - unknown_face_notified_time) > UNKNOWN_FACE_COOLDOWN
                        ):
                            unknown_face_notified_time = now
                            unknown_face_first_seen = None
                            self._notify_unknown_face()
                            if feat is not None:
                                self._notify_unknown_face_enrollment(feat, aligned)
                else:
                    if detected_user is not None and detected_user != self.current_user:
                        if facing_camera:
                            if detected_user == candidate_user:
                                candidate_count += 1
                            else:
                                candidate_user = detected_user
                                candidate_count = 1

                            if candidate_count >= self.confirm_frames:
                                old_user = self.current_user
                                self.current_user = candidate_user
                                self.last_active_user_seen_time = now
                                candidate_user = None
                                candidate_count = 0
                                unregistered_face_frames = 0
                                unknown_face_first_seen = None

                                profile_name = self.profiles.get(self.current_user, {}).get("name", self.current_user.title())
                                logger.info(f"✨ Switching active user: '{old_user}' -> '{profile_name}' (score={best_score:.3f})")
                                self.camera_status = f"recognized: {profile_name}"
                                self._notify_mirror(self.current_user, name=profile_name)

                                last_clothing_check_time = now
                                torso_crop, legs_crop, head_crop = extract_body_crops(frame, face)
                                self._notify_clothing(self.current_user, torso_crop, legs_crop, head_crop, is_new_presence=True)
                        else:
                            candidate_user = None
                            candidate_count = 0

                    elif detected_user == self.current_user:
                        self.last_active_user_seen_time = now
                        candidate_user = None
                        candidate_count = 0
                        unregistered_face_frames = 0

                        if facing_camera and (now - last_clothing_check_time > 20.0) and not getattr(self, "_clothing_in_progress", False):
                            last_clothing_check_time = now
                            torso_crop, legs_crop, head_crop = extract_body_crops(frame, face)
                            self._notify_clothing(self.current_user, torso_crop, legs_crop, head_crop)
                    else:
                        candidate_user = None
                        candidate_count = 0
                        current_user_emb = self.registered.get(self.current_user)
                        current_similarity = 0.0
                        if feat is not None and current_user_emb is not None:
                            try:
                                current_similarity = float(recognizer.match(feat, current_user_emb, cv2.FaceRecognizerSF_FR_COSINE))
                            except Exception:
                                current_similarity = 0.0

                        if current_similarity >= 0.28:
                            self.last_active_user_seen_time = now
                            unregistered_face_frames = 0
                        else:
                            unregistered_face_frames += 1
                            if unregistered_face_frames >= 12:
                                logger.info(
                                    f"Unregistered person in front of mirror (similarity to '{self.current_user}'={current_similarity:.2f}) "
                                    f"— switching active user to Guest."
                                )
                                self.current_user = FALLBACK_USER_ID
                                self.camera_status = "scanning for faces"
                                self._notify_mirror(FALLBACK_USER_ID, name="Guest")
                                unregistered_face_frames = 0

            # AI cadence sleep
            elapsed = time.time() - now
            ai_sleep = 0.16 - elapsed
            if ai_sleep > 0:
                time.sleep(ai_sleep)
            else:
                time.sleep(0.01)

        if gesture_controller and gesture_controller.landmarker:
            try:
                gesture_controller.landmarker.close()
            except Exception:
                pass

    def _privacy_mode_enabled(self) -> bool:
        try:
            from app.database.repositories import SettingsRepository
            return SettingsRepository.get("privacy_mode", default="false") == "true"
        except Exception:
            try:
                response = requests.get(f"http://{self.api_host}/api/privacy/status", timeout=1.0)
                if response.status_code == 200:
                    return bool(response.json().get("privacy_mode"))
            except Exception:
                pass
            return False


def main():
    print("=" * 60)
    print("    ReflectAI — Face Recognition Service (Motion-Aware)")
    print("=" * 60)
    api_host = os.getenv("API_HOST", "localhost:5000")
    service = FaceRecognitionService(
        camera_index=int(os.getenv("CAMERA_INDEX", "0")),
        detection_fps=4,
        show_preview=os.getenv("SHOW_PREVIEW", "1").lower() in ("1", "true", "yes"),
        api_host=api_host,
        enable_motion_standby=os.getenv("ENABLE_MOTION_STANDBY", "0").lower() in ("1", "true", "yes"),
    )
    service.start()

    # Synchronize motion with ReflectAI dashboard in standalone mode
    def _motion_sync_worker():
        while service.running:
            try:
                r = requests.get(f"http://{service.api_host}/api/status", timeout=1.5)
                if r.status_code == 200:
                    data = r.json()
                    sensors = data.get("sensors", {})
                    if sensors.get("motion"):
                        service.on_motion_detected()
            except Exception:
                pass
            time.sleep(1.0)

    sync_thread = threading.Thread(target=_motion_sync_worker, daemon=True)
    sync_thread.start()

    try:
        while service.running:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping Face Recognition Service...")
        service.stop()
        print("Done.")


if __name__ == "__main__":
    main()
