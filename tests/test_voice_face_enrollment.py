"""
tests/test_voice_face_enrollment.py — Tests for interactive voice face enrollment & app login.
"""

import json
import os
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np

from app.assistant.brain import VoiceBrain
from app.dashboard.dashboard import app, _complete_enrollment_internal
from app.dashboard.state import _pending_face_enrollment, _qr_register_state
from app.database.database import init_db
from app.database.repositories import UserRepository, SettingsRepository
from app.config.settings import settings


class TestVoiceFaceEnrollment(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.tmp_dir, "test.db")
        self.embeddings_dir = os.path.join(self.tmp_dir, "embeddings")
        os.makedirs(self.embeddings_dir, exist_ok=True)
        self.profiles_path = os.path.join(self.tmp_dir, "profiles.json")

        from pathlib import Path
        self.orig_db = settings.DATABASE_PATH
        self.orig_data = settings.DATA_DIR
        self.orig_logs = settings.LOGS_DIR
        self.orig_camera_mock = settings.CAMERA_MOCK_MODE
        settings.DATABASE_PATH = Path(self.db_path)
        settings.DATA_DIR = Path(self.tmp_dir)
        settings.LOGS_DIR = Path(self.tmp_dir) / "logs"
        settings.CAMERA_MOCK_MODE = True

        import app.dashboard.dashboard as d_mod
        self.orig_emb_dir = d_mod.EMBEDDINGS_DIR
        self.orig_profiles = d_mod.PROFILES_FILE
        d_mod.EMBEDDINGS_DIR = Path(self.embeddings_dir)
        d_mod.PROFILES_FILE = Path(self.profiles_path)

        init_db()
        self.client = app.test_client()

        # Reset state
        _pending_face_enrollment["embedding"] = None
        _pending_face_enrollment["crop_bytes"] = None
        _pending_face_enrollment["timestamp"] = 0.0
        _pending_face_enrollment["status"] = "idle"
        _pending_face_enrollment["cooldown_until"] = 0.0

    def tearDown(self):
        settings.DATABASE_PATH = self.orig_db
        settings.DATA_DIR = self.orig_data
        settings.LOGS_DIR = self.orig_logs
        settings.CAMERA_MOCK_MODE = self.orig_camera_mock
        import app.dashboard.dashboard as d_mod
        d_mod.EMBEDDINGS_DIR = self.orig_emb_dir
        d_mod.PROFILES_FILE = self.orig_profiles
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_extract_spoken_name(self):
        """Validates that spoken names are accurately parsed from diverse STT outputs."""
        self.assertEqual(VoiceBrain.extract_spoken_name("my name is rohit"), "Rohit")
        self.assertEqual(VoiceBrain.extract_spoken_name("I am Priya"), "Priya")
        self.assertEqual(VoiceBrain.extract_spoken_name("i'm alex"), "Alex")
        self.assertEqual(VoiceBrain.extract_spoken_name("call me rohit sharma"), "Rohit Sharma")
        self.assertEqual(VoiceBrain.extract_spoken_name("rohit"), "Rohit")
        self.assertEqual(VoiceBrain.extract_spoken_name("priya verma"), "Priya Verma")

        # Non-names / conversational greetings should be rejected
        self.assertIsNone(VoiceBrain.extract_spoken_name("hello mirror"))
        self.assertIsNone(VoiceBrain.extract_spoken_name("what is the weather"))
        self.assertIsNone(VoiceBrain.extract_spoken_name("stop"))
        self.assertIsNone(VoiceBrain.extract_spoken_name(""))

    def test_pending_enrollment_api(self):
        """Validates buffering of unknown face embeddings and retrieval via GET endpoint."""
        # 1. GET initially returns has_pending=False
        res = self.client.get("/api/face/pending-enrollment")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertFalse(data["has_pending"])

        # 2. POST with mock embedding and image crop
        mock_embedding = [float(x) for x in np.random.randn(128)]

        post_res = self.client.post(
            "/api/face/pending-enrollment",
            json={"embedding": mock_embedding, "face_crop_b64": "dummy"},
        )
        self.assertEqual(post_res.status_code, 200)
        self.assertEqual(post_res.get_json()["status"], "ok")

        # 3. GET now returns has_pending=True
        res2 = self.client.get("/api/face/pending-enrollment")
        self.assertEqual(res2.status_code, 200)
        self.assertTrue(res2.get_json()["has_pending"])
        self.assertEqual(res2.get_json()["status"], "pending")

    def test_complete_enrollment_creates_user_and_embedding(self):
        """Validates that complete-enrollment persists the face vector, avatar, SQLite user, and profiles.json."""
        mock_vec = np.random.randn(128).astype(np.float32)
        mock_vec /= np.linalg.norm(mock_vec)
        _pending_face_enrollment["embedding"] = mock_vec.tolist()
        _pending_face_enrollment["crop_bytes"] = b"FAKE_AVATAR_BYTES"
        _pending_face_enrollment["timestamp"] = time.time()
        _pending_face_enrollment["status"] = "pending"

        res = self.client.post(
            "/api/face/complete-enrollment",
            json={"name": "My name is Rohit Sharma"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["name"], "Rohit Sharma")
        user_id = data["user_id"]
        self.assertIn("rohit_sharma", user_id)

        # Verify SQLite record
        u = UserRepository.get(user_id)
        self.assertIsNotNone(u)
        self.assertEqual(u["name"], "Rohit Sharma")

        # Verify active user switch
        self.assertEqual(SettingsRepository.get("active_user"), user_id)

        # Verify saved embedding file
        emb_path = os.path.join(self.embeddings_dir, f"{user_id}.npy")
        self.assertTrue(os.path.exists(emb_path))
        saved_vec = np.load(emb_path)
        self.assertTrue(np.allclose(saved_vec, mock_vec, atol=1e-5))

        # Verify saved avatar file
        avatar_path = os.path.join(self.embeddings_dir, f"{user_id}.jpg")
        self.assertTrue(os.path.exists(avatar_path))
        with open(avatar_path, "rb") as f:
            self.assertEqual(f.read(), b"FAKE_AVATAR_BYTES")

        # Verify pending state was cleared
        self.assertEqual(_pending_face_enrollment["status"], "completed")
        self.assertIsNone(_pending_face_enrollment["embedding"])

    def test_voice_ask_enrollment_interception(self):
        """Validates that voice_ask automatically completes pending face enrollment when user states their name."""
        mock_vec = np.random.randn(128).astype(np.float32)
        _pending_face_enrollment["embedding"] = mock_vec.tolist()
        _pending_face_enrollment["crop_bytes"] = b"JPEG_BYTES"
        _pending_face_enrollment["timestamp"] = time.time()
        _pending_face_enrollment["status"] = "pending"

        # User speaks: "I am Priya"
        res = self.client.post(
            "/api/voice/ask",
            json={"query": "I am Priya", "speak_mirror": False},
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["action"], "face_enrollment")
        self.assertIn("Priya", data["reply"])
        self.assertIn("priya", data["user_id"])

        # Verify user exists in SQLite
        u = UserRepository.get(data["user_id"])
        self.assertIsNotNone(u)
        self.assertEqual(u["name"], "Priya")

    def test_voice_add_user_request_shows_registration_qr_for_60_seconds(self):
        import app.dashboard.dashboard as d_mod

        SettingsRepository.set("privacy_mode", "false")
        response = self.client.post(
            "/api/voice/ask",
            json={"query": "I want to add a new user to the assistant", "speak_mirror": False},
        )

        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["action"], "register_user_qr")
        self.assertIn("within 60 seconds", data["reply"])
        self.assertGreater(_qr_register_state["show_until"] - time.time(), 58)

        status = self.client.get("/api/status").get_json()
        self.assertTrue(status["qr_register"]["show"])
        self.assertTrue(status["qr_register"]["url"].endswith("/app"))
        history = self.client.get("/api/voice/history").get_json()
        self.assertEqual(history["history"][0]["reply"], data["reply"])

    def test_voice_history_feedback_privacy_and_language_controls(self):
        SettingsRepository.set("voice_history_enabled", "true")
        with patch.object(VoiceBrain, "process_query", return_value={"reply": "hello", "source": "llm", "action": None}):
            _ = self.client.post("/api/voice/ask", json={"query": "hello", "speak_mirror": False})
        history = self.client.get("/api/voice/history").get_json()
        self.assertEqual(len(history["history"]), 1)

        report = self.client.post("/api/voice/history", json={"action": "report"})
        self.assertEqual(report.status_code, 200)
        history = self.client.get("/api/voice/history").get_json()
        self.assertEqual(history["history"][0]["feedback"], "reported_wrong")

        saved_mode = self.client.post("/api/voice/preferences", json={"language_mode": "auto"})
        self.assertEqual(saved_mode.get_json()["language_mode"], "auto")
        self.assertEqual(self.client.get("/api/voice/preferences").get_json()["language_mode"], "auto")

        disabled = self.client.post("/api/voice/history", json={"action": "set_enabled", "enabled": False})
        self.assertFalse(disabled.get_json()["enabled"])
        self.client.post("/api/voice/history", json={"action": "clear"})
        self.assertEqual(self.client.get("/api/voice/history").get_json()["history"], [])

    def test_privacy_mode_blocks_camera_uploads_and_reports_state(self):
        SettingsRepository.set("privacy_mode", "true")
        self.assertTrue(self.client.get("/api/privacy/status").get_json()["privacy_mode"])
        for endpoint in ("/api/mirror/clothing/live", "/api/mirror/grooming/live", "/api/auth/face-login"):
            response = self.client.post(endpoint)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.get_json()["reason"], "privacy_mode")


if __name__ == "__main__":
    unittest.main()
