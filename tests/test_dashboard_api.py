"""
tests/test_dashboard_api.py — Unit tests for the ReflectAI Dashboard REST API and Blueprints.
"""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.config.settings import settings
from app.database.database import init_db
from app.database.repositories import UserRepository, WardrobeRepository
from app.dashboard.dashboard import app


class TestDashboardAPI(unittest.TestCase):
    def setUp(self):
        self.old_db_path = settings.DATABASE_PATH
        self.temp_dir = tempfile.mkdtemp()
        self.test_db = Path(self.temp_dir) / "test_api.db"
        settings.DATABASE_PATH = self.test_db
        init_db()

        UserRepository.create_or_update("dash_user", "Dashboard User")

        self.app = app
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def tearDown(self):
        settings.DATABASE_PATH = self.old_db_path
        if hasattr(self, "temp_dir") and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_status_endpoint(self):
        res = self.client.get("/api/status")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("sensors", data)
        self.assertIn("user", data)
        self.assertIn("privacy_mode", data)
        self.assertIn("voice", data)
        self.assertIn("system", data)

    def test_esp32_state_endpoint(self):
        payload = {
            "device": "esp32",
            "temperature": 24.2,
            "humidity": 51.5,
            "motion": True,
        }
        res = self.client.post("/api/esp32/state", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data.get("status"), "ok")

        # Verify state reflected in /api/status sensors object
        status_res = self.client.get("/api/status")
        status_data = status_res.get_json()
        self.assertEqual(status_data["sensors"].get("temperature"), 24.2)
        self.assertEqual(status_data["sensors"].get("humidity"), 51.5)
        self.assertTrue(status_data["sensors"].get("motion"))

    def test_privacy_status_and_toggle(self):
        # Initial status
        res = self.client.get("/api/privacy/status")
        self.assertEqual(res.status_code, 200)
        initial = res.get_json().get("privacy_mode", False)

        # Toggle privacy
        toggle_res = self.client.post("/api/mirror/privacy/toggle")
        self.assertEqual(toggle_res.status_code, 200)
        toggled = toggle_res.get_json().get("privacy_mode")
        self.assertEqual(toggled, not initial)

        # Verify status endpoint reflects new state
        verify_res = self.client.get("/api/privacy/status")
        self.assertEqual(verify_res.get_json().get("privacy_mode"), toggled)

    def test_weather_endpoint(self):
        with patch("app.weather.WeatherService.get_weather", return_value={
            "temperature": 21.0,
            "condition": "Partly cloudy",
            "high": 24.0,
            "low": 15.0,
            "city": "London",
            "icon": "partly-cloudy"
        }):
            res = self.client.get("/api/weather")
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertEqual(data.get("temperature"), 21.0)
            self.assertEqual(data.get("city"), "London")

    def test_calendar_endpoints(self):
        # 1. Add event
        add_res = self.client.post("/api/calendar", json={
            "user_id": "dash_user",
            "title": "Strategy Sync",
            "time": "14:00"
        })
        self.assertEqual(add_res.status_code, 200)
        data = add_res.get_json()
        self.assertEqual(data.get("status"), "ok")
        event_id = data.get("event", {}).get("id")

        # 2. Get events
        get_res = self.client.get("/api/calendar?user_id=dash_user")
        self.assertEqual(get_res.status_code, 200)
        resp_data = get_res.get_json()
        events = resp_data.get("events", [])
        titles = [e.get("title") for e in events]
        self.assertIn("Strategy Sync", titles)

        # 3. Delete event
        if event_id:
            del_res = self.client.delete(f"/api/calendar/{event_id}")
            self.assertEqual(del_res.status_code, 200)

        # 4. Clear all events
        clear_res = self.client.post("/api/calendar/clear", json={"user_id": "dash_user"})
        self.assertEqual(clear_res.status_code, 200)

    def test_reminders_endpoints(self):
        # 1. Create reminder
        create_res = self.client.post("/api/reminders", json={
            "user_id": "dash_user",
            "title": "Refill water bottle",
            "datetime": "2026-10-23T11:00:00"
        })
        self.assertEqual(create_res.status_code, 200)
        data = create_res.get_json()
        self.assertEqual(data.get("status"), "ok")

        # 2. Get reminders
        get_res = self.client.get("/api/reminders?user_id=dash_user")
        self.assertEqual(get_res.status_code, 200)
        resp_data = get_res.get_json()
        reminders = resp_data.get("reminders", [])
        self.assertGreaterEqual(len(reminders), 1)
        self.assertEqual(reminders[0].get("title"), "Refill water bottle")

        # 3. Delete reminder
        rem_id = reminders[0].get("id")
        del_res = self.client.delete(f"/api/reminders/{rem_id}")
        self.assertEqual(del_res.status_code, 200)

    def test_voice_event_and_status(self):
        # Send voice event
        event_res = self.client.post("/api/voice/event", json={
            "state": "listening",
            "text": "Listening for your question..."
        })
        self.assertEqual(event_res.status_code, 200)
        data = event_res.get_json()
        self.assertEqual(data.get("status"), "ok")

        # Reset greeting state
        reset_res = self.client.post("/api/voice/greeting/reset")
        self.assertEqual(reset_res.status_code, 200)

    def test_voice_ask_endpoint(self):
        with patch("app.assistant.VoiceBrain.process_query", return_value={
            "reply": "It is currently 21 degrees and partly cloudy.",
            "category": "weather"
        }):
            res = self.client.post("/api/voice/ask", json={
                "query": "What's the weather today?",
                "user_id": "dash_user"
            })
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertEqual(data.get("status"), "ok")
            self.assertIn("reply", data)
            self.assertIn("degrees", data["reply"].lower())

    def test_face_active_user_switch(self):
        # Switch to active user
        res = self.client.post("/api/user/active", json={
            "userId": "dash_user",
            "name": "Dashboard User"
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data.get("status"), "ok")
        self.assertEqual(data.get("active_user"), "dash_user")

        # Get active user
        get_res = self.client.get("/api/user/active")
        self.assertEqual(get_res.status_code, 200)
        get_data = get_res.get_json()
        self.assertEqual(get_data.get("active_user"), "dash_user")

    def test_pending_enrollment_endpoint(self):
        res = self.client.get("/api/face/pending-enrollment")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("has_pending", data)

    def test_wardrobe_api_endpoints(self):
        # 1. Seed wardrobe
        seed_res = self.client.post("/api/wardrobe/seed", json={"user_id": "dash_user"})
        self.assertEqual(seed_res.status_code, 200)
        seed_data = seed_res.get_json()
        self.assertEqual(seed_data.get("status"), "ok")

        # 2. List wardrobe
        list_res = self.client.get("/api/wardrobe?user_id=dash_user")
        self.assertEqual(list_res.status_code, 200)
        resp_data = list_res.get_json()
        items = resp_data.get("items", [])
        self.assertEqual(len(items), 11)

        # 3. Daily outfit recommendation
        with patch("app.weather.WeatherService.get_weather", return_value={
            "temperature": 22.0,
            "condition": "Clear",
            "icon": "clear"
        }):
            outfit_res = self.client.get("/api/outfit?user_id=dash_user")
            self.assertEqual(outfit_res.status_code, 200)
            outfit_data = outfit_res.get_json()
            self.assertEqual(outfit_data.get("status"), "ok")
            self.assertIn("items", outfit_data)
            self.assertGreaterEqual(len(outfit_data["items"]), 1)

    def test_one_time_direct_style_check_on_user_recognition(self):
        from app.dashboard.state import _session_style_check_pending, _user_style_check_spoken
        from app.assistant import VoiceConciergeService
        import io

        _session_style_check_pending.clear()
        _user_style_check_spoken.clear()

        # Switch active user from guest to dash_user
        res = self.client.post("/api/user/active", json={"userId": "dash_user"})
        self.assertEqual(res.status_code, 200)
        self.assertTrue(_session_style_check_pending.get("dash_user", False))

        # First live clothing check triggers one-time direct style check
        mock_assessment = {
            "detected": {"name": "Navy Blue Shirt", "confidence": 0.85},
            "advice": "Pair with beige chinos for a sharp look.",
            "top": "Navy Blue Shirt",
        }
        with patch("app.recommendations.MirrorStylist.assess_clothing", return_value=mock_assessment):
            with patch.object(VoiceConciergeService, "play_on_mirror_async") as mock_speak:
                live_res = self.client.post(
                    "/api/mirror/clothing/live",
                    data={"userId": "dash_user", "image": (io.BytesIO(b"fake_jpeg"), "torso.jpg")},
                    content_type="multipart/form-data"
                )
                self.assertEqual(live_res.status_code, 200)
                mock_speak.assert_called_once()
                spoken_script = mock_speak.call_args[0][0]
                self.assertIn("Navy Blue Shirt", spoken_script)
                self.assertIn("Dashboard User", spoken_script)

        # Style check is now marked complete and pending is False
        self.assertFalse(_session_style_check_pending.get("dash_user", False))

        # Subsequent live clothing check must NOT speak again
        with patch("app.recommendations.MirrorStylist.assess_clothing", return_value=mock_assessment):
            with patch.object(VoiceConciergeService, "play_on_mirror_async") as mock_speak:
                live_res2 = self.client.post(
                    "/api/mirror/clothing/live",
                    data={"userId": "dash_user", "image": (io.BytesIO(b"fake_jpeg"), "torso.jpg")},
                    content_type="multipart/form-data"
                )
                self.assertEqual(live_res2.status_code, 200)
                mock_speak.assert_not_called()

    def test_guest_welcome_and_clothing_greeting(self):
        from app.dashboard.state import _session_style_check_pending, _user_style_check_spoken
        from app.assistant import VoiceConciergeService
        import io

        _session_style_check_pending.clear()
        _user_style_check_spoken.clear()

        # Switch to guest
        res = self.client.post("/api/user/active", json={"userId": "guest"})
        self.assertEqual(res.status_code, 200)
        self.assertTrue(_session_style_check_pending.get("guest", False))

        mock_assessment = {
            "detected": {"name": "Green Shirt", "confidence": 0.95},
            "advice": "Pair this green shirt with dark jeans.",
            "top": "Green Shirt",
        }
        with patch("app.recommendations.MirrorStylist.assess_clothing", return_value=mock_assessment):
            with patch.object(VoiceConciergeService, "play_on_mirror_async") as mock_speak:
                live_res = self.client.post(
                    "/api/mirror/clothing/live",
                    data={"userId": "guest", "is_new_presence": "1", "image": (io.BytesIO(b"fake_jpeg"), "torso.jpg")},
                    content_type="multipart/form-data"
                )
                self.assertEqual(live_res.status_code, 200)
                mock_speak.assert_called_once()
                spoken_script = mock_speak.call_args[0][0]
                self.assertIn("Welcome to AAINA!", spoken_script)
                self.assertIn("wearing a Green Shirt", spoken_script)


if __name__ == "__main__":
    unittest.main()
