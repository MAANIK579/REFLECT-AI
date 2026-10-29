"""
tests/test_mirror_stylist.py — Tests for Live Camera Clothing Recognition and Mirror Stylist.

Run with: python -m unittest tests.test_mirror_stylist -v
"""

import io
import unittest
from datetime import date
from unittest.mock import patch

from PIL import Image

from app.config.settings import settings
from app.database.database import get_connection, init_db
from app.database.repositories import WardrobeRepository, OutfitLogRepository
from app.recommendations.mirror_stylist import MirrorStylist
from app.dashboard.dashboard import app


class TestMirrorStylist(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        settings.DATABASE_PATH = settings.DATA_DIR / "test_reflectai_stylist.db"
        if settings.DATABASE_PATH.exists():
            settings.DATABASE_PATH.unlink()
        init_db()

    @classmethod
    def tearDownClass(cls):
        if settings.DATABASE_PATH.exists():
            settings.DATABASE_PATH.unlink()

    def setUp(self):
        with get_connection() as conn:
            conn.execute("DELETE FROM wardrobe")
            conn.execute("DELETE FROM outfit_log")

    @patch('app.recommendations.mirror_stylist.ClothingClassifier.classify', return_value=None)
    @patch('app.recommendations.mirror_stylist.WeatherService')
    @patch('app.recommendations.mirror_stylist.CalendarService')
    def test_missing_camera_detection_does_not_claim_profile_outfit(self, mock_classify, mock_weather, mock_cal):
        mock_weather.get_weather.return_value = {"temperature": 22, "icon": "clear", "condition": "Clear sky"}
        mock_cal.get_events_for_user.return_value = []

        result = MirrorStylist.assess_clothing(user_id="daksh")

        self.assertEqual(result["detected"]["name"], "Clothing not detected")
        self.assertIn("can't currently see", result["voice_summary"])

    @patch('app.recommendations.mirror_stylist.WeatherService')
    @patch('app.recommendations.mirror_stylist.CalendarService')
    def test_candid_formal_day_advice_suggests_a_wardrobe_fix(self, mock_cal, mock_weather):
        mock_weather.get_weather.return_value = {"temperature": 22, "icon": "clear", "condition": "Clear sky"}
        mock_cal.get_events_for_user.return_value = [{"time": "10:00 AM", "title": "Client Presentation"}]
        user_id = "candid_style_user"
        WardrobeRepository.add_item(user_id, "White Oxford Shirt", "top", color="White")
        detected = {
            "category": "top",
            "color": "White",
            "sub_category": "T-Shirt",
            "suggested_name": "White T-Shirt",
        }

        result = MirrorStylist.assess_clothing(user_id, precomputed_detection=detected)

        self.assertIn("too casual", result["advice"])
        self.assertIn("White Oxford Shirt", result["advice"])
        self.assertNotIn("Looking good", result["advice"])

    @patch('app.recommendations.mirror_stylist.WeatherService')
    @patch('app.recommendations.mirror_stylist.CalendarService')
    def test_mirror_stylist_cold_weather_layering(self, mock_cal, mock_weather):
        mock_weather.get_weather.return_value = {
            "temperature": 12,
            "icon": "rain",
            "condition": "Moderate rain",
        }
        mock_cal.get_events_for_user.return_value = []

        user_id = "stylist_user"
        WardrobeRepository.add_item(user_id, "Black Warm Coat", "outerwear", weather="cold")
        WardrobeRepository.add_item(user_id, "Blue Jeans", "bottom", color="Blue")

        # User standing in front of camera wearing a white t-shirt
        detected = {
            "category": "top",
            "color": "White",
            "sub_category": "Topwear",
            "suggested_name": "White Topwear",
        }

        result = MirrorStylist.assess_clothing(user_id, precomputed_detection=detected)
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["needs_layer"])
        self.assertIn("12°", result["advice"])

        # Outerwear should be recommended from wardrobe
        pairing_names = [p["name"] for p in result["pairings"]]
        self.assertIn("Black Warm Coat", pairing_names)
        self.assertIn("Blue Jeans", pairing_names)

    @patch('app.recommendations.mirror_stylist.WeatherService')
    @patch('app.recommendations.mirror_stylist.CalendarService')
    def test_mirror_stylist_schedule_recognition(self, mock_cal, mock_weather):
        mock_weather.get_weather.return_value = {
            "temperature": 25,
            "icon": "clear",
            "condition": "Clear sky",
        }
        mock_cal.get_events_for_user.return_value = [
            {"time": "10:00 AM", "title": "Client Meeting & Review"}
        ]

        user_id = "schedule_user"
        WardrobeRepository.add_item(user_id, "Grey Trousers", "bottom", color="Grey")

        detected = {
            "category": "top",
            "color": "Black",
            "sub_category": "Topwear",
            "suggested_name": "Black Topwear",
        }

        result = MirrorStylist.assess_clothing(user_id, precomputed_detection=detected)
        self.assertEqual(result["status"], "ok")
        self.assertIn("Client Meeting & Review", result["advice"])

    def test_api_mirror_clothing_endpoints(self):
        client = app.test_client()

        # Create dummy torso crop image
        img = Image.new("RGB", (224, 224), color=(255, 255, 255))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)

        # POST /api/mirror/clothing/live
        res = client.post(
            "/api/mirror/clothing/live",
            data={"userId": "test_cam_user", "image": (buf, "torso.jpg")}
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data.get("status"), "ok")
        self.assertIn("assessment", data)

        # GET /api/mirror/clothing/status
        res_status = client.get("/api/mirror/clothing/status?user_id=test_cam_user")
        self.assertEqual(res_status.status_code, 200)
        status_data = res_status.get_json()
        self.assertEqual(status_data.get("status"), "ok")
        self.assertIn("advice", status_data)

    def test_extract_body_crops_logic(self):
        from face_engine.face_service import extract_body_crops
        import numpy as np

        # Create a mock 720x1280 frame
        mock_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Mock face bounding box: x=500, y=50, w=100, h=100
        mock_face = [500, 50, 100, 100]

        torso_crop, legs_crop, head_crop = extract_body_crops(mock_frame, mock_face)
        self.assertIsNotNone(torso_crop)
        self.assertIsNotNone(legs_crop)
        self.assertIsNotNone(head_crop)
        # Torso height ~245px, legs height ~430px, head crop > 0
        self.assertGreater(torso_crop.shape[0], 80)
        self.assertGreater(legs_crop.shape[0], 100)
        self.assertGreater(head_crop.shape[0], 50)

    def test_grooming_classifier_and_endpoints(self):
        from app.recommendations.grooming_classifier import GroomingClassifier

        img = Image.new("RGB", (224, 224), color=(180, 140, 100))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        raw_bytes = buf.getvalue()

        # Test classifier direct analysis
        result = GroomingClassifier.analyze(raw_bytes)
        self.assertIn("scores", result)
        self.assertIn("hair", result)
        self.assertIn("facial_hair", result)
        self.assertIn("skin", result)
        self.assertIn("well_groomed", result)

        # Test POST /api/mirror/grooming/live
        client = app.test_client()
        buf.seek(0)
        res = client.post(
            "/api/mirror/grooming/live",
            data={"userId": "test_grooming_user", "image_head": (buf, "head.jpg")}
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data.get("status"), "ok")
        self.assertIn("grooming", data)

        # Test GET /api/mirror/grooming/status
        res_status = client.get("/api/mirror/grooming/status?user_id=test_grooming_user")
        self.assertEqual(res_status.status_code, 200)
        status_data = res_status.get_json()
        self.assertEqual(status_data.get("status"), "ok")
        self.assertIn("hair", status_data)
        self.assertIn("skin", status_data)

        # Test GET /api/status includes grooming
        res_overall = client.get("/api/status")
        self.assertEqual(res_overall.status_code, 200)
        overall_data = res_overall.get_json()
        self.assertIn("grooming", overall_data)

    def test_mirror_stylist_single_shirt_no_phantom_pants(self):
        """Ensure that when only a shirt is visible, MirrorStylist does not hallucinate pants."""
        user_id = "single_shirt_user"
        detected = {
            "category": "top",
            "color": "White",
            "sub_category": "Shirt",
            "suggested_name": "White Shirt",
            "confidence": 0.95,
        }
        result = MirrorStylist.assess_clothing(user_id, precomputed_detection=detected)
        self.assertEqual(result["status"], "ok")
        self.assertIsNone(result["detected"]["bottom"])
        self.assertEqual(result["detected"]["name"], "White Shirt")
        self.assertNotIn("+", result["detected"]["name"])
        self.assertIn("wearing your White Shirt", result["voice_summary"])
        self.assertNotIn("with", result["voice_summary"])

    def test_is_standing_and_facing_camera(self):
        import numpy as np
        from face_engine.face_service import is_standing_and_facing_camera

        frame_w, frame_h = 640, 480

        # 1. Normal frontal standing face
        # x, y, w, h, rex, rey, lex, ley, nx, ny, rmx, rmy, lmx, lmy
        frontal_face = np.array([
            270.0, 120.0, 100.0, 100.0,
            290.0, 150.0, 350.0, 150.0,
            320.0, 175.0,
            300.0, 200.0, 340.0, 200.0,
            0.99
        ])
        self.assertTrue(is_standing_and_facing_camera(frontal_face, frame_w, frame_h))

        # 2. Turned away / sideways (yaw off)
        profile_face = frontal_face.copy()
        profile_face[8] = 285.0  # nose too close to right eye
        self.assertFalse(is_standing_and_facing_camera(profile_face, frame_w, frame_h))

        # 3. Looking down at phone/floor (pitch off: nose below mouth)
        looking_down_face = frontal_face.copy()
        looking_down_face[9] = 210.0  # nose below mouth
        self.assertFalse(is_standing_and_facing_camera(looking_down_face, frame_w, frame_h))

        # 4. Too far in background (tiny face)
        tiny_face = frontal_face.copy()
        tiny_face[2] = 20.0  # width 20px < min_face_size (38.4px)
        tiny_face[3] = 20.0
        self.assertFalse(is_standing_and_facing_camera(tiny_face, frame_w, frame_h))

        # 5. At extreme edge of frame
        edge_face = frontal_face.copy()
        edge_face[0] = 5.0  # cx = 55 < 64 (10% of 640)
        self.assertFalse(is_standing_and_facing_camera(edge_face, frame_w, frame_h))


if __name__ == "__main__":
    unittest.main()
