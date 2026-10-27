"""
tests/test_outfit_and_classifiers.py — Unit tests for OutfitEngine, ClothingClassifier, and GroomingClassifier.
"""

import os
import shutil
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
from PIL import Image

from app.config.settings import settings
from app.database.database import init_db
from app.database.repositories import UserRepository, WardrobeRepository
from app.recommendations.outfit_engine import (
    OutfitEngine,
    infer_weather_tag,
    _freshness_score,
    _weather_match_score,
    _needs_outerwear,
    _detect_occasion,
)
from app.recommendations.clothing_classifier import ClothingClassifier
from app.recommendations.grooming_classifier import GroomingClassifier


class TestOutfitEngine(unittest.TestCase):
    def setUp(self):
        self.old_db_path = settings.DATABASE_PATH
        self.temp_dir = tempfile.mkdtemp()
        self.test_db = Path(self.temp_dir) / "test_outfits.db"
        settings.DATABASE_PATH = self.test_db
        init_db()

    def tearDown(self):
        settings.DATABASE_PATH = self.old_db_path
        if hasattr(self, "temp_dir") and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_infer_weather_tag(self):
        self.assertEqual(infer_weather_tag(35.0), "hot")
        self.assertEqual(infer_weather_tag(32.0), "hot")
        self.assertEqual(infer_weather_tag(26.0), "warm")
        self.assertEqual(infer_weather_tag(24.0), "warm")
        self.assertEqual(infer_weather_tag(18.0), "cool")
        self.assertEqual(infer_weather_tag(15.0), "cool")
        self.assertEqual(infer_weather_tag(10.0), "cold")
        self.assertEqual(infer_weather_tag(-5.0), "cold")

    def test_freshness_score(self):
        # Never worn
        self.assertEqual(_freshness_score({}), 1.1)
        self.assertEqual(_freshness_score({"last_worn": None}), 1.1)

        today_str = date.today().isoformat()
        yesterday_str = (date.today() - timedelta(days=1)).isoformat()
        two_days_str = (date.today() - timedelta(days=2)).isoformat()
        three_days_str = (date.today() - timedelta(days=3)).isoformat()
        week_ago_str = (date.today() - timedelta(days=7)).isoformat()

        self.assertEqual(_freshness_score({"last_worn": today_str}), 0.0)
        self.assertEqual(_freshness_score({"last_worn": yesterday_str}), 0.2)
        self.assertEqual(_freshness_score({"last_worn": two_days_str}), 0.5)
        self.assertEqual(_freshness_score({"last_worn": three_days_str}), 0.8)
        self.assertEqual(_freshness_score({"last_worn": week_ago_str}), 1.0)

    def test_weather_match_score(self):
        # "any" always matches 1.0
        self.assertEqual(_weather_match_score({"weather": "any"}, "clear", 25.0), 1.0)

        # Ideal match by condition icon
        self.assertEqual(_weather_match_score({"weather": "hot"}, "clear", 33.0), 1.2)

        # Opposites match penalty (hot item in cold weather)
        self.assertEqual(_weather_match_score({"weather": "hot"}, "snow", 5.0), 0.1)

        # Temperature constraints (min / max) when condition is neutral
        self.assertEqual(
            _weather_match_score({"weather": "cool", "temperature_min": 15.0}, "clear", 10.0),
            0.0
        )
        self.assertEqual(
            _weather_match_score({"weather": "warm", "temperature_max": 25.0}, "clear", 30.0),
            0.0
        )

    def test_needs_outerwear(self):
        self.assertTrue(_needs_outerwear(12.0, "clear"))     # Cold temp
        self.assertTrue(_needs_outerwear(22.0, "rain"))      # Rain condition
        self.assertTrue(_needs_outerwear(22.0, "showers"))   # Showers condition
        self.assertFalse(_needs_outerwear(25.0, "clear"))    # Warm and clear

    def test_detect_occasion(self):
        # Empty events -> Daily Casual
        casual = _detect_occasion([])
        self.assertEqual(casual["occasion"], "Daily Casual")
        self.assertFalse(casual["is_formal"])

        # Business event
        biz = _detect_occasion([{"title": "Client Board Meeting", "time": "10:00"}])
        self.assertTrue(biz["is_formal"])
        self.assertIn("Business", biz["occasion"])

        # Evening dinner
        eve = _detect_occasion([{"title": "Networking Dinner", "time": "19:00"}])
        self.assertTrue(eve["has_evening"])
        self.assertIn("Dinner", eve["occasion"])

        # Athletic / gym
        gym = _detect_occasion([{"title": "Morning Gym Workout", "time": "07:00"}])
        self.assertTrue(gym["has_athletic"])
        self.assertIn("Athletic", gym["occasion"])

    def test_recommend_with_wardrobe(self):
        UserRepository.create_or_update("engine_user_1", "Engine User")
        # Add basic wardrobe
        top_id = WardrobeRepository.add_item("engine_user_1", "Linen Shirt", "top", "White", "warm")
        bot_id = WardrobeRepository.add_item("engine_user_1", "Chinos", "bottom", "Beige", "warm")
        foot_id = WardrobeRepository.add_item("engine_user_1", "Loafers", "footwear", "Brown", "any")
        coat_id = WardrobeRepository.add_item("engine_user_1", "Wool Coat", "outerwear", "Black", "cold")

        with patch("app.weather.WeatherService.get_weather", return_value={
            "temperature": 12.0,
            "condition": "Cloudy",
            "icon": "cloudy"
        }):
            rec = OutfitEngine.recommend("engine_user_1")
            self.assertIsNotNone(rec)
            self.assertEqual(rec["status"], "ok")
            self.assertIn("items", rec)
            categories = {item["category"] for item in rec["items"]}
            self.assertIn("top", categories)
            self.assertIn("bottom", categories)
            self.assertIn("footwear", categories)
            # Cold temp (12 C) should recommend outerwear
            self.assertIn("outerwear", categories)


class TestClassifiers(unittest.TestCase):
    def test_clothing_classifier_fabric_color_detection(self):
        # Test detection of solid primary colors with synthetic images
        # Blue image (BGR: [255, 0, 0])
        blue_img = np.zeros((100, 100, 3), dtype=np.uint8)
        blue_img[:, :] = [255, 0, 0]
        detected = ClothingClassifier.detect_fabric_color(blue_img)
        self.assertIn(detected.lower(), ["blue", "navy blue"])

        # White image (BGR: [255, 255, 255])
        white_img = np.full((100, 100, 3), 255, dtype=np.uint8)
        detected_white = ClothingClassifier.detect_fabric_color(white_img)
        self.assertEqual(detected_white.lower(), "white")

        # Black image (BGR: [0, 0, 0])
        black_img = np.zeros((100, 100, 3), dtype=np.uint8)
        detected_black = ClothingClassifier.detect_fabric_color(black_img)
        self.assertEqual(detected_black.lower(), "black")

    def test_clothing_classifier_to_cv2_bgr(self):
        # Test conversion from PIL Image
        pil_img = Image.new("RGB", (50, 50), color=(255, 0, 0))
        bgr = ClothingClassifier._to_cv2_bgr(pil_img)
        self.assertIsNotNone(bgr)
        self.assertEqual(bgr.shape, (50, 50, 3))
        # Red in RGB is [0, 0, 255] in BGR
        self.assertEqual(bgr[0, 0, 2], 255)

        # Test conversion from numpy array
        np_arr = np.zeros((40, 40, 3), dtype=np.uint8)
        bgr_arr = ClothingClassifier._to_cv2_bgr(np_arr)
        self.assertEqual(bgr_arr.shape, (40, 40, 3))

    def test_grooming_classifier_fallback_analysis(self):
        # Analyzing synthetic head crop with mock/fallback
        head_crop = np.full((120, 120, 3), 180, dtype=np.uint8)
        with patch.object(GroomingClassifier, "load_model", return_value=False):
            res = GroomingClassifier.analyze(head_crop)
            self.assertIsNotNone(res)
            self.assertEqual(res["status"], "ok")
            self.assertIn("hair", res)
            self.assertIn("facial_hair", res)
            self.assertIn("skin", res)
            self.assertTrue(res["well_groomed"])
            self.assertIn("voice_summary", res)


if __name__ == "__main__":
    unittest.main()
