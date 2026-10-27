import tempfile
import unittest
from pathlib import Path

from app.config.settings import settings
from app.database.database import init_db
from app.database.repositories import StyleMemoryRepository, UserRepository, WardrobeRepository


class TestStyleMemory(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_db = settings.DATABASE_PATH
        settings.DATABASE_PATH = Path(self.temp_dir.name) / "style.db"
        init_db()
        UserRepository.create_or_update("style_test", "Style Test")
        self.top_id = WardrobeRepository.add_item("style_test", "White Tee", "top", color="white")
        self.bottom_id = WardrobeRepository.add_item("style_test", "Blue Jeans", "bottom", color="blue")

    def tearDown(self):
        settings.DATABASE_PATH = self.original_db
        self.temp_dir.cleanup()

    def test_feedback_drives_memory_and_style_timeline(self):
        StyleMemoryRepository.record("style_test", "worn", [self.top_id, self.bottom_id])
        StyleMemoryRepository.record("style_test", "liked", [self.top_id])
        memory = StyleMemoryRepository.get_memory("style_test")
        evolution = StyleMemoryRepository.get_evolution("style_test")

        self.assertGreater(memory["scores"][self.top_id], memory["scores"][self.bottom_id])
        self.assertEqual(evolution["last_30_days"]["wear_events"], 1)
        self.assertEqual(evolution["last_30_days"]["top_colors"][0]["name"], "White")


if __name__ == "__main__":
    unittest.main()
