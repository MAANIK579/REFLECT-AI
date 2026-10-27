"""
tests/test_database_repositories.py — Comprehensive unit tests for database and repository layers.
"""

import os
import shutil
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from app.config.settings import settings
from app.database.database import init_db, get_connection
from app.database.repositories import (
    UserRepository,
    SettingsRepository,
    ReminderRepository,
    ScheduleRepository,
    WardrobeRepository,
    OutfitLogRepository,
    StyleMemoryRepository,
)


class TestDatabaseAndRepositories(unittest.TestCase):
    def setUp(self):
        self.old_db_path = settings.DATABASE_PATH
        self.temp_dir = tempfile.mkdtemp()
        self.test_db = Path(self.temp_dir) / "test_repos.db"
        settings.DATABASE_PATH = self.test_db
        init_db()

    def tearDown(self):
        settings.DATABASE_PATH = self.old_db_path
        if hasattr(self, "temp_dir") and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_database_schema_and_idempotence(self):
        # Calling init_db() a second time should be idempotent without error
        init_db()
        with get_connection() as conn:
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            names = {r["name"] for r in tables}
            required = {
                "users", "preferences", "face_embeddings", "wardrobe",
                "hairstyles", "clothing", "outfits", "reminders",
                "settings", "schedules", "outfit_log", "style_events"
            }
            for table in required:
                self.assertIn(table, names, f"Table {table} missing from SQLite schema")

    def test_user_repository_crud(self):
        # 1. Create user
        UserRepository.create_or_update(
            user_id="user_test_1",
            name="Alice",
            preferred_style="minimalist",
            hair_preference="fade",
            temperature_unit="F",
        )
        user = UserRepository.get("user_test_1")
        self.assertIsNotNone(user)
        self.assertEqual(user["name"], "Alice")
        self.assertEqual(user["preferred_style"], "minimalist")
        self.assertEqual(user["hair_preference"], "fade")
        self.assertEqual(user["temperature_unit"], "F")

        # 2. Update existing user
        UserRepository.create_or_update(
            user_id="user_test_1",
            name="Alice Cooper",
            preferred_style="rocker",
            hair_preference="long",
            temperature_unit="C",
        )
        updated = UserRepository.get("user_test_1")
        self.assertEqual(updated["name"], "Alice Cooper")
        self.assertEqual(updated["preferred_style"], "rocker")

        # 3. List all
        UserRepository.create_or_update("user_test_2", "Bob")
        users = UserRepository.list_all()
        user_ids = [u["id"] for u in users]
        self.assertIn("user_test_1", user_ids)
        self.assertIn("user_test_2", user_ids)

        # 4. Delete
        UserRepository.delete("user_test_1")
        self.assertIsNone(UserRepository.get("user_test_1"))

    def test_settings_repository(self):
        # Default value returned when key absent
        self.assertIsNone(SettingsRepository.get("non_existent_key"))
        self.assertEqual(SettingsRepository.get("non_existent_key", default="fallback"), "fallback")

        # Set and retrieve
        SettingsRepository.set("mirror_brightness", "85")
        self.assertEqual(SettingsRepository.get("mirror_brightness"), "85")

        # Overwrite value
        SettingsRepository.set("mirror_brightness", "100")
        self.assertEqual(SettingsRepository.get("mirror_brightness"), "100")

    def test_reminder_repository_crud(self):
        UserRepository.create_or_update("user_rem", "Rem User")
        ReminderRepository.create("user_rem", "Buy Milk", "2026-10-25T09:00:00")
        ReminderRepository.create("user_rem", "Dentist Appointment", "2026-10-26T14:00:00")

        # Active reminders
        active = ReminderRepository.list_for_user("user_rem")
        self.assertEqual(len(active), 2)
        titles = [r["title"] for r in active]
        self.assertIn("Buy Milk", titles)
        self.assertIn("Dentist Appointment", titles)

        # Complete one reminder
        rem_id = active[0]["id"]
        ReminderRepository.complete(rem_id)

        # Now only 1 active reminder remains
        active_after = ReminderRepository.list_for_user("user_rem")
        self.assertEqual(len(active_after), 1)

        # Include completed
        all_rem = ReminderRepository.list_for_user("user_rem", include_completed=True)
        self.assertEqual(len(all_rem), 2)

        # Delete reminder
        ReminderRepository.delete(all_rem[1]["id"])
        remaining = ReminderRepository.list_for_user("user_rem", include_completed=True)
        self.assertEqual(len(remaining), 1)

    def test_schedule_repository_crud(self):
        UserRepository.create_or_update("user_sched", "Sched User")
        s1 = ScheduleRepository.add("user_sched", "Team Standup", "09:30")
        s2 = ScheduleRepository.add("user_sched", "Architecture Review", "11:00")
        s3 = ScheduleRepository.add("user_sched", "Lunch with Mentor", "12:30")

        items = ScheduleRepository.list_for_user("user_sched")
        self.assertEqual(len(items), 3)
        self.assertEqual(items[0]["title"], "Team Standup")
        self.assertEqual(items[1]["time"], "11:00")

        # Delete specific item
        ScheduleRepository.delete(s2)
        items_after_del = ScheduleRepository.list_for_user("user_sched")
        self.assertEqual(len(items_after_del), 2)
        self.assertNotIn("Architecture Review", [i["title"] for i in items_after_del])

        # Clear all for user
        ScheduleRepository.clear_for_user("user_sched")
        items_empty = ScheduleRepository.list_for_user("user_sched")
        self.assertEqual(len(items_empty), 0)

    def test_wardrobe_repository_crud(self):
        UserRepository.create_or_update("user_ward", "Wardrobe User")
        item_id = WardrobeRepository.add_item(
            user_id="user_ward",
            name="Navy Blazer",
            category="outerwear",
            color="Navy Blue",
            weather="cool",
            temperature_min=10.0,
            temperature_max=22.0,
            occasion="business",
            image_filename="navy_blazer.jpg"
        )
        self.assertIsInstance(item_id, int)

        # Get item
        item = WardrobeRepository.get_item(item_id)
        self.assertIsNotNone(item)
        self.assertEqual(item["name"], "Navy Blazer")
        self.assertEqual(item["color"], "Navy Blue")
        self.assertEqual(item["active"], 1)
        self.assertEqual(item["times_worn"], 0)

        # Update item
        WardrobeRepository.update_item(item_id, name="Tailored Navy Blazer", occasion="formal")
        item_updated = WardrobeRepository.get_item(item_id)
        self.assertEqual(item_updated["name"], "Tailored Navy Blazer")
        self.assertEqual(item_updated["occasion"], "formal")

        # Mark worn (idempotent for same date)
        today_str = date.today().isoformat()
        WardrobeRepository.mark_worn(item_id, today_str)
        item_worn = WardrobeRepository.get_item(item_id)
        self.assertEqual(item_worn["times_worn"], 1)
        self.assertEqual(item_worn["last_worn"], today_str)

        # Calling mark_worn again on the same date should not increment times_worn
        WardrobeRepository.mark_worn(item_id, today_str)
        item_worn_again = WardrobeRepository.get_item(item_id)
        self.assertEqual(item_worn_again["times_worn"], 1)

        # Deactivate and activate
        WardrobeRepository.deactivate(item_id)
        self.assertEqual(len(WardrobeRepository.list_for_user("user_ward", active_only=True)), 0)
        self.assertEqual(len(WardrobeRepository.list_for_user("user_ward", active_only=False)), 1)

        WardrobeRepository.activate(item_id)
        self.assertEqual(len(WardrobeRepository.list_for_user("user_ward", active_only=True)), 1)

        # Delete item
        WardrobeRepository.delete_item(item_id)
        self.assertIsNone(WardrobeRepository.get_item(item_id))

    def test_wardrobe_seed_starter_wardrobe(self):
        UserRepository.create_or_update("seed_user", "Seed User")
        count = WardrobeRepository.seed_starter_wardrobe("seed_user")
        self.assertEqual(count, 11)

        items = WardrobeRepository.list_for_user("seed_user")
        self.assertEqual(len(items), 11)

        # Seeding a second time must be a no-op (return 0)
        count_repeat = WardrobeRepository.seed_starter_wardrobe("seed_user")
        self.assertEqual(count_repeat, 0)
        self.assertEqual(len(WardrobeRepository.list_for_user("seed_user")), 11)

    def test_outfit_log_repository(self):
        UserRepository.create_or_update("log_user", "Log User")
        today_str = date.today().isoformat()
        OutfitLogRepository.log_outfit(
            user_id="log_user",
            date=today_str,
            top_id=101,
            bottom_id=202,
            footwear_id=303,
            outerwear_id=404,
            temperature=22.5,
            weather_condition="partly-cloudy"
        )

        today_outfit = OutfitLogRepository.get_today("log_user")
        self.assertIsNotNone(today_outfit)
        self.assertEqual(today_outfit["top_id"], 101)
        self.assertEqual(today_outfit["bottom_id"], 202)
        self.assertEqual(today_outfit["temperature"], 22.5)

        # Overwrite on the same date should update, not duplicate
        OutfitLogRepository.log_outfit(
            user_id="log_user",
            date=today_str,
            top_id=102,
            bottom_id=202,
            footwear_id=303,
            outerwear_id=None,
            temperature=23.0,
            weather_condition="sunny"
        )
        today_updated = OutfitLogRepository.get_today("log_user")
        self.assertEqual(today_updated["top_id"], 102)
        self.assertIsNone(today_updated["outerwear_id"])

        recent = OutfitLogRepository.get_recent("log_user", days=7)
        self.assertEqual(len(recent), 1)

    def test_style_memory_repository(self):
        UserRepository.create_or_update("style_user", "Style User")
        t_id = WardrobeRepository.add_item("style_user", "White Linen Shirt", "top", "White")
        b_id = WardrobeRepository.add_item("style_user", "Navy Chinos", "bottom", "Navy Blue")

        # Record events
        StyleMemoryRepository.record("style_user", "worn", [t_id, b_id])
        StyleMemoryRepository.record("style_user", "liked", [t_id])

        # Unsupported event type raises ValueError
        with self.assertRaises(ValueError):
            StyleMemoryRepository.record("style_user", "invalid_action", [t_id])

        # Empty item_ids raises ValueError
        with self.assertRaises(ValueError):
            StyleMemoryRepository.record("style_user", "worn", [])

        events = StyleMemoryRepository.get_events("style_user", days=30)
        self.assertEqual(len(events), 2)

        # Verify memory scores
        mem = StyleMemoryRepository.get_memory("style_user")
        self.assertIn("scores", mem)
        self.assertIn(t_id, mem["scores"])
        self.assertGreater(mem["scores"][t_id], 0.0)

        # Evolution summary
        evo = StyleMemoryRepository.get_evolution("style_user")
        self.assertIn("summary", evo)
        self.assertIn("last_30_days", evo)
        self.assertEqual(evo["last_30_days"]["wear_events"], 1)


if __name__ == "__main__":
    unittest.main()
