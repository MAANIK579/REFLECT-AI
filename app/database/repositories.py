"""
app/database/repositories.py — repository layer.

Per the spec: "Keep database access behind a service/repository layer."
Other modules call these functions; nothing else touches sqlite directly.
"""

import datetime
import json
from typing import Any, Dict, List, Optional

from app.database.database import get_connection


class UserRepository:
    @staticmethod
    def create_or_update(user_id: str, name: str, preferred_style: str = None,
                          hair_preference: str = None, temperature_unit: str = "C"):
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO users (id, name, preferred_style, hair_preference, temperature_unit)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    preferred_style=excluded.preferred_style,
                    hair_preference=excluded.hair_preference,
                    temperature_unit=excluded.temperature_unit
                """,
                (user_id, name, preferred_style, hair_preference, temperature_unit),
            )

    @staticmethod
    def get(user_id: str):
        with get_connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return dict(row) if row else None

    @staticmethod
    def list_all():
        with get_connection() as conn:
            rows = conn.execute("SELECT * FROM users").fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def delete(user_id: str):
        with get_connection() as conn:
            conn.execute("DELETE FROM users WHERE id = ?", (user_id,))


class SettingsRepository:
    """Simple key-value store for system state, e.g. privacy mode."""

    @staticmethod
    def set(key: str, value: str):
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (key, value),
            )

    @staticmethod
    def get(key: str, default: str = None):
        with get_connection() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else default


class ReminderRepository:
    @staticmethod
    def create(user_id: str, title: str, datetime_str: str):
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO reminders (user_id, title, datetime) VALUES (?, ?, ?)",
                (user_id, title, datetime_str),
            )

    @staticmethod
    def list_for_user(user_id: str, include_completed: bool = False):
        query = "SELECT * FROM reminders WHERE user_id = ?"
        if not include_completed:
            query += " AND completed = 0"
        with get_connection() as conn:
            rows = conn.execute(query, (user_id,)).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def complete(reminder_id: int):
        with get_connection() as conn:
            conn.execute("UPDATE reminders SET completed = 1 WHERE id = ?", (reminder_id,))

    @staticmethod
    def delete(reminder_id: int):
        with get_connection() as conn:
            conn.execute("DELETE FROM reminders WHERE id = ?", (reminder_id,))


class ScheduleRepository:
    """CRUD for daily schedule items fed by users with daily refresh."""

    @staticmethod
    def add(user_id: str, title: str, time_str: str, event_date: Optional[str] = None) -> int:
        if not event_date:
            event_date = datetime.date.today().isoformat()
        with get_connection() as conn:
            cursor = conn.execute(
                "INSERT INTO schedules (user_id, title, time, event_date) VALUES (?, ?, ?, ?)",
                (user_id, title, time_str, event_date),
            )
            return cursor.lastrowid

    @staticmethod
    def list_for_user(user_id: str, target_date: Optional[str] = None) -> List[Dict[str, Any]]:
        if not target_date:
            target_date = datetime.date.today().isoformat()
        with get_connection() as conn:
            rows = conn.execute(
                """SELECT * FROM schedules 
                   WHERE user_id = ? 
                     AND (event_date = ? OR (event_date IS NULL AND date(created_at) = ?))
                   ORDER BY id ASC""",
                (user_id, target_date, target_date),
            ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def delete(schedule_id: int):
        with get_connection() as conn:
            conn.execute("DELETE FROM schedules WHERE id = ?", (schedule_id,))

    @staticmethod
    def clear_for_user(user_id: str, target_date: Optional[str] = None):
        if not target_date:
            target_date = datetime.date.today().isoformat()
        with get_connection() as conn:
            conn.execute(
                """DELETE FROM schedules 
                   WHERE user_id = ? 
                     AND (event_date = ? OR (event_date IS NULL AND date(created_at) = ?))""",
                (user_id, target_date, target_date),
            )


class WardrobeRepository:
    """CRUD for user wardrobe items — their actual, photographed clothes."""

    @staticmethod
    def add_item(user_id: str, name: str, category: str, color: str = None,
                 weather: str = "any", temperature_min: float = None,
                 temperature_max: float = None, occasion: str = "casual",
                 image_filename: str = None) -> int:
        with get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO wardrobe
                    (user_id, name, category, color, weather, temperature_min,
                     temperature_max, occasion, image_filename)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, name, category, color, weather, temperature_min,
                 temperature_max, occasion, image_filename),
            )
            return cursor.lastrowid

    @staticmethod
    def get_item(item_id: int):
        with get_connection() as conn:
            row = conn.execute("SELECT * FROM wardrobe WHERE id = ?", (item_id,)).fetchone()
            return dict(row) if row else None

    @staticmethod
    def list_for_user(user_id: str, category: str = None, active_only: bool = True):
        query = "SELECT * FROM wardrobe WHERE user_id = ?"
        params = [user_id]
        if active_only:
            query += " AND active = 1"
        if category:
            query += " AND category = ?"
            params.append(category)
        query += " ORDER BY created_at DESC"
        with get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def update_item(item_id: int, **fields):
        allowed = {"name", "category", "color", "weather", "temperature_min",
                    "temperature_max", "occasion", "image_filename", "active",
                    "times_worn", "last_worn"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [item_id]
        with get_connection() as conn:
            conn.execute(f"UPDATE wardrobe SET {set_clause} WHERE id = ?", values)

    @staticmethod
    def mark_worn(item_id: int, date: str):
        with get_connection() as conn:
            # Only increment if it hasn't already been marked worn on this exact date
            conn.execute(
                """
                UPDATE wardrobe 
                SET times_worn = times_worn + 1, last_worn = ? 
                WHERE id = ? AND (last_worn IS NULL OR last_worn != ?)
                """,
                (date, item_id, date),
            )

    @staticmethod
    def deactivate(item_id: int):
        with get_connection() as conn:
            conn.execute("UPDATE wardrobe SET active = 0 WHERE id = ?", (item_id,))

    @staticmethod
    def activate(item_id: int):
        with get_connection() as conn:
            conn.execute("UPDATE wardrobe SET active = 1 WHERE id = ?", (item_id,))

    @staticmethod
    def delete_item(item_id: int):
        with get_connection() as conn:
            conn.execute("DELETE FROM wardrobe WHERE id = ?", (item_id,))

    @staticmethod
    def seed_starter_wardrobe(user_id: str) -> int:
        """Seed a clean, versatile starter wardrobe for a user if their closet is empty."""
        starter_items = [
            {"name": "White Oxford Shirt", "category": "top", "color": "White", "weather": "warm", "occasion": "business", "image_filename": "white_oxford_shirt.svg"},
            {"name": "Navy Blue Polo", "category": "top", "color": "Navy Blue", "weather": "warm", "occasion": "casual", "image_filename": "navy_blue_polo.svg"},
            {"name": "Black Crewneck T-Shirt", "category": "top", "color": "Black", "weather": "warm", "occasion": "casual", "image_filename": "black_crewneck_tshirt.svg"},
            {"name": "Grey Knit Sweater", "category": "top", "color": "Grey", "weather": "cool", "occasion": "casual", "image_filename": "grey_knit_sweater.svg"},
            {"name": "Classic Blue Denim Jeans", "category": "bottom", "color": "Blue", "weather": "any", "occasion": "casual", "image_filename": "blue_denim_jeans.svg"},
            {"name": "Charcoal Grey Trousers", "category": "bottom", "color": "Charcoal", "weather": "any", "occasion": "business", "image_filename": "charcoal_grey_trousers.svg"},
            {"name": "Beige Chinos", "category": "bottom", "color": "Beige", "weather": "warm", "occasion": "casual", "image_filename": "beige_chinos.svg"},
            {"name": "Dark Navy Bomber Jacket", "category": "outerwear", "color": "Navy Blue", "weather": "cool", "occasion": "casual", "image_filename": "navy_bomber_jacket.svg"},
            {"name": "Black Tailored Blazer", "category": "outerwear", "color": "Black", "weather": "cool", "occasion": "business", "image_filename": "black_tailored_blazer.svg"},
            {"name": "White Minimalist Sneakers", "category": "footwear", "color": "White", "weather": "any", "occasion": "casual", "image_filename": "white_minimalist_sneakers.svg"},
            {"name": "Dark Brown Leather Loafers", "category": "footwear", "color": "Brown", "weather": "any", "occasion": "business", "image_filename": "dark_brown_leather_loafers.svg"},
        ]
        with get_connection() as conn:
            existing = conn.execute("SELECT count(*) as c FROM wardrobe WHERE user_id = ?", (user_id,)).fetchone()
            if existing and existing["c"] > 0:
                return 0
            for item in starter_items:
                conn.execute(
                    """
                    INSERT INTO wardrobe (user_id, name, category, color, weather, occasion, image_filename, active)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (user_id, item["name"], item["category"], item["color"], item["weather"], item["occasion"], item.get("image_filename")),
                )
            return len(starter_items)


class OutfitLogRepository:
    """Tracks which outfit was recommended each day to avoid repeats."""

    @staticmethod
    def log_outfit(user_id: str, date: str, top_id: int = None,
                   bottom_id: int = None, footwear_id: int = None,
                   outerwear_id: int = None, temperature: float = None,
                   weather_condition: str = None):
        with get_connection() as conn:
            # Replace if already logged today
            conn.execute("DELETE FROM outfit_log WHERE user_id = ? AND date = ?",
                         (user_id, date))
            conn.execute(
                """
                INSERT INTO outfit_log
                    (user_id, date, top_id, bottom_id, footwear_id,
                     outerwear_id, temperature, weather_condition)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, date, top_id, bottom_id, footwear_id,
                 outerwear_id, temperature, weather_condition),
            )

    @staticmethod
    def get_today(user_id: str):
        from datetime import date
        today = date.today().isoformat()
        with get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM outfit_log WHERE user_id = ? AND date = ?",
                (user_id, today),
            ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def get_recent(user_id: str, days: int = 7):
        from datetime import date, timedelta
        cutoff = (date.today() - timedelta(days=days)).isoformat()
        with get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM outfit_log WHERE user_id = ? AND date >= ? ORDER BY date DESC",
                (user_id, cutoff),
            ).fetchall()
            return [dict(r) for r in rows]


class StyleMemoryRepository:
    """Stores explicit wear and feedback events, separate from generated recommendations."""

    EVENT_TYPES = {"worn", "liked", "disliked"}

    @staticmethod
    def record(user_id: str, event_type: str, item_ids):
        if event_type not in StyleMemoryRepository.EVENT_TYPES:
            raise ValueError("Unsupported style event")
        clean_ids = sorted({int(item_id) for item_id in item_ids})
        if not clean_ids:
            raise ValueError("At least one wardrobe item is required")
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO style_events (user_id, event_type, item_ids) VALUES (?, ?, ?)",
                (user_id, event_type, json.dumps(clean_ids)),
            )

    @staticmethod
    def get_events(user_id: str, days: int = 90, offset_days: int = 0):
        lower_bound = f"-{days + offset_days} days"
        with get_connection() as conn:
            if offset_days:
                rows = conn.execute(
                    "SELECT * FROM style_events WHERE user_id = ? AND created_at >= datetime('now', ?) AND created_at < datetime('now', ?) ORDER BY created_at DESC",
                    (user_id, lower_bound, f"-{offset_days} days"),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM style_events WHERE user_id = ? AND created_at >= datetime('now', ?) ORDER BY created_at DESC",
                    (user_id, lower_bound),
                ).fetchall()
        events = []
        for row in rows:
            event = dict(row)
            try:
                event["item_ids"] = json.loads(event["item_ids"])
            except (TypeError, json.JSONDecodeError):
                event["item_ids"] = []
            events.append(event)
        return events

    @staticmethod
    def get_memory(user_id: str):
        from collections import defaultdict

        scores = defaultdict(float)
        latest_worn = {}
        for event in StyleMemoryRepository.get_events(user_id, days=90):
            for item_id in event["item_ids"]:
                if event["event_type"] == "worn":
                    scores[item_id] = min(0.4, scores[item_id] + 0.08)
                    latest_worn.setdefault(item_id, event["created_at"][:10])
                elif event["event_type"] == "liked":
                    scores[item_id] = min(0.8, scores[item_id] + 0.45)
                elif event["event_type"] == "disliked":
                    scores[item_id] = max(-1.0, scores[item_id] - 0.75)
        return {"scores": dict(scores), "latest_worn": latest_worn}

    @staticmethod
    def get_evolution(user_id: str):
        from collections import Counter
        from datetime import datetime, timedelta

        recent_events = StyleMemoryRepository.get_events(user_id, days=30)
        previous_events = StyleMemoryRepository.get_events(user_id, days=30, offset_days=30)

        def summarize(events):
            colors = Counter()
            categories = Counter()
            worn_events = 0
            for event in events:
                if event["event_type"] != "worn":
                    continue
                worn_events += 1
                for item_id in event["item_ids"]:
                    item = WardrobeRepository.get_item(item_id)
                    if item:
                        if item.get("color"):
                            colors[item["color"].title()] += 1
                        if item.get("category"):
                            categories[item["category"].title()] += 1
            return {
                "wear_events": worn_events,
                "colors": colors,
                "categories": categories,
            }

        current = summarize(recent_events)
        previous = summarize(previous_events)
        favorite_color = current["colors"].most_common(1)
        favorite_category = current["categories"].most_common(1)
        if current["wear_events"]:
            summary = f"You logged {current['wear_events']} outfits in the last 30 days."
            if favorite_color:
                summary += f" {favorite_color[0][0]} is your most-worn color."
            if favorite_category:
                summary += f" You wore {favorite_category[0][0].lower()} pieces most."
            if current["wear_events"] > previous["wear_events"]:
                summary += " You're logging outfits more often than last month."
            elif current["wear_events"] < previous["wear_events"]:
                summary += " Your outfit logging has slowed compared with last month."
        else:
            summary = "Your style timeline starts when you log outfits you actually wear."

        return {
            "summary": summary,
            "last_30_days": {
                "wear_events": current["wear_events"],
                "top_colors": [{"name": name, "count": count} for name, count in current["colors"].most_common(3)],
                "top_categories": [{"name": name, "count": count} for name, count in current["categories"].most_common(3)],
            },
            "previous_30_days": {"wear_events": previous["wear_events"]},
        }


class VoiceLogRepository:
    """Stores and retrieves voice assistant interactions in the database."""

    @staticmethod
    def add(user_id: str, query: str, reply: str, intent: str = "general", confidence: float = 1.0) -> int:
        with get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO voice_logs (user_id, query, reply, intent, confidence)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id or "guest", query, reply, intent, confidence),
            )
            return cursor.lastrowid

    @staticmethod
    def get_recent(user_id: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        with get_connection() as conn:
            if user_id and user_id.lower() not in ("all", "none"):
                rows = conn.execute(
                    """
                    SELECT id, user_id, query, reply, intent, confidence, flagged, created_at
                    FROM voice_logs
                    WHERE user_id = ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (user_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, user_id, query, reply, intent, confidence, flagged, created_at
                    FROM voice_logs
                    ORDER BY id DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    @staticmethod
    def get_last(user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with get_connection() as conn:
            if user_id and user_id.lower() not in ("all", "none"):
                row = conn.execute(
                    """
                    SELECT id, user_id, query, reply, intent, confidence, flagged, created_at
                    FROM voice_logs
                    WHERE user_id = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (user_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT id, user_id, query, reply, intent, confidence, flagged, created_at
                    FROM voice_logs
                    ORDER BY id DESC LIMIT 1
                    """
                ).fetchone()
            return dict(row) if row else None

    @staticmethod
    def flag_latest(user_id: Optional[str] = None) -> bool:
        with get_connection() as conn:
            last = VoiceLogRepository.get_last(user_id)
            if not last:
                return False
            conn.execute("UPDATE voice_logs SET flagged = 1 WHERE id = ?", (last["id"],))
            return True

    @staticmethod
    def clear(user_id: Optional[str] = None):
        with get_connection() as conn:
            if user_id and user_id.lower() not in ("all", "none"):
                conn.execute("DELETE FROM voice_logs WHERE user_id = ?", (user_id,))
            else:
                conn.execute("DELETE FROM voice_logs")

    @staticmethod
    def count(user_id: Optional[str] = None) -> int:
        with get_connection() as conn:
            if user_id and user_id.lower() not in ("all", "none"):
                row = conn.execute("SELECT COUNT(*) AS c FROM voice_logs WHERE user_id = ?", (user_id,)).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS c FROM voice_logs").fetchone()
            return row["c"] if row else 0
