"""
app/calendar/calendar_service.py — Calendar & schedule resolution.

Resolves today's schedule for the active recognized user by combining:
1. Profiles defined in data/profiles.json (from face registration)
2. Active reminders in SQLite (reminders table)
3. Smart default agenda for guest users
"""

import datetime
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

from app.config.settings import settings
from app.database.repositories import ReminderRepository, ScheduleRepository

logger = logging.getLogger("reflectai.calendar")


class CalendarService:
    @staticmethod
    def _load_profiles() -> Dict[str, Any]:
        profiles_path = settings.DATA_DIR / "profiles.json"
        if profiles_path.exists():
            try:
                with open(profiles_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not read profiles.json: {e}")
        return {}

    @classmethod
    def get_events_for_user(cls, user_id: str, target_date: Optional[str] = None) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        user_key = (user_id or "").lower().strip()
        if not target_date:
            target_date = datetime.date.today().isoformat()

        # 1. Look up user-fed schedules from SQLite database for target_date
        try:
            db_schedules = ScheduleRepository.list_for_user(user_key, target_date=target_date)
            for item in db_schedules:
                events.append({
                    "id": item.get("id"),
                    "time": item.get("time") or "Today",
                    "title": item.get("title", ""),
                    "date": item.get("event_date") or target_date,
                    "type": "schedule",
                })
        except Exception as e:
            logger.warning(f"Error querying schedules for {user_key}: {e}")

        # 2. Look up active reminders in database
        try:
            db_reminders = ReminderRepository.list_for_user(user_key, include_completed=False)
            for reminder in db_reminders:
                events.append({
                    "id": reminder.get("id"),
                    "time": cls._format_time_or_default(reminder.get("datetime")),
                    "title": reminder.get("title", ""),
                    "date": target_date,
                    "type": "reminder",
                })
        except Exception as e:
            logger.warning(f"Error querying reminders for {user_key}: {e}")

        # 3. Look up user in profiles.json if custom entries were set
        profiles = cls._load_profiles()
        user_profile = profiles.get(user_key)

        if user_profile and "calendar" in user_profile:
            raw_entries = user_profile["calendar"]
            for entry in raw_entries:
                parsed = cls._parse_event_string(entry)
                if parsed and parsed.get("title"):
                    if not any(e["title"].lower() == parsed["title"].lower() for e in events):
                        parsed["date"] = target_date
                        events.append(parsed)

        return events

    @classmethod
    def add_event_for_user(cls, user_id: str, title: str, time_str: str, event_date: Optional[str] = None) -> int:
        user_key = (user_id or "").lower().strip()
        return ScheduleRepository.add(user_key, title, time_str, event_date=event_date)

    @classmethod
    def delete_event(cls, event_id: int):
        ScheduleRepository.delete(event_id)

    @classmethod
    def clear_events_for_user(cls, user_id: str, target_date: Optional[str] = None):
        user_key = (user_id or "").lower().strip()
        ScheduleRepository.clear_for_user(user_key, target_date=target_date)

    @staticmethod
    def _parse_event_string(entry: str) -> Dict[str, str]:
        """Parses strings like '10:30 AM · Project Review' or '4:00 PM * Gym'"""
        if not entry:
            return {"time": "Today", "title": ""}

        # Split on ·, *, -, or |
        parts = re.split(r"\s*[·\*\-\|]\s*", entry, maxsplit=1)
        if len(parts) == 2:
            return {"time": parts[0].strip(), "title": parts[1].strip()}

        return {"time": "Today", "title": entry.strip()}

    @staticmethod
    def _format_time_or_default(datetime_str: str) -> str:
        if not datetime_str:
            return "Reminder"
        # If ISO format (e.g. 2026-09-20T14:30:00), extract time
        if "T" in datetime_str:
            time_part = datetime_str.split("T")[1][:5]
            return time_part
        return datetime_str
