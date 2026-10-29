"""
app/assistant/brain.py — Centralized Voice Brain & Database Knowledge Hub for ReflectAI.

Connects the voice assistant to *everything* across ReflectAI:
- User profile & preferences (users, preferences, profiles.json)
- Reminders (reminders table — add, list, delete, complete)
- Wardrobe & Outfits (wardrobe, outfit_log, OutfitEngine — counts, wear stats, recommendations)
- ESP32 Telemetry (temperature, humidity, motion, light, connection status)
- Live Camera Vision (MirrorStylist detected clothing, GroomingClassifier hair/skin/beard analysis)
- Live Weather (WeatherService outdoor conditions, high/low, rain forecast)
- Calendar & Schedule (CalendarService events today)
- System Settings & Privacy (SettingsRepository privacy_mode toggle, active user switching, user list)

Uses a Hybrid Architecture:
1. Fast-Path Action & Exact Query Engine (deterministic, 0ms LLM latency, zero hallucination)
2. Dynamic Knowledge Grounding + Local LLM (for open-ended conversational reasoning)
"""

import json
import logging
import os
import re
import sys
from datetime import datetime, date, timedelta
from typing import Any, Dict, List, Optional, Tuple

from app.calendar import CalendarService
from app.config.settings import settings
from app.database.repositories import (
    OutfitLogRepository,
    ReminderRepository,
    ScheduleRepository,
    SettingsRepository,
    UserRepository,
    VoiceLogRepository,
    WardrobeRepository,
)
from app.recommendations import OutfitEngine
from app.weather import WeatherService

logger = logging.getLogger("reflectai.voice_brain")

# LLM singleton if llama-cpp is loaded locally
_local_llm = None
_local_llm_attempted = False


def _get_local_llm():
    global _local_llm, _local_llm_attempted
    if _local_llm is not None:
        return _local_llm
    if _local_llm_attempted:
        return None

    _local_llm_attempted = True
    try:
        from llama_cpp import Llama

        if sys.platform.startswith("linux"):
            candidates = [
                settings.PROJECT_ROOT / "voice_engine" / "qwen2.5-0.5b-instruct-q4_k_m.gguf",
                settings.PROJECT_ROOT / "voice_engine" / "qwen2.5-1.5b-instruct-q4_k_m.gguf",
                settings.PROJECT_ROOT / "voice_engine" / "qwen2.5-3b-instruct-q4_k_m.gguf",
            ]
        else:
            candidates = [
                settings.PROJECT_ROOT / "voice_engine" / "qwen2.5-1.5b-instruct-q4_k_m.gguf",
                settings.PROJECT_ROOT / "voice_engine" / "qwen2.5-0.5b-instruct-q4_k_m.gguf",
                settings.PROJECT_ROOT / "voice_engine" / "qwen2.5-3b-instruct-q4_k_m.gguf",
            ]
        chosen = None
        for c in candidates:
            if c.exists() and c.stat().st_size > 100 * 1024 * 1024:
                chosen = c
                break

        if chosen:
            logger.info(f"Loading local LLM for VoiceBrain: {chosen.name}")
            _local_llm = Llama(
                model_path=str(chosen),
                n_ctx=1024,
                n_threads=3 if sys.platform.startswith("linux") else 4,
                verbose=False,
            )
            return _local_llm
    except Exception as e:
        logger.warning(f"Could not initialize local LLM in VoiceBrain: {e}")
    return None


class VoiceBrain:
    @classmethod
    def get_knowledge_snapshot(
        cls,
        user_id: Optional[str] = None,
        esp32_data: Optional[Dict[str, Any]] = None,
        stylist_data: Optional[Dict[str, Any]] = None,
        grooming_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Gathers a complete, live snapshot of everything across ReflectAI:
        User, registered users, reminders, wardrobe, outfit log, ESP32, vision, weather, calendar, settings.
        """
        if not user_id:
            user_id = SettingsRepository.get("active_user", default="guest")
        user_id = (user_id or "guest").strip()

        # 1. User Profile & Registered Users
        user = UserRepository.get(user_id)
        user_name = user["name"] if user else user_id.title()
        all_users = UserRepository.list_all()

        profiles_file = settings.DATA_DIR / "profiles.json"
        profile_json = {}
        if profiles_file.exists():
            try:
                with open(profiles_file, "r", encoding="utf-8") as f:
                    profile_json = json.load(f).get(user_id.lower(), {})
            except Exception:
                pass

        user_info = {
            "id": user_id,
            "name": user_name,
            "preferred_style": (user.get("preferred_style") if user else None) or "Casual",
            "hair_preference": (user.get("hair_preference") if user else None) or profile_json.get("hair", ""),
            "temperature_unit": (user.get("temperature_unit") if user else None) or "C",
            "created_at": user.get("created_at") if user else None,
            "favorite_pieces": profile_json.get("outfit", []),
        }

        # 2. Reminders
        reminders_active = ReminderRepository.list_for_user(user_id, include_completed=False)
        reminders_all = ReminderRepository.list_for_user(user_id, include_completed=True)
        reminders_completed = [r for r in reminders_all if r.get("completed")]

        # 3. Wardrobe Inventory
        wardrobe_items = WardrobeRepository.list_for_user(user_id, active_only=True)
        categories = {}
        colors = set()
        most_worn_item = None
        max_worn = -1

        for item in wardrobe_items:
            cat = (item.get("category") or "other").lower()
            categories[cat] = categories.get(cat, 0) + 1
            if item.get("color"):
                colors.add(item["color"].title())
            times = item.get("times_worn") or 0
            if times > max_worn:
                max_worn = times
                most_worn_item = item

        # 4. Outfits & History
        today_recommendation = {}
        try:
            today_recommendation = OutfitEngine.recommend(user_id)
        except Exception as e:
            logger.warning(f"Error computing outfit recommendation: {e}")

        recent_outfit_logs = []
        try:
            recent_outfit_logs = OutfitLogRepository.get_recent(user_id, days=7)
        except Exception:
            pass

        # 5. Outdoor Weather
        weather = {}
        try:
            weather = WeatherService.get_weather()
        except Exception:
            pass

        # 6. ESP32 Room Climate
        esp32 = esp32_data or {}

        # 7. Calendar
        calendar_events = []
        try:
            calendar_events = CalendarService.get_events_for_user(user_id)
        except Exception:
            pass

        # 8. Live Vision
        vision = {
            "stylist": stylist_data or {},
            "grooming": grooming_data or {},
        }

        # 9. System Settings
        privacy_mode = SettingsRepository.get("privacy_mode", default="false") == "true"
        active_user_setting = SettingsRepository.get("active_user", default="guest")

        return {
            "active_user": user_info,
            "registered_users": [u["name"] for u in all_users],
            "reminders": {
                "active": reminders_active,
                "completed": reminders_completed,
            },
            "wardrobe": {
                "total_items": len(wardrobe_items),
                "items": wardrobe_items,
                "category_counts": categories,
                "colors": sorted(list(colors)),
                "most_worn": most_worn_item,
            },
            "outfit": {
                "recommendation": today_recommendation,
                "recent_history": recent_outfit_logs,
            },
            "esp32": esp32,
            "weather": weather,
            "calendar": calendar_events,
            "vision": vision,
            "system": {
                "privacy_mode": privacy_mode,
                "active_user_id": active_user_setting,
            },
            "timestamp": datetime.now().isoformat(),
        }

    @classmethod
    def execute_action_or_query(
        cls,
        query: str,
        user_id: Optional[str] = None,
        esp32_data: Optional[Dict[str, Any]] = None,
        stylist_data: Optional[Dict[str, Any]] = None,
        grooming_data: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Fast-Path Intent & Direct Database Action Router.
        Returns a dict {"reply": str, "action": str, "data": Any} if handled directly,
        or None if it should fall back to grounded LLM reasoning.
        """
        if not user_id:
            user_id = SettingsRepository.get("active_user", default="guest")
        q = query.strip().lower()
        # Clean punctuation for easier matching
        clean_q = re.sub(r"[^\w\s]", " ", q)
        clean_q = re.sub(r"\s+", " ", clean_q).strip()

        # ======================================================================
        # 1. REMINDERS ACTIONS & QUERIES
        # ======================================================================

        # 1A. Add Reminder
        # e.g.: "add reminder to buy groceries at 5 pm", "remind me to call mom at 3pm", "add reminder project work"
        m_add = (
            re.search(r"(?:add\s+reminder|remind\s+me)\s+(?:to\s+)?(.+?)\s+(?:at|for|by)\s+([0-9]{1,2}(?::[0-9]{2})?\s*(?:am|pm)?)", clean_q)
            or re.search(r"(?:add\s+reminder|remind\s+me)\s+(?:to\s+)?(.+)", clean_q)
        )
        if m_add and ("add reminder" in clean_q or "remind me" in clean_q):
            title = m_add.group(1).strip()
            time_str = m_add.group(2).strip() if len(m_add.groups()) > 1 and m_add.group(2) else "Today"
            # Filter out non-title words
            title = re.sub(r"^(please\s+|can\s+you\s+)", "", title).strip()
            if title:
                ReminderRepository.create(user_id, title.capitalize(), time_str)
                return {
                    "reply": f"I've added a reminder for {title.capitalize()} at {time_str}.",
                    "action": "add_reminder",
                    "data": {"title": title, "datetime": time_str, "user_id": user_id},
                }

        # 1B. Delete / Complete Reminder
        # e.g.: "delete reminder project work", "complete reminder buy milk", "mark reminder project work as done"
        m_del = re.search(r"(?:delete|remove|clear|cancel)\s+reminder\s+(.+)", clean_q)
        if m_del:
            target = m_del.group(1).strip().lower()
            reminders = ReminderRepository.list_for_user(user_id, include_completed=True)
            matched = next((r for r in reminders if target in r["title"].lower()), None)
            if matched:
                ReminderRepository.delete(matched["id"])
                return {
                    "reply": f"I have deleted the reminder: {matched['title']}.",
                    "action": "delete_reminder",
                    "data": matched,
                }
            return {
                "reply": f"I couldn't find a reminder matching '{target}'.",
                "action": "delete_reminder_not_found",
            }

        m_comp = re.search(r"(?:complete|mark|finish)\s+reminder\s+(.+?)(?:\s+as\s+done)?$", clean_q)
        if m_comp:
            target = m_comp.group(1).strip().lower()
            reminders = ReminderRepository.list_for_user(user_id, include_completed=False)
            matched = next((r for r in reminders if target in r["title"].lower()), None)
            if matched:
                ReminderRepository.complete(matched["id"])
                return {
                    "reply": f"I've marked your reminder '{matched['title']}' as completed.",
                    "action": "complete_reminder",
                    "data": matched,
                }
            return {
                "reply": f"I couldn't find a pending reminder matching '{target}'.",
                "action": "complete_reminder_not_found",
            }

        # 1C. List Reminders
        if any(p in clean_q for p in ["what are my reminders", "list my reminders", "do i have any reminders", "my reminders", "show reminders", "what tasks do i have"]):
            reminders = ReminderRepository.list_for_user(user_id, include_completed=False)
            if not reminders:
                return {
                    "reply": "You have no pending reminders.",
                    "action": "list_reminders",
                    "data": [],
                }
            if len(reminders) == 1:
                r = reminders[0]
                return {
                    "reply": f"You have 1 reminder: {r['title']} at {r['datetime']}.",
                    "action": "list_reminders",
                    "data": reminders,
                }
            rem_list = ", ".join([f"{r['title']} at {r['datetime']}" for r in reminders])
            return {
                "reply": f"You have {len(reminders)} reminders: {rem_list}.",
                "action": "list_reminders",
                "data": reminders,
            }

        # 1D. Add Schedule Event
        # e.g.: "add to schedule gym at 5 pm", "schedule team meeting at 10 am", "add event class at 9 am"
        m_sched = (
            re.search(r"(?:add\s+to\s+schedule|schedule|add\s+schedule|add\s+event)\s+(?:to\s+)?(.+?)\s+(?:at|for|by)\s+([0-9]{1,2}(?::[0-9]{2})?\s*(?:am|pm)?)", clean_q)
            or re.search(r"(?:add\s+to\s+schedule|add\s+schedule|add\s+event)\s+(?:to\s+)?(.+)", clean_q)
        )
        if m_sched and not ("what is" in clean_q or "what's" in clean_q or "show" in clean_q or "list" in clean_q):
            title = m_sched.group(1).strip()
            time_str = m_sched.group(2).strip() if len(m_sched.groups()) > 1 and m_sched.group(2) else "Today"
            title = re.sub(r"^(please\s+|can\s+you\s+)", "", title).strip()
            if title and title.lower() not in ("mode", "events", "calendar", "mirror"):
                from app.database.repositories import ScheduleRepository
                item_id = ScheduleRepository.add(user_id, title.title(), time_str)
                return {
                    "reply": f"I've added {title.title()} at {time_str} to your schedule.",
                    "action": "add_schedule",
                    "data": {"id": item_id, "title": title.title(), "time": time_str, "user_id": user_id},
                }

        # 1E. Clear / Delete from Schedule
        if any(p in clean_q for p in ["clear my schedule", "clear schedule", "delete all schedule", "delete my schedule"]):
            from app.database.repositories import ScheduleRepository
            ScheduleRepository.clear_for_user(user_id)
            return {
                "reply": "Your schedule for today has been cleared.",
                "action": "clear_schedule",
                "data": {"user_id": user_id},
            }

        # ======================================================================
        # 2. PRIVACY MODE CONTROL
        # ======================================================================
        if any(p in clean_q for p in ["turn on privacy mode", "enable privacy mode", "enable privacy", "privacy on", "turn privacy on"]):
            SettingsRepository.set("privacy_mode", "true")
            return {
                "reply": "Privacy mode is now enabled. Camera feeds and personal details are hidden.",
                "action": "set_privacy_mode",
                "data": {"privacy_mode": True},
            }

        if any(p in clean_q for p in ["turn off privacy mode", "disable privacy mode", "disable privacy", "privacy off", "turn privacy off"]):
            SettingsRepository.set("privacy_mode", "false")
            return {
                "reply": "Privacy mode is now disabled. Full smart mirror features are active.",
                "action": "set_privacy_mode",
                "data": {"privacy_mode": False},
            }

        if any(p in clean_q for p in ["is privacy mode on", "is privacy on", "privacy status", "check privacy"]):
            is_priv = SettingsRepository.get("privacy_mode", default="false") == "true"
            status_text = "enabled" if is_priv else "disabled"
            return {
                "reply": f"Privacy mode is currently {status_text}.",
                "action": "get_privacy_mode",
                "data": {"privacy_mode": is_priv},
            }

        # ======================================================================
        # 3. USER PROFILE & SWITCHING
        # ======================================================================

        # 3A. Switch User
        m_switch = re.search(r"(?:switch\s+(?:user\s+)?to|log\s*in\s+as)\s+([a-zA-Z0-9_\s]+)", clean_q)
        if m_switch:
            target_name = m_switch.group(1).strip()
            users = UserRepository.list_all()
            matched_user = next(
                (u for u in users if u["name"].lower() == target_name.lower() or u["id"].lower() == target_name.lower()),
                None
            )
            if matched_user:
                SettingsRepository.set("active_user", matched_user["id"])
                return {
                    "reply": f"Switched active user to {matched_user['name']}.",
                    "action": "switch_user",
                    "data": matched_user,
                }
            else:
                user_names = ", ".join([u["name"] for u in users])
                return {
                    "reply": f"I couldn't find user '{target_name}'. Available registered users are: {user_names}.",
                    "action": "switch_user_failed",
                }

        # 3B. Who is registered / List Users
        if any(p in clean_q for p in ["who is registered", "list all users", "list users", "registered users", "what users are on this mirror", "who has an account"]):
            users = UserRepository.list_all()
            user_names = ", ".join([u["name"] for u in users])
            return {
                "reply": f"The registered users on ReflectAI are: {user_names}.",
                "action": "list_users",
                "data": users,
            }

        # 3C. Delete User
        # e.g.: "delete user maanik", "remove user ayush"
        m_del_u = re.search(r"(?:delete|remove)\s+user\s+([a-zA-Z0-9_\s]+)", clean_q)
        if m_del_u:
            target_name = m_del_u.group(1).strip().lower()
            if target_name in ("guest", "default"):
                return {
                    "reply": "The default guest profile cannot be deleted.",
                    "action": "delete_user_failed",
                }
            users = UserRepository.list_all()
            matched_user = next(
                (u for u in users if u["name"].lower() == target_name or u["id"].lower() == target_name),
                None
            )
            if matched_user:
                uid = matched_user["id"]
                from app.dashboard.dashboard import api_user_delete
                api_user_delete(uid)
                return {
                    "reply": f"User {matched_user['name']} has been successfully deleted.",
                    "action": "delete_user",
                    "data": {"user_id": uid, "name": matched_user["name"]},
                }
            return {
                "reply": f"I couldn't find a user matching '{target_name}'.",
                "action": "delete_user_not_found",
            }

        # 3C. Who am I / Active User & Complete Knowledge Profile
        profile_triggers = [
            "who am i", "what is my name", "who is logged in", "who is the active user",
            "what is my profile", "tell me about myself", "what do you know about me",
            "tell me everything about me", "tell me about me", "do you know me", "my profile",
            "about myself", "about me", "mera naam"
        ]
        if any(p in clean_q for p in profile_triggers):
            user = UserRepository.get(user_id)
            name = user["name"] if user else user_id.title()
            style = (user.get("preferred_style") if user else None) or "Casual"
            hair = (user.get("hair_preference") if user else None) or "Standard"

            # Check live camera clothing
            det_cloth = None
            if not stylist_data:
                from app.dashboard.state import _live_stylist_state
                stylist_data = _live_stylist_state.get(user_id)
            if stylist_data and stylist_data.get("status") == "ok":
                c_name = stylist_data.get("detected", {}).get("name")
                if c_name and c_name != "Clothing unclear":
                    det_cloth = c_name

            # Check today's schedule
            events = []
            try:
                events = CalendarService.get_events_for_user(user_id)
                events = [e for e in events if e.get("title") and "no more upcoming" not in e.get("title", "").lower()]
            except Exception:
                pass

            # Check wardrobe items count
            wardrobe_count = 0
            try:
                w_items = WardrobeRepository.list_for_user(user_id, active_only=True)
                wardrobe_count = len(w_items)
            except Exception:
                pass

            # If user asks for comprehensive knowledge about themselves
            if any(p in clean_q for p in ["tell me about myself", "what do you know about me", "tell me everything about me", "tell me about me", "my profile"]):
                parts = [f"You are recognized as {name} with a {style} style preference."]
                if det_cloth:
                    parts.append(f"Right now the camera detects you are wearing a {det_cloth}.")
                if events:
                    ev_str = "; ".join([f"{e['time']}: {e['title']}" for e in events])
                    parts.append(f"Today's schedule: {ev_str}.")
                else:
                    parts.append("You have a clear schedule today.")
                if wardrobe_count > 0:
                    parts.append(f"You have {wardrobe_count} items in your wardrobe.")
                return {
                    "reply": " ".join(parts),
                    "action": "get_user_profile_comprehensive",
                    "data": {"user": user, "clothing": det_cloth, "events": events, "wardrobe_count": wardrobe_count},
                }

            # Standard "who am i"
            wearing_suffix = f" Currently wearing a {det_cloth}." if det_cloth else ""
            return {
                "reply": f"You are recognized as {name}, with a {style} style preference and {hair} hair preference.{wearing_suffix}",
                "action": "get_user_profile",
                "data": user,
            }

        # ======================================================================
        # 4. WARDROBE & CLOTHES QUERIES
        # ======================================================================

        # 4A. Total Count or Category Counts
        # e.g.: "how many clothes do i have", "how many shirts do i have", "how many pants do i have"
        m_count = re.search(r"how\s+many\s+([a-zA-Z\s]+?)\s+do\s+i\s+have", clean_q)
        if m_count:
            target_cat = m_count.group(1).strip().lower()
            items = WardrobeRepository.list_for_user(user_id, active_only=True)
            
            if any(w in target_cat for w in ["clothes", "items", "outfits", "pieces", "things in my wardrobe"]):
                return {
                    "reply": f"You have {len(items)} items in your wardrobe.",
                    "action": "wardrobe_count",
                    "data": {"count": len(items)},
                }
            
            # Map common category words
            cat_filter = None
            if any(w in target_cat for w in ["shirt", "top", "tshirt", "t shirt", "hoodie", "sweater"]):
                cat_filter = "top"
            elif any(w in target_cat for w in ["pant", "jean", "bottom", "trousers", "track pant", "shorts"]):
                cat_filter = "bottom"
            elif any(w in target_cat for w in ["shoe", "footwear", "sneaker", "boot"]):
                cat_filter = "footwear"
            elif any(w in target_cat for w in ["jacket", "coat", "outerwear", "blazer"]):
                cat_filter = "outerwear"

            if cat_filter:
                filtered = [i for i in items if i.get("category", "").lower() == cat_filter]
                names = ", ".join([i["name"] for i in filtered]) if filtered else "none"
                return {
                    "reply": f"You have {len(filtered)} {cat_filter}s: {names}.",
                    "action": "wardrobe_category_count",
                    "data": {"category": cat_filter, "count": len(filtered), "items": filtered},
                }

        # 4B. What clothes do I have / List wardrobe
        if any(p in clean_q for p in ["what clothes do i have", "list my wardrobe", "what is in my wardrobe", "show my wardrobe", "tell me my clothes", "what clothes are in my wardrobe"]):
            items = WardrobeRepository.list_for_user(user_id, active_only=True)
            if not items:
                return {
                    "reply": "Your wardrobe is currently empty. You can add items in the Wardrobe Manager.",
                    "action": "list_wardrobe",
                    "data": [],
                }
            tops = [i["name"] for i in items if i.get("category", "").lower() == "top"]
            bottoms = [i["name"] for i in items if i.get("category", "").lower() == "bottom"]
            others = [i["name"] for i in items if i.get("category", "").lower() not in ["top", "bottom"]]
            
            parts = [f"You have {len(items)} items in your wardrobe."]
            if tops:
                parts.append(f"Tops: {', '.join(tops[:4])}.")
            if bottoms:
                parts.append(f"Bottoms: {', '.join(bottoms[:4])}.")
            if others:
                parts.append(f"Other pieces: {', '.join(others[:3])}.")
            return {
                "reply": " ".join(parts),
                "action": "list_wardrobe",
                "data": items,
            }

        # 4C. Wear Frequency for specific item
        # e.g.: "how many times have i worn my white tshirt", "how often have i worn black jeans"
        m_wear_count = re.search(r"how\s+(?:many\s+times|often)\s+(?:have\s+i\s+worn|did\s+i\s+wear)\s+(?:my\s+)?(.+)", clean_q)
        if m_wear_count:
            target_item = m_wear_count.group(1).strip().lower()
            items = WardrobeRepository.list_for_user(user_id, active_only=True)
            matched = next((i for i in items if target_item in i["name"].lower()), None)
            if matched:
                times = matched.get("times_worn") or 0
                last = matched.get("last_worn") or "never"
                return {
                    "reply": f"You've worn your {matched['name']} {times} times, most recently on {last}.",
                    "action": "item_wear_frequency",
                    "data": matched,
                }

        # 4D. Last worn date for specific item
        m_last_worn = re.search(r"when\s+(?:did\s+i\s+last\s+wear|was\s+the\s+last\s+time\s+i\s+wore)\s+(?:my\s+)?(.+)", clean_q)
        if m_last_worn:
            target_item = m_last_worn.group(1).strip().lower()
            items = WardrobeRepository.list_for_user(user_id, active_only=True)
            matched = next((i for i in items if target_item in i["name"].lower()), None)
            if matched:
                last = matched.get("last_worn")
                if last:
                    return {
                        "reply": f"You last wore your {matched['name']} on {last}.",
                        "action": "item_last_worn",
                        "data": matched,
                    }
                else:
                    return {
                        "reply": f"You haven't logged wearing your {matched['name']} yet.",
                        "action": "item_last_worn",
                        "data": matched,
                    }

        # 4E. Most worn item
        if any(p in clean_q for p in ["most worn", "favorite clothes", "what do i wear the most", "clothes i wear most"]):
            items = WardrobeRepository.list_for_user(user_id, active_only=True)
            if items:
                sorted_items = sorted(items, key=lambda x: x.get("times_worn") or 0, reverse=True)
                top_item = sorted_items[0]
                times = top_item.get("times_worn") or 0
                return {
                    "reply": f"Your most worn item is your {top_item['name']}, which you have worn {times} times.",
                    "action": "most_worn_item",
                    "data": top_item,
                }

        # 4F. What did I wear yesterday / recently
        if any(p in clean_q for p in ["what did i wear yesterday", "what did i wear recently", "outfit history", "what did i wear"]):
            recent_logs = OutfitLogRepository.get_recent(user_id, days=7)
            if recent_logs:
                items = {i["id"]: i["name"] for i in WardrobeRepository.list_for_user(user_id, active_only=False)}
                log = recent_logs[0]
                pieces = []
                for k in ["top_id", "bottom_id", "footwear_id", "outerwear_id"]:
                    if log.get(k) and log[k] in items:
                        pieces.append(items[log[k]])
                pieces_str = " and ".join(pieces) if pieces else "a casual outfit"
                return {
                    "reply": f"On {log['date']}, you wore your {pieces_str}.",
                    "action": "recent_outfit_log",
                    "data": log,
                }
            return {
                "reply": "You haven't logged any recent outfits yet.",
                "action": "recent_outfit_log",
                "data": None,
            }

        # 4G. Recommended Outfit Today / Outfit Suggestions
        outfit_triggers = [
            "what should i wear",
            "what to wear",
            "what should i be wearing",
            "what should i be ordered",  # Vosk phonetic misinterpretation of "what should i be wearing"
            "recommend an outfit",
            "outfit recommendation",
            "what outfit should i wear",
            "outfit suggestion",
            "suggest an outfit",
            "how should i dress",
            "what should i put on",
            "clothes suggestion",
            "pick an outfit",
            "what should i wear today",
            "what to wear for meeting",
            "what to wear for my meeting",
            "what should i wear for my meeting",
            "what should i wear for meeting",
            "out of wardrobe",
            "from wardrobe",
            "from wardrobe or out of wardrobe",
            "suggestion what to wear",
            "suggesstion what to wear",
            "meeting outfit",
        ]
        if any(p in clean_q for p in outfit_triggers):
            try:
                rec = OutfitEngine.recommend(user_id)
                items = rec.get("items", [])
                top_item = next((i for i in items if i.get("label") == "Top"), None)
                bot_item = next((i for i in items if i.get("label") == "Bottom"), None)
                if rec.get("styling_advice"):
                    return {
                        "reply": rec["styling_advice"],
                        "action": "recommend_outfit",
                        "data": rec,
                    }
                elif top_item and bot_item:
                    return {
                        "reply": f"Today I recommend your {top_item['name']} paired with {bot_item['name']}.",
                        "action": "recommend_outfit",
                        "data": rec,
                    }
                elif top_item:
                    return {
                        "reply": f"For today, I suggest wearing your {top_item['name']}.",
                        "action": "recommend_outfit",
                        "data": rec,
                    }
                elif rec.get("reason"):
                    return {
                        "reply": f"Outfit suggestion: {rec['reason']}.",
                        "action": "recommend_outfit",
                        "data": rec,
                    }
                else:
                    return {
                        "reply": "Your wardrobe is currently empty. You can register clothes in the Wardrobe Manager to get daily outfit recommendations.",
                        "action": "recommend_outfit",
                        "data": rec,
                    }
            except Exception as e:
                logger.warning(f"Error in outfit recommendation: {e}")

        # ======================================================================
        # 5. INDOOR CLIMATE & ESP32 SENSOR
        # ======================================================================
        if any(p in clean_q for p in ["room temperature", "indoor temperature", "how warm is it in here", "temperature inside", "what is the temperature in my room"]):
            if esp32_data and esp32_data.get("temperature") is not None:
                t = float(esp32_data["temperature"])
                return {
                    "reply": f"The room temperature is currently {t:.1f} degrees Celsius.",
                    "action": "room_temperature",
                    "data": esp32_data,
                }
            return {
                "reply": "The indoor room sensor telemetry is currently updating.",
                "action": "room_temperature_unavailable",
            }

        if any(p in clean_q for p in ["room humidity", "indoor humidity", "how humid is it in here", "humidity inside"]):
            if esp32_data and esp32_data.get("humidity") is not None:
                h = int(round(float(esp32_data["humidity"])))
                return {
                    "reply": f"Indoor humidity is currently {h} percent.",
                    "action": "room_humidity",
                    "data": esp32_data,
                }
            return {
                "reply": "Indoor humidity data is currently updating.",
                "action": "room_humidity_unavailable",
            }

        if any(p in clean_q for p in ["motion detected", "is anyone in the room", "motion sensor"]):
            if esp32_data and "motion" in esp32_data:
                m = bool(esp32_data["motion"])
                status = "Motion is currently detected in the room." if m else "No motion detected in the room right now."
                return {
                    "reply": status,
                    "action": "motion_status",
                    "data": {"motion": m},
                }

        if any(p in clean_q for p in ["indoor climate", "room status", "sensor status", "esp32 status"]):
            if esp32_data and esp32_data.get("temperature") is not None:
                t = float(esp32_data["temperature"])
                h = esp32_data.get("humidity")
                h_str = f" with {int(round(float(h)))} percent humidity" if h is not None else ""
                return {
                    "reply": f"The room is currently {t:.1f} degrees Celsius{h_str}.",
                    "action": "indoor_climate",
                    "data": esp32_data,
                }

        # ======================================================================
        # 6. LIVE CAMERA VISION & APPEARANCE
        # ======================================================================
        clothing_triggers = [
            "what am i wearing", "what am i wearing right now", "what clothes am i wearing",
            "what clothes do i have on", "what shirt am i wearing", "what am i wearing today",
            "what do i have on", "tell me what i am wearing", "check my clothes", "check my outfit",
            "am i wearing a shirt", "am i wearing pants", "what color is my shirt", "describe my clothes",
            "what is the camera seeing", "what do you see me wearing", "detect my clothes", "my clothes"
        ]
        if any(p in clean_q for p in clothing_triggers):
            if not stylist_data:
                from app.dashboard.state import _live_stylist_state
                stylist_data = _live_stylist_state.get(user_id)

            if stylist_data and stylist_data.get("status") == "ok":
                detected = stylist_data.get("detected", {})
                confidence = float(detected.get("confidence", 1.0) or 0.0)
                d_name = detected.get("name")
                if d_name == "Clothing unclear" or confidence < 0.72:
                    return {
                        "reply": "I can't reliably identify your clothes from the current camera frames. Please stand centered in front of the mirror.",
                        "action": "camera_clothing_uncertain",
                        "data": stylist_data,
                    }
                if d_name:
                    advice = f" Stylist advice: {stylist_data['advice']}" if stylist_data.get("advice") else ""
                    return {
                        "reply": f"The mirror camera detects you are wearing a {d_name}.{advice}",
                        "action": "camera_clothing",
                        "data": stylist_data,
                    }
            return {
                "reply": "The mirror camera hasn't detected any specific clothing right now. Please stand in front of the camera.",
                "action": "camera_clothing_none",
            }

        if any(p in clean_q for p in ["how do i look", "how is my hair", "how is my beard", "how is my grooming", "grooming check", "hair check", "appearance check"]):
            if not grooming_data:
                from app.dashboard.state import _live_grooming_state
                grooming_data = _live_grooming_state.get(user_id)

            if grooming_data and grooming_data.get("status") == "ok":
                hair = grooming_data.get("hair", "")
                beard = grooming_data.get("facial_hair", "")
                skin = grooming_data.get("skin", "")
                advice = grooming_data.get("advice", "")
                parts = []
                if hair:
                    parts.append(f"Hair: {hair}")
                if beard:
                    parts.append(f"facial hair: {beard}")
                if skin:
                    parts.append(f"skin: {skin}")
                summary = "; ".join(parts)
                adv_str = f" {advice}" if advice else ""
                return {
                    "reply": f"Your grooming scan shows: {summary}.{adv_str}",
                    "action": "camera_grooming",
                    "data": grooming_data,
                }
            return {
                "reply": "Live grooming scan is not ready yet. Please stand centered in front of the camera.",
                "action": "camera_grooming_none",
            }

        # ======================================================================
        # 7. OUTDOOR WEATHER & CALENDAR
        # ======================================================================
        if any(p in clean_q for p in ["what is the weather", "how is the weather", "weather today", "will it rain", "forecast today", "tell me the weather", "mausam kaisa hai"]):
            try:
                w = WeatherService.get_weather()
                temp = w.get("temperature")
                cond = w.get("condition", "Clear")
                city = w.get("city", "your area")
                high = w.get("high")
                low = w.get("low")
                if temp is not None:
                    h_l = f" High of {high} and low of {low}." if high is not None and low is not None else ""
                    return {
                        "reply": f"Right now in {city}, it's {int(round(float(temp)))} degrees and {cond.lower()}.{h_l}",
                        "action": "weather_query",
                        "data": w,
                    }
            except Exception:
                pass

        schedule_triggers = [
            "what is my schedule", "schedule today", "calendar events", "what do i have today",
            "what meetings do i have", "my agenda", "do i have any meetings", "what is on my calendar",
            "show my calendar", "tell me my schedule", "any events today", "what do i have scheduled",
            "what's my schedule", "today's schedule", "todays schedule", "do i have any plans"
        ]
        if any(p in clean_q for p in schedule_triggers):
            try:
                events = CalendarService.get_events_for_user(user_id)
                valid = [e for e in events if e.get("title") and "no more upcoming" not in e.get("title", "").lower()]
                if valid:
                    ev_str = "; ".join([f"{e['time']}: {e['title']}" for e in valid])
                    return {
                        "reply": f"On your agenda today: {ev_str}.",
                        "action": "calendar_query",
                        "data": valid,
                    }
                name_display = UserRepository.get(user_id)
                display_name = name_display["name"] if name_display else user_id.title()
                return {
                    "reply": f"You have a clear schedule with no events scheduled for today, {display_name}.",
                    "action": "calendar_query",
                    "data": [],
                }
            except Exception:
                pass

        # ======================================================================
        # 8. DAILY BRIEFING / MORNING UPDATE
        # ======================================================================
        if any(p in clean_q for p in ["daily briefing", "morning briefing", "give me my briefing", "brief me", "morning update", "aaj ka update", "aaj ka briefing"]):
            try:
                from app.assistant.concierge import VoiceConciergeService
                b = VoiceConciergeService.build_briefing(
                    user_id=user_id,
                    esp32_data=esp32_data,
                    stylist_data=stylist_data,
                    grooming_data=grooming_data,
                )
                return {
                    "reply": b.get("text", "Good day! Your briefing is ready."),
                    "action": "daily_briefing",
                    "data": b,
                }
            except Exception as e:
                logger.warning(f"Briefing error: {e}")

        # ======================================================================
        # 9. DEPARTURE & LEAVING CHECKLIST / TIME TO LEAVE
        # ======================================================================
        if any(p in clean_q for p in ["when should i leave", "departure time", "leaving time", "time to leave", "kab nikalna hai"]):
            try:
                events = CalendarService.get_events_for_user(user_id)
                valid = [e for e in events if e.get("title") and "no more upcoming" not in e.get("title", "").lower()]
                if valid:
                    first_ev = valid[0]
                    ev_time = first_ev.get("time", "soon")
                    return {
                        "reply": f"Your next scheduled event is {first_ev['title']} at {ev_time}. With preparation and travel buffer, I recommend departing 20 to 25 minutes prior.",
                        "action": "departure_recommendation",
                        "data": {"next_event": first_ev, "prep_buffer_min": 25},
                    }
                return {
                    "reply": "You have no upcoming appointments on your schedule today, so there is no fixed departure deadline.",
                    "action": "departure_recommendation",
                    "data": None,
                }
            except Exception:
                pass

        if any(p in clean_q for p in ["leaving checklist", "departure checklist", "checklist before leaving", "what should i take", "nikalne se pehle checklist", "kya le jana hai"]):
            try:
                w = WeatherService.get_weather()
                cond = w.get("condition", "").lower()
                items = ["Phone", "Keys", "Wallet", "ReflectAI access card"]
                if "rain" in cond or "storm" in cond or "drizzle" in cond:
                    items.append("Umbrella")
                items_str = ", ".join(items)
                return {
                    "reply": f"Here is your leaving checklist: {items_str}. All set for departure!",
                    "action": "leaving_checklist",
                    "data": {"checklist": items},
                }
            except Exception:
                return {
                    "reply": "Leaving checklist: Phone, Keys, Wallet, and ID. Make sure to lock up!",
                    "action": "leaving_checklist",
                    "data": {"checklist": ["Phone", "Keys", "Wallet"]},
                }

        # ======================================================================
        # 10. SYSTEM STATUS & TIME/DATE
        # ======================================================================
        if any(p in clean_q for p in ["system status", "mirror status", "system health", "diagnostics"]):
            is_priv = SettingsRepository.get("privacy_mode", default="false") == "true"
            esp_status = "connected" if (esp32_data and esp32_data.get("status") == "online") else "mock mode"
            return {
                "reply": f"ReflectAI is fully operational. Active user: {user_id}. Privacy mode: {'enabled' if is_priv else 'disabled'}. Sensors: {esp_status}.",
                "action": "system_status",
                "data": {"user_id": user_id, "privacy_mode": is_priv, "sensors": esp_status},
            }

        if any(p in clean_q for p in ["what time is it", "current time", "what is the time", "tell me the time", "kitna time hua", "samay kya hai"]):
            try:
                from app.dashboard.state import get_real_datetime
                now_dt = get_real_datetime()
            except Exception:
                now_dt = datetime.now()
            now_str = now_dt.strftime("%I:%M %p")
            return {
                "reply": f"The current time is {now_str}.",
                "action": "get_time",
                "data": {"time": now_str},
            }

        if any(p in clean_q for p in ["what is the date", "what is today s date", "today s date", "todays date", "date today", "what date", "aaj ki date", "aaj ki tareekh"]):
            try:
                from app.dashboard.state import get_real_datetime
                now_dt = get_real_datetime()
            except Exception:
                now_dt = datetime.now()
            date_str = now_dt.strftime("%A, %B %d, %Y")
            return {
                "reply": f"Today is {date_str}.",
                "action": "get_date",
                "data": {"date": date_str},
            }

        # ======================================================================
        # 11. HELP & CAPABILITIES (What can I ask?)
        # ======================================================================
        if any(p in clean_q for p in [
            "what can you do", "what can i ask", "what questions can i ask", "help",
            "voice commands", "what are your features", "how do you work", "commands",
            "what can i say", "kya pooch sakte hain", "help me"
        ]):
            return {
                "reply": (
                    "You can ask me: 'What am I wearing?', 'What should I wear today?', "
                    "'What clothes do I have?', 'What's my schedule?', 'What are my reminders?', "
                    "'Add reminder to buy groceries at 5 PM', 'What is the room temperature?', "
                    "'What is the weather outside?', 'How do I look?', 'What was my last question?', "
                    "or 'Tell me a joke!'"
                ),
                "action": "help_capabilities",
                "data": {"capabilities": [
                    "wearing_scan", "outfit_recommendation", "wardrobe_search",
                    "schedule_calendar", "reminders", "room_temperature",
                    "outdoor_weather", "grooming_appearance", "voice_history", "jokes"
                ]},
            }

        # ======================================================================
        # 12. EXTENDED WARDROBE & CLOTHES QUERIES (Database Synced)
        # ======================================================================

        # 12A. Wardrobe search by color
        # e.g.: "do i have anything in blue", "show my black clothes", "do i have any white shirts"
        m_color = (
            re.search(r"(?:anything\s+in|in|any)\s+(blue|black|white|red|green|brown|grey|gray|yellow|navy|olive|pink|purple|orange|beige)\b", clean_q)
            or re.search(r"\b(blue|black|white|red|green|brown|grey|gray|yellow|navy|olive|pink|purple|orange|beige)\s+(?:clothes|items|shirts|tshirts|pants|bottoms|shoes|jackets)", clean_q)
        )
        if m_color:
            color_target = m_color.group(1).strip().lower()
            items = WardrobeRepository.list_for_user(user_id, active_only=True)
            matched = [i for i in items if color_target in (i.get("color") or "").lower()]
            if matched:
                item_names = ", ".join([i["name"] for i in matched])
                return {
                    "reply": f"You have {len(matched)} {color_target} item{'s' if len(matched) > 1 else ''}: {item_names}.",
                    "action": "wardrobe_color_search",
                    "data": {"color": color_target, "items": matched},
                }
            else:
                return {
                    "reply": f"You don't have any clothes listed in {color_target} in your wardrobe.",
                    "action": "wardrobe_color_search_empty",
                    "data": {"color": color_target},
                }

        # 12B. Category-specific queries: Shoes, Pants, Jackets
        if any(p in clean_q for p in ["what shoes do i have", "list my shoes", "show my shoes", "my footwear", "what footwear do i have", "what sneakers do i have"]):
            items = WardrobeRepository.list_for_user(user_id, active_only=True)
            shoes = [i["name"] for i in items if i.get("category", "").lower() == "footwear"]
            if shoes:
                return {
                    "reply": f"You have {len(shoes)} pair{'s' if len(shoes) > 1 else ''} of shoes: {', '.join(shoes)}.",
                    "action": "list_footwear",
                    "data": {"footwear": shoes},
                }
            return {
                "reply": "You don't have any footwear registered in your wardrobe yet.",
                "action": "list_footwear_empty",
            }

        if any(p in clean_q for p in ["what pants do i have", "list my pants", "show my pants", "what jeans do i have", "show my bottoms", "list my trousers"]):
            items = WardrobeRepository.list_for_user(user_id, active_only=True)
            bottoms = [i["name"] for i in items if i.get("category", "").lower() == "bottom"]
            if bottoms:
                return {
                    "reply": f"In your wardrobe, you have {len(bottoms)} bottoms: {', '.join(bottoms)}.",
                    "action": "list_bottoms",
                    "data": {"bottoms": bottoms},
                }
            return {
                "reply": "You have no pants or bottoms saved in your wardrobe.",
                "action": "list_bottoms_empty",
            }

        if any(p in clean_q for p in ["what jackets do i have", "list my jackets", "show my jackets", "do i have a coat", "my outerwear", "what hoodies do i have"]):
            items = WardrobeRepository.list_for_user(user_id, active_only=True)
            outer = [i["name"] for i in items if i.get("category", "").lower() == "outerwear"]
            if outer:
                return {
                    "reply": f"You have {len(outer)} outerwear piece{'s' if len(outer) > 1 else ''}: {', '.join(outer)}.",
                    "action": "list_outerwear",
                    "data": {"outerwear": outer},
                }
            return {
                "reply": "You have no outerwear or jackets saved in your wardrobe.",
                "action": "list_outerwear_empty",
            }

        # 12C. Most Worn & Least Worn Items
        if any(p in clean_q for p in ["what is my most worn", "most worn item", "most worn clothes", "what do i wear the most"]):
            items = WardrobeRepository.list_for_user(user_id, active_only=True)
            if items:
                sorted_items = sorted(items, key=lambda x: x.get("times_worn") or 0, reverse=True)
                top_item = sorted_items[0]
                times = top_item.get("times_worn") or 0
                return {
                    "reply": f"Your most worn piece is your {top_item['name']}, which you have worn {times} times.",
                    "action": "most_worn_item",
                    "data": top_item,
                }
            return {
                "reply": "No wear history is available yet in your wardrobe.",
                "action": "most_worn_unavailable",
            }

        # 12D. Recent Outfit History (Yesterday / Past Outfits)
        if any(p in clean_q for p in [
            "what did i wear yesterday", "what did i wear recently", "what was my last outfit",
            "last outfit", "recent outfit", "what outfit did i wear", "yesterday's outfit"
        ]):
            try:
                recent_logs = OutfitLogRepository.get_recent(user_id, days=7)
                if recent_logs:
                    last_log = recent_logs[0]
                    pieces = []
                    for cat in ["top_id", "bottom_id", "footwear_id", "outerwear_id"]:
                        item_id = last_log.get(cat)
                        if item_id:
                            item = WardrobeRepository.get_item(item_id)
                            if item:
                                pieces.append(item["name"])
                    pieces_str = ", ".join(pieces) if pieces else "an outfit from your wardrobe"
                    log_date = last_log.get("date", "recently")
                    return {
                        "reply": f"On {log_date}, you wore: {pieces_str}.",
                        "action": "recent_outfit_history",
                        "data": last_log,
                    }
                return {
                    "reply": "You haven't logged any outfits in the past week yet.",
                    "action": "recent_outfit_history_empty",
                }
            except Exception as e:
                logger.warning(f"Error querying outfit log: {e}")

        # ======================================================================
        # 13. PREFERENCES & DATABASE PROFILE UPDATES
        # ======================================================================
        m_set_style = re.search(r"(?:change|set|update)\s+(?:my\s+)?(?:preferred\s+)?style\s+(?:to\s+)?([a-zA-Z\s]+)", clean_q)
        if m_set_style and not ("what is" in clean_q or "what's" in clean_q):
            new_style = m_set_style.group(1).strip().title()
            user = UserRepository.get(user_id)
            current_name = user["name"] if user else user_id.title()
            UserRepository.create_or_update(
                user_id=user_id,
                name=current_name,
                preferred_style=new_style,
                hair_preference=(user.get("hair_preference") if user else "Standard"),
                temperature_unit=(user.get("temperature_unit") if user else "C"),
            )
            return {
                "reply": f"I've updated your style preference to {new_style} in your profile.",
                "action": "update_preferred_style",
                "data": {"user_id": user_id, "preferred_style": new_style},
            }

        if any(p in clean_q for p in ["what is my preferred style", "what is my style preference", "my style"]):
            user = UserRepository.get(user_id)
            style = (user.get("preferred_style") if user else None) or "Casual"
            return {
                "reply": f"Your current style preference is set to {style}.",
                "action": "get_preferred_style",
                "data": {"preferred_style": style},
            }

        m_set_hair = re.search(r"(?:change|set|update)\s+(?:my\s+)?(?:hair\s+)?preference\s+(?:to\s+)?([a-zA-Z\s]+)", clean_q)
        if m_set_hair and "hair" in clean_q and not ("what is" in clean_q or "how is" in clean_q):
            new_hair = m_set_hair.group(1).strip().title()
            user = UserRepository.get(user_id)
            current_name = user["name"] if user else user_id.title()
            UserRepository.create_or_update(
                user_id=user_id,
                name=current_name,
                preferred_style=(user.get("preferred_style") if user else "Casual"),
                hair_preference=new_hair,
                temperature_unit=(user.get("temperature_unit") if user else "C"),
            )
            return {
                "reply": f"I've updated your hair preference to {new_hair}.",
                "action": "update_hair_preference",
                "data": {"user_id": user_id, "hair_preference": new_hair},
            }

        # ======================================================================
        # 14. VOICE HISTORY & DATABASE AUDIT
        # ======================================================================
        if any(p in clean_q for p in [
            "what was my last question", "what was the last question", "what did i ask before",
            "show voice history", "previous question", "what did i just ask"
        ]):
            try:
                recent = VoiceLogRepository.get_recent(user_id=user_id, limit=3)
                # Skip the current question if already logged
                past = [r for r in recent if "last question" not in r.get("query", "").lower()]
                if past:
                    last_rec = past[0]
                    return {
                        "reply": f"Your previous question was: '{last_rec['query']}', and my answer was: '{last_rec['reply']}'.",
                        "action": "voice_history_last",
                        "data": last_rec,
                    }
                return {
                    "reply": "I don't have any previous questions logged in your database history yet.",
                    "action": "voice_history_empty",
                }
            except Exception as e:
                logger.warning(f"Voice log lookup error: {e}")

        # ======================================================================
        # 15. UPCOMING EVENT & SCHEDULE EXTENSIONS
        # ======================================================================
        if any(p in clean_q for p in ["what is my next meeting", "what is my next event", "what is coming up next", "next event", "next meeting", "upcoming meeting"]):
            try:
                events = CalendarService.get_events_for_user(user_id)
                valid = [e for e in events if e.get("title") and "no more upcoming" not in e.get("title", "").lower()]
                if valid:
                    first = valid[0]
                    return {
                        "reply": f"Your next event is {first['title']} at {first.get('time', 'today')}.",
                        "action": "next_event",
                        "data": first,
                    }
                return {
                    "reply": "You have no upcoming events on your schedule today.",
                    "action": "next_event_none",
                }
            except Exception:
                pass

        # ======================================================================
        # 16. WEATHER & RAIN EXTENSIONS
        # ======================================================================
        if any(p in clean_q for p in ["will it rain today", "do i need an umbrella", "is it going to rain", "rain today", "barish hogi kya"]):
            try:
                w = WeatherService.get_weather()
                cond = (w.get("condition") or "").lower()
                if any(r in cond for r in ["rain", "storm", "drizzle", "shower", "thunder"]):
                    return {
                        "reply": f"Yes, rain is expected today with {cond}. I recommend taking an umbrella!",
                        "action": "weather_rain_yes",
                        "data": w,
                    }
                else:
                    return {
                        "reply": f"No rain is in today's forecast. It's currently {cond} and {int(round(float(w.get('temperature', 25))))} degrees.",
                        "action": "weather_rain_no",
                        "data": w,
                    }
            except Exception:
                return {
                    "reply": "No rain is predicted today. You should be good without an umbrella.",
                    "action": "weather_rain_fallback",
                }

        if any(p in clean_q for p in ["do i need a jacket", "is it cold outside", "is it cold today", "is it warm outside"]):
            try:
                w = WeatherService.get_weather()
                temp = float(w.get("temperature", 24))
                if temp < 18:
                    return {
                        "reply": f"It's chilly outside at {int(round(temp))} degrees. You should definitely grab a jacket or sweater.",
                        "action": "jacket_advice_yes",
                        "data": {"temp": temp, "need_jacket": True},
                    }
                elif temp < 22:
                    return {
                        "reply": f"It's a mild {int(round(temp))} degrees outside. A light jacket or layer is optional.",
                        "action": "jacket_advice_optional",
                        "data": {"temp": temp, "need_jacket": False},
                    }
                else:
                    return {
                        "reply": f"It's pleasantly warm outside at {int(round(temp))} degrees. No jacket is needed today.",
                        "action": "jacket_advice_no",
                        "data": {"temp": temp, "need_jacket": False},
                    }
            except Exception:
                pass

        # ======================================================================
        # 17. ROOM AMBIENCE & LIGHT SENSOR
        # ======================================================================
        if any(p in clean_q for p in ["is the light on", "is it bright in here", "room lighting", "how is the lighting", "room light"]):
            if esp32_data and "light" in esp32_data:
                l_val = esp32_data.get("light")
                status = "bright" if l_val in ("BRIGHT", "LIGHT") or (isinstance(l_val, (int, float)) and l_val > 500) else "dim"
                return {
                    "reply": f"The room lighting is currently {status}.",
                    "action": "room_lighting",
                    "data": {"light": l_val},
                }

        # ======================================================================
        # 18. JOKES, FACTS, FASHION QUOTES & COMPLIMENTS
        # ======================================================================
        if any(p in clean_q for p in ["tell me a joke", "say something funny", "make me laugh", "tell a joke", "joke sunao", "joke"]):
            import random
            jokes = [
                "Why don't mirrors ever lie? Because lucky for you, they only reflect the truth!",
                "What did the hat say to the scarf? You hang around while I go on ahead!",
                "Why was the smart mirror blushing? Because it saw the reflection changing clothes!",
                "Why do computers love smart mirrors? Because they're always checking out their cache!",
                "What does a fashionable ghost wear? Sheet-chic and boo-tiful sneakers!",
            ]
            chosen_joke = random.choice(jokes)
            return {
                "reply": chosen_joke,
                "action": "tell_joke",
                "data": {"joke": chosen_joke},
            }

        if any(p in clean_q for p in ["tell me an interesting fact", "tell me a fact", "fun fact", "interesting fact", "give me a fact"]):
            import random
            facts = [
                "Did you know? In ancient Rome, wealthy citizens polished bronze and obsidian stone to use as the earliest personal mirrors.",
                "Fashion fact: The little pocket on your jeans was originally designed in the 1800s to hold pocket watches safely.",
                "Optics fact: Photons from your reflection travel to the mirror and back to your eyes in just two billionths of a second!",
                "Style fact: The color navy blue was officially adopted by the British Royal Navy in 1748 and has remained a staple ever since.",
            ]
            chosen_fact = random.choice(facts)
            return {
                "reply": chosen_fact,
                "action": "tell_fact",
                "data": {"fact": chosen_fact},
            }

        if any(p in clean_q for p in ["give me a fashion tip", "style tip", "fashion quote", "fashion advice"]):
            import random
            tips = [
                "Style tip: When in doubt, match the leather of your shoes with the leather of your belt or watch strap for an effortlessly polished look.",
                "Fashion tip: Balance proportions. If you're wearing an oversized top, pair it with structured, fitted pants, and vice-versa.",
                "Style rule: Classic solid colors like navy, olive, white, and black make mixing and matching effortless every morning.",
            ]
            chosen_tip = random.choice(tips)
            return {
                "reply": chosen_tip,
                "action": "fashion_tip",
                "data": {"tip": chosen_tip},
            }

        if any(p in clean_q for p in ["compliment me", "say something nice", "tarreef karo", "praise me"]):
            user = UserRepository.get(user_id)
            name = user["name"] if user else user_id.title()
            return {
                "reply": f"You're looking sharp and confident today, {name}! Your outfit coordinates great with your style.",
                "action": "compliment",
                "data": {"user": name},
            }

        # Not handled by fast-path direct action
        return None

    @classmethod
    def build_llm_grounding_prompt(cls, snapshot: Dict[str, Any]) -> str:
        """
        Builds a compact, high-density grounding block for the local Qwen LLM.
        All facts are strictly grounded in real database rows and sensor inputs.
        """
        now = datetime.now()
        user = snapshot.get("active_user", {})
        reminders = snapshot.get("reminders", {}).get("active", [])
        wardrobe = snapshot.get("wardrobe", {})
        categories = wardrobe.get("category_counts", {})
        outfit = snapshot.get("outfit", {})
        rec = outfit.get("recommendation", {})
        history = outfit.get("recent_history", [])
        weather = snapshot.get("weather", {})
        esp32 = snapshot.get("esp32", {})
        vision = snapshot.get("vision", {})
        system = snapshot.get("system", {})
        reg_users = snapshot.get("registered_users", [])
        calendar = snapshot.get("calendar", [])

        facts = [
            f"Current time: {now.strftime('%I:%M %p')}, date: {now.strftime('%A, %B %d, %Y')}.",
            f"Active user: {user.get('name', 'User')} (ID: {user.get('id', 'guest')}). Style preference: {user.get('preferred_style', 'Casual')}. Hair preference: {user.get('hair_preference', 'Textured')}.",
            f"Registered users on mirror: {', '.join(reg_users)}.",
            f"Privacy mode: {'ENABLED' if system.get('privacy_mode') else 'DISABLED'}.",
        ]

        # Reminders
        if reminders:
            rem_str = "; ".join([f"{r['title']} at {r['datetime']}" for r in reminders])
            facts.append(f"Active user's reminders ({len(reminders)}): {rem_str}.")
        else:
            facts.append("Active user's reminders: None.")

        # Wardrobe
        items = wardrobe.get("items", [])
        top_names = [i["name"] for i in items if i.get("category", "").lower() == "top"]
        bot_names = [i["name"] for i in items if i.get("category", "").lower() == "bottom"]
        cats_str = ", ".join([f"{count} {cat}s" for cat, count in categories.items()]) or "0 items"
        facts.append(f"Wardrobe total: {wardrobe.get('total_items', 0)} items ({cats_str}).")
        if top_names:
            facts.append(f"Tops: {', '.join(top_names[:5])}.")
        if bot_names:
            facts.append(f"Bottoms: {', '.join(bot_names[:5])}.")
        if wardrobe.get("most_worn"):
            mw = wardrobe["most_worn"]
            facts.append(f"Most worn item: {mw.get('name')} ({mw.get('times_worn', 0)} times).")

        # Outfit Recommendation & History
        if rec:
            if rec.get("items"):
                rec_pieces = ", ".join([f"{it['label']}: {it['name']}" for it in rec["items"]])
                facts.append(f"Today's recommended outfit (from wardrobe): {rec_pieces}.")
            if rec.get("out_of_wardrobe"):
                oow_pieces = ", ".join([f"{it['label']}: {it['name']}" for it in rec["out_of_wardrobe"]])
                facts.append(f"Recommended out-of-wardrobe additions/alternatives: {oow_pieces}.")
            if rec.get("styling_advice"):
                facts.append(f"Styling guidance: {rec['styling_advice']}")
        if history:
            h = history[0]
            facts.append(f"Most recent logged outfit on {h.get('date')}.")

        # Weather & Indoor Telemetry
        if weather.get("temperature") is not None:
            facts.append(f"Outdoor weather in {weather.get('city', 'your city')}: {weather.get('temperature')}°C, {weather.get('condition', 'Clear')}. High {weather.get('high')}°C, Low {weather.get('low')}°C.")
        if esp32.get("temperature") is not None:
            facts.append(f"Indoor room temperature: {esp32.get('temperature')}°C, humidity: {esp32.get('humidity', '--')}%.")

        # Schedule
        valid_events = [e for e in calendar if e.get("title") and "no more upcoming" not in e.get("title", "").lower()]
        if valid_events:
            ev_str = "; ".join([f"{e['time']}: {e['title']}" for e in valid_events])
            facts.append(f"Today's schedule: {ev_str}.")

        # Vision
        stylist = vision.get("stylist", {})
        if stylist.get("detected", {}).get("name"):
            facts.append(f"Camera detected user wearing: {stylist['detected']['name']}.")
        groom = vision.get("grooming", {})
        if groom.get("hair") or groom.get("facial_hair"):
            facts.append(f"Camera grooming: Hair: {groom.get('hair')}, Beard: {groom.get('facial_hair')}, Skin: {groom.get('skin')}.")

        facts_block = "\n".join(facts)

        return (
            "You are ReflectAI, an intelligent smart mirror voice assistant connected to all user data and hardware.\n"
            "Be candid and practical. Avoid generic praise; identify specific mismatches and give a concrete fix. Be respectful and never insult the user's body or appearance.\n"
            "Keep answers direct, natural, conversational, and under two short sentences. Never use bullet points, markdown, or headers.\n"
            "Answer questions using the exact database and system facts below:\n\n"
            f"{facts_block}"
        )

    @classmethod
    def generate_grounded_fallback(cls, query: str, snapshot: Dict[str, Any]) -> str:
        """
        Intelligent, knowledge-grounded natural language responder used when
        a local LLM is not loaded. Answers all questions accurately using the
        real database snapshot and active user context.
        """
        q = (query or "").lower().strip()
        user = snapshot.get("active_user", {})
        user_name = user.get("name") or "User"
        user_id = user.get("id") or "guest"
        weather = snapshot.get("weather", {})
        reminders = snapshot.get("reminders", {}).get("active", [])
        wardrobe = snapshot.get("wardrobe", {})
        outfit = snapshot.get("outfit", {})
        rec = outfit.get("recommendation", {})
        calendar = snapshot.get("calendar", [])
        esp32 = snapshot.get("esp32", {})
        vision = snapshot.get("vision", {})

        # 1. Greetings & Pleasantries
        if any(w in q for w in ["hello", "hi", "hey", "good morning", "good evening", "good afternoon", "how are you"]):
            if "morning" in q:
                return f"Good morning, {user_name}! Ready to help you with your day."
            if "evening" in q:
                return f"Good evening, {user_name}! Hope you had a wonderful day."
            if "how are you" in q:
                return f"I'm doing great, {user_name}! How can I assist you right now?"
            return f"Hello {user_name}! Ask me about your outfit, the weather, your schedule, or reminders."

        # 2. Assistant Identity & Capabilities
        if any(w in q for w in ["who are you", "what are you", "what is your name", "your name", "koun ho", "what can you do", "help me"]):
            return "I am AAINA, your AI assistant in the smart mirror. I recommend daily outfits, manage your schedule and reminders, check weather, and monitor your room environment."

        # 3. User Identity
        if any(w in q for w in ["who am i", "what is my name", "do you know me", "my name", "mera naam"]):
            if user_id != "guest":
                pref = user.get("preferred_style", "Casual")
                return f"You are recognized as {user_name}. Your preferred style is {pref}."
            return "You are currently in Guest mode. Stand in front of the mirror camera or log into your profile in the AAINA companion app."

        # 4. Outfits & Clothing
        if any(w in q for w in ["what to wear", "what should i wear", "outfit", "recommendation", "cloth", "clothes", "wardrobe", "pehan", "kya pehnu", "shirt", "pant", "jacket"]):
            if rec and rec.get("styling_advice"):
                return rec["styling_advice"]
            if rec and rec.get("items"):
                pieces = ", ".join([f"{it.get('name')}" for it in rec.get("items", [])])
                temp_str = f"For today's {weather.get('temperature', 25)}°C weather, " if weather.get("temperature") is not None else ""
                return f"{temp_str}I recommend wearing: {pieces}."
            total = wardrobe.get("total_items", 0)
            if total > 0:
                tops = [i["name"] for i in wardrobe.get("items", []) if i.get("category", "").lower() == "top"]
                tops_str = f" such as your {tops[0]}" if tops else ""
                return f"You have {total} items in your wardrobe{tops_str}. Would you like me to recommend a top and bottom combination?"
            return "Your wardrobe is currently empty. You can register clothes in the Wardrobe Manager to get daily outfit recommendations."

        # 5. Weather & Rain & Climate
        if any(w in q for w in ["weather", "temperature", "rain", "hot", "cold", "forecast", "climate", "mausam", "barish", "sunny", "humid"]):
            temp = weather.get("temperature")
            cond = weather.get("condition", "Clear")
            city = weather.get("city", "your area")
            if temp is not None:
                if any(w in q for w in ["rain", "barish"]):
                    is_rain = "rain" in cond.lower() or "drizzle" in cond.lower() or "shower" in cond.lower()
                    if is_rain:
                        return f"Yes, rain is expected in {city} with {cond.lower()}. You should take an umbrella!"
                    return f"No rain is currently expected in {city}. It's {cond.lower()} at {temp}°C."
                return f"The weather in {city} is {temp}°C and {cond.lower()}."
            return "Weather telemetry is currently running on cached local data."

        # 6. Appearance, Hair, Beard & Vision
        if any(w in q for w in ["how do i look", "look like", "appearance", "wearing", "hair", "beard", "skin", "groom", "face", "dress check"]):
            stylist = vision.get("stylist", {})
            groom = vision.get("grooming", {})
            detected = stylist.get("detected", {}).get("name")
            if detected:
                adv = f" {stylist.get('advice')}" if stylist.get("advice") else ""
                return f"The camera detects you are wearing a {detected}.{adv}"
            hair = groom.get("hair")
            if hair:
                return f"Your grooming scan reports your hair as {hair}."
            return "I can't verify your appearance from the current camera data."

        # 7. Schedule & Calendar
        if any(w in q for w in ["schedule", "calendar", "event", "meeting", "plans", "today", "agenda"]):
            valid_events = [e for e in calendar if e.get("title") and "no more upcoming" not in e.get("title", "").lower()]
            if valid_events:
                ev_str = "; ".join([f"{e.get('time')}: {e.get('title')}" for e in valid_events])
                return f"Here is your agenda today: {ev_str}."
            return f"You have no more upcoming events scheduled for today, {user_name}."

        # 8. Reminders
        if any(w in q for w in ["reminder", "reminders", "task", "todo", "to do"]):
            if reminders:
                r_str = "; ".join([f"{r.get('title')} at {r.get('datetime', 'today')}" for r in reminders])
                return f"You have {len(reminders)} active reminders: {r_str}."
            return "You don't have any active reminders right now. Say 'add reminder' if you'd like to create one."

        # 9. Room & Sensors
        if any(w in q for w in ["room", "indoor", "sensor", "esp32", "humidity"]):
            t = esp32.get("temperature")
            h = esp32.get("humidity")
            if t is not None:
                h_str = f" with {int(round(float(h)))}% humidity" if h is not None else ""
                return f"The room temperature is {t:.1f}°C{h_str}."
            return "Indoor sensors are operating normally."

        # 10. Departure & Briefing
        if any(w in q for w in ["leave", "departure", "briefing", "summary", "daily briefing"]):
            temp = weather.get("temperature", 24)
            return f"Daily briefing for {user_name}: Weather is {temp}°C. Check your outfit recommendation and calendar before leaving!"

        # 11. Unmatched smart mirror domain queries fall through to LLM / Gemini
        return None

    @classmethod
    def ask_gemini_api(cls, query: str, snapshot: Dict[str, Any]) -> Optional[str]:
        """
        Queries Google Gemini API with the grounded smart mirror context.
        Enables AAINA to answer any question across the world with voice-friendly answers.
        """
        from app.config.settings import settings
        api_key = settings.GEMINI_API_KEY or os.environ.get("GEMINI_API_KEY")
        if not api_key or len(api_key) < 8:
            return None

        prompt = cls.build_llm_grounding_prompt(snapshot)
        configured_model = settings.GEMINI_MODEL or "gemini-3.1-flash-lite"
        models_to_try = [
            configured_model,
            "gemini-3.1-flash-lite",
            "gemini-3.5-flash-lite",
            "gemini-3.8-flash",
            "gemini-flash-latest",
        ]
        seen = set()
        clean_models = [m for m in models_to_try if m and not (m in seen or seen.add(m))]

        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            language_mode = SettingsRepository.get("voice_language_mode", default="english")
            if language_mode == "english":
                language_instruction = "Reply only in English, regardless of the input language."
            elif re.search(r"[\u0900-\u097f]", query):
                language_instruction = "Reply in natural Hindi using Devanagari script. Do not switch languages."
            elif re.search(r"\b(kya|kaise|hai|hain|mujhe|mera|meri|aap|tum|karna|batao|kyun|acha)\b", query.lower()):
                language_instruction = "Reply in natural Hinglish using Latin script, matching the user's Romanized Hindi. Do not use Devanagari."
            else:
                language_instruction = "Reply in English, matching the user's language."
            system_instruction = (
                "You are AAINA, the smart mirror voice AI assistant.\n"
                "Be candid and practical. Avoid generic praise; give a specific, constructive fix when something is off. Never insult the user's body or appearance.\n"
                "Keep answers direct, natural, conversational, and under two short sentences.\n"
                "Never use markdown formatting, asterisks, bullet points, or numbered lists.\n"
                + language_instruction + "\n"
                + "You have access to the user's real-time smart mirror context below:\n"
                + prompt
            )
            for model_name in clean_models:
                try:
                    chat = client.chats.create(
                        model=model_name,
                        config={"system_instruction": system_instruction}
                    )
                    res = chat.send_message(query)
                    if res and res.text:
                        reply = res.text.strip()
                        # Clean asterisks or bullet markdown if any
                        reply = re.sub(r"[\*\_#`]", "", reply).strip()
                        if reply:
                            return reply
                except Exception as model_err:
                    logger.debug(f"Gemini API model {model_name} attempt: {model_err}")
                    continue
        except Exception as e:
            logger.warning(f"Google GenAI client error: {e}")

        return None

    @classmethod
    def ask_groq_api(cls, query: str, snapshot: Dict[str, Any]) -> Optional[str]:
        """
        Queries Groq Cloud API with grounded smart mirror context.
        Provides ultra-fast (~150-250ms) inference with Llama 3.3 70B / 3.1 8B.
        """
        from app.config.settings import settings
        api_key = settings.GROQ_API_KEY or os.environ.get("GROQ_API_KEY") or SettingsRepository.get("groq_api_key", default="")
        if not api_key:
            return None

        prompt = cls.build_llm_grounding_prompt(snapshot)
        import requests
        try:
            import urllib3
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        except Exception:
            pass

        models_to_try = [
            settings.GROQ_MODEL,
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant"
        ]
        clean_models = [m for m in dict.fromkeys(models_to_try) if m]

        system_instruction = (
            "You are AAINA, the smart mirror voice AI assistant.\n"
            "Keep answers direct, natural, conversational, and under two short sentences.\n"
            "Never use markdown formatting, asterisks, bold text, bullet points, or numbered lists because this will be spoken aloud.\n"
            "You have access to the user's real-time smart mirror context below:\n"
            + prompt
        )
        
        headers = {
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json"
        }
        
        import requests
        insecure = os.getenv("INSECURE_SSL", "true").lower() == "true"

        for model in clean_models:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": query}
                ],
                "max_tokens": 80,
                "temperature": 0.6
            }
            try:
                resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=5.0,
                    verify=not insecure
                )
                if resp.status_code == 200:
                    text_content = resp.text.strip()
                    if text_content.startswith("<"):
                        logger.warning("Network captive portal intercepted request. Please authenticate on WiFi.")
                        return None
                    data = resp.json()
                    reply = data["choices"][0]["message"]["content"].strip()
                    reply = re.sub(r"[\*\_#`]", "", reply).strip()
                    if reply:
                        logger.info(f"⚡ Groq voice answer generated ({model}): {reply}")
                        return reply
                elif resp.status_code == 404:
                    logger.debug(f"Groq model {model} not found, trying next...")
                    continue
                else:
                    logger.warning(f"Groq API returned status {resp.status_code}: {resp.text[:100]}")
            except Exception as e:
                logger.warning(f"Groq API error on {model}: {e}")
        return None

    @classmethod
    def ask_llm(cls, query: str, snapshot: Dict[str, Any]) -> str:
        """
        Executes query through:
        1. Grounded fast responder (<5ms for common assistant queries: capabilities, identity, weather, appearance)
        2. Groq Cloud API (Llama 3.3 70B / 3.1 8B — ultra-fast ~150-250ms voice latency)
        3. Google Gemini API (if key available)
        4. Local GGUF LLM (if loaded locally for open-ended queries)
        5. Final default fallback
        """
        # 1. Grounded instant responder for smart mirror domains
        fallback = cls.generate_grounded_fallback(query, snapshot)
        if fallback:
            return fallback

        # 2. Try Groq Cloud API (fastest voice turnaround on earth)
        groq_reply = cls.ask_groq_api(query, snapshot)
        if groq_reply:
            return groq_reply

        # 3. Try Google Gemini API for general intelligence on all questions
        gemini_reply = cls.ask_gemini_api(query, snapshot)
        if gemini_reply:
            return gemini_reply

        # 4. Try Local GGUF LLM if present
        llm = _get_local_llm()
        if llm:
            prompt = cls.build_llm_grounding_prompt(snapshot)
            prompt += "\nReply in English."
            try:
                res = llm.create_chat_completion(
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": query},
                    ],
                    max_tokens=50 if sys.platform.startswith("linux") else 90,
                    temperature=0.6,
                )
                return res["choices"][0]["message"]["content"].strip()
            except Exception as e:
                logger.error(f"Local LLM generation failed: {e}")

        return "I am AAINA, your smart mirror assistant. You can ask me about outfits, weather, your schedule, or reminders."

    @classmethod
    def process_query(
        cls,
        query: str,
        user_id: Optional[str] = None,
        esp32_data: Optional[Dict[str, Any]] = None,
        stylist_data: Optional[Dict[str, Any]] = None,
        grooming_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Primary entrypoint for the Voice Assistant:
        1. Evaluates Fast-Path Action & Exact Query Engine.
        2. If matched, performs action/lookup with zero hallucination.
        3. If not matched, pulls full snapshot and queries the grounded LLM.
        """
        if not user_id:
            user_id = SettingsRepository.get("active_user", default="guest")

        # 1. Fast-Path Engine
        action_res = cls.execute_action_or_query(
            query=query,
            user_id=user_id,
            esp32_data=esp32_data,
            stylist_data=stylist_data,
            grooming_data=grooming_data,
        )
        if action_res:
            reply = action_res["reply"]
            return {
                "status": "ok",
                "query": query,
                "reply": reply,
                "action": action_res["action"],
                "data": action_res.get("data"),
                "source": "action",
                "user_id": user_id,
            }

        # 2. Grounded LLM
        snapshot = cls.get_knowledge_snapshot(
            user_id=user_id,
            esp32_data=esp32_data,
            stylist_data=stylist_data,
            grooming_data=grooming_data,
        )
        llm_reply = cls.ask_llm(query, snapshot)

        return {
            "status": "ok",
            "query": query,
            "reply": llm_reply,
            "action": None,
            "data": None,
            "source": "llm",
            "user_id": user_id,
        }

    @classmethod
    def extract_spoken_name(cls, transcript: str) -> Optional[str]:
        """
        Robustly extracts a human name from speech-to-text transcripts.
        Handles phrases like:
          - "my name is rohit"
          - "i am priya"
          - "i'm alex"
          - "call me rohit sharma"
          - "rohit"
        """
        if not transcript or not isinstance(transcript, str):
            return None

        cleaned = transcript.strip().lower()
        # Remove punctuation
        cleaned = re.sub(r"[^\w\s]", "", cleaned)

        patterns = [
            r"(?:my name is|i am|im|this is|call me|names)\s+([a-z\s]+)",
            r"^([a-z]+(?:\s+[a-z]+)?)$",
        ]

        stopwords = {
            "hello", "hi", "hey", "aaina", "mirror", "please", "yes",
            "no", "what", "who", "thanks", "thank", "you", "ok", "okay", "the",
            "good", "morning", "afternoon", "evening", "stop", "cancel", "bye"
        }

        for pat in patterns:
            m = re.search(pat, cleaned)
            if m:
                candidate = m.group(1).strip()
                words = [w for w in candidate.split() if w not in stopwords and len(w) > 1]
                if words and len(words) <= 3:
                    # Return title-cased name, e.g. "Rohit" or "Rohit Sharma"
                    return " ".join(words).title()

        return None
