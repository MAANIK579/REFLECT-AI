"""
app/dashboard/blueprints/widgets_api.py — Weather, calendar, and reminders API blueprint.
"""

import datetime
import logging
from flask import Blueprint, jsonify, request

from app.calendar import CalendarService
from app.database.repositories import ReminderRepository, SettingsRepository
from app.weather import WeatherService

logger = logging.getLogger("reflectai.dashboard.widgets")

widgets_bp = Blueprint("widgets_api", __name__)


@widgets_bp.route("/api/weather")
def weather():
    force_refresh = request.args.get("refresh", "false").lower() in ("1", "true", "yes")
    data = WeatherService.get_weather(force_refresh=force_refresh)
    return jsonify(data)


@widgets_bp.route("/api/calendar")
def calendar():
    user_id = request.args.get("user_id") or SettingsRepository.get("active_user", default="guest")
    target_date = request.args.get("date") or datetime.date.today().isoformat()
    events = CalendarService.get_events_for_user(user_id, target_date=target_date)
    return jsonify({
        "user_id": user_id,
        "date": target_date,
        "events": events,
    })


@widgets_bp.route("/api/calendar", methods=["POST"])
def api_calendar_post():
    data = request.get_json(force=True, silent=True) or {}
    user_id = data.get("user_id") or SettingsRepository.get("active_user", default="guest")
    title = data.get("title", "").strip()
    time_str = data.get("time", "").strip() or "Today"
    event_date = data.get("date") or datetime.date.today().isoformat()

    if not title:
        return jsonify({"error": "title is required"}), 400

    event_id = CalendarService.add_event_for_user(user_id, title, time_str, event_date=event_date)
    return jsonify({
        "status": "ok",
        "message": f"Added '{title}' at {time_str} to schedule",
        "event": {
            "id": event_id,
            "user_id": user_id,
            "title": title,
            "time": time_str,
            "date": event_date,
            "type": "schedule",
        }
    })


@widgets_bp.route("/api/calendar/<int:event_id>", methods=["DELETE"])
def api_calendar_delete(event_id):
    CalendarService.delete_event(event_id)
    return jsonify({"status": "ok", "message": "Event deleted from schedule"})


@widgets_bp.route("/api/calendar/clear", methods=["POST", "DELETE"])
def api_calendar_clear():
    data = request.get_json(force=True, silent=True) or {}
    user_id = data.get("user_id") or request.args.get("user_id") or SettingsRepository.get("active_user", default="guest")
    CalendarService.clear_events_for_user(user_id)
    return jsonify({"status": "ok", "message": f"Schedule cleared for {user_id}"})


@widgets_bp.route("/api/reminders", methods=["GET"])
def api_reminders_list():
    user_id = request.args.get("user_id") or SettingsRepository.get("active_user", default="guest")
    reminders = ReminderRepository.list_for_user(user_id)
    return jsonify({"user_id": user_id, "reminders": reminders})


@widgets_bp.route("/api/reminders", methods=["POST"])
def api_reminders_add():
    data = request.get_json(force=True, silent=True) or request.form or {}
    user_id = data.get("user_id") or SettingsRepository.get("active_user", default="guest")
    title = data.get("title", "").strip()
    datetime_str = data.get("datetime", "").strip()
    if not title:
        return jsonify({"error": "title is required"}), 400
    if not datetime_str:
        datetime_str = datetime.datetime.now().strftime("%I:%M %p")
    ReminderRepository.create(user_id=user_id, title=title, datetime_str=datetime_str)
    return jsonify({"status": "ok", "message": "Reminder added"})


@widgets_bp.route("/api/reminders/<int:reminder_id>", methods=["DELETE"])
def api_reminders_delete(reminder_id):
    ReminderRepository.delete(reminder_id)
    return jsonify({"status": "ok"})
