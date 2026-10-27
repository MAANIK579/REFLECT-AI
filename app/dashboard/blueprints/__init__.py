"""
app/dashboard/blueprints/__init__.py — Blueprint registry for ReflectAI dashboard.
"""

from app.dashboard.blueprints.voice_api import voice_bp
from app.dashboard.blueprints.face_api import face_bp
from app.dashboard.blueprints.wardrobe_api import wardrobe_bp
from app.dashboard.blueprints.sensors_api import sensors_bp
from app.dashboard.blueprints.widgets_api import widgets_bp

__all__ = [
    "voice_bp",
    "face_bp",
    "wardrobe_bp",
    "sensors_bp",
    "widgets_bp",
]
