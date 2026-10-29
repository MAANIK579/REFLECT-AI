"""
app/assistant/concierge.py — Multimodal Voice Concierge & Morning Briefing Service.

Aggregates:
- User identity & preferences (UserRepository)
- Live weather & forecast (WeatherService)
- Schedule & reminders (CalendarService / ReminderRepository)
- Live camera styling & grooming (MirrorStylist / GroomingClassifier / OutfitEngine)
- ESP32 indoor telemetry (temperature, humidity, motion)

Synthesizes voice briefing offline using Piper TTS and streams audio
or plays through mirror speakers.
"""

import hashlib
import io
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import wave
from datetime import datetime
from typing import Any, Callable, Dict, Optional

from app.calendar import CalendarService
from app.assistant.audio_playback import speaker_playback_lock
from app.config.settings import settings
from app.database.repositories import SettingsRepository, UserRepository
from app.recommendations import OutfitEngine
from app.weather import WeatherService

logger = logging.getLogger("reflectai.concierge")


def get_piper_binary() -> Optional[str]:
    """Finds the Piper TTS executable on Windows or Linux."""
    candidates = [
        settings.PROJECT_ROOT / "voice_engine" / "piper.exe",
        settings.PROJECT_ROOT / "voice_engine" / "piper",
        settings.PROJECT_ROOT / ".venv" / "bin" / "piper",
        settings.PROJECT_ROOT / ".venv" / "Scripts" / "piper.exe",
    ]
    for c in candidates:
        if c.exists() and os.access(str(c), os.X_OK | os.R_OK):
            return str(c)

    # Check system PATH
    found = shutil.which("piper") or shutil.which("piper.exe")
    if found:
        return found
    return None


def get_voice_model() -> Optional[str]:
    """Returns absolute path to the Piper ONNX voice model."""
    model_path = settings.PROJECT_ROOT / "voice_engine" / "en_US-lessac-medium.onnx"
    return str(model_path) if model_path.exists() else None


def get_espeak_data() -> Optional[str]:
    """Returns espeak-ng-data directory path for phonemization."""
    data_path = settings.PROJECT_ROOT / "voice_engine" / "espeak-ng-data"
    return str(data_path) if data_path.exists() else None


def get_alsa_playback_device() -> str:
    """
    Finds the active hardware playback device for ALSA.
    Prioritizes USB Audio / Sound Device, then onboard 3.5mm jack, before falling back to default.
    Returns e.g. 'plughw:3,0' so ALSA's plug layer automatically converts sample rates
    and channels for hardware compatibility.
    """
    try:
        if os.path.exists("/proc/asound/cards"):
            with open("/proc/asound/cards", "r") as f:
                cards = f.read()
            # 1. Look for USB sound device (e.g. C-Media, Texas Instruments PCM2902, generic USB audio)
            match = re.search(r"^\s*(\d+)\s+\[.*?(usb|sound|dongle|codec)", cards, re.IGNORECASE | re.MULTILINE)
            if match:
                return f"plughw:{match.group(1)},0"
            # 2. Look for 3.5mm Headphones jack (bcm2835)
            match = re.search(r"^\s*(\d+)\s+\[.*?(headphones|bcm2835)", cards, re.IGNORECASE | re.MULTILINE)
            if match:
                return f"plughw:{match.group(1)},0"
    except Exception:
        pass
    return "default"


_piper_voice = None
_piper_voice_lock = threading.Lock()


def get_piper_voice():
    """Lazily initializes and caches the in-memory PiperVoice engine for 5x-10x faster synthesis."""
    global _piper_voice
    if _piper_voice is None:
        with _piper_voice_lock:
            if _piper_voice is None:
                try:
                    from piper import PiperVoice
                    model_file = get_voice_model()
                    if model_file and os.path.exists(model_file):
                        logger.info(f"Loading in-memory PiperVoice model from {model_file}...")
                        _piper_voice = PiperVoice.load(model_file)
                        logger.info("In-memory PiperVoice engine loaded successfully.")
                except Exception as e:
                    logger.debug(f"PiperVoice in-memory load not available ({e}); will use subprocess fallback.")
    return _piper_voice


def get_audio_cache_dir() -> Path:
    cache_dir = settings.PROJECT_ROOT / "data" / "audio_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def get_cached_pcm_48k(text: str) -> Optional[bytes]:
    """Returns pre-resampled 48,000 Hz 16-bit mono PCM bytes if cached on disk."""
    try:
        clean = text.strip()
        key = hashlib.md5(clean.lower().encode("utf-8")).hexdigest()
        path = get_audio_cache_dir() / f"{key}_48k.raw"
        if path.exists() and path.stat().st_size > 0:
            return path.read_bytes()
    except Exception:
        pass
    return None


def store_cached_pcm_48k(text: str, pcm_bytes: bytes) -> None:
    """Stores 48,000 Hz 16-bit mono PCM bytes in the audio cache for instant replay."""
    try:
        clean = text.strip()
        key = hashlib.md5(clean.lower().encode("utf-8")).hexdigest()
        path = get_audio_cache_dir() / f"{key}_48k.raw"
        path.write_bytes(pcm_bytes)
    except Exception as e:
        logger.warning(f"Failed to cache audio: {e}")


def resample_wav_to_48k(wav_bytes: bytes) -> bytes:
    """Fast in-memory resampling of any WAV audio to 48,000 Hz 16-bit Mono PCM for hardware DAC."""
    import numpy as np
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf, "rb") as wf:
        framerate = wf.getframerate()
        raw_data = wf.readframes(wf.getnframes())
    audio_orig = np.frombuffer(raw_data, dtype=np.int16)
    if framerate == 48000:
        return audio_orig.tobytes()
    num_target = int(len(audio_orig) * 48000 / framerate)
    x_orig = np.linspace(0, 1, len(audio_orig))
    x_target = np.linspace(0, 1, num_target)
    return np.interp(x_target, x_orig, audio_orig).astype(np.int16).tobytes()


class VoiceConciergeService:
    _lock = threading.Lock()
    _is_playing = False
    _stop_requested = False

    @classmethod
    def get_time_greeting(cls, now: Optional[datetime] = None) -> str:
        if now is None:
            now = datetime.now()
        hour = now.hour
        if 4 <= hour < 12:
            return "Good morning"
        elif 12 <= hour < 17:
            return "Good afternoon"
        else:
            return "Good evening"

    @classmethod
    def build_briefing(
        cls,
        user_id: Optional[str] = None,
        weather_data: Optional[Dict[str, Any]] = None,
        esp32_data: Optional[Dict[str, Any]] = None,
        stylist_data: Optional[Dict[str, Any]] = None,
        grooming_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Builds a comprehensive, natural conversational briefing for the given user.
        """
        if not user_id:
            user_id = SettingsRepository.get("active_user", default="guest")

        user = UserRepository.get(user_id) if user_id else None
        user_name = user["name"] if user else (user_id.replace("_", " ").title() if user_id != "guest" else "there")

        now = datetime.now()
        time_greeting = cls.get_time_greeting(now)
        date_str = now.strftime("%A, %B %d")

        # 1. Greeting section
        greeting_text = f"{time_greeting}, {user_name}! Today is {date_str}."

        # 2. Outdoor Weather section
        if weather_data is None:
            try:
                weather_data = WeatherService.get_weather()
            except Exception as e:
                logger.warning(f"Could not load weather for briefing: {e}")
                weather_data = {}

        weather_text = ""
        temp = weather_data.get("temperature")
        cond = weather_data.get("condition", "Clear")
        city = weather_data.get("city", "your area")
        high = weather_data.get("high")
        low = weather_data.get("low")

        if temp is not None:
            weather_text = f"Right now in {city}, it's {int(round(float(temp)))} degrees and {cond.lower()}."
            if high is not None and low is not None:
                weather_text += f" You can expect a high of {int(round(float(high)))} and a low of {int(round(float(low)))} degrees."
        else:
            weather_text = "Weather data is currently updating."

        # 3. Schedule & Reminders section
        schedule_text = ""
        valid_events = []
        try:
            events = CalendarService.get_events_for_user(user_id)
            valid_events = [e for e in events if e.get("title") and "no more upcoming" not in e.get("title", "").lower()]
            if valid_events:
                if len(valid_events) == 1:
                    ev = valid_events[0]
                    schedule_text = f"On your agenda today, you have {ev['title']} at {ev['time']}."
                else:
                    ev1, ev2 = valid_events[0], valid_events[1]
                    schedule_text = f"You have {len(valid_events)} items scheduled today: {ev1['title']} at {ev1['time']}, followed by {ev2['title']} at {ev2['time']}."
            else:
                schedule_text = "You have a completely clear schedule today."
        except Exception as e:
            logger.warning(f"Could not load calendar events: {e}")
            schedule_text = "Your schedule is clear for today."

        coaching_text = ""
        if valid_events:
            event_title = str(valid_events[0].get("title", "")).lower()
            if "interview" in event_title:
                coaching_text = "Before your interview, prepare two concise examples of your impact, a clear opening, and one thoughtful question for the team."
            elif any(word in event_title for word in ("presentation", "presenting", "pitch")):
                coaching_text = "Before your presentation, rehearse the first minute, make your main recommendation explicit, and prepare for the toughest likely question."
            elif any(word in event_title for word in ("client", "strategy", "project")):
                coaching_text = "For your meeting, decide the one outcome you need, bring three concise agenda points, and end with a named owner and next step."
            elif len(valid_events) > 0:
                coaching_text = f"For {valid_events[0].get('title', 'your next event')}, arrive with one clear goal and the materials you need."

        # 4. Wardrobe & Mirror Stylist Advice
        style_text = ""
        if stylist_data and stylist_data.get("advice"):
            style_text = f"Mirror Stylist recommends: {stylist_data['advice']}"
        else:
            try:
                rec = OutfitEngine.recommend(user_id)
                items = rec.get("items", [])
                top_item = next((i for i in items if i.get("label") == "Top"), None)
                bot_item = next((i for i in items if i.get("label") == "Bottom"), None)
                if top_item and bot_item:
                    style_text = f"Today's recommended outfit is your {top_item['name']} paired with {bot_item['name']}."
                elif top_item:
                    style_text = f"For today's outfit, I suggest your {top_item['name']}."
                elif rec.get("reason"):
                    style_text = f"Styling tip: {rec.get('reason')}."
            except Exception as e:
                logger.warning(f"Could not load outfit recommendation: {e}")

        # Grooming compliment/check if present
        if grooming_data and grooming_data.get("status") == "ok":
            groom_advice = grooming_data.get("advice")
            if groom_advice:
                style_text = f"{style_text} {groom_advice}".strip()

        # 5. ESP32 Room Climate
        indoor_text = ""
        if esp32_data and esp32_data.get("temperature") is not None:
            in_temp = esp32_data.get("temperature")
            in_hum = esp32_data.get("humidity")
            if in_hum is not None:
                indoor_text = f"Your room is currently {float(in_temp):.1f} degrees with {int(round(float(in_hum)))} percent humidity."
            else:
                indoor_text = f"Your room temperature is {float(in_temp):.1f} degrees."

        # 6. Assemble complete conversational script
        parts = [greeting_text, weather_text, schedule_text]
        if style_text:
            parts.append(style_text)
        if coaching_text:
            parts.append(coaching_text)
        if indoor_text:
            parts.append(indoor_text)
        parts.append("Have a fantastic and productive day ahead!")

        full_text = " ".join(p.strip() for p in parts if p.strip())

        return {
            "status": "ok",
            "user_id": user_id,
            "user_name": user_name,
            "greeting": time_greeting,
            "full_text": full_text,
            "sections": {
                "greeting": greeting_text,
                "weather": weather_text,
                "schedule": schedule_text,
                "style": style_text,
                "coaching": coaching_text,
                "indoor": indoor_text,
            },
            "timestamp": time.time(),
        }

    @classmethod
    def synthesize_to_wav(cls, text: str) -> bytes:
        """
        Synthesizes text into high quality 22050Hz 16-bit Mono WAV bytes using Piper TTS.
        Prefers in-memory PiperVoice engine for 5x-10x faster generation.
        Falls back to piper executable/subprocess if in-memory engine is not active.
        Falls back to empty silent WAV if Piper engine is missing entirely.
        """
        voice = get_piper_voice()
        if voice is not None:
            try:
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    voice.synthesize_wav(text, wf)
                wav_bytes = buf.getvalue()
                if wav_bytes and len(wav_bytes) > 44:
                    return wav_bytes
            except Exception as e:
                logger.warning(f"In-memory Piper synthesis failed ({e}); falling back to subprocess.")

        piper_bin = get_piper_binary()
        model_file = get_voice_model()
        espeak_dir = get_espeak_data()

        if not piper_bin or not model_file or not os.path.exists(piper_bin) or not os.path.exists(model_file):
            logger.warning("Piper TTS binary or model not available; generating silent fallback WAV.")
            return cls._create_silent_wav()

        cmd = [piper_bin, "-m", model_file, "--output-raw"]
        if sys.platform.startswith("win") and espeak_dir and os.path.exists(espeak_dir):
            cmd.extend(["--espeak-ng-data", espeak_dir])

        try:
            res = subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=120,
            )
            if res.returncode != 0:
                logger.error(f"Piper TTS synthesis failed (code {res.returncode}): {res.stderr.decode('utf-8', errors='ignore')}")
                return cls._create_silent_wav()

            raw_pcm = res.stdout
            if not raw_pcm:
                logger.warning("Piper TTS returned empty audio data.")
                return cls._create_silent_wav()

            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(22050)
                wf.writeframes(raw_pcm)
            return buf.getvalue()
        except Exception as e:
            logger.error(f"Exception during Piper synthesis: {e}")
            return cls._create_silent_wav()

    @classmethod
    def _create_silent_wav(cls, duration_sec: float = 0.5) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(22050)
            num_samples = int(22050 * duration_sec)
            wf.writeframes(b"\x00\x00" * num_samples)
        return buf.getvalue()

    @classmethod
    def play_on_mirror_async(
        cls,
        text: str,
        user_id: Optional[str] = None,
        on_start: Optional[Callable[[str], None]] = None,
        on_finish: Optional[Callable[[], None]] = None,
    ):
        """
        Synthesizes and plays audio asynchronously on local speakers.
        On Linux / Raspberry Pi OS with PipeWire, routes directly through pw-play.
        Pre-synthesizes audio before acquiring the lock to avoid playback delays.
        Immediately stops any previous speech when a new query arrives.
        Guarantees on_finish callback execution even on failure or timeouts.
        """
        def _runner():
            # Stop any previous ambient playback so new direct response plays immediately
            cls.stop_playback()

            clean_text = (text or "").strip()
            if not clean_text:
                if on_finish:
                    try:
                        on_finish()
                    except Exception:
                        pass
                return

            # Check cache or synthesize audio OUTSIDE the playback lock
            cached_pcm = get_cached_pcm_48k(clean_text)
            wav_bytes = None

            if cached_pcm is None:
                # On macOS, use native say if Piper binary is not installed
                piper_bin = get_piper_binary()
                if sys.platform == "darwin" and (not piper_bin or not os.path.exists(piper_bin)):
                    if on_start:
                        try:
                            on_start(clean_text)
                        except Exception:
                            pass
                    which_say = shutil.which("say")
                    if which_say:
                        subprocess.run([which_say, "-v", "Aman", clean_text], timeout=45)
                    if on_finish:
                        try:
                            on_finish()
                        except Exception:
                            pass
                    return

                wav_bytes = cls.synthesize_to_wav(clean_text)
                if not wav_bytes:
                    logger.warning(f"Failed to synthesize audio for: '{clean_text[:50]}'")
                    if on_finish:
                        try:
                            on_finish()
                        except Exception:
                            pass
                    return

            try:
                with speaker_playback_lock(timeout=10.0):
                    with cls._lock:
                        cls._is_playing = True
                        cls._stop_requested = False

                    if on_start:
                        try:
                            on_start(clean_text)
                        except Exception:
                            pass

                    # 1. On Linux with PipeWire (pw-play) — lowest latency, zero device busy contention
                    if sys.platform.startswith("linux"):
                        if cached_pcm is not None:
                            try:
                                pw_proc = subprocess.run(
                                    ["pw-play", "--rate", "48000", "--channels", "1", "--format", "s16", "--raw", "-"],
                                    input=cached_pcm,
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.PIPE,
                                    timeout=45,
                                )
                                if pw_proc.returncode == 0:
                                    return
                                logger.warning(f"pw-play raw PCM exited {pw_proc.returncode}: {pw_proc.stderr.decode('utf-8', errors='ignore')}")
                            except Exception as e:
                                logger.warning(f"pw-play raw PCM execution failed: {e}")
                        elif wav_bytes is not None:
                            try:
                                pw_proc = subprocess.run(
                                    ["pw-play", "-"],
                                    input=wav_bytes,
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.PIPE,
                                    timeout=45,
                                )
                                if pw_proc.returncode == 0:
                                    # Cache short phrases (<160 chars) after successful play
                                    if len(clean_text) < 160:
                                        pcm_conv = resample_wav_to_48k(wav_bytes)
                                        if pcm_conv:
                                            store_cached_pcm_48k(clean_text, pcm_conv)
                                    return
                                logger.warning(f"pw-play WAV exited {pw_proc.returncode}: {pw_proc.stderr.decode('utf-8', errors='ignore')}")
                            except Exception as e:
                                logger.warning(f"pw-play WAV execution failed: {e}")

                        # Fallback to direct ALSA routing if PipeWire is unavailable
                        try:
                            audio_payload = cached_pcm if cached_pcm is not None else wav_bytes
                            cmd = ["aplay", "-D", "default"] if cached_pcm is None else ["aplay", "-D", "default", "-r", "48000", "-f", "S16_LE", "-t", "raw"]
                            aplay_proc = subprocess.run(
                                cmd,
                                input=audio_payload,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE,
                                timeout=45,
                            )
                            if aplay_proc.returncode == 0:
                                return
                        except Exception as aplay_err:
                            logger.warning(f"aplay fallback error: {aplay_err}")

                    # 2. PortAudio / sounddevice fallback (Windows, macOS, or generic Linux)
                    try:
                        import numpy as np
                        import sounddevice as sd

                        if cached_pcm is not None:
                            audio_arr = np.frombuffer(cached_pcm, dtype=np.int16)
                            sr = 48000
                        else:
                            import wave
                            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                                sr = wf.getframerate()
                                frames = wf.readframes(wf.getnframes())
                                audio_arr = np.frombuffer(frames, dtype=np.int16)

                        sd.play(audio_arr, samplerate=sr)
                        duration = len(audio_arr) / float(sr)
                        time.sleep(duration + 0.1)
                        sd.stop()
                    except Exception as sd_err:
                        logger.error(f"Mirror speaker sounddevice playback error: {sd_err}")
            except Exception as e:
                logger.error(f"Mirror speaker audio playback error: {e}")
            finally:
                with cls._lock:
                    cls._is_playing = False
                    cls._stop_requested = False
                if on_finish:
                    try:
                        on_finish()
                    except Exception:
                        pass

        thread = threading.Thread(target=_runner, daemon=True)
        thread.start()

    @classmethod
    def stop_playback(cls):
        """Stops any active audio playback on mirror immediately."""
        with cls._lock:
            cls._stop_requested = True
        if sys.platform.startswith("linux"):
            try:
                subprocess.run(["pkill", "-f", "pw-play"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                subprocess.run(["pkill", "-f", "aplay"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass
        with cls._lock:
            cls._is_playing = False

    @classmethod
    def prewarm_and_cache_greetings(cls):
        """
        Pre-warms the in-memory PiperVoice engine and caches standard walk-up
        greetings for all registered users so greetings play with ZERO delay.
        Runs in background thread.
        """
        def _prewarm():
            try:
                voice = get_piper_voice()
                if not voice:
                    return
                users = ["daksh", "maanik", "keshav", "divya", "guest"]
                user_titles = {
                    "daksh": "Daksh",
                    "maanik": "Maanik",
                    "keshav": "Keshav",
                    "divya": "Divya",
                    "guest": "Friend",
                }
                greetings = ["Good morning", "Good afternoon", "Good evening"]
                for uid in users:
                    name = user_titles.get(uid, uid.title())
                    for gr in greetings:
                        text = f"{gr}, {name}! Welcome to ReflectAI."
                        if get_cached_pcm_48k(text) is None:
                            try:
                                wav = cls.synthesize_to_wav(text)
                                if wav:
                                    pcm = resample_wav_to_48k(wav)
                                    store_cached_pcm_48k(text, pcm)
                                    logger.info(f"Cached greeting audio for '{text}'")
                            except Exception as e:
                                logger.warning(f"Failed to pre-cache '{text}': {e}")
            except Exception as e:
                logger.warning(f"Error in prewarm_and_cache_greetings: {e}")

        threading.Thread(target=_prewarm, daemon=True).start()
