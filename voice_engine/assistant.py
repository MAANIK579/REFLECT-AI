"""
assistant.py — full assistant loop using the small local LLM instead of
rigid phrase matching, with silence-based recording (stops automatically
once you stop talking, instead of a fixed time window).

Uses ONE continuous microphone stream that switches between "listening
for wake word" and "recording a command" internally — opening two
separate streams at once is unreliable on Windows, so we avoid that.

Say "hey aaina" -> speak your question -> it stops once you go quiet
-> Vosk transcribes -> the LLM (grounded with real time/date/weather)
replies -> Piper speaks it.
"""

import json
import difflib
import queue
import re
import subprocess
import sys
import threading
import time

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass
from datetime import datetime

import numpy as np
import requests
import sounddevice as sd
try:
    from llama_cpp import Llama
    _HAS_LLAMA = True
except ImportError:
    _HAS_LLAMA = False

try:
    from openwakeword.model import Model
    _HAS_OPENWAKEWORD = True
except ImportError:
    _HAS_OPENWAKEWORD = False

try:
    from faster_whisper import WhisperModel
    _HAS_WHISPER = True
except ImportError:
    _HAS_WHISPER = False

try:
    from vosk import KaldiRecognizer, Model as VoskModel
    _HAS_VOSK = True
except ImportError:
    _HAS_VOSK = False

import os
import sys
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = Path(SCRIPT_DIR).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from app.assistant import VoiceBrain
    _HAS_VOICE_BRAIN = True
except Exception:
    _HAS_VOICE_BRAIN = False

from app.assistant.audio_playback import is_speaker_busy, speaker_playback_lock

# ---------- Config ----------
SAMPLE_RATE = 16000
WAKE_FRAME_SIZE = 1280       # openWakeWord expects 80ms chunks at 16kHz
WAKE_THRESHOLD = float(os.getenv("WAKE_THRESHOLD", "0.30"))  # Calibrated for sensitive wake word detection

WAKE_WORD_MODEL = os.getenv("WAKE_WORD_MODEL", "")

VOSK_MODEL_PATH = os.path.join(SCRIPT_DIR, "model")

def get_best_llm_model():
    """
    Selects the highest capability model available in voice_engine:
    On Linux / Raspberry Pi: selects 0.5B first for ~4s low-latency inference and minimal RAM usage.
    """
    custom = os.getenv("LLM_MODEL_PATH")
    if custom and os.path.exists(custom):
        return custom

    if sys.platform.startswith("linux"):
        candidates = [
            os.path.join(SCRIPT_DIR, "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
            os.path.join(SCRIPT_DIR, "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
            os.path.join(SCRIPT_DIR, "qwen2.5-3b-instruct-q4_k_m.gguf"),
        ]
    else:
        candidates = [
            os.path.join(SCRIPT_DIR, "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
            os.path.join(SCRIPT_DIR, "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
            os.path.join(SCRIPT_DIR, "qwen2.5-3b-instruct-q4_k_m.gguf"),
        ]
    for c in candidates:
        if os.path.exists(c) and os.path.getsize(c) > 100 * 1024 * 1024:
            return c
    return candidates[-1]

LLM_MODEL_PATH = get_best_llm_model()
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "5000"))
WEATHER_API_URL = f"http://localhost:{DASHBOARD_PORT}/api/weather"
VOICE_EVENT_URL = f"http://localhost:{DASHBOARD_PORT}/api/voice/event"
VOICE_ASK_URL = f"http://localhost:{DASHBOARD_PORT}/api/voice/ask"
ACTIVE_USER_URL = f"http://localhost:{DASHBOARD_PORT}/api/user/active"
PENDING_ENROLLMENT_URL = f"http://localhost:{DASHBOARD_PORT}/api/face/pending-enrollment"
PRIVACY_STATUS_URL = f"http://localhost:{DASHBOARD_PORT}/api/privacy/status"
def get_alsa_playback_device() -> str:
    """
    Finds the active hardware playback device for ALSA.
    Prioritizes USB Audio / Sound Device, then onboard 3.5mm jack, before falling back to default.
    Returns e.g. 'plughw:3,0' so ALSA's plug layer automatically converts sample rates
    (e.g. 22050 -> 48000) and channels (mono -> stereo) for hardware compatibility.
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


def get_active_user_name() -> str:
    """Fetches active user display name from dashboard API for personalized spoken responses."""
    try:
        user_res = requests.get(ACTIVE_USER_URL, timeout=0.8)
        if user_res.status_code == 200:
            data = user_res.json()
            user_obj = data.get("user")
            if user_obj and user_obj.get("name"):
                return user_obj["name"]
            uid = data.get("active_user")
            if uid and uid.lower() not in ("guest", "default"):
                return uid.title()
    except Exception:
        pass
    return ""


def notify_ui(state_name, text="", reply=""):
    """
    Sends voice assistant state transitions and transcripts to the mirror UI.
    Runs asynchronously in a background daemon thread so it never delays the audio loop.
    """
    def _post():
        try:
            requests.post(
                VOICE_EVENT_URL,
                json={"state": state_name, "text": text, "reply": reply},
                timeout=0.5,
            )
        except Exception:
            pass  # Mirror UI might not be running; assistant continues working offline

    threading.Thread(target=_post, daemon=True).start()


import shutil

PIPER_EXE = os.path.join(SCRIPT_DIR, "piper.exe")
VOICE_MODEL = os.path.join(SCRIPT_DIR, "en_US-lessac-medium.onnx")
ESPEAK_DATA = os.path.join(SCRIPT_DIR, "espeak-ng-data")
TTS_SAMPLE_RATE = 22050

def _get_tts_runner():
    """Detect platform TTS binary: Windows piper.exe, Linux .venv/bin/piper, macOS say, or espeak-ng."""
    if sys.platform.startswith("win") and os.path.exists(PIPER_EXE):
        return ("piper_win", PIPER_EXE)
    
    # Check Linux venv piper
    venv_piper = os.path.join(sys.prefix, "bin", "piper")
    if os.path.exists(venv_piper):
        return ("piper_linux", venv_piper)

    # Check PATH piper
    which_piper = shutil.which("piper")
    if which_piper:
        return ("piper_linux", which_piper)

    # Check macOS native say
    if sys.platform == "darwin":
        which_say = shutil.which("say")
        if which_say:
            return ("say", which_say)

    # Fallback to system espeak-ng
    which_espeak = shutil.which("espeak-ng")
    if which_espeak:
        return ("espeak", which_espeak)

    return ("none", None)


def _generate_beep_wav(sr=SAMPLE_RATE):
    """Generates a pleasant two-tone ascending smart-assistant chime (D5 -> A5)."""
    try:
        import io, wave
        # Note 1: 587.3 Hz (D5), 80ms
        dur1 = 0.080
        t1 = np.linspace(0, dur1, int(sr * dur1), dtype=np.float32)
        env1 = np.ones_like(t1)
        fade1 = int(sr * 0.008)
        env1[:fade1] = np.linspace(0, 1, fade1)
        env1[-fade1:] = np.linspace(1, 0, fade1)
        tone1 = (0.55 * np.sin(2 * np.pi * 587.33 * t1) * env1 * 32767).astype(np.int16)

        # Note 2: 880.0 Hz (A5), 140ms
        dur2 = 0.140
        t2 = np.linspace(0, dur2, int(sr * dur2), dtype=np.float32)
        env2 = np.ones_like(t2)
        fade2 = int(sr * 0.012)
        env2[:fade2] = np.linspace(0, 1, fade2)
        env2[-fade2:] = np.linspace(1, 0, fade2)
        tone2 = (0.60 * np.sin(2 * np.pi * 880.0 * t2) * env2 * 32767).astype(np.int16)

        full_tone = np.concatenate([tone1, tone2])
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(full_tone.tobytes())
        return buf.getvalue()
    except Exception:
        return b""

_PRELOADED_BEEP_WAV = _generate_beep_wav()

def play_beep():
    """Play a pleasant chime for instant wake-word acknowledgement asynchronously (<2ms latency)."""
    if not _PRELOADED_BEEP_WAV:
        return
    def _run():
        if sys.platform.startswith("linux"):
            try:
                res = subprocess.run(
                    ["pw-play", "-"],
                    input=_PRELOADED_BEEP_WAV,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=1.0,
                )
                if res.returncode == 0:
                    return
            except Exception:
                pass
            try:
                subprocess.run(
                    ["aplay", "-D", "default", "-q"],
                    input=_PRELOADED_BEEP_WAV,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=1.0,
                )
            except Exception:
                pass
        else:
            try:
                sd.play(np.frombuffer(_PRELOADED_BEEP_WAV[44:], dtype=np.int16), SAMPLE_RATE)
            except Exception:
                pass
    threading.Thread(target=_run, daemon=True).start()

    try:
        t = np.linspace(0, 0.11, int(SAMPLE_RATE * 0.11), dtype=np.float32)
        tone = (0.35 * np.sin(2 * np.pi * 880 * t) * 32767).astype(np.int16)
        sd.play(tone, samplerate=SAMPLE_RATE)
        sd.wait()
    except Exception as e:
        print(f"  [Beep] Could not play tone: {e}")

# Silence & Speech detection tuning (values are on raw int16 amplitude)
SPEECH_THRESHOLD = int(os.getenv("SPEECH_THRESHOLD", "220"))      # Calibrated: lower threshold ensures soft speech is not missed
SILENCE_THRESHOLD = int(os.getenv("SILENCE_THRESHOLD", "160"))     # Calibrated: prevents cutting off early
SILENCE_DURATION = float(os.getenv("SILENCE_DURATION", "0.9"))     # seconds of quiet AFTER speech before processing command
MAX_RECORD_SECONDS = 15     # maximum command length once speaking has started
NO_SPEECH_TIMEOUT = 30      # max seconds to wait in listening mode if nobody speaks at all
MIN_RECORD_SECONDS = 0.4    # minimum speaking time before silence check engages

STOP_PHRASES = [
    "stop", "cancel", "never mind", "nevermind",
    "exit", "quit", "shut up", "bye", "stop listening",
    "go to sleep"
]


def is_stop_command(text):
    if not text:
        return False
    clean = text.strip().lower()
    words = clean.split()
    return clean in STOP_PHRASES or any(w in STOP_PHRASES for w in words)


WAKE_PHONETICS = (
    "hey aaina", "hey aania", "hey aina", "hey ayna", "hey ayina", "hey anna", "hey ana", "hey ina", "hey ena",
    "hey ayana", "hey iana", "hey aana", "hey mirror", "hi aaina", "hi aania", "hi aina", "hi ayna",
    "hello aaina", "hello aania", "hello aina", "ok aaina", "ok aania", "okay aaina", "okay aania",
    "suno aaina", "suno aania", "sun aaina", "he aaina", "he aania", "he aina",
    "hey in a", "hey i know", "hey eye know", "hey on a", "hey aye know", "hey i now",
    "hey hyena", "hey arena", "hey china", "hey dino", "hey fiona", "fiona",
    "hi in a", "hi i know", "hi eye know", "ok in a", "okay in a", "suno in a",
    "aaina", "aania", "aina", "ayna", "ayina", "anna", "ana", "ina", "ena",
    "ayana", "iana", "aana", "anya", "aanya", "ania", "hey anya", "hey aanya", "hey ania",
    "in a", "i know", "eye know", "mirror", "reflect",
    "here we go", "here and now", "here now", "hey now", "hi now", "yeah", "hey", "hi", "hello"
)

WAKE_GRAMMAR_WORDS = [
    "hey ana", "hey anna", "hey ina", "hey ena", "hey fiona",
    "hey in a", "hey on a", "hey eye know", "hey i know", "hey i now", "hey hi know",
    "hey hyena", "hey arena", "hey china", "hey mirror", "hey reflect",
    "hi ana", "hi anna", "hi ina", "hi fiona", "hi mirror",
    "hello mirror", "hello anna",
    "ana", "anna", "ina", "fiona", "mirror", "reflect",
    "here we go", "here and now", "here", "now", "yeah", "hey", "hi", "hello",
    "[unk]"
]


def _wake_phrase_in_text(text, wake_phonetics=WAKE_PHONETICS):
    """Match the wake phrase despite small Vosk spelling or segmentation errors."""
    if not text:
        return False
    normalized = re.sub(r"[^a-z\s]", " ", text.lower())
    words = normalized.split()
    if not words:
        return False

    # 1. Direct match in wake phonetics
    compact = " ".join(words)
    if any(phrase in compact for phrase in wake_phonetics):
        return True

    # 2. Fuzzy match single-word aliases (e.g. aaina, aania, aina, ayna, anna, ana, etc.)
    aliases = ("aaina", "aania", "aina", "ayna", "ayina", "anna", "ana", "ayana",
               "iana", "aana", "anya", "aanya", "ania", "hyena", "china", "fiona")
    for word in words:
        if len(word) >= 3:
            for alias in aliases:
                if difflib.SequenceMatcher(None, word, alias).ratio() >= 0.72:
                    return True

    # 3. Two-word split utterances for 'aaina' (e.g. "in a", "i know", "eye know", "on a")
    wake_splits = {"in a", "i know", "eye know", "on a", "aye know", "i now", "i no", "hi know", "a in a", "fiona"}
    if compact in wake_splits or compact in aliases:
        return True

    # If greeting preceded the split:
    if len(words) <= 4 and any(w in ("hey", "hi", "ok", "okay", "hello", "sun", "suno", "he", "yeah") for w in words):
        bigrams = [" ".join(words[i:i+2]) for i in range(len(words)-1)]
        if any(bg in wake_splits for bg in bigrams):
            return True

    return False


def _create_wake_recognizer(model, sample_rate):
    """
    Unconstrained phonetic recognizer allows Vosk to decode spoken syllables
    matching WAKE_PHONETICS and inline commands without dropping unfamiliar words as [unk].
    """
    return KaldiRecognizer(model, sample_rate)


# ---------- Setup ----------
print("Loading models... (this can take a bit)")

def _load_wakeword_model(model_name=""):
    """Try multiple initialization strategies for different openwakeword versions."""
    import openwakeword
    
    # First, ensure requested pretrained model is downloaded if helper exists
    try:
        if hasattr(openwakeword, "utils") and hasattr(openwakeword.utils, "download_models"):
            openwakeword.utils.download_models(model_names=[model_name])
    except Exception:
        pass

    # Resolve actual model file path for openwakeword v0.4
    matched_paths = []
    if hasattr(openwakeword, "get_pretrained_model_paths"):
        try:
            available = openwakeword.get_pretrained_model_paths()
            matched_paths = [p for p in available if model_name in os.path.basename(p)]
            if not matched_paths and available:
                matched_paths = [available[0]]
        except Exception as e:
            print(f"  Note: get_pretrained_model_paths error: {e}")

    target_path = matched_paths[0] if matched_paths else model_name

    errors = []
    strategies = [
        ("v0.4 resolved path",  lambda: Model(wakeword_model_paths=[target_path])),
        ("v0.6+ with ONNX",     lambda: Model(wakeword_models=[model_name], inference_framework="onnx")),
        ("v0.6+ default",       lambda: Model(wakeword_models=[model_name])),
        ("v0.4 legacy string",  lambda: Model(wakeword_model_paths=[model_name])),
    ]
    for label, init_fn in strategies:
        try:
            m = init_fn()
            print(f"  Loaded wake word via: {label} (model: {os.path.basename(str(target_path))})")
            return m
        except Exception as e:
            errors.append(f"    {label}: {e}")
            continue

    error_detail = "\n".join(errors)
    raise RuntimeError(
        f"Could not initialize openWakeWord model.\n"
        f"Tried {len(strategies)} strategies, all failed:\n{error_detail}"
    )

oww_model = None
if WAKE_WORD_MODEL and WAKE_WORD_MODEL.lower() not in ("hey_jarvis", "jarvis", "none", "false", "") and _HAS_OPENWAKEWORD:
    try:
        oww_model = _load_wakeword_model(WAKE_WORD_MODEL)
        print(f"  Wake word neural model: {WAKE_WORD_MODEL}")
    except Exception as e:
        print(f"  Note: Custom wake word model '{WAKE_WORD_MODEL}' could not be loaded ({e}).")
        oww_model = None

if oww_model is None:
    print("  Wake Word Engine: Vosk Real-Time Phonetics ('Hey AAINA')")

# Speech-to-Text: Local Vosk (Default, 100% offline & fast) with optional Faster-Whisper
whisper_model = None
vosk_model = None
use_whisper = False

enable_whisper = os.getenv("ENABLE_FASTER_WHISPER", "0").lower() in ("1", "true", "yes")
if _HAS_WHISPER and enable_whisper:
    try:
        whisper_model = WhisperModel("base.en", device="cpu", compute_type="int8")
        use_whisper = True
        print("  STT Engine: Faster-Whisper (base.en, int8)")
    except Exception as e:
        print(f"  Faster-Whisper init failed ({e}), falling back to Vosk...")

if not use_whisper and _HAS_VOSK and os.path.exists(VOSK_MODEL_PATH):
    vosk_model = VoskModel(VOSK_MODEL_PATH)
    print("  STT Engine: Vosk (offline)")

_llm_instance = None
_llm_attempted = False
_llm_lock = threading.Lock()

def get_llm():
    """Lazily loads local LLM on first conversational demand rather than blocking startup."""
    global _llm_instance, _llm_attempted
    if _llm_instance is not None:
        return _llm_instance
    if _llm_attempted:
        return None
    with _llm_lock:
        if _llm_instance is not None:
            return _llm_instance
        if _llm_attempted:
            return None
        _llm_attempted = True
        if _HAS_LLAMA and os.path.exists(LLM_MODEL_PATH):
            try:
                print(f"  Loading LLM Model: {os.path.basename(LLM_MODEL_PATH)}...")
                _llm_instance = Llama(model_path=LLM_MODEL_PATH, n_ctx=2048, n_threads=4, verbose=False)
                print(f"  ✓ LLM Model loaded successfully ({os.path.basename(LLM_MODEL_PATH)})")
            except Exception as e:
                print(f"  Llama init failed ({e}). Using VoiceBrain deterministic hub.")
        else:
            print("  Local LLM not configured. Using fast VoiceBrain reasoning.")
        return _llm_instance

_piper_voice_instance = None
_piper_voice_lock = threading.Lock()

def get_in_memory_piper_voice():
    """Loads and caches PiperVoice in memory for sub-second offline TTS synthesis on Linux / Raspberry Pi."""
    global _piper_voice_instance
    if _piper_voice_instance is None:
        with _piper_voice_lock:
            if _piper_voice_instance is None:
                try:
                    from piper import PiperVoice
                    if os.path.exists(VOICE_MODEL):
                        _piper_voice_instance = PiperVoice.load(VOICE_MODEL)
                except Exception:
                    _piper_voice_instance = False
    return _piper_voice_instance if _piper_voice_instance is not False else None

# Preload in-memory Piper TTS model in background for instantaneous first response on Linux/Pi
if sys.platform.startswith("linux"):
    threading.Thread(target=get_in_memory_piper_voice, daemon=True, name="PiperPreloader").start()

audio_queue = queue.Queue()

# state.mode: "wake" or "command"
state = {
    "mode": "wake",
    "buffer": [],
    "pre_speech_buffer": [],
    "speech_detected": False,
    "silence_start": None,
    "record_start": None,
}


_is_speaking = False
_privacy_mode = False
_active_mic_stream = None


def audio_callback(indata, frames, time_info, status):
    if not _privacy_mode and not _is_speaking:
        if audio_queue.qsize() > 30:
            try:
                for _ in range(15):
                    audio_queue.get_nowait()
            except Exception:
                pass
        audio_queue.put(bytes(indata))


def audio_callback_48k(indata, frames, time_info, status):
    """Downsamples 48kHz hardware stream to 16kHz via anti-aliased 3-point box averaging."""
    if not _privacy_mode and not _is_speaking:
        if audio_queue.qsize() > 30:
            try:
                for _ in range(15):
                    audio_queue.get_nowait()
            except Exception:
                pass
        arr = np.frombuffer(indata, dtype=np.int16)
        c32 = arr.astype(np.int32)
        rem = len(c32) % 3
        if rem != 0:
            c32 = c32[:-rem]
        downsampled = ((c32[0::3] + c32[1::3] + c32[2::3]) // 3).astype(np.int16)
        audio_queue.put(bytes(downsampled))


def _privacy_status_from_dashboard():
    try:
        response = requests.get(PRIVACY_STATUS_URL, timeout=0.5)
        if response.status_code == 200:
            return bool(response.json().get("privacy_mode", False))
    except Exception:
        pass
    return False


def _clear_audio_queue():
    while not audio_queue.empty():
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break


def _monitor_privacy_mode():
    global _privacy_mode, _active_mic_stream
    previous_mode = _privacy_mode
    while True:
        _privacy_mode = _privacy_status_from_dashboard()
        mic_stream = _active_mic_stream
        if mic_stream is not None:
            try:
                if _privacy_mode:
                    if mic_stream.active:
                        mic_stream.stop()
                    mic_stream.close()
                    _active_mic_stream = None
                    _clear_audio_queue()
                    state["mode"] = "wake"
                    notify_ui("idle")
                    print("Privacy mode enabled; microphone device released.")
            except Exception as e:
                print(f"Microphone privacy control error: {e}")
        elif not _privacy_mode:
            try:
                _active_mic_stream = get_input_stream()
                _active_mic_stream.start()
                _clear_audio_queue()
                print("Privacy mode disabled; microphone device reopened.")
            except Exception as e:
                _active_mic_stream = None
                print(f"Could not reopen microphone after privacy mode: {e}")
        elif _privacy_mode != previous_mode:
            _clear_audio_queue()
        previous_mode = _privacy_mode
        time.sleep(0.5)


def speak(text):
    with speaker_playback_lock():
        _speak_with_speaker_lock(text)


def _speak_with_speaker_lock(text):
    global _is_speaking
    print(f"Assistant: {text}")
    piper_model = VOICE_MODEL
    runner_type, runner_bin = _get_tts_runner()
    if runner_type == "none":
        print("  [TTS Warning] No TTS synthesizer found (piper/espeak-ng).")
        return

    _is_speaking = True
    try:
        if runner_type == "piper_win":
            result = subprocess.run(
                [
                    runner_bin,
                    "--model", piper_model,
                    "--espeak-ng-data", ESPEAK_DATA,
                    "--output-raw",
                ],
                input=text.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=45,
            )
            if result.returncode == 0:
                audio = np.frombuffer(result.stdout, dtype=np.int16)
                sd.play(audio, samplerate=TTS_SAMPLE_RATE)
                sd.wait()
                return
        elif runner_type == "piper_linux":
            wav_bytes = None
            voice = get_in_memory_piper_voice()
            if voice is not None:
                try:
                    import io, wave
                    buf = io.BytesIO()
                    with wave.open(buf, "wb") as wf:
                        voice.synthesize_wav(text, wf)
                    wav_bytes = buf.getvalue()
                except Exception as e:
                    print(f"  [TTS] In-memory Piper synthesis exception: {e}")
                    wav_bytes = None

            if not wav_bytes:
                # Piper CLI fallback
                result = subprocess.run(
                    [
                        runner_bin,
                        "-m", piper_model,
                        "--output_file", "-",
                    ],
                    input=text.encode("utf-8"),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=45,
                )
                if result.returncode == 0 and result.stdout:
                    wav_bytes = result.stdout

            if wav_bytes:
                # 1. PipeWire native playback (lowest latency, zero device busy contention)
                try:
                    pw_res = subprocess.run(
                        ["pw-play", "-"],
                        input=wav_bytes,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=40,
                    )
                    if pw_res.returncode == 0:
                        return
                except Exception:
                    pass

                # 2. ALSA default routing fallback
                try:
                    aplay_def = subprocess.run(
                        ["aplay", "-D", "default"],
                        input=wav_bytes,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=40,
                    )
                    if aplay_def.returncode == 0:
                        return
                except Exception:
                    pass

                # 3. SoundDevice fallback
                try:
                    import io, wave
                    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                        sr = wf.getframerate()
                        frames = wf.readframes(wf.getnframes())
                        audio_arr = np.frombuffer(frames, dtype=np.int16)
                    sd.play(audio_arr, samplerate=sr)
                    sd.wait()
                    return
                except Exception:
                    pass
        elif runner_type == "say":
            subprocess.run([runner_bin, "-v", "Aman", text], timeout=30)
            return
        elif runner_type == "espeak":
            subprocess.run([runner_bin, "-v", "en", "-s", "150", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
            return

        # Fallback to system espeak-ng if piper failed or was not found
        subprocess.run(["espeak-ng", "-s", "150", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
    except Exception as e:
        print(f"TTS error: {e}")
    finally:
        # Flush audio queue so mic feedback from speakers never leaks into wake or command state
        time.sleep(0.08)
        while not audio_queue.empty():
            try:
                audio_queue.get_nowait()
            except Exception:
                break
        _is_speaking = False


def get_context_facts():
    now = datetime.now()
    facts = [
        f"Current time: {now.strftime('%I:%M %p')}",
        f"Current date: {now.strftime('%A, %B %d, %Y')}",
    ]
    try:
        res = requests.get(WEATHER_API_URL, timeout=1.5)
        data = res.json()
        if "temperature" in data:
            facts.append(
                f"Current weather: {data['temperature']}°, {data['condition']}, "
                f"in {data['city']}"
            )
        else:
            facts.append("Current weather: unavailable")
    except Exception:
        facts.append("Current weather: unavailable")

    # Fetch active user profile for personalized responses
    try:
        res = requests.get(ACTIVE_USER_URL, timeout=1)
        user_data = res.json()
        user = user_data.get("user", {})
        name = user.get("name", "User")
        user_id = user.get("id", "guest")
        facts.append(f"Active user: {name}")
        
        cal_res = requests.get(f"http://localhost:{DASHBOARD_PORT}/api/calendar?user_id={user_id}", timeout=1)
        cal_data = cal_res.json()
        events = cal_data.get("events", [])
        if events:
            cal_str = "; ".join([f"{e['time']}: {e['title']}" for e in events if e['title']])
            facts.append(f"User's schedule today: {cal_str}")

        # Fetch live camera clothing detection and stylist advice
        try:
            stylist_res = requests.get(f"http://localhost:{DASHBOARD_PORT}/api/mirror/clothing/status?user_id={user_id}", timeout=1)
            stylist_data = stylist_res.json()
            if stylist_data and stylist_data.get("status") == "ok":
                detected = stylist_data.get("detected", {})
                advice = stylist_data.get("advice", "")
                if detected.get("name"):
                    facts.append(f"Camera detected user is wearing: {detected['name']}.")
                if advice:
                    facts.append(f"AI Stylist clothing advice: {advice}")
        except Exception:
            pass

        # Fetch live camera grooming & appearance analysis
        try:
            groom_res = requests.get(f"http://localhost:{DASHBOARD_PORT}/api/mirror/grooming/status?user_id={user_id}", timeout=1)
            groom_data = groom_res.json()
            if groom_data and groom_data.get("status") == "ok":
                hair = groom_data.get("hair", "")
                beard = groom_data.get("facial_hair", "")
                skin = groom_data.get("skin", "")
                groom_advice = groom_data.get("advice", "")
                facts.append(f"User grooming & appearance: hair: {hair}; facial hair: {beard}; skin: {skin}.")
                if groom_advice:
                    facts.append(f"Grooming & wellness advice: {groom_advice}")
        except Exception:
            pass
    except Exception:
        pass  # Mirror server may not be running

    return "\n".join(facts)


def build_system_prompt():
    facts = get_context_facts()
    return (
        "You are a helpful voice assistant embedded in a smart mirror named ReflectAI. "
        "Keep every answer to one or two short sentences. Be candid, practical, and "
        "conversational; avoid generic praise, give specific fixes, and never insult the user. No bullet points or markdown.\n\n"
        "Reply in English.\n\n"
        "Use the facts below when asked about time, date, weather, the user's schedule, "
        "what they are wearing, or how their hair, beard, skin, and grooming look. "
        "If asked something these facts don't cover, answer normally from general knowledge.\n\n"
        f"{facts}"
    )


def ask_llm(user_text):
    # 1. Primary: Use VoiceBrain (Fast-path actions, instant mirror responses, and Groq Cloud Llama in ~200ms)
    if _HAS_VOICE_BRAIN:
        try:
            active_uid = get_active_user() or "guest"
            res = VoiceBrain.process_query(user_text, user_id=active_uid)
            if res and res.get("reply"):
                return res["reply"]
        except Exception as e:
            print(f"VoiceBrain error: {e}")

    # 2. Secondary fallback: Local GGUF LLM only if VoiceBrain failed or returned nothing
    model = get_llm()
    if model is not None:
        try:
            response = model.create_chat_completion(
                messages=[
                    {"role": "system", "content": build_system_prompt()},
                    {"role": "user", "content": user_text},
                ],
                max_tokens=60,
                temperature=0.6,
            )
            return response["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"Local LLM fallback error: {e}")

    return "I am here."


def transcribe(raw_frames):
    if not raw_frames:
        return ""

    if use_whisper and whisper_model is not None:
        try:
            raw_bytes = b"".join(raw_frames)
            audio_int16 = np.frombuffer(raw_bytes, dtype=np.int16)
            audio_float32 = audio_int16.astype(np.float32) / 32768.0
            segments, _ = whisper_model.transcribe(audio_float32, beam_size=1, language="en")
            text = " ".join(s.text for s in segments).strip()
            if text:
                return text
        except Exception as e:
            print(f"Faster-Whisper transcription error: {e}")

    # Fallback to Vosk
    if vosk_model is not None:
        try:
            raw_bytes = b"".join(raw_frames)
            audio_arr = np.frombuffer(raw_bytes, dtype=np.int16)
            # Automatic gain control / dynamic range normalization for microphone audio
            max_amp = np.max(np.abs(audio_arr)) if len(audio_arr) > 0 else 0
            if 0 < max_amp < 14000:
                scale = min(3.5, 16000.0 / max(1, max_amp))
                audio_arr = np.clip(audio_arr * scale, -32768, 32767).astype(np.int16)
                raw_bytes = audio_arr.tobytes()

            recognizer = KaldiRecognizer(vosk_model, SAMPLE_RATE)
            # Feed in 4000-byte chunks
            chunk_size = 4000
            for i in range(0, len(raw_bytes), chunk_size):
                recognizer.AcceptWaveform(raw_bytes[i:i + chunk_size])
            result = json.loads(recognizer.FinalResult())
            return result.get("text", "").strip()
        except Exception as e:
            print(f"Vosk transcription error: {e}")

    return ""


def clean_spoken_query(text: str) -> str:
    """
    Cleans spoken commands from Vosk / Faster-Whisper:
    1. Strips leading wake words / acoustic artifacts ('hey aaina', 'aaina', 'hey i know', etc.)
    2. Removes mirrored/echoed prompts if microphone captured mirror playback
    3. Trims whitespace and non-alphanumeric edges
    """
    if not text:
        return ""
    q = text.strip()

    # If the transcript captured mirrored TTS prompt residue, take the portion after the prompt
    tts_echo_patterns = [
        r".*could you rephrase your question[\s,\.\?]*",
        r".*connected to all your data[\s,\.\?]*",
        r".*ask me anything[\s,\.\?]*",
        r".*hearing you speak[\s,\.\?]*",
    ]
    for pat in tts_echo_patterns:
        m = re.search(pat, q, flags=re.IGNORECASE)
        if m:
            remainder = q[m.end():].strip()
            if remainder:
                q = remainder
                break

    # Strip leading wake words / acoustic artifacts
    wake_strip_pat = (
        r"^(?:(?:hey|hi|ok|okay|hello|sun|suno|he)\s+)?(?:aaina|aania|aina|ayna|ayina|anna|ana|ina|ena|ayana|iana|aana|anya|aanya|ania|mirror|reflect|in\s+a|on\s+a|yeah\s+i\s+(?:i\s+)?know|i\s+(?:i\s+)?know|eye\s+know|know|china|hyena|arena|degree|fiona|here\s+we\s+go|here\s+and\s+now|here|now)\b[\s,\.\?-]*"
    )
    cleaned = re.sub(wake_strip_pat, "", q, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"^(?:hey|hi|ok|okay|hello|sun|suno|he|yeah|mirror|reflect)\b[\s,\.\?-]*", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def handle_command(text):
    original_text = text
    text = clean_spoken_query(text)
    print(f"You said: '{text}' (raw: '{original_text}')")

    if not text:
        if _wake_phrase_in_text(original_text):
            wake_msg = "Yes, I'm listening!"
            notify_ui("speaking", text="Wake word detected", reply=wake_msg)
            speak(wake_msg)
            notify_ui("listening", text="Listening...", reply="")
            state["mode"] = "command"
            return
        reply = "Sorry, I didn't catch that."
        try:
            notify_ui("speaking", text=original_text, reply=reply)
            speak(reply)
        finally:
            notify_ui("idle")
            print("\nReady. Say 'Hey AAINA' to start.")
        return

    notify_ui("processing", text=text)
    reply = ""

    # Fetch active user from dashboard to guarantee personalized results
    active_user_id = "guest"
    try:
        user_res = requests.get(ACTIVE_USER_URL, timeout=1.0)
        if user_res.status_code == 200:
            active_user_id = user_res.json().get("active_user") or "guest"
    except Exception:
        pass

    try:
        # 1. Try querying the mirror dashboard backend
        try:
            res = requests.post(
                VOICE_ASK_URL,
                json={"query": text, "user_id": active_user_id, "speak_mirror": False},
                timeout=7,
            )
            if res.status_code == 200:
                data = res.json()
                reply = data.get("reply", "")
        except Exception:
            pass

        # 2. Offline fallback if dashboard backend is not running
        if not reply and _HAS_VOICE_BRAIN:
            try:
                res = VoiceBrain.process_query(text, user_id=active_user_id)
                reply = res.get("reply", "")
            except Exception as e:
                print(f"VoiceBrain offline query error: {e}")

        # 3. Fallback to basic local LLM query
        if not reply:
            reply = ask_llm(text)

        if not reply:
            reply = "I'm listening, but couldn't find an answer for that."

        notify_ui("speaking", text=text, reply=reply)
        speak(reply)
    finally:
        notify_ui("idle")
        print("\nReady. Say 'Hey AAINA' to start.")


def get_input_stream():
    """
    Tries multiple candidate device & rate configurations to open a valid microphone stream.
    Supports native 16000Hz as well as 48000Hz hardware capture with decimation downsampling.
    """
    candidates = []

    try:
        # 1. System default device handle
        def_in = None
        try:
            if sd.default.device is not None:
                def_in = int(sd.default.device[0])
        except Exception:
            def_in = None

        if def_in is not None and def_in >= 0:
            candidates.append({"device": def_in, "rate": SAMPLE_RATE, "callback": audio_callback, "blocksize": WAKE_FRAME_SIZE})
            candidates.append({"device": def_in, "rate": 48000, "callback": audio_callback_48k, "blocksize": WAKE_FRAME_SIZE * 3})

        # 2. Add device=None (system default API handle)
        candidates.append({"device": None, "rate": SAMPLE_RATE, "callback": audio_callback, "blocksize": WAKE_FRAME_SIZE})
        candidates.append({"device": None, "rate": 48000, "callback": audio_callback_48k, "blocksize": WAKE_FRAME_SIZE * 3})

        devs = sd.query_devices()
        usb_candidates = []
        other_candidates = []
        for i, d in enumerate(devs):
            name = d.get("name", "").lower()
            is_usb = any(k in name for k in ("usb", "sound", "dongle", "mic", "codec", "pnp", "air"))
            has_in = d.get("max_input_channels", 0) > 0
            if is_usb or has_in:
                # 48kHz first (native hardware rate on USB PnP cards), then 16kHz fallback
                usb_candidates.append({"device": i, "rate": 48000, "callback": audio_callback_48k, "blocksize": WAKE_FRAME_SIZE * 3})
                usb_candidates.append({"device": i, "rate": SAMPLE_RATE, "callback": audio_callback, "blocksize": WAKE_FRAME_SIZE})
            else:
                other_candidates.append({"device": i, "rate": SAMPLE_RATE, "callback": audio_callback, "blocksize": WAKE_FRAME_SIZE})
                other_candidates.append({"device": i, "rate": 48000, "callback": audio_callback_48k, "blocksize": WAKE_FRAME_SIZE * 3})
        # Prioritize detected USB capture hardware before generic system default
        candidates = usb_candidates + candidates + other_candidates
    except Exception:
        candidates = [
            {"device": None, "rate": SAMPLE_RATE, "callback": audio_callback, "blocksize": WAKE_FRAME_SIZE},
        ]

    for c in candidates:
        try:
            stream = sd.RawInputStream(
                samplerate=c["rate"],
                blocksize=c["blocksize"],
                device=c["device"],
                dtype="int16",
                channels=1,
                callback=c["callback"],
            )
            print(f"  [Audio] Microphone stream active on device: {c['device']} ({c['rate']}Hz)")
            return stream
        except Exception:
            continue

    return sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=WAKE_FRAME_SIZE,
        dtype="int16",
        channels=1,
        callback=audio_callback,
    )


_pending_enrollment_dialogue = False

def _enrollment_dialogue_checker():
    global _pending_enrollment_dialogue
    while True:
        try:
            resp = requests.get(PENDING_ENROLLMENT_URL, timeout=0.8)
            if resp.status_code == 200:
                _pending_enrollment_dialogue = (resp.json().get("status") == "in_dialogue")
            else:
                _pending_enrollment_dialogue = False
        except Exception:
            _pending_enrollment_dialogue = False
        time.sleep(1.2)


def main():
    global _is_speaking, _active_mic_stream, _privacy_mode, _pending_enrollment_dialogue
    print("Ready. Say 'Hey AAINA' to start.")
    _privacy_mode = _privacy_status_from_dashboard()
    if _privacy_mode:
        print("Privacy mode is currently enabled in mirror settings.")

    # Initialize Vosk recognizers once upfront to avoid runtime allocation latency
    vosk_wake_rec = None
    cmd_rec = None
    if vosk_model is not None:
        try:
            vosk_wake_rec = _create_wake_recognizer(vosk_model, SAMPLE_RATE)
            cmd_rec = KaldiRecognizer(vosk_model, SAMPLE_RATE)
        except Exception as e:
            print(f"Vosk recognizer init exception: {e}")

    cmd_start_time = 0.0
    last_speech_time = None
    has_words = False
    last_partial = ""
    wake_prefix_until = 0.0

    threading.Thread(target=_enrollment_dialogue_checker, daemon=True, name="EnrollmentDialogueChecker").start()

    with get_input_stream() as mic_stream:
        _active_mic_stream = mic_stream
        threading.Thread(target=_monitor_privacy_mode, daemon=True, name="PrivacyModeMonitor").start()
        while True:
            try:
                data = audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if _privacy_mode:
                continue

            if _is_speaking or is_speaker_busy():
                continue

            if state["mode"] == "wake":
                now = time.time()
                # Check for explicit face enrollment dialogue trigger (background polled flag)
                if _pending_enrollment_dialogue:
                    _pending_enrollment_dialogue = False
                    print("\n[VoiceAssistant] User enrollment dialogue active! Listening for name...")
                    notify_ui("listening", text="Say your name...", reply="What is your name?")
                    state["mode"] = "command"
                    if cmd_rec:
                        cmd_rec.Reset()
                    cmd_start_time = time.time()
                    last_speech_time = None
                    has_words = False
                    last_partial = ""
                    continue

                audio = np.frombuffer(data, dtype=np.int16)
                max_a = np.max(np.abs(audio)) if len(audio) > 0 else 0
                if 60 <= max_a < 18000:
                    boost_scale = min(6.0, 20000.0 / max(1, max_a))
                    boosted_audio = np.clip(audio.astype(np.float32) * boost_scale, -32768, 32767).astype(np.int16)
                else:
                    boosted_audio = audio

                # Check 1: openWakeWord trigger
                oww_triggered = False
                if oww_model is not None:
                    prediction = oww_model.predict(boosted_audio)
                    oww_triggered = any(score > WAKE_THRESHOLD for score in prediction.values())

                # Check 2: Vosk phonetic stream trigger
                vosk_triggered = False
                inline_cmd = ""
                if vosk_wake_rec is not None:
                    boosted_bytes = boosted_audio.tobytes()
                    accepted = vosk_wake_rec.AcceptWaveform(boosted_bytes)
                    w_text = ""
                    if accepted:
                        try:
                            w_text = json.loads(vosk_wake_rec.Result()).get("text", "").lower()
                        except Exception:
                            pass
                    else:
                        try:
                            w_text = json.loads(vosk_wake_rec.PartialResult()).get("partial", "").lower()
                        except Exception:
                            pass

                    wake_candidate = w_text
                    if w_text and re.search(r"\bhey\b", w_text):
                        wake_prefix_until = now + 2.0
                    elif w_text and now <= wake_prefix_until:
                        wake_candidate = f"hey {w_text}"

                    if w_text and w_text != "[unk]":
                        print(f"🎙️ [Heard] '{w_text}'")

                    if wake_candidate and _wake_phrase_in_text(wake_candidate, WAKE_PHONETICS):
                        vosk_triggered = True
                        # Check if user spoke a full command in the same breath.
                        wake_strip_pat = (
                            r"^(?:(?:hey|hi|ok|okay|hello|sun|suno|he)\s+)?(?:aaina|aania|aina|ayna|ayina|anna|ana|ina|ena|ayana|iana|aana|anya|aanya|ania|mirror|reflect|in\s+a|on\s+a|yeah\s+i\s+(?:i\s+)?know|i\s+(?:i\s+)?know|eye\s+know|know|china|hyena|arena|degree|fiona|here\s+we\s+go|here\s+and\s+now|here|now)\b[\s,\.\?-]*"
                        )
                        rem = re.sub(wake_strip_pat, "", w_text, flags=re.IGNORECASE).strip()
                        rem = re.sub(r"^(?:hey|hi|ok|okay|hello|sun|suno|he|yeah|mirror|reflect)\b[\s,\.\?-]*", "", rem, flags=re.IGNORECASE).strip()
                        # Only treat as in-line command if user actually asked a real multi-word question in the same breath
                        if rem and len(rem.split()) >= 2 and not _wake_phrase_in_text(rem):
                            inline_cmd = rem
                        else:
                            inline_cmd = ""

                if oww_triggered or vosk_triggered:
                    trigger_label = "Hey AAINA"
                    print(f"⚡ Wake word detected ({trigger_label})! Listening immediately...")

                    if vosk_wake_rec:
                        vosk_wake_rec.Reset()

                    # Flush audio queue
                    while not audio_queue.empty():
                        try:
                            audio_queue.get_nowait()
                        except Exception:
                            break

                    # If an inline command was spoken in the same breath ("Hey AAINA what is the weather")
                    if inline_cmd:
                        print(f"⚡ In-line command detected from wake stream: '{inline_cmd}'")
                        notify_ui("processing", text=inline_cmd)
                        handle_command(inline_cmd)
                        continue

                    # Otherwise, instant non-blocking beep + enter command listening mode
                    print(f"🔊 Wake acknowledged (beep)")
                    notify_ui("listening", text="Listening...", reply="")
                    play_beep()

                    # Enter command listening mode with pre-allocated recognizer
                    state["mode"] = "command"
                    notify_ui("listening", text="Listening...", reply="")
                    if cmd_rec:
                        cmd_rec.Reset()
                    cmd_start_time = time.time()
                    last_speech_time = None
                    has_words = False
                    last_partial = ""

            elif state["mode"] == "command":
                now = time.time()
                elapsed = now - cmd_start_time

                # Steady linear gain for command recognition without chunk boundary artifacts
                audio = np.frombuffer(data, dtype=np.int16)
                max_a = np.max(np.abs(audio)) if len(audio) > 0 else 0
                if 60 <= max_a < 18000:
                    boost_scale = min(6.0, 20000.0 / max(1, max_a))
                    boosted_audio = np.clip(audio.astype(np.float32) * boost_scale, -32768, 32767).astype(np.int16)
                else:
                    boosted_audio = audio
                boosted_bytes = boosted_audio.tobytes()

                if cmd_rec is not None:
                    accepted = cmd_rec.AcceptWaveform(boosted_bytes)

                    # 1. Kaldi detected acoustic sentence completion
                    if accepted:
                        try:
                            text = json.loads(cmd_rec.Result()).get("text", "").strip()
                        except Exception:
                            text = ""

                        if text:
                            if is_stop_command(text):
                                print(f"Stop command received: '{text}'.")
                                notify_ui("idle")
                                state["mode"] = "wake"
                                continue

                            print(f"✓ Speech utterance complete ({elapsed:.1f}s): '{text}'")
                            notify_ui("processing", text=text)
                            state["mode"] = "wake"
                            handle_command(text)
                            continue

                    # 2. Track partial speech
                    try:
                        partial = json.loads(cmd_rec.PartialResult()).get("partial", "").strip()
                    except Exception:
                        partial = ""

                    if partial:
                        if partial != last_partial:
                            last_partial = partial
                            last_speech_time = now
                            has_words = True
                            print(f"  [Listening...] {partial}")
                            notify_ui("listening", text=partial, reply="Hearing you speak...")
                        else:
                            last_speech_time = last_speech_time or now

                    # 3. Fast pause finalization: User stopped speaking for 0.75s -> execute immediately
                    if has_words and last_speech_time and (now - last_speech_time > 0.75) and elapsed > 0.5:
                        try:
                            final_text = json.loads(cmd_rec.FinalResult()).get("text", "").strip() or last_partial
                        except Exception:
                            final_text = last_partial

                        if final_text:
                            if is_stop_command(final_text):
                                print(f"Stop command received: '{final_text}'.")
                                notify_ui("idle")
                                state["mode"] = "wake"
                                continue

                            print(f"✓ Speech pause detected ({elapsed:.1f}s): '{final_text}'")
                            notify_ui("processing", text=final_text)
                            state["mode"] = "wake"
                            handle_command(final_text)
                            continue

                # 3. Timeout handling
                # If no words spoken at all within 4.5 seconds -> return to wake mode
                if not has_words and elapsed > 4.5:
                    print("No speech detected within 4.5s. Returning to wake mode.")
                    notify_ui("idle")
                    state["mode"] = "wake"
                    continue
                # If command is taking too long (> 12.0s), finalize whatever we have
                elif has_words and elapsed > 12.0:
                    try:
                        final_text = json.loads(cmd_rec.FinalResult()).get("text", "").strip() or last_partial
                    except Exception:
                        final_text = last_partial
                    if final_text:
                        print(f"✓ Command duration cap reached: '{final_text}'")
                        notify_ui("processing", text=final_text)
                        state["mode"] = "wake"
                        handle_command(final_text)
                        continue
                    else:
                        notify_ui("idle")
                        state["mode"] = "wake"
                        continue
                    state["mode"] = "wake"
                    continue

                # If speaking exceeded maximum duration (8.0s cap) -> finalize whatever was said
                if elapsed > 8.0:
                    final_text = ""
                    if cmd_rec:
                        try:
                            final_text = json.loads(cmd_rec.FinalResult()).get("text", "").strip() or last_partial
                        except Exception:
                            final_text = last_partial

                    state["mode"] = "wake"
                    if final_text and not is_stop_command(final_text):
                        print(f"✓ Command reached max time limit ({elapsed:.1f}s): '{final_text}'")
                        notify_ui("processing", text=final_text)
                        handle_command(final_text)
                    else:
                        notify_ui("idle")
                        print("\nReady. Say 'Hey AAINA' to start.")
                    continue


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
