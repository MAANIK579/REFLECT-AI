"""
wakeword_test.py — Step 2: confirm wake word detection works.

Uses a pretrained openWakeWord model to listen for a wake phrase.
We start with a built-in phrase ("hey jarvis") to prove the pipeline
works, before training a custom "Hey Mirror" wake word later.

Say "hey jarvis" and watch the terminal. Press Ctrl+C to stop.
"""

import numpy as np
import sounddevice as sd
from openwakeword.model import Model

SAMPLE_RATE = 16000
FRAME_SIZE = 1280  # openWakeWord expects 80ms chunks at 16kHz
THRESHOLD = 0.5

import os

def _load_wakeword_model(wake_word="hey_jarvis"):
    import openwakeword
    target_path = wake_word
    if hasattr(openwakeword, "get_pretrained_model_paths"):
        try:
            available = openwakeword.get_pretrained_model_paths()
            matched = [p for p in available if wake_word in os.path.basename(p)]
            if matched:
                target_path = matched[0]
            elif available:
                target_path = available[0]
        except Exception:
            pass

    for init_fn in [
        lambda: Model(wakeword_model_paths=[target_path]),
        lambda: Model(wakeword_models=[wake_word], inference_framework="onnx"),
        lambda: Model(wakeword_models=[wake_word]),
    ]:
        try:
            return init_fn()
        except TypeError:
            continue
        except Exception:
            continue
    raise RuntimeError("Could not initialize openWakeWord model.")

oww_model = _load_wakeword_model("hey_jarvis")

print("Loading model...")
print("Listening for wake word 'hey jarvis'... Ctrl+C to stop.")


def audio_callback(indata, frames, time_info, status):
    if status:
        print(status)

    audio = np.frombuffer(indata, dtype=np.int16)
    prediction = oww_model.predict(audio)

    for wakeword, score in prediction.items():
        if score > THRESHOLD:
            print(f"Wake word detected! ({wakeword}, score={score:.2f})")


def main():
    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=FRAME_SIZE,
        dtype="int16",
        channels=1,
        callback=audio_callback,
    ):
        while True:
            sd.sleep(1000)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")