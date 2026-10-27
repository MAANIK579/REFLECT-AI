"""Privacy-gated hand-gesture shortcuts for the mirror camera."""

import logging
import math
import time
from collections import deque
from pathlib import Path

import cv2
import requests

logger = logging.getLogger("reflectai.gestures")


class HandGestureController:
    """Recognizes a few deliberate hand poses and sends debounced UI actions."""

    def __init__(self, api_host: str, model_path: str):
        self.api_host = api_host
        self.landmarker = None
        self.recent = deque(maxlen=3)
        self.last_gesture = None
        self.last_sent_at = 0.0
        try:
            import mediapipe as mp

            if not Path(model_path).exists():
                raise FileNotFoundError(model_path)
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=0.65,
                min_hand_presence_confidence=0.6,
                min_tracking_confidence=0.6,
            )
            self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        except Exception as error:
            logger.warning("Hand gesture controls unavailable: %s", error)

    def process(self, frame):
        if self.landmarker is None:
            return
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            import mediapipe as mp
            result = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame))
        except Exception as error:
            logger.debug("Hand gesture detection failed: %s", error)
            self.recent.clear()
            return
        if not result.hand_landmarks:
            self.recent.clear()
            self.last_gesture = None
            return

        gesture = self._classify(result.hand_landmarks[0])
        self.recent.append(gesture)
        if not gesture or len(self.recent) < self.recent.maxlen:
            return
        if any(candidate != gesture for candidate in self.recent):
            return
        now = time.monotonic()
        if gesture == self.last_gesture or now - self.last_sent_at < 1.5:
            return
        self.last_gesture = gesture
        self.last_sent_at = now
        try:
            response = requests.post(
                f"http://{self.api_host}/api/mirror/gesture",
                json={"action": gesture},
                timeout=0.5,
            )
            response.raise_for_status()
        except requests.RequestException as error:
            logger.debug("Could not send hand gesture: %s", error)

    @staticmethod
    def _classify(landmarks):
        wrist = landmarks[0]
        finger_pairs = ((8, 6), (12, 10), (16, 14), (20, 18))
        extended = []
        for tip_index, joint_index in finger_pairs:
            tip = landmarks[tip_index]
            joint = landmarks[joint_index]
            tip_distance = math.hypot(tip.x - wrist.x, tip.y - wrist.y)
            joint_distance = math.hypot(joint.x - wrist.x, joint.y - wrist.y)
            extended.append(tip_distance > joint_distance * 1.18)

        if all(extended):
            return "dismiss"
        if not any(extended):
            return "hear_more"
        if extended == [True, True, False, False]:
            return "switch_view"
        return None
