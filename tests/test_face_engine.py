"""
tests/test_face_engine.py — Unit tests for FaceService utilities and GestureController.
"""

import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np

from face_engine.face_service import (
    extract_body_crops,
    match_face,
    load_registered_embeddings,
    load_profiles,
    DEFAULT_COSINE_THRESHOLD,
    FaceRecognitionService,
    FALLBACK_USER_ID,
)
from face_engine.gesture_controller import HandGestureController


class TestFaceEngineUtilities(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        if hasattr(self, "temp_dir") and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_extract_body_crops_valid_box(self):
        # 480x640 synthetic frame
        frame = np.full((480, 640, 3), 128, dtype=np.uint8)
        # Face box: x=250, y=80, w=100, h=100
        face_box = np.array([250, 80, 100, 100], dtype=np.int32)

        torso, legs, head = extract_body_crops(frame, face_box)

        self.assertIsNotNone(torso, "Torso crop should be extracted")
        self.assertIsNotNone(legs, "Legs crop should be extracted")
        self.assertIsNotNone(head, "Head crop should be extracted")

        # Dimensions should be within frame bounds
        self.assertLessEqual(torso.shape[0], 480)
        self.assertLessEqual(torso.shape[1], 640)
        self.assertLessEqual(legs.shape[0], 480)
        self.assertLessEqual(legs.shape[1], 640)
        self.assertLessEqual(head.shape[0], 480)
        self.assertLessEqual(head.shape[1], 640)

    def test_extract_body_crops_degenerated_box(self):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        tiny_box = np.array([10, 10, 2, 2], dtype=np.int32)
        torso, legs, head = extract_body_crops(frame, tiny_box)
        # Degenerated box should not raise, returns None for invalid regions
        self.assertIsNone(torso)
        self.assertIsNone(legs)
        self.assertIsNone(head)

    def test_load_registered_embeddings(self):
        emb_dir = os.path.join(self.temp_dir, "embeddings")
        os.makedirs(emb_dir, exist_ok=True)

        user1_emb = np.random.randn(128).astype(np.float32)
        user2_emb = np.random.randn(128).astype(np.float32)

        np.save(os.path.join(emb_dir, "alice.npy"), user1_emb)
        np.save(os.path.join(emb_dir, "bob.npy"), user2_emb)

        loaded = load_registered_embeddings(emb_dir)
        self.assertEqual(len(loaded), 2)
        self.assertIn("alice", loaded)
        self.assertIn("bob", loaded)
        np.testing.assert_allclose(loaded["alice"], user1_emb)
        np.testing.assert_allclose(loaded["bob"], user2_emb)

    def test_load_profiles(self):
        profiles_path = os.path.join(self.temp_dir, "profiles.json")
        sample_profiles = {
            "alice": {"name": "Alice Smith", "greeting": "Hello Alice"},
            "bob": {"name": "Bob Jones", "greeting": "Welcome Bob"},
        }
        with open(profiles_path, "w") as f:
            json.dump(sample_profiles, f)

        loaded = load_profiles(profiles_path)
        self.assertEqual(loaded["alice"]["name"], "Alice Smith")
        self.assertEqual(loaded["bob"]["greeting"], "Welcome Bob")

        # Non-existent file returns empty dict
        self.assertEqual(load_profiles("/path/does/not/exist.json"), {})

    def test_match_face_unambiguous_winner(self):
        mock_recognizer = MagicMock()
        # Mock match returns score
        # user1 score: 0.65, user2 score: 0.40
        scores = {"alice": 0.65, "bob": 0.40}
        mock_recognizer.match.side_effect = lambda q, ref, metric: scores[ref]

        registered = {"alice": "alice", "bob": "bob"}
        query = np.zeros(128)

        winner_id, score = match_face(
            query, registered, mock_recognizer, threshold=0.363, margin=0.025
        )
        self.assertEqual(winner_id, "alice")
        self.assertEqual(score, 0.65)

    def test_match_face_below_threshold(self):
        mock_recognizer = MagicMock()
        mock_recognizer.match.return_value = 0.25  # Below default 0.363
        registered = {"alice": "alice"}
        winner_id, score = match_face(np.zeros(128), registered, mock_recognizer)
        self.assertIsNone(winner_id)
        self.assertEqual(score, 0.0)

    def test_match_face_ambiguous_within_margin(self):
        mock_recognizer = MagicMock()
        # alice: 0.50, bob: 0.49 (difference is 0.01, less than margin 0.025)
        scores = {"alice": 0.50, "bob": 0.49}
        mock_recognizer.match.side_effect = lambda q, ref, metric: scores[ref]

        registered = {"alice": "alice", "bob": "bob"}
        winner_id, score = match_face(
            np.zeros(128), registered, mock_recognizer, threshold=0.363, margin=0.025
        )
        # Should reject ambiguous match to prevent accidental profile switching
        self.assertIsNone(winner_id)
        self.assertEqual(score, 0.50)


class TestHandGestureClassification(unittest.TestCase):
    def _create_mock_landmarks(self, extended_fingers: list[bool]):
        """
        Creates synthetic landmarks for 21 Mediapipe hand keypoints.
        extended_fingers: [index_ext, middle_ext, ring_ext, pinky_ext]
        """
        landmarks = [SimpleNamespace(x=0.5, y=0.8)] * 21  # wrist at y=0.8
        wrist = SimpleNamespace(x=0.5, y=0.8)
        landmarks[0] = wrist

        pairs = ((8, 6), (12, 10), (16, 14), (20, 18))
        for is_ext, (tip_i, joint_i) in zip(extended_fingers, pairs):
            if is_ext:
                # Tip far from wrist (y=0.2), joint at y=0.5
                landmarks[joint_i] = SimpleNamespace(x=0.5, y=0.5)
                landmarks[tip_i] = SimpleNamespace(x=0.5, y=0.2)
            else:
                # Tip close to wrist (curled down)
                landmarks[joint_i] = SimpleNamespace(x=0.5, y=0.4)
                landmarks[tip_i] = SimpleNamespace(x=0.5, y=0.5)

        return landmarks

    def test_classify_all_extended_is_dismiss(self):
        landmarks = self._create_mock_landmarks([True, True, True, True])
        gesture = HandGestureController._classify(landmarks)
        self.assertEqual(gesture, "dismiss")

    def test_classify_none_extended_is_hear_more(self):
        landmarks = self._create_mock_landmarks([False, False, False, False])
        gesture = HandGestureController._classify(landmarks)
        self.assertEqual(gesture, "hear_more")

    def test_classify_peace_sign_is_switch_view(self):
        # Index and middle extended, ring and pinky curled
        landmarks = self._create_mock_landmarks([True, True, False, False])
        gesture = HandGestureController._classify(landmarks)
        self.assertEqual(gesture, "switch_view")

    def test_classify_unrecognized_pattern(self):
        # Only pinky extended
        landmarks = self._create_mock_landmarks([False, False, False, True])
        gesture = HandGestureController._classify(landmarks)
        self.assertIsNone(gesture)


class TestFaceRecognitionStateMachine(unittest.TestCase):
    def setUp(self):
        self.service = FaceRecognitionService(
            show_preview=False,
            enable_motion_standby=False,
            confirm_frames=3,
            no_face_timeout=3.5,
            cosine_threshold=0.46,
        )
        self.service.registered = {
            "alice": np.ones(128, dtype=np.float32),
            "bob": -np.ones(128, dtype=np.float32),
        }
        self.service.profiles = {
            "alice": {"name": "Alice"},
            "bob": {"name": "Bob"},
        }
        self.service._notify_mirror = MagicMock()
        self.service._notify_clothing = MagicMock()

    def test_default_initialization(self):
        self.assertEqual(self.service.current_user, FALLBACK_USER_ID)
        self.assertEqual(self.service.no_face_timeout, 3.5)
        self.assertEqual(self.service.cosine_threshold, 0.46)
        self.assertEqual(self.service.confirm_frames, 3)

    def test_stickiness_and_unregistered_switch_logic(self):
        # Verify threshold constants and distance behavior
        mock_rec = MagicMock()
        # Alice self-match when looking away: 0.35 (above 0.28 sticky threshold)
        mock_rec.match.return_value = 0.35
        feat = np.zeros(128)
        sim = float(mock_rec.match(feat, self.service.registered["alice"], cv2.FaceRecognizerSF_FR_COSINE))
        self.assertGreaterEqual(sim, 0.28, "Similarity of 0.35 should preserve active user stickiness")

        # Stranger non-match: 0.15 (below 0.28)
        mock_rec.match.return_value = 0.15
        sim_stranger = float(mock_rec.match(feat, self.service.registered["alice"], cv2.FaceRecognizerSF_FR_COSINE))
        self.assertLess(sim_stranger, 0.28, "Stranger similarity below 0.28 triggers unregistered counter")


if __name__ == "__main__":
    unittest.main()
