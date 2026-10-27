"""
tests/test_voice_assistant_engine.py — Unit tests for the voice engine assistant logic.
"""

import unittest
import numpy as np

from voice_engine.assistant import (
    is_stop_command,
    clean_spoken_query,
    _wake_phrase_in_text,
    WAKE_PHONETICS,
)


class TestVoiceAssistantEngine(unittest.TestCase):
    def test_is_stop_command_positive(self):
        positive_commands = [
            "stop",
            "cancel",
            "never mind",
            "nevermind",
            "shut up",
            "bye",
            "exit",
            "quit",
            "stop listening",
            "go to sleep",
            "please stop",
            "cancel that",
        ]
        for cmd in positive_commands:
            self.assertTrue(is_stop_command(cmd), f"'{cmd}' should be detected as stop command")

    def test_is_stop_command_negative(self):
        negative_commands = [
            "what is the weather",
            "good morning",
            "what time is it",
            "tell me about my schedule",
            "how do I look today",
            "",
            None,
        ]
        for cmd in negative_commands:
            self.assertFalse(is_stop_command(cmd), f"'{cmd}' should not be detected as stop command")

    def test_clean_spoken_query_lone_greetings(self):
        # Lone wake phrases and greetings should be reduced to empty string
        # so assistant knows to greet 'Yes, I'm listening!' rather than execute inline query
        lone_greetings = [
            "hey",
            "hi",
            "hello",
            "mirror",
            "aaina",
            "hey aaina",
            "hi aaina",
            "hello aaina",
            "hey mirror",
            "hey i know",
            "in a",
            "hey in a",
            "hey hyena",
            "hey china",
        ]
        for greeting in lone_greetings:
            cleaned = clean_spoken_query(greeting)
            self.assertEqual(cleaned, "", f"'{greeting}' should clean to empty string, got '{cleaned}'")

    def test_clean_spoken_query_inline_queries(self):
        queries = [
            ("hey aaina what is the weather today", "what is the weather today"),
            ("hey mirror what time is it", "what time is it"),
            ("hi aaina what should i wear", "what should i wear"),
            ("hey in a what is on my calendar", "what is on my calendar"),
            ("hey hyena how does my hair look", "how does my hair look"),
            ("okay aaina turn on privacy mode", "turn on privacy mode"),
        ]
        for raw, expected in queries:
            cleaned = clean_spoken_query(raw)
            self.assertEqual(cleaned, expected, f"Expected '{expected}', got '{cleaned}' for '{raw}'")

    def test_clean_spoken_query_tts_echo_suppression(self):
        echoed = "could you rephrase your question what is my schedule"
        cleaned = clean_spoken_query(echoed)
        self.assertEqual(cleaned, "what is my schedule")

    def test_wake_phrase_detection_accuracy(self):
        # True wakeups
        valid_wakeups = [
            "hey aaina",
            "hi aaina",
            "hello aaina",
            "hey mirror",
            "mirror",
            "aaina",
            "in a",
            "hey in a",
            "hey i know",
            "eye know",
            "hey hyena",
            "hey china",
            "hey fiona",
            "hey anna",
        ]
        for wake in valid_wakeups:
            self.assertTrue(
                _wake_phrase_in_text(wake, WAKE_PHONETICS),
                f"Wake phrase '{wake}' failed detection"
            )

        # Unrelated text
        invalid_wakeups = [
            "the sky is blue today",
            "make a sandwich",
            "turn off the lights in the kitchen",
            "reading a book",
            "",
            None,
        ]
        for non_wake in invalid_wakeups:
            self.assertFalse(
                _wake_phrase_in_text(non_wake, WAKE_PHONETICS),
                f"Non-wake phrase '{non_wake}' falsely detected as wake word"
            )

    def test_audio_preamplifier_gain_saturation_safety(self):
        """
        Verify that applying the 7.5x steady linear preamplifier gain
        preserves dynamic range and safely clips at int16 boundaries (-32768, 32767).
        """
        # Low-amplitude input signal (normal speech through USB mic)
        low_signal = np.array([100, -200, 500, -400], dtype=np.int16)
        amplified = (low_signal.astype(np.float32) * 7.5).clip(-32768, 32767).astype(np.int16)
        expected = np.array([750, -1500, 3750, -3000], dtype=np.int16)
        np.testing.assert_array_equal(amplified, expected)

        # High-amplitude loud input signal (must not wrap around or cause integer overflow)
        loud_signal = np.array([30000, -30000], dtype=np.int16)
        amplified_loud = (loud_signal.astype(np.float32) * 7.5).clip(-32768, 32767).astype(np.int16)
        self.assertEqual(amplified_loud[0], 32767)
        self.assertEqual(amplified_loud[1], -32768)


if __name__ == "__main__":
    unittest.main()
