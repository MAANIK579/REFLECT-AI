import unittest
from voice_engine.assistant import _wake_phrase_in_text, clean_spoken_query, WAKE_PHONETICS


class TestVoiceWakePhrase(unittest.TestCase):
    def test_transcribed_wake_phrase_is_not_treated_as_a_command(self):
        self.assertEqual(clean_spoken_query("hey i i know"), "")
        self.assertEqual(clean_spoken_query("hey i know"), "")

    def test_inline_command_remains_after_wake_phrase_cleanup(self):
        self.assertEqual(clean_spoken_query("hey i know what am i wearing?"), "what am i wearing?")
        self.assertEqual(clean_spoken_query("hey aaina what is the weather?"), "what is the weather?")

    def test_vosk_wake_alias_remains_a_wakeup_not_a_command(self):
        self.assertTrue(_wake_phrase_in_text("hey know", ("hey know",)))
        self.assertEqual(clean_spoken_query("hey know"), "")

    def test_inline_command_survives_vosk_wake_alias_cleanup(self):
        self.assertEqual(clean_spoken_query("hey know what is the weather?"), "what is the weather?")

    def test_split_vosk_phonetics_detected(self):
        self.assertTrue(_wake_phrase_in_text("hey in a", WAKE_PHONETICS))
        self.assertTrue(_wake_phrase_in_text("in a", WAKE_PHONETICS))
        self.assertTrue(_wake_phrase_in_text("hey i know", WAKE_PHONETICS))
        self.assertTrue(_wake_phrase_in_text("eye know", WAKE_PHONETICS))
        self.assertTrue(_wake_phrase_in_text("hey anna", WAKE_PHONETICS))
        self.assertTrue(_wake_phrase_in_text("hey aina", WAKE_PHONETICS))
        self.assertTrue(_wake_phrase_in_text("hey hyena", WAKE_PHONETICS))
        self.assertTrue(_wake_phrase_in_text("hey china", WAKE_PHONETICS))
        self.assertTrue(_wake_phrase_in_text("hey aaina", WAKE_PHONETICS))
        self.assertTrue(_wake_phrase_in_text("aaina", WAKE_PHONETICS))

    def test_inline_commands_strip_split_phonetics(self):
        self.assertEqual(clean_spoken_query("hey in a what is the weather"), "what is the weather")
        self.assertEqual(clean_spoken_query("hey anna turn on privacy mode"), "turn on privacy mode")
        self.assertEqual(clean_spoken_query("hey aina what should i wear"), "what should i wear")
        self.assertEqual(clean_spoken_query("hey hyena what's on my calendar"), "what's on my calendar")


if __name__ == "__main__":
    unittest.main()
