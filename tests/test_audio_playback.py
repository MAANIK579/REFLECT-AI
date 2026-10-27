import threading
import unittest

from app.assistant.audio_playback import is_speaker_busy, speaker_playback_lock


class TestAudioPlayback(unittest.TestCase):
    def test_speaker_lock_serializes_playback_threads(self):
        acquired = threading.Event()

        def wait_for_speaker():
            with speaker_playback_lock():
                acquired.set()

        with speaker_playback_lock():
            self.assertTrue(is_speaker_busy())
            worker = threading.Thread(target=wait_for_speaker)
            worker.start()
            self.assertFalse(acquired.wait(timeout=0.1))

        worker.join(timeout=2)
        self.assertTrue(acquired.is_set())
        self.assertFalse(is_speaker_busy())


if __name__ == "__main__":
    unittest.main()
