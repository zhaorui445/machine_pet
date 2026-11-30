import io
import sys
import unittest
import wave
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline_voice import transcribe

class OfflineVoiceTests(unittest.TestCase):
    def test_invalid_audio_is_rejected(self):
        with self.assertRaises(ValueError):
            transcribe(b"invalid")

    def test_stereo_audio_is_rejected(self):
        stream = io.BytesIO()
        with wave.open(stream, "wb") as audio:
            audio.setnchannels(2)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(bytes(6400))
        with self.assertRaises(ValueError):
            transcribe(stream.getvalue())

    def test_empty_audio_is_rejected(self):
        stream = io.BytesIO()
        with wave.open(stream, "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
        with self.assertRaises(ValueError):
            transcribe(stream.getvalue())
