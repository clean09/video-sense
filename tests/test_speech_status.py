import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anker
import erleben
import tonanalyse


class SpeechStatusTest(unittest.TestCase):
    def report(self, ton):
        data = {
            "video": {"dauer": 8, "breite": 320, "hoehe": 240, "fps": 25, "hat_ton": True},
            "schnitte": [], "szenen": [], "ton": ton,
        }
        with tempfile.TemporaryDirectory() as tmp:
            return erleben.schreibe_bericht("test.mp4", Path(tmp), data, None, None).read_text(encoding="utf-8")

    def test_missing_model_is_reported(self):
        with patch.dict(sys.modules, {"faster_whisper": None}):
            segmente, sprache, woerter, fehler = anker.erkenne_sprache_woerter("x.wav", mit_fehler=True)
        self.assertEqual((segmente, sprache, woerter), ([], None, []))
        self.assertTrue(fehler)
        text = self.report({"sprache_aktiv": True, "sprache": segmente, "sprache_fehler": fehler})
        self.assertIn(f"Sprache: Erkennung nicht moeglich ({fehler})", text)
        self.assertNotIn("Sprache: keine erkannt", text)

    def test_success_without_speech_and_disabled(self):
        model = SimpleNamespace(transcribe=lambda *args, **kwargs: (iter([]), SimpleNamespace(language="de")))
        with patch.dict(anker._WHISPER, {"m": model}, clear=True), patch.dict(
            sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=object)}
        ):
            self.assertEqual(anker.erkenne_sprache_woerter("x.wav", mit_fehler=True), ([], None, [], None))
            self.assertEqual(anker.erkenne_sprache_woerter("x.wav"), ([], None, []))
        self.assertIn("Sprache: keine erkannt", self.report({"sprache_aktiv": True, "sprache": []}))
        self.assertNotIn("- Sprache", self.report({"sprache_aktiv": False, "sprache": []}))

    def test_whisper_uses_local_files_and_only_downloads_when_missing(self):
        for cached, loader in ((True, anker.erkenne_sprache_woerter), (False, tonanalyse._whisper)):
            calls = []

            class FakeWhisperModel:
                def __init__(self, *args, **kwargs):
                    calls.append(kwargs)
                    if not cached and kwargs.get("local_files_only"):
                        raise RuntimeError("model not cached")

                def transcribe(self, *args, **kwargs):
                    return iter([]), SimpleNamespace(language="de")

            with patch.dict(anker._WHISPER, {}, clear=True), patch.dict(
                    sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=FakeWhisperModel)}):
                if cached:
                    loader("x.wav")
                else:
                    loader()
            self.assertEqual([c.get("local_files_only") is True for c in calls], [True] if cached else [True, False])

    def test_lazy_transcription_failure(self):
        def segments():
            raise RuntimeError("transcription failed")
            yield

        model = SimpleNamespace(transcribe=lambda *args, **kwargs: (segments(), SimpleNamespace(language="de")))
        with patch.dict(anker._WHISPER, {"m": model}, clear=True), patch.dict(
            sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=object)}
        ):
            self.assertEqual(anker.erkenne_sprache_woerter("x.wav", mit_fehler=True)[3], "transcription failed")


if __name__ == "__main__":
    unittest.main()
