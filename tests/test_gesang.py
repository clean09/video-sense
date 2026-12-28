# -*- coding: utf-8 -*-
"""Sung lyrics (second transcription pass without voice filter) and held tones under speech. No model needed."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anker
import erleben
import musik


def segment(text, logprob=-0.3, prob=0.8, compression=1.4, no_speech=0.5):
    words = [SimpleNamespace(word=" " + w, start=i * 0.4, end=i * 0.4 + 0.3, probability=prob)
             for i, w in enumerate(text.split())]
    return SimpleNamespace(text=text, start=0.0, end=len(words) * 0.4, words=words, avg_logprob=logprob,
                           compression_ratio=compression, no_speech_prob=no_speech)


class Model:
    def __init__(self, filtered, unfiltered):
        self.result, self.calls = {True: filtered, False: unfiltered}, []

    def transcribe(self, wav, vad_filter, **kwargs):
        self.calls.append(vad_filter)
        return iter(self.result[vad_filter]), SimpleNamespace(language="en")


def recognise(model):
    with patch.dict(anker._WHISPER, {"m": model}, clear=True), patch.dict(
            sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=object)}):
        return anker.erkenne_sprache_woerter("x.wav", mit_fehler=True)


class SungTest(unittest.TestCase):
    def test_lyrics_found_without_filter_are_marked(self):
        model = Model([], [segment("we will stand tall and face it all")])
        liste, sprache, woerter, fehler = recognise(model)
        self.assertEqual((model.calls, sprache, fehler, len(woerter)), ([True, False], "en", None, 8))
        self.assertTrue(liste[0]["gesungen"])

    def test_speech_needs_no_second_pass(self):
        model = Model([segment("this is plain spoken text")], [])
        liste = recognise(model)[0]
        self.assertEqual(model.calls, [True])
        self.assertNotIn("gesungen", liste[0])

    def test_hallucinations_are_dropped(self):
        for bad in (segment("Thank you for watching!"),
                    segment("some words nobody ever sang here", logprob=-1.05),
                    segment("some words nobody ever sang here", prob=0.2),
                    segment("some words nobody ever sang here", compression=3.0),
                    segment("some words nobody ever sang here", no_speech=0.95),
                    segment("here here here here here here here"),
                    segment("Yo, this")):
            self.assertEqual(recognise(Model([], [bad])), ([], None, [], None), bad.text)

    def test_report_says_sung(self):
        ton = {"sprache_aktiv": True, "sprache_sprache": "en", "woerter": [],
               "sprache": [{"start": 0, "ende": 2, "text": "we will stand tall", "gesungen": True}]}
        data = {"video": {"dauer": 8, "breite": 320, "hoehe": 240, "fps": 25, "hat_ton": True},
                "schnitte": [], "szenen": [], "ton": ton}
        with tempfile.TemporaryDirectory() as tmp:
            text = erleben.schreibe_bericht("test.mp4", Path(tmp), data, None, None).read_text(encoding="utf-8")
        self.assertIn("- Speech: sung (lyrics, uncertain), language en", text)
        self.assertIn('- Sprache (en, sung (lyrics, uncertain)): ', text)


class HeldToneTest(unittest.TestCase):
    SR = 22050

    def voice(self, seconds=12):
        """Harmonics whose pitch never rests, like speech."""
        t = np.arange(int(seconds * self.SR)) / self.SR
        phase = 2 * np.pi * np.cumsum(140 + 40 * np.sin(2 * np.pi * 0.9 * t)) / self.SR
        syllables = (np.sin(2 * np.pi * 2.5 * t) > -0.3).astype(float)     # short pauses, as between syllables
        return sum(np.sin(k * phase) / k for k in range(1, 12)) * 0.2 * syllables

    def chord(self, seconds=12):
        t = np.arange(int(seconds * self.SR)) / self.SR
        return sum(np.sin(2 * np.pi * f * t) for f in (220.0, 261.6, 329.6)) / 3

    def test_gliding_voice_and_noise_have_none(self):
        noise = np.random.RandomState(0).randn(12 * self.SR) * 0.1
        for y in (self.voice(), noise):
            self.assertLess(musik.gehaltene_toene(y.astype(np.float32), self.SR)["anteil"], 0.05)

    def test_quiet_chord_under_voice_is_found(self):
        y = self.voice() + 0.25 * self.chord()
        self.assertGreater(musik.gehaltene_toene(y.astype(np.float32), self.SR)["anteil"], 0.8)

    def test_report_line(self):
        self.assertIn("**yes**", musik._halte_zeile({"gehaltene_toene": {"anteil": 0.4, "ab_s": 1.3}})[0])
        self.assertIn("does not rule out", musik._halte_zeile({"gehaltene_toene": {"anteil": 0.0, "ab_s": None}})[0])


if __name__ == "__main__":
    unittest.main()
