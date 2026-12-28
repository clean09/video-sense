"""Long videos: report (bericht_lang.py), sound classes in the timeline, second speech pass on sung stretches,
resuming an interrupted run."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import anker  # noqa: E402
import bericht_lang  # noqa: E402
import erleben  # noqa: E402
import kapitel  # noqa: E402
import tonanalyse  # noqa: E402
import zeitliste  # noqa: E402


def data(duration=7200):
    """A long video as anker.json: a cut every 3 s, speech every 8 s, music in every second minute."""
    cuts = [float(t) for t in range(3, duration, 3)]
    speech = [{"start": float(t), "ende": t + 4.0, "text": "a fairly long sentence of somebody talking at second %d" % t,
               "sprache": "en"} for t in range(10, duration - 10, 8)]
    words = [{"start": s["start"], "ende": s["ende"], "wort": "word", "sprache": "en"} for s in speech]
    windows = [{"start": float(t), "ende": t + 10.0, "klassen": [("music" if t // 60 % 2 else "speech", 0.9)]}
               for t in range(0, duration, 10)]
    parts = [{"start": float(t), "ende": t + 300.0, "tempo_bpm": 120.0, "tonart": "A minor",
              "musik_zuverlaessig": True} for t in range(0, duration, 300)]
    return {"video": {"dauer": float(duration), "breite": 1280, "hoehe": 720, "fps": 24.0, "hat_ton": True},
            "schnitte": cuts, "szenen": [], "pro_szene": [],
            "schnittrhythmus": {"median_dauer": 3.0, "laengste": 3.0},
            "bewegung": {"hz": 10, "energie": [0.3] * (duration * 10),
                         "kamera": [{"start": 0.0, "ende": float(duration), "art": "stand", "richtung": None}]},
            "ton": {"sprache": speech, "woerter": words, "sprache_sprache": "en", "sprache_aktiv": True,
                    "lautstaerke": {"hz": 10, "wert": [0.5] * (duration * 10)}, "abschnitte": parts,
                    "musik": {"zuverlaessig": True, "tonart": {"name": "A minor"}, "tempo_bpm": 120.0}},
            "geraeusche": windows}


def chapters(duration, count):
    step = duration / count
    return [{"nr": i + 1, "start": i * step, "ende": (i + 1) * step, "grund": "x"} for i in range(count)]


def state(**over):
    s = {"hidden": {"sections": 16, "seconds": 48.0, "found": 0, "failed": False}, "shapes": [], "text": "off",
         "model": "long", "strom": None, "motion": True, "question": None, "important_texts": [], "details": [],
         "subtitles": []}
    s.update(over)
    return s


class Report(unittest.TestCase):
    def test_head_stays_small_and_honest(self):
        for duration, count in ((1800, 8), (7200, 40)):
            head, rest = bericht_lang.build("film.mp4", ".", data(duration), None, None,
                                            chapters(duration, count), (9000, 250), state())
            text = "\n".join(head)
            self.assertLessEqual(len(text), bericht_lang.HEAD_MAX_CHARS, duration)
            self.assertEqual(sum(line.startswith("|") for line in head), count + 2)
            for words in ("48 s of %d s" % duration, "not read (--no-text)", "off for videos over 10 min",
                          "no other noises", "timeline.tsv"):
                self.assertIn(words, text)
            self.assertEqual(sum(line.startswith("### ") for line in rest), count)
            self.assertLessEqual(len(text + "\n".join(rest)), 24000, duration)

    def test_chapter_figures(self):
        d = data(1800)
        row = bericht_lang.chapter_row(d, {"start": 0.0, "ende": 120.0}, bericht_lang.pieces(d))
        self.assertEqual((round(row["music"], 2), round(row["speech"], 2), row["key"]), (0.5, 0.47, "A minor"))
        self.assertAlmostEqual(row["cuts"], 19.5)

    def test_a_segment_over_a_long_pause_is_not_all_speech(self):
        d = data(1800)
        d["ton"]["sprache"] = [{"start": 10.0, "ende": 110.0, "text": "one two"}]
        d["ton"]["woerter"] = [{"start": 10.0, "ende": 11.0, "wort": "one"}, {"start": 109.0, "ende": 110.0, "wort": "two"}]
        row = bericht_lang.chapter_row(d, {"start": 0.0, "ende": 100.0}, bericht_lang.pieces(d))
        self.assertAlmostEqual(row["speech"], 0.01)

    def test_unmeasured_is_a_dash(self):
        d = data(1800)
        del d["geraeusche"]
        d["ton"]["sprache_fehler"] = "boom"
        head, _ = bericht_lang.build("f.mp4", ".", d, None, None, chapters(1800, 3), None,
                                     state(hidden=None, motion=False))
        text = "\n".join(head)
        self.assertNotIn("music%", text)
        for words in ("recognition failed", "not searched", "Sound classes (speech, singing, music, silence): not",
                      "timeline could not be written", "Beat timing and held frames: not measured"):
            self.assertIn(words, text)

    def test_failed_sound_analysis_is_not_a_silent_video(self):
        d = data(1800)
        d["ton"] = None
        del d["geraeusche"]
        head, rest = bericht_lang.build("f.mp4", ".", d, None, None, chapters(1800, 3), None, state())
        text = "\n".join(head + rest)
        self.assertIn("Sound: analysis failed, speech and music not measured", text)
        self.assertIn("speech, music, loudness and sound classes are not measured", text)
        self.assertEqual(rest.count("- speech not measured"), 3)
        self.assertNotIn("no speech", text)
        d["video"]["hat_ton"] = False
        head, rest = bericht_lang.build("f.mp4", ".", d, None, None, chapters(1800, 3), None, state())
        text = "\n".join(head + rest)
        self.assertIn("Sound: none, so no speech and no music", text)
        self.assertNotIn("analysis failed", text)

    def test_text_from_the_video_stays_on_its_line(self):
        self.assertEqual(bericht_lang.quoted('a\n## b "c" `d`'), '"a ## b \'c\' \'d\'"')


class Timeline(unittest.TestCase):
    def test_sound_classes(self):
        lines = zeitliste.class_events({"geraeusche": [
            {"start": 0.0, "ende": 10.0, "klassen": [("speech", 1), ("music", 1)]},
            {"start": 10.0, "ende": 20.0, "klassen": [("music", 1), ("speech", 1)]},
            {"start": 20.0, "ende": 30.0, "klassen": []},
            {"start": 30.0, "ende": 40.0, "klassen": [("silence", 1)]}]})
        self.assertEqual([(e[0], e[1], e[2]) for e in lines],
                         [(0.0, "GERAEUSCH", "music+speech until 20.0"), (30.0, "GERAEUSCH", "silence until 40.0")])

    def test_write_takes_this_run_instead_of_old_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "anker.json").write_text(json.dumps(data(900)), encoding="utf-8")
            (folder / "text.json").write_text(json.dumps({"events": [
                {"start": 1, "end": 9, "text": "OLD TEXT", "confidence": 1.0}]}), encoding="utf-8")
            events, _, found = zeitliste.write(folder, text=None)
            self.assertTrue(found)
            self.assertNotIn("TEXT", {e[1] for e in events})


class SungStretches(unittest.TestCase):
    def test_widened_and_joined(self):
        self.assertEqual(tonanalyse.gesang_stellen([(0, 10), (11, 20), (100, 110)], 105.0),
                         [(0.0, 22.0), (98.0, 105.0)])

    def test_second_pass_only_on_singing(self):
        heard = []

        class Model:
            def transcribe(self, audio, **kw):
                heard.append(len(audio) / 16000.0)
                return [], None

        audio = np.zeros(16000 * 900, np.float32)
        parts = [(0.0, 300.0), (300.0, 600.0), (600.0, 900.0)]
        with patch.dict(anker._WHISPER, {"m": Model()}, clear=True):
            tonanalyse.gesang_runde(audio, [], [], parts, None, [(400.0, 420.0)])
            self.assertEqual(heard, [24.0])
            del heard[:]
            tonanalyse.gesang_runde(audio, [], [], parts, None, [])
            self.assertEqual(heard, [])
            tonanalyse.gesang_runde(audio, [], [], parts, None, None)        # not measured: as before
            self.assertEqual(heard, [300.0] * 3)

    def test_never_downloads_the_sound_model(self):
        with patch.object(tonanalyse, "klassen_modell_da", return_value=False):
            self.assertIsNone(tonanalyse.geraeusch_fenster("no.wav"))


class Resume(unittest.TestCase):
    def test_stages_of_the_same_run_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            erleben.merke_stand(tmp, ["video", {"text": True}, "code"], ["anker", "motion"])
            self.assertEqual(erleben.lies_stand(tmp, ["video", {"text": True}, "code"]), ["anker", "motion"])
            self.assertEqual(erleben.lies_stand(tmp, ["video", {"text": False}, "code"]), [])

    def test_sound_of_a_long_video_is_measured_once(self):
        calls = []

        def measure(*a, **k):
            calls.append(1)
            return {"sprache": [], "beats": []}

        with tempfile.TemporaryDirectory() as tmp:
            video = os.path.join(tmp, "v.bin")
            Path(video).write_bytes(b"x" * 100)
            with patch.object(tonanalyse, "analysiere_ton", measure):
                args = (video, tmp, [], 3600.0, True, None, True, None, True)
                self.assertEqual(anker._ton(*args), anker._ton(*args))
                self.assertEqual(len(calls), 1)
                anker._ton(video, tmp, [], 3600.0, False, None, True, None, True)    # other options
                self.assertEqual(len(calls), 2)
                anker._ton(video, tmp, [], 20.0, True, None, True, None, True)       # short: nothing stored
                anker._ton(video, tmp, [], 20.0, True, None, True, None, True)
                self.assertEqual(len(calls), 4)

    def test_chapters_start_below_the_model_limit(self):
        self.assertLessEqual(kapitel.MIN_VIDEO_S, erleben.MODELL_MAX_S)


if __name__ == "__main__":
    unittest.main()
