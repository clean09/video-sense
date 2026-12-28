"""Long videos and the time budget of on-screen text: the long report says what was left unread, and a
resumed run reads coarse text again if its budget asks for more. Run: python tests/test_textbudget_lang.py"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bericht_lang  # noqa: E402
import erleben  # noqa: E402
import kapitel  # noqa: E402
import textbild  # noqa: E402

COARSE = {"coarse": [{"start": 60.0, "end": 120.0, "every_s": 4.0}], "events": []}
FINE = {"events": []}
ANKER = {"video": {"dauer": float(kapitel.MIN_VIDEO_S)}, "ton": None, "schnitte": []}
STAMP = ["video", {"text": True}, "code"]


class Note(unittest.TestCase):
    def lines(self, text):
        state = {"hidden": None, "text": "read", "text_note": erleben._lesehinweis(text), "model": "long",
                 "motion": True}
        return "\n".join(bericht_lang.not_measured(dict(ANKER, ton=None), state))

    def test_long_report_names_the_unread_ranges(self):
        self.assertIn(textbild.reading_note(COARSE), self.lines(COARSE))
        small = {"small_print_every_s": 2.0, "events": []}
        self.assertIn(textbild.reading_note(small), self.lines(small))
        self.assertNotIn("Time budget", self.lines(FINE))


class Resume(unittest.TestCase):
    def run_twice(self, stored, first, second):
        """A run with --text-budget `first` stops after reading text; returns the calls of the second run."""
        calls = []

        def read(video, folder, budget_s=None):
            calls.append(budget_s)
            data = stored if len(calls) == 1 else FINE
            (Path(folder) / "text.json").write_text(json.dumps(data), encoding="utf-8")
            return data

        def measure(video, folder, **_):
            (Path(folder) / "anker.json").write_text(json.dumps(ANKER), encoding="utf-8")
            return ANKER

        def args(budget):
            more = [] if budget is None else ["--text-budget", str(budget)]
            return erleben.parse_args(["v.mp4", "--no-motion", "--no-hidden"] + more)

        with tempfile.TemporaryDirectory() as tmp, patch("anker.analysiere", side_effect=measure) as picture, \
                patch("textbild.textbild", side_effect=read), patch.object(erleben, "_gesamtbild"), \
                patch.object(erleben, "angaben_uebernehmen"), patch.object(erleben, "video_kennung"):
            for budget in (first, second):
                result = erleben._messen(args(budget), "v.mp4", Path(tmp), 0.0, STAMP)
            self.assertEqual(picture.call_count, 1)        # picture and sound are kept
            self.assertEqual(result[2], FINE if len(calls) == 2 else stored)
        return calls

    def test_coarse_text_is_read_again_for_more_budget(self):
        self.assertEqual(self.run_twice(COARSE, None, 0), [None, 0.0])
        self.assertEqual(self.run_twice(COARSE, 100, 200), [100.0, 200.0])

    def test_coarse_text_serves_the_same_or_a_tighter_budget(self):
        self.assertEqual(self.run_twice(COARSE, None, None), [None])
        self.assertEqual(self.run_twice(COARSE, 600, 100), [600.0])

    def test_complete_text_is_always_reused(self):
        self.assertEqual(self.run_twice(FINE, 600, 0), [600.0])


if __name__ == "__main__":
    unittest.main()
