"""Export cuts and beats as CSV from a small made-up measurements file."""
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import export  # noqa: E402


def schreibe(ordner, daten):
    (Path(ordner) / "anker.json").write_text(json.dumps(daten), encoding="utf-8")


def lese(pfad):
    with open(pfad, encoding="utf-8", newline="") as fh:
        return list(csv.reader(fh))


class ExportTest(unittest.TestCase):
    def test_cuts_and_beats_sorted(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25}, "schnitte": [2.0, 0.5],
                           "ton": {"beats": [0.5, 1.2, 2.0]}})
            ziel = export.exportiere(tmp, "csv")
            self.assertEqual(lese(ziel), [
                ["type", "seconds", "frame"],
                ["cut", "0.5", "12"],
                ["beat", "0.5", "12"],
                ["beat", "1.2", "30"],
                ["cut", "2.0", "50"],
                ["beat", "2.0", "50"],
            ])

    def test_no_sound(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 30}, "schnitte": [1.0], "ton": None})
            ziel = export.exportiere(tmp)
            self.assertEqual(lese(ziel), [["type", "seconds", "frame"], ["cut", "1.0", "30"]])

    def test_no_cuts(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25}, "schnitte": [], "ton": {"beats": [0.4]}})
            ziel = export.exportiere(tmp)
            self.assertEqual(lese(ziel), [["type", "seconds", "frame"], ["beat", "0.4", "10"]])

    def test_missing_file_gives_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as cm:
                export.exportiere(tmp)
            self.assertIn("anker.json", str(cm.exception))

    def test_broken_file_gives_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "anker.json").write_text("{not json", encoding="utf-8")
            with self.assertRaises(SystemExit) as cm:
                export.exportiere(tmp)
            self.assertIn("anker.json", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
