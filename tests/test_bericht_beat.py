import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import erleben  # noqa: E402


class BerichtSchnitteTest(unittest.TestCase):
    def test_bericht_zaehlt_schnitte_statt_szenen(self):
        for schnitte in ([], [2.2]):
            with self.subTest(schnitte=schnitte), tempfile.TemporaryDirectory() as tmp:
                anker = {
                    "video": {"dauer": 8, "breite": 320, "hoehe": 240, "fps": 25},
                    "schnitte": schnitte,
                    "szenen": [],
                    "schnittrhythmus": {"anzahl": len(schnitte), "szenen_anzahl": len(schnitte) + 1, "einschaetzung": "ruhig"},
                }
                bericht = erleben.schreibe_bericht("test.mp4", Path(tmp), anker, None, None)
                zeilen = bericht.read_text(encoding="utf-8").splitlines()
                zeile = next(z for z in zeilen if z.startswith("- Schnitte:"))
                self.assertTrue(
                    zeile.startswith(f"- Schnitte: {len(schnitte)}, Rhythmus **ruhig**"),
                    zeile,
                )


class BerichtBeatTest(unittest.TestCase):
    def musikzeile(self, schnitte, anteil):
        anker = {
            "video": {"dauer": 8, "breite": 320, "hoehe": 240, "fps": 25, "hat_ton": True},
            "schnitte": schnitte,
            "szenen": [],
            "ton": {"tempo_bpm": 120, "schnitte_auf_beat": {"anteil": anteil}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            bericht = erleben.schreibe_bericht("test.mp4", Path(tmp), anker, None, None)
            zeilen = bericht.read_text(encoding="utf-8").splitlines()
        return next(z for z in zeilen if z.startswith("- Musik:"))

    def test_ohne_schnitte(self):
        zeile = self.musikzeile([], None)
        self.assertIn("120 BPM", zeile)
        self.assertNotIn("%", zeile)

    def test_kein_schnitt_auf_dem_beat(self):
        self.assertIn("120 BPM, 0 % der Schnitte", self.musikzeile([2.2], 0.0))

    def test_jeder_zweite_schnitt_auf_dem_beat(self):
        self.assertIn("120 BPM, 50 % der Schnitte", self.musikzeile([2.2, 4.0], 0.5))


if __name__ == "__main__":
    unittest.main()
