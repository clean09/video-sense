"""Pure helpers in erleben.py: check sections, timed text, platform Angaben.

No ffmpeg and no video needed; everything here is plain dicts and a
temporary folder with a quelle.json.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import erleben  # noqa: E402


def szene(nr, start, ende):
    return {"nr": nr, "start": start, "ende": ende, "dauer": ende - start}


class PruefAbschnitteTest(unittest.TestCase):
    def test_ten_second_scene_gives_four_sections(self):
        abschnitte = erleben.pruef_abschnitte({"szenen": [szene(0, 0, 10)]})
        self.assertEqual(len(abschnitte), 4)
        nr, von, bis = abschnitte[0]
        self.assertEqual(nr, 0)
        self.assertAlmostEqual(von, 0.1)
        self.assertAlmostEqual(bis, 2.55)
        # Sections are contiguous and stay inside the scene (0.1 s margin).
        for (_, _, bis), (_, naechster_von, _) in zip(abschnitte, abschnitte[1:]):
            self.assertAlmostEqual(bis, naechster_von)
        self.assertAlmostEqual(abschnitte[-1][2], 9.9)

    def test_short_scene_is_skipped(self):
        self.assertEqual(
            erleben.pruef_abschnitte({"szenen": [szene(0, 0, 0.2)]}), [])

    def test_scene_of_exactly_min_dauer_is_kept(self):
        abschnitte = erleben.pruef_abschnitte({"szenen": [szene(0, 0, 1.5)]})
        self.assertEqual(len(abschnitte), 1)
        self.assertAlmostEqual(abschnitte[0][1], 0.1)
        self.assertAlmostEqual(abschnitte[0][2], 1.4)

    def test_many_scenes_capped_at_16_spread_evenly(self):
        szenen = [szene(i, i * 5, i * 5 + 5) for i in range(20)]
        abschnitte = erleben.pruef_abschnitte({"szenen": szenen})
        self.assertEqual(len(abschnitte), 16)
        self.assertEqual(abschnitte[0][0], 0)
        self.assertEqual(abschnitte[-1][0], 19)

    def test_scenes_are_sorted_by_number(self):
        abschnitte = erleben.pruef_abschnitte(
            {"szenen": [szene(1, 10, 12), szene(0, 0, 2)]})
        self.assertEqual([nr for nr, _, _ in abschnitte], [0, 1])

    def test_empty_input(self):
        self.assertEqual(erleben.pruef_abschnitte({}), [])
        self.assertEqual(erleben.pruef_abschnitte({"szenen": []}), [])


class BerichtBilderTest(unittest.TestCase):
    def test_only_existing_images_are_listed(self):
        anker = {"video": {"dauer": 2, "breite": 64, "hoehe": 48, "fps": 10}, "szenen": []}
        bilder = ("zeitachse.png", "gesamtbild.png", "zeitscheibe.png")
        for name in bilder:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                ordner = Path(tmp)
                (ordner / name).touch()
                pfad = erleben.schreibe_bericht("test.mp4", ordner, anker, None, None)
                bericht = pfad.read_text(encoding="utf-8")
                self.assertEqual([b for b in bilder if b in bericht], [name])


class TextMitZeitenTest(unittest.TestCase):
    def test_words_grouped_into_lines(self):
        woerter = [
            {"wort": "a", "start": 0.0, "ende": 0.3},
            {"wort": "b", "start": 0.4, "ende": 0.7},
            {"wort": "c", "start": 1.5, "ende": 1.8},
            {"wort": "d", "start": 2.6, "ende": 2.9},
        ]
        zeilen = [z for z in erleben.text_mit_zeiten({"woerter": woerter})
                  if z.startswith("- ")]
        self.assertEqual(len(zeilen), 3)
        self.assertTrue(zeilen[0].startswith('- 0:00.0  "a b"'), zeilen[0])
        self.assertTrue(zeilen[1].startswith('- 0:01.5  "c"'), zeilen[1])
        self.assertTrue(zeilen[2].startswith('- 0:02.6  "d"'), zeilen[2])

    def test_no_words(self):
        self.assertEqual(erleben.text_mit_zeiten({"woerter": []}), [])
        self.assertEqual(erleben.text_mit_zeiten({}), [])
        self.assertEqual(erleben.text_mit_zeiten(None), [])

    def test_single_word(self):
        zeilen = [z for z in erleben.text_mit_zeiten(
            {"woerter": [{"wort": "hallo", "start": 61.2, "ende": 61.8}]})
            if z.startswith("- ")]
        self.assertEqual(zeilen, ['- 1:01.2  "hallo"  (61.20-61.80 s)'])


class AngabenZeilenTest(unittest.TestCase):
    def setUp(self):
        # angaben_zeilen prefers the module-global ANGABEN when filled;
        # keep these tests on the quelle.json path and restore afterwards.
        self._angaben = erleben.ANGABEN
        erleben.ANGABEN = {}

    def tearDown(self):
        erleben.ANGABEN = self._angaben

    def zeilen_fuer(self, angaben):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "quelle.json").write_text(
                json.dumps(angaben), encoding="utf-8")
            return erleben.angaben_zeilen(tmp)

    def test_original_sound_is_marked_as_creators_own(self):
        zeilen = self.zeilen_fuer(
            {"song": "Originalton - X", "kuenstler": "X"})
        self.assertEqual(len(zeilen), 1)
        self.assertIn("eigene Ton", zeilen[0])
        self.assertIn("Originalton - X", zeilen[0])

    def test_song_title_containing_original_is_not_marked_as_own(self):
        zeilen = self.zeilen_fuer(
            {"song": "Original Prankster", "kuenstler": "The Offspring"})
        self.assertEqual(len(zeilen), 1)
        self.assertIn("Original Prankster", zeilen[0])
        self.assertNotIn("eigene Ton", zeilen[0])

    def test_named_song_is_not_marked_as_own(self):
        zeilen = self.zeilen_fuer({"song": "Ein Song", "kuenstler": "Y"})
        self.assertEqual(len(zeilen), 1)
        self.assertIn("Ein Song", zeilen[0])
        self.assertIn("Y", zeilen[0])
        self.assertNotIn("eigene Ton", zeilen[0])

    def test_creator_and_platform_lines(self):
        zeilen = self.zeilen_fuer(
            {"song": "Ein Song", "ersteller": "Z", "plattform": "Test"})
        self.assertIn('- Ersteller: "Z" (Test)', zeilen)

    def test_missing_song(self):
        zeilen = self.zeilen_fuer({})
        self.assertEqual(
            zeilen, ["- Song: von der Plattform nicht angegeben"])

    def test_no_quelle_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(erleben.angaben_zeilen(tmp), [])
        self.assertEqual(erleben.angaben_zeilen(None), [])


if __name__ == "__main__":
    unittest.main()
