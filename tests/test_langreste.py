"""Long report details: outline of dialogue videos, whole-picture "hidden shapes", last frame of the overview,
--fresh, search examples.

Run: python tests/test_langreste.py
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bericht_lang  # noqa: E402
import erleben  # noqa: E402
import sammelbild  # noqa: E402
import zeitliste  # noqa: E402


class Outline(unittest.TestCase):
    def test_music_only_where_reliable_and_heard(self):
        anker = {"ton": {"abschnitte": [{"start": 0, "ende": 300, "musik_zuverlaessig": True},
                                        {"start": 300, "ende": 600, "musik_zuverlaessig": False}]},
                 "geraeusche": [{"start": 0, "ende": 10, "klassen": [["music", 1]]},
                                {"start": 10, "ende": 20, "klassen": [["speech", 1]]},
                                {"start": 300, "ende": 310, "klassen": [["music", 1]]}]}
        self.assertEqual([zeitliste.music_running(anker, t) for t in (5, 15, 305)], [True, False, False])
        del anker["geraeusche"]
        self.assertEqual([zeitliste.music_running(anker, t) for t in (15, 305)], [True, False])

    def test_short_lines_keep_the_words(self):
        anker = {"ton": {"sprache_sprache": "en"}}
        line = zeitliste._shortened(anker, (5.0, "SPRACHE", 'until 9.0 [en] "until 3 o\'clock"', ""))
        self.assertEqual(line[2], '"until 3 o\'clock"')
        line = zeitliste._shortened(anker, (5.0, "SPRACHE", 'until 9.0 [de] "ja gut"', ""))
        self.assertEqual(line[2], '[de] "ja gut"')


class WholePicture(unittest.TestCase):
    def test_camera_move_is_not_a_shape_but_an_object_is(self):
        edges = np.zeros((48, 96), bool)
        edges[10:40, :20] = edges[10:40, -20:] = True       # both sides move differently: zoom or pan
        inside = np.zeros((48, 96), bool)
        inside[8:40, 12:84] = True                          # a large shape, but inside the picture
        full = [0, 0, 1280, 544]
        self.assertTrue(erleben.ganzes_bild(edges, full, 1280, 544))
        self.assertFalse(erleben.ganzes_bild(inside, full, 1280, 544))
        self.assertFalse(erleben.ganzes_bild(edges, [0, 0, 400, 300], 1280, 544))
        self.assertFalse(erleben.ganzes_bild(edges, None, 1280, 544))


class Overview(unittest.TestCase):
    def test_a_one_frame_shot_at_the_end_keeps_its_time(self):
        chosen = sammelbild.waehle_zeiten(15.849, [], [], [(1, 0.0, 15.816), (2, 15.816, 0.033)], 16)
        self.assertEqual([t for t, tags in chosen if "scene 2" in tags], [15.816])

    def test_time_behind_the_last_frame(self):
        frames = lambda video, times, seite: [None if t > 9.0 else int(t * 10) for t in times]
        with patch.object(sammelbild.bildstrom, "bilder_bei", frames):
            self.assertEqual(sammelbild._lies_bilder("v", [1.0, 9.2], 1000.0), [9, 89])


class Search(unittest.TestCase):
    def test_examples_only_for_what_is_there(self):
        text = "\n".join(bericht_lang.search_lines(720, 100, {"SCHNITT"}, False))
        for word in ("singing", "sound class", "when is it said"):
            self.assertNotIn(word, text)
        self.assertIn('grep "^00:0[0-4]"', text)
        text = "\n".join(bericht_lang.search_lines(5400, 100, {"SPRACHE", "GERAEUSCH"}, True))
        self.assertIn('grep "^00:4[0-4]"', text)
        self.assertIn('grep -E "singing"', text)


class Fresh(unittest.TestCase):
    def test_fresh_drops_what_an_interrupted_run_left(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            stored = Path(tmp) / "stuecke"
            stored.mkdir()
            (stored / "ton_x.json").write_text("{}", encoding="utf-8")
            args = erleben.parse_args(["v.mp4", "--fresh"])
            with patch("anker.analysiere", side_effect=SystemExit("stop")):
                with self.assertRaises(SystemExit):
                    erleben._messen(args, "v.mp4", Path(tmp), 0.0)
            self.assertFalse(stored.exists())


if __name__ == "__main__":
    unittest.main()
