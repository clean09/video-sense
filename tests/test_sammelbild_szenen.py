"""A tile of the overview picture is only labelled with a scene that it lies in.
Run: python tests/test_sammelbild_szenen.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sammelbild  # noqa: E402


class SzenenEtikettTest(unittest.TestCase):
    def test_scene_start_is_not_merged_into_a_frame_of_the_next_scene(self):
        szenen = [(13, 15.967, 1.266), (14, 17.233, 1.1)]
        zeiten = sammelbild.waehle_zeiten(27.0, [(17.25, "PEAK")], [], szenen, 15)
        self.assertEqual([tags for t, tags in zeiten if t == 17.25], [["PEAK", "scene 14"]])
        von_13 = [t for t, tags in zeiten if "scene 13" in tags]
        self.assertEqual(len(von_13), 1)
        self.assertTrue(15.967 <= von_13[0] < 17.233, von_13)

    def test_every_label_matches_its_frame(self):
        laengen = [0.2, 0.3, 1.5, 0.1, 0.7, 2.0, 0.25, 0.9] * 3
        szenen, start = [], 0.0
        for nr, laenge in enumerate(laengen, 1):
            szenen.append((nr, start, laenge))
            start += laenge
        punkte = [(szenen[1][1] + 0.01, "PEAK"), (szenen[9][1] + 0.01, "MUSIC"), (szenen[5][1] + 1.9, "CALM")]
        zeiten = sammelbild.waehle_zeiten(start, punkte, [], szenen, 15)
        self.assertLessEqual(len(zeiten), 15)
        for t, tags in zeiten:
            for tag in tags:
                if tag.startswith("scene "):
                    _, von, laenge = szenen[int(tag[6:]) - 1]
                    self.assertTrue(von <= t < von + laenge, (t, tags))


if __name__ == "__main__":
    unittest.main()
