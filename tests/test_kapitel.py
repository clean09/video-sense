"""kapitel.py: chapters where picture and sound change for good, and the change value of each cut."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kapitel  # noqa: E402

PARTS = [(0, 300, 0.2, 0.1, "#101010"), (300, 660, 0.9, 0.8, "#e0e0e0"), (660, 1200, 0.4, 0.3, "#c02020")]


def anker(parts=PARTS, cut_every=10.0):
    """Parts of (start, end, loudness, motion, colour) with a cut every few seconds, also on their borders."""
    end = parts[-1][1]
    cuts = sorted({round(t, 2) for a, b, *_ in parts for t in [a + k * cut_every for k in range(int((b - a) // cut_every))]
                   if t > 0})
    scenes, looks = [], []
    for nr, (a, b) in enumerate(zip([0] + cuts, cuts + [end]), 1):
        part = next(p for p in parts if p[0] <= a < p[1])
        scenes.append({"nr": nr, "start": a, "ende": b})
        looks.append({"nr": nr, "helligkeit": part[2], "saettigung": part[3], "palette": [part[4]] * 5})
    return {"video": {"dauer": end}, "schnitte": cuts, "szenen": scenes, "pro_szene": looks,
            "bewegung": {"hz": 10, "energie": [p[3] for p in parts for _ in range((p[1] - p[0]) * 10)]},
            "ton": {"lautstaerke": {"hz": 10, "wert": [p[2] for p in parts for _ in range((p[1] - p[0]) * 10)]},
                    "sprache": [{"start": 300.0, "ende": 660.0, "text": "talk"}]}}


class Chapters(unittest.TestCase):
    def test_borders_lie_on_the_changes(self):
        found = kapitel.finde(anker())
        starts = [c["start"] for c in found]
        for border in (300.0, 660.0):
            self.assertIn(border, starts)
        self.assertEqual([c["nr"] for c in found], list(range(1, len(found) + 1)))
        self.assertEqual((found[0]["start"], found[-1]["ende"]), (0.0, 1200.0))
        for before, after in zip(found, found[1:]):
            self.assertEqual(before["ende"], after["start"])
        self.assertTrue(all(120 <= c["ende"] - c["start"] <= 900 for c in found))
        self.assertIn("change of", found[1]["grund"])

    def test_short_video_has_none(self):
        self.assertEqual(kapitel.finde(anker([(0, 599, 0.2, 0.1, "#101010")])), [])

    def test_a_long_uniform_video_is_still_split(self):
        found = kapitel.finde(anker([(0, 2400, 0.5, 0.5, "#808080")]))
        self.assertTrue(len(found) >= 3)
        self.assertTrue(all(120 <= c["ende"] - c["start"] <= 900 for c in found))

    def test_cuts_only_at_the_start_still_gives_chapters_within_the_limits(self):
        data = {"video": {"dauer": 3600.0}, "schnitte": [float(t) for t in range(2, 600, 2)], "szenen": [],
                "ton": None}
        lengths = [c["ende"] - c["start"] for c in kapitel.finde(data)]
        self.assertTrue(all(120 <= x <= 900 for x in lengths), lengths)
        self.assertLessEqual(len(lengths), 8)                   # not chopped into two-minute pieces

    def test_without_sound_and_cuts(self):
        data = {"video": {"dauer": 1300}, "schnitte": [], "szenen": [], "ton": None,
                "bewegung": {"hz": 10, "energie": [0.1] * 7000 + [0.9] * 6000}}
        self.assertIn(700.0, [c["start"] for c in kapitel.finde(data)])
        self.assertEqual(kapitel.cut_change(data), [])

    def test_cut_change_is_high_where_a_new_part_starts(self):
        data = anker()
        change = dict(zip(data["schnitte"], kapitel.cut_change(data)))
        self.assertGreater(change[300.0], 3 * max(change[280.0], change[320.0], 0.3))


if __name__ == "__main__":
    unittest.main()
