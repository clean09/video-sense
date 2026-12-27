"""The report carries a short "Motion timing" section from motion.py; --no-motion turns it off."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import erleben  # noqa: E402

ANKER = {
    "video": {"dauer": 8, "breite": 320, "hoehe": 240, "fps": 25},
    "schnitte": [2.0],
    "szenen": [],
    "schnittrhythmus": {"anzahl": 2, "einschaetzung": "ruhig"},
}


def summary(count):
    return {"count": count, "median_offset_ms": 12, "on_quarter_share": 0.5, "chance_quarter_share": 0.2,
            "p_quarter": 0.01, "on_eighth_grid_share": 0.75, "chance_eighth_share": 0.4,
            "tendency": "no systematic tendency measured"}


MOTION = {
    "video": {"file": "test.mp4", "fps": 25.0, "frames": 200, "duration_s": 8.0, "variable_frame_rate": False},
    "cuts": {"source": "anker.json", "frames": [50]},
    "timing": {"beat_source": "anker.json", "beats": 16, "tempo_bpm": 120.0, "tolerance_ms": 50,
               "summary": {"all": summary(4), "cuts": summary(1), "motion_peaks": summary(3),
                           "motion_stops": {"count": 0}}},
    "cadence": {"held_frames": 100, "held_share": 0.5,
                "stepped": [{"start_s": 1.0 * k, "end_s": 1.0 * k + 0.8, "on": 2, "new_pictures_per_s": 12.5}
                            for k in range(5)],
                "stills": [{"start_s": 6.0, "duration_s": 1.0, "frames": 25}],
                "flashes": [{"time_s": round(0.5 + 0.1 * k, 2), "frame": k, "frames": 1, "kind": "bright"}
                            for k in range(7)],
                "speed_changes": []},
    "notes": ["first note", "second note", "third note"],
}


class MotionAbschnittTest(unittest.TestCase):
    def bericht(self, motion):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = str(Path(tmp).resolve())  # tempfile may give a short or symlinked path
            pfad = erleben.schreibe_bericht("test.mp4", Path(tmp), ANKER, None, None, motion)
            return pfad.read_text(encoding="utf-8")

    def test_section_is_short_and_points_to_motion_md(self):
        text = self.bericht(MOTION)
        teil = text.split("## Motion timing", 1)[1].split("## Bilder zum Ansehen", 1)[0]
        zeilen = [z for z in teil.splitlines() if z.strip()]
        self.assertLessEqual(len(zeilen), 11)
        self.assertIn("motion.md", zeilen[0])
        self.assertIn("about 120.0 BPM", teil)
        self.assertIn("- Cuts: 1, 50 % on the beat (chance 20 %, p=0.010)", teil)
        self.assertIn("- Motion peaks: 3", teil)
        self.assertNotIn("Motion stops", teil)           # no stops: no line
        self.assertIn("(+2 more)", teil)                 # five stepped stretches, three shown
        self.assertIn("(+2 more)", teil.split("Flash frames", 1)[1])  # seven flashes, five shown
        self.assertNotIn("Jumps in motion energy", teil)
        self.assertNotIn("third note", teil)

    def test_one_tempo_and_one_share_of_cuts_on_the_beat(self):
        ton = {"tempo_bpm": 119.0, "schnitte_auf_beat": {"anteil": 0.9, "toleranz_s": 0.08}}
        with tempfile.TemporaryDirectory() as tmp:
            pfad = erleben.schreibe_bericht("test.mp4", Path(tmp), dict(ANKER, ton=ton), None, None, MOTION)
            text = pfad.read_text(encoding="utf-8")
        self.assertIn("- Musik: etwa 120.0 BPM, 50 % der Schnitte sitzen auf dem Beat (+-50 ms)", text)
        self.assertNotIn("119.0", text)
        self.assertNotIn("90 %", text)

    def test_without_beat(self):
        text = self.bericht(dict(MOTION, timing=None))
        self.assertIn("Beat timing: not measured", text)

    def test_no_section_without_motion(self):
        self.assertNotIn("## Motion timing", self.bericht(None))

    def test_no_motion_aliases(self):
        self.assertFalse(erleben.parse_args(["clip.mp4"]).ohne_motion)
        self.assertEqual(erleben.parse_args(["clip.mp4", "--no-motion"]),
                         erleben.parse_args(["clip.mp4", "--ohne-motion"]))
        self.assertTrue(erleben.parse_args(["clip.mp4", "--no-motion"]).ohne_motion)


if __name__ == "__main__":
    unittest.main()
