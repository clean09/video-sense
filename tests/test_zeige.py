"""run.py show: pictures from the original video at a time or over a range, and the measured facts there."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import aufraeumen  # noqa: E402
import bildstrom  # noqa: E402
import run as run_cli  # noqa: E402
import zeige  # noqa: E402

FPS, FRAMES, W, H = 25, 250, 320, 192


def numbered_video(path):
    """10 s; every frame shows its own number as eight black or white squares."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for n in range(FRAMES):
        frame = np.zeros((H, W, 3), np.uint8)
        for bit in range(8):
            if n >> bit & 1:
                frame[64:128, bit * 40:bit * 40 + 40] = 255
        out.write(frame)
    out.release()


def number(picture):
    gray = cv2.cvtColor(cv2.resize(picture, (W, H)), cv2.COLOR_BGR2GRAY)
    return sum(1 << bit for bit in range(8) if gray[80:112, bit * 40 + 10:bit * 40 + 30].mean() > 128)


def measured(video):
    return {
        "video": {"pfad": str(video), "dauer": 10.0, "breite": W, "hoehe": H, "fps": FPS, "hat_ton": True},
        "schnitte": [2.0, 6.0],
        "szenen": [],
        "bewegung": {"hz": 10, "energie": [0.2] * 100,
                     "kamera": [{"start": 0.0, "ende": 4.0, "art": "zoom", "richtung": "ein"},
                                {"start": 4.0, "ende": 10.0, "art": "stand", "richtung": None}]},
        "ton": {"beats": [i * 0.5 for i in range(20)], "lautstaerke": {"hz": 10, "wert": [0.5] * 100},
                "sprache_aktiv": True, "sprache": [{"start": 1.0, "ende": 3.0, "text": "early words"},
                                                   {"start": 8.0, "ende": 9.0, "text": "late words"}],
                "woerter": [{"start": 1.0, "ende": 1.5, "wort": " early"}, {"start": 2.5, "ende": 3.0, "wort": " words"},
                            {"start": 8.0, "ende": 8.4, "wort": " late"}, {"start": 8.5, "ende": 9.0, "wort": " words"}]},
    }


class Times(unittest.TestCase):
    def test_times_and_ranges(self):
        self.assertEqual(zeige.parse_time("83.5"), 83.5)
        self.assertEqual(zeige.parse_time("1:23"), 83)
        self.assertEqual(zeige.parse_time("1:02:03.5"), 3723.5)
        self.assertEqual(zeige.parse_span("1:23-1:40", 200), (83, 100))
        self.assertEqual(zeige.parse_span("90-500", 200), (90, 200))
        self.assertEqual(zeige.parse_span("7", 200), (7, None))
        for bad in ("abc", "5-2", "300", "1:2:3:4", "-3", "1:75", "1:99:99", "1.5:30"):
            with self.assertRaises(ValueError, msg=bad):
                zeige.parse_span(bad, 200)

    def test_new_shots_are_among_the_chosen_times(self):
        chosen = zeige.choose_times(0.0, 10.0, FPS, [2.0, 6.0], 8)
        self.assertEqual(len(chosen), 8)
        self.assertEqual([round(t, 2) for t, cut in chosen if cut], [2.02, 6.02])
        self.assertEqual(chosen, sorted(chosen))
        many = zeige.choose_times(0.0, 10.0, FPS, [i * 0.2 for i in range(1, 49)], 12)
        self.assertEqual((len(many), sum(cut for _, cut in many)), (12, 6))

    def test_sheet_stays_small(self):
        for size in ((1920, 1080), (1080, 1920), (320, 192)):
            info = {"breite": size[0], "hoehe": size[1]}
            for count, width in ((12, None), (30, None), (12, 600), (4, 5000)):
                n, columns, w, h = zeige.sheet_layout(info, count, width)
                rows = -(-n // columns)
                total_w, total_h = columns * w, rows * (h + zeige.SCHRIFT) + zeige.KOPF
                self.assertLessEqual(total_w * total_h, zeige.MAX_PIXEL, (size, count, width))
                self.assertLessEqual(max(total_w, total_h), zeige.MAX_KANTE, (size, count, width))
            w = zeige.single_width(info)
            self.assertLessEqual(w * w * size[1] / size[0], zeige.MAX_PIXEL * 1.01)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg")
class Show(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.video = root / "clip.mp4"
        numbered_video(cls.video)
        cls.folder = root / "out"
        cls.folder.mkdir()
        (cls.folder / "anker.json").write_text(json.dumps(measured(cls.video)), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_pictures_are_the_frames_asked_for_in_one_pass_and_by_seeking(self):
        info = bildstrom.info(str(self.video))
        times = [0.0, 2.02, 4.0, 7.96]
        wanted = [0, 51, 100, 199]
        together = zeige.pictures(str(self.video), info, times, W)
        single = [zeige.pictures(str(self.video), info, [t], W)[0] for t in times]
        for got in (together, single):
            self.assertEqual([number(p) for p in got], wanted)

    def test_the_last_moment_still_gives_a_picture(self):
        info = bildstrom.info(str(self.video))
        self.assertIsNotNone(zeige.pictures(str(self.video), info, [9.999], W)[0])

    def run_show(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = zeige.main([str(self.folder), *args])
        return code, out.getvalue(), err.getvalue()

    def test_range_gives_a_sheet_and_only_the_facts_of_that_range(self):
        code, out, err = self.run_show("0-4")
        self.assertEqual(code, 0, err)
        image = cv2.imread(str(self.folder / "zeige" / "zeige_0.00-4.00.jpg"))
        self.assertIsNotNone(image)
        self.assertLessEqual(image.shape[0] * image.shape[1], zeige.MAX_PIXEL)
        for part in ("IMAGE: ", "Cuts (1)", "0:02.0", "zoom in", '"early words"', "Sound: level 0.50"):
            self.assertIn(part, out)
        self.assertNotIn("late", out)
        self.assertLess(len(out), 1500)

    def test_one_time_gives_one_picture(self):
        code, out, err = self.run_show("8.2", "--breite", "200")
        self.assertEqual(code, 0, err)
        image = cv2.imread(str(self.folder / "zeige" / "zeige_8.20.jpg"))
        self.assertEqual(image.shape[1], 200)
        self.assertIn('"late words"', out)
        self.assertIn("Cuts: none, shot 3 of 3", out)

    def test_missing_video_is_said_clearly_and_can_be_given(self):
        data = measured(self.folder / "gone.mp4")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "anker.json").write_text(json.dumps(data), encoding="utf-8")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(zeige.main([tmp, "1"]), 1)
            self.assertIn("Video not found", err.getvalue())
            self.assertIn("--video", err.getvalue())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(zeige.main([tmp, "1", "--video", str(self.video)]), 0)

    def test_clean_removes_the_pictures(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "zeige").mkdir()
            self.assertIn("zeige", [f.name for f in aufraeumen.eigene(Path(tmp))])


class OnScreenText(unittest.TestCase):
    def test_repeated_words_are_absent_between_readings(self):
        anker = measured("clip.mp4")
        text = {"events": [{"start": t, "end": t + 2, "text": "SALE TODAY"} for t in (0, 8)]}
        for start, end, visible in [(1, 2, True), (2, 8, False), (5, 6, False), (8, 9, True)]:
            with self.subTest(start=start, end=end):
                lines = zeige.facts(Path("."), anker, None, text, [], start, end)
                self.assertEqual(any("SALE TODAY" in line for line in lines), visible)


class UnreliableMusic(unittest.TestCase):
    def test_music_lines_are_marked(self):
        anker = measured("clip.mp4")
        music = {"ereignisse": [{"typ": "Drop", "zeit_s": 1.0, "beschreibung": "louder"}], "zuverlaessig": True}
        anker["ton"]["musik"] = music
        self.assertIn("Music:", zeige.facts(Path("."), anker, None, None, [], 0.0, 4.0))
        music["zuverlaessig"] = False
        lines = zeige.facts(Path("."), anker, None, None, [], 0.0, 4.0)
        self.assertNotIn("Music:", lines)
        self.assertIn("Music (uncertain: mostly speech or noise):", lines)


class Command(unittest.TestCase):
    def test_run_py_resolves_show(self):
        for name in ("show", "zeige"):
            script, rest = run_cli.resolve([name, "folder", "1-2"])
            self.assertEqual(script, ROOT / "scripts" / "zeige.py")
            self.assertEqual(rest, ["folder", "1-2"])


if __name__ == "__main__":
    unittest.main()
