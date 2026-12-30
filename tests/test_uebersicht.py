"""The overview batch writes over many videos: one table, one picture."""
import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import aufraeumen  # noqa: E402
import batch  # noqa: E402
import uebersicht  # noqa: E402


def make_folder(root, name, cuts=(), speech=(), text=None, size=(108, 192)):
    """An output folder as a measurement leaves it, with a short real video beside it."""
    video = root / (name + ".mp4")
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, size)
    for n in range(50):
        out.write(np.full((size[1], size[0], 3), (40, 40, 200), np.uint8))
    out.release()
    folder = root / "out" / name
    folder.mkdir(parents=True)
    anker = {"video": {"pfad": str(video), "dauer": 2.0, "breite": size[0], "hoehe": size[1], "fps": 25},
             "schnitte": list(cuts), "szenen": [{"nr": 1, "start": 0.0, "ende": 2.0}],
             "pro_szene": [{"nr": 1, "palette": ["#c82828"], "helligkeit": 0.2}],
             "ton": {"tempo_bpm": 120.0, "sprache_aktiv": True, "sprache": list(speech),
                     "musik": {"tonart": {"name": "C minor", "sicher": False}, "stimmung": {"stimmung": "serious"}}}}
    (folder / "anker.json").write_text(json.dumps(anker), encoding="utf-8")
    if text:
        event = {"start": 0.0, "end": 2.0, "text": text, "box": [0.1, 0.1, 0.9, 0.2], "proof_image": None, "confidence": 1.0, "samples": 4, "layer": "overlay"}
        (folder / "text.json").write_text(json.dumps({"events": [event]}), encoding="utf-8")
    return folder


class Parts(unittest.TestCase):
    def test_table_keeps_folder_and_shows_only_the_video_filename(self):
        rows = []
        paths = (("first", "/clips/a.mp4"), ("second", r"C:\clips\a.mov"), ("third", "/clips/p|q.mp4"))
        with tempfile.TemporaryDirectory() as tmp:
            for name, path in paths:
                folder = Path(tmp) / name
                folder.mkdir()
                video = {"pfad": path, "dauer": 2, "breite": 320, "hoehe": 180}
                (folder / "anker.json").write_text(json.dumps({"video": video}), encoding="utf-8")
                rows.append(uebersicht.row(folder))

        text = uebersicht.table(rows, [], image=False)
        self.assertIn("| 1 | first | a.mp4 |", text)
        self.assertIn("| 2 | second | a.mov |", text)
        self.assertIn("| 3 | third | p/q.mp4 |", text)
        self.assertIn("| # | folder | file |", text)
        for line in text.splitlines():
            if line.startswith("|"):
                self.assertNotIn("clips", line)
                self.assertEqual(line.count("|"), 13)

    def test_colour_names(self):
        for code, name in (("#000000", "black"), ("#ffffff", "white"), ("#808080", "gray"), ("#c82828", "red"),
                           ("#06ad42", "green"), ("#215b89", "blue"), ("#5a3010", "brown")):
            self.assertEqual(uebersicht.colour_name(code), name, code)

    def test_picture_layout_stays_within_limits(self):
        for count in (1, 8, 20, 60):
            for ratio in (9 / 16, 16 / 9, 1.0):
                columns, frames, w, h = uebersicht.layout(count, ratio)
                rows = -(-count // columns)
                total_w = columns * (frames * w + uebersicht.GAP) - uebersicht.GAP
                total_h = rows * (h + uebersicht.SCHRIFT)
                self.assertLessEqual(total_w * total_h, uebersicht.MAX_PIXEL, (count, ratio))
                self.assertLessEqual(max(total_w, total_h), uebersicht.MAX_KANTE, (count, ratio))
        self.assertEqual(uebersicht.layout(8, 9 / 16)[1], 4)
        self.assertGreaterEqual(uebersicht.layout(8, 9 / 16)[3], 200)

    def test_unreliable_music_gives_no_drop_voice_or_mood(self):
        music = {"ereignisse": [{"typ": "Drop", "zeit_s": 1.0}], "gesang": {"anteil": 0.9, "stil": "rap"},
                 "stimmung": {"stimmung": "serious"}, "zuverlaessig": True}
        anker = {"video": {"dauer": 10.0}, "schnitte": [5.0], "ton": {"musik": music}}
        self.assertEqual(uebersicht.notable(anker, None, []), ["drop at 0:01.0", "voice: rap"])
        self.assertIs(uebersicht.reliable_music(anker), music)
        music["zuverlaessig"] = False
        self.assertEqual(uebersicht.notable(anker, None, []), [])
        self.assertEqual(uebersicht.reliable_music(anker), {})

    def test_failed_sound_analysis_is_not_called_no_sound(self):
        self.assertEqual(uebersicht.speech_cell({"video": {"hat_ton": True}, "ton": None}), "sound not measured")
        self.assertEqual(uebersicht.speech_cell({"video": {"hat_ton": False}, "ton": None}), "no sound")

    def test_speech_cell_counts_characters_for_japanese_and_chinese(self):
        for text, count in (("日本語の文章です", 8), ("你好，世界", 4)):
            anker = {"video": {"hat_ton": True}, "ton": {"sprache": [{"text": text}]}}
            self.assertIn("%d characters" % count, uebersicht.speech_cell(anker))

    def test_speech_cell_keeps_word_count_for_english_with_a_japanese_name(self):
        text = "Hello 田中, how are you today?"
        anker = {"video": {"hat_ton": True}, "ton": {"sprache": [{"text": text}]}}
        self.assertIn('6 words "Hello 田中, how are you today?"', uebersicht.speech_cell(anker))

    def test_speech_cell_does_not_count_punctuation_or_symbols_as_characters(self):
        text = "你好，世界！🙂 —"
        anker = {"video": {"hat_ton": True}, "ton": {"sprache": [{"text": text}]}}
        self.assertIn("4 characters", uebersicht.speech_cell(anker))

    def test_landscape_videos_among_upright_ones_get_two_rows(self):
        self.assertEqual(uebersicht.inner_grid(4, 16 / 9, 548, 244), (2, 2))
        self.assertEqual(uebersicht.inner_grid(4, 9 / 16, 548, 244), (4, 1))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg")
class Overview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_table_and_picture(self):
        a = make_folder(self.root, "alpha", cuts=[0.5, 1.0], text="buy | now")
        b = make_folder(self.root, "beta", speech=[{"start": 0, "ende": 1, "text": "hello there"}])
        target = self.root / "out" / "uebersicht-x"
        written = uebersicht.write([("alpha.mp4", str(a), None), ("broken.mp4", None, "unreadable"),
                                    ("beta.mp4", str(b), None)], target)
        self.assertEqual([p.name for p in written], ["uebersicht.md", "uebersicht.jpg"])
        text = written[0].read_text(encoding="utf-8")
        rows = [line for line in text.splitlines() if line.startswith(("| 1 ", "| 2 "))]
        self.assertEqual(len(rows), 2)
        for part in ("alpha", "60 (2)", "120", "C minor?", "serious, dark; red", "yes \"buy / now\"", "one take"):
            self.assertIn(part, text)
        self.assertIn('yes 2 words "hello there"', rows[1])
        self.assertIn("broken.mp4 (unreadable)", text)
        self.assertEqual(rows[0].count("|"), 13)
        image = cv2.imread(str(written[1]))
        self.assertLessEqual(image.shape[0] * image.shape[1], uebersicht.MAX_PIXEL)
        self.assertTrue(aufraeumen.ist_ausgabe(target))
        aufraeumen.loesche(target)
        self.assertFalse(target.exists())

    def test_a_users_own_uebersicht_is_not_an_output_folder(self):
        (self.root / "uebersicht.md").write_text("# my notes\n", encoding="utf-8")
        self.assertFalse(aufraeumen.ist_ausgabe(self.root))

    def test_nothing_readable_writes_nothing(self):
        target = self.root / "o"
        self.assertEqual(uebersicht.write([("a.mp4", None, "failed")], target), [])
        self.assertFalse(target.exists())

    def test_batch_writes_the_overview_at_the_end(self):
        videos = self.root / "My Reels"
        videos.mkdir()
        for name in ("one", "two"):
            (videos / (name + ".mp4")).write_bytes(b"x")
        folders = {n: make_folder(self.root, n) for n in ("one", "two")}

        def fake_run(cmd, **kwargs):
            folder = folders[Path(cmd[2]).stem]
            return subprocess.CompletedProcess([], 0, stdout="BERICHT: %s\n" % (folder / "bericht.md"), stderr="")

        out = io.StringIO()
        # the picture needs ffmpeg through the same subprocess module that is replaced here
        with mock.patch.object(batch.subprocess, "run", side_effect=fake_run), \
                mock.patch.object(uebersicht, "picture", return_value=None), contextlib.redirect_stdout(out):
            self.assertEqual(batch.main([str(videos)]), 0)
        self.assertRegex(out.getvalue(), r"OVERVIEW: .*uebersicht-my-reels-[0-9a-f]{6}.uebersicht\.md")
        self.assertIn("read uebersicht.md", out.getvalue())


if __name__ == "__main__":
    unittest.main()
