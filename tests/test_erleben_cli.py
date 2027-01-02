"""Unreadable files and failed downloads end with one clear error line, no traceback.
quelle.json is only used for the video it was made for."""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import erleben  # noqa: E402


class OptionsTest(unittest.TestCase):
    def test_invalid_text_budget_has_a_helpful_error(self):
        error = io.StringIO()
        with contextlib.redirect_stderr(error), self.assertRaises(SystemExit) as ctx:
            erleben.parse_args(["clip.mp4", "--text-budget", "abc"])

        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("0 (no limit) or a positive number of seconds", error.getvalue())
        self.assertNotIn("invalid _budget value", error.getvalue())

    def test_english_aliases_keep_the_same_settings(self):
        german = erleben.parse_args(["clip.mp4", "--nur-anker", "--ohne-sprache", "--ohne-klang",
                                     "--ohne-verborgen", "--ausgabe", "results", "--frage", "Why?"])
        english = erleben.parse_args(["clip.mp4", "--measure-only", "--no-speech", "--no-listening",
                                      "--no-hidden", "--out", "results", "--question", "Why?"])
        self.assertEqual(english, german)
        self.assertEqual(english.ausgabe, "results")
        self.assertEqual(english.frage, "Why?")

    def test_allow_long_aliases(self):
        german = erleben.parse_args(["clip.mp4", "--erlaube-lang"])
        english = erleben.parse_args(["clip.mp4", "--allow-long"])
        self.assertTrue(german.erlaube_lang)
        self.assertEqual(english, german)

    def test_output_file_exits_with_one_clear_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip.mp4"
            clip.touch()
            output = Path(tmp) / "existing.txt"
            output.write_text("keep me", encoding="utf-8")
            argv = ["erleben.py", str(clip), "--out", str(output), "--measure-only"]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.dict(sys.modules, {"kapitel": mock.Mock()}), \
                    mock.patch.object(erleben, "ffmpeg_problem", return_value=None), \
                    mock.patch.object(erleben, "_hat_videospur") as probe:
                with self.assertRaises(SystemExit) as ctx:
                    erleben.main()
            self.assertEqual(ctx.exception.code, "--out must be a folder")
            probe.assert_not_called()
            self.assertEqual(output.read_text(encoding="utf-8"), "keep me")


class FailedDownloadTest(unittest.TestCase):
    def test_failed_download_exits_cleanly_and_removes_empty_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            basis = Path(tmp)
            fehler = subprocess.CalledProcessError(
                3, ["yt-dlp"], output="", stderr="WARNING: something\nERROR: Private video\n")
            with mock.patch.object(erleben.shutil, "which", return_value="yt-dlp"), \
                    mock.patch.object(erleben.subprocess, "run", side_effect=fehler):
                with self.assertRaises(SystemExit) as ctx:
                    erleben.hole_video("http://localhost:1/x.mp4", basis)
            meldung = str(ctx.exception)
            self.assertIn("yt-dlp exit code 3", meldung)
            self.assertIn("ERROR: Private video", meldung)
            self.assertNotIn("\n", meldung)
            self.assertEqual(list(basis.glob("url-*")), [])


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe not installed")
class UnreadableFileTest(unittest.TestCase):
    def test_unreadable_files_exit_with_one_error_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = root / "fake.mp4"
            text.write_text("hello\n", encoding="utf-8")
            leer = root / "leer.mp4"
            leer.touch()
            ton = root / "ton.wav"
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                 "-i", "sine=frequency=440:duration=0.2", str(ton)],
                check=True,
            )
            env = {**os.environ, "VIDEO_SENSE_OUT": str(root / "ausgabe")}
            for datei in (text, leer, ton):
                with self.subTest(datei=datei.name):
                    result = subprocess.run(
                        [sys.executable, str(ROOT / "erleben.py"), str(datei), "--nur-anker"],
                        capture_output=True, text=True, env=env,
                    )
                    self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                    self.assertNotIn("Traceback", result.stdout + result.stderr)
                    self.assertEqual(len(result.stderr.splitlines()), 1, result.stdout + result.stderr)
                    self.assertIn("could not read video file", result.stderr)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe not installed")
class QuelleJsonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name, quelle in (("first.mp4", "testsrc"), ("new.mp4", "testsrc2")):
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                 "-i", f"{quelle}=s=160x120:r=10:d=2", "-pix_fmt", "yuv420p", str(self.root / name)],
                check=True,
            )
        self.shared = self.root / "shared"

    def bericht(self, video, *args):
        env = {**os.environ, "VIDEO_SENSE_OUT": str(self.root / "ausgabe"), "VIDEO_SENSE_NICHT_FRAGEN": "1"}
        result = subprocess.run(
            [sys.executable, str(ROOT / "erleben.py"), str(self.root / video), "--nur-anker", "--ohne-sprache",
             "--ohne-klang", "--ohne-musik", "--ohne-verborgen", *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        ordner = self.shared if "--ausgabe" in args else self.root / "ausgabe" / Path(video).stem
        return (ordner / "bericht.md").read_text(encoding="utf-8")

    def alte_angaben(self, ordner):
        """A quelle.json as older versions wrote it, without the "video" mark."""
        ordner.mkdir(parents=True, exist_ok=True)
        (ordner / "quelle.json").write_text(
            json.dumps({"song": "OLD SONG", "kuenstler": "Other", "ersteller": "Someone"}), encoding="utf-8")

    def test_same_video_keeps_song_and_other_video_gets_nothing(self):
        aus = ["--ausgabe", str(self.shared)]
        self.assertIn("OLD SONG", self.bericht("first.mp4", *aus, "--song", "OLD SONG - Other"))
        self.assertIn("OLD SONG", self.bericht("first.mp4", *aus))
        shutil.copy(self.root / "first.mp4", self.root / "moved.mp4")
        self.assertIn("OLD SONG", self.bericht("moved.mp4", *aus))
        bericht = self.bericht("first.mp4", *aus, "--song", "NEW SONG")
        self.assertIn("NEW SONG", bericht)
        self.assertNotIn("OLD SONG", bericht)
        bericht = self.bericht("new.mp4", *aus)
        self.assertNotIn("NEW SONG", bericht)
        self.assertNotIn("Song", bericht)
        self.assertIn("NEW SONG", self.bericht("first.mp4", *aus))

    def test_old_file_in_a_shared_folder_is_not_used(self):
        self.alte_angaben(self.shared)
        bericht = self.bericht("new.mp4", "--ausgabe", str(self.shared))
        self.assertNotIn("OLD SONG", bericht)
        self.assertNotIn("Someone", bericht)

    def test_old_file_in_the_videos_own_folder_is_kept(self):
        self.bericht("first.mp4")
        self.alte_angaben(self.root / "ausgabe" / "first")
        self.assertIn("OLD SONG", self.bericht("first.mp4"))


if __name__ == "__main__":
    unittest.main()
