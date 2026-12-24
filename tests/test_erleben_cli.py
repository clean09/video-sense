"""Unreadable files and failed downloads end with one clear error line, no traceback."""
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


if __name__ == "__main__":
    unittest.main()
