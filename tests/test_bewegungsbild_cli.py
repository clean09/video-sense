"""Check CLI validation using a small, generated video."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "bewegungsbild.py"


class CliTest(unittest.TestCase):
    def test_english_help_and_missing_arguments(self):
        help_result = subprocess.run([sys.executable, str(SCRIPT), "--help"],
                                     capture_output=True, text=True, check=True)
        self.assertIn("motion", help_result.stdout)
        self.assertIn("output directory", help_result.stdout)
        missing = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(missing.returncode, 1)
        self.assertIn("OUTPUT_DIR", missing.stderr)

    def test_invalid_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "tiny.mp4"
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                 "-i", "testsrc2=size=64x48:rate=10", "-t", "1", "-pix_fmt", "yuv420p", str(video)],
                check=True,
            )
            output = str(root / "out")
            cases = [
                ([str(root / "missing.mp4"), output], "video file not found"),
                ([str(video), output, "--ausschnitt", "1,2"], "expected four integers"),
                ([str(video), output, "--von"], "expected one argument"),
                ([str(video), output, "--von", "3", "--bis", "1"], "invalid time range"),
                ([str(video), output, "--ausschnitt", "0,0,9999,9999"], "crop lies outside"),
            ]
            for args, expected in cases:
                with self.subTest(args=args):
                    result = subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertEqual(len((result.stdout + result.stderr).splitlines()), 1)
                    self.assertNotIn("Traceback", result.stdout + result.stderr)
                    self.assertIn(expected, result.stderr)
            self.assertFalse(Path(output).exists())

            valid = subprocess.run([sys.executable, str(SCRIPT), str(video), output], capture_output=True, text=True)
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertTrue((Path(output) / "bewegungsbild.png").is_file())


if __name__ == "__main__":
    unittest.main()
