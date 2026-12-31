"""Tests for CLI switch parsing and usage help in anker.py."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import anker  # noqa: E402


class AnkerCliTest(unittest.TestCase):
    def _run_main(self, argv):
        stdout = StringIO()
        stderr = StringIO()
        fake_result = {"_laufzeit_s": 0.1, "szenen": [], "schnitte": []}
        with mock.patch.object(anker, "ffmpeg_problem", return_value=None), \
                mock.patch.object(anker, "analysiere", return_value=fake_result) as mock_analysiere, \
                redirect_stdout(stdout), redirect_stderr(stderr):
            code = anker.main(argv)
        return code, stdout.getvalue(), stderr.getvalue(), mock_analysiere

    def test_english_switches_match_german_switches(self):
        code_de, _, _, mock_de = self._run_main([
            "anker.py", "clip.mp4", "out",
            "--ohne-sprache", "--ohne-klang", "--ohne-musik", "--erlaube-lang",
        ])
        code_en, _, _, mock_en = self._run_main([
            "anker.py", "clip.mp4", "out",
            "--no-speech", "--no-listening", "--no-music", "--allow-long",
        ])
        self.assertEqual(code_de, 0)
        self.assertEqual(code_en, 0)
        self.assertEqual(mock_en.call_args, mock_de.call_args)
        mock_en.assert_called_once_with(
            "clip.mp4",
            "out",
            sprache=False,
            klang=False,
            musik=False,
            erlaube_lang=True,
        )

    def test_individual_english_switches_toggle_only_their_flag(self):
        cases = [
            ("--no-speech", {"sprache": False, "klang": True, "musik": True, "erlaube_lang": False}),
            ("--no-listening", {"sprache": True, "klang": False, "musik": True, "erlaube_lang": False}),
            ("--no-music", {"sprache": True, "klang": True, "musik": False, "erlaube_lang": False}),
            ("--allow-long", {"sprache": True, "klang": True, "musik": True, "erlaube_lang": True}),
        ]
        for flag, expected in cases:
            with self.subTest(flag=flag):
                code, _, err, mock_analysiere = self._run_main(["anker.py", "clip.mp4", "out", flag])
                self.assertEqual(code, 0, err)
                mock_analysiere.assert_called_once_with("clip.mp4", "out", **expected)

    def test_default_switches_keep_all_analyses_enabled(self):
        code, _, err, mock_analysiere = self._run_main(["anker.py", "clip.mp4", "out"])
        self.assertEqual(code, 0, err)
        mock_analysiere.assert_called_once_with(
            "clip.mp4",
            "out",
            sprache=True,
            klang=True,
            musik=True,
            erlaube_lang=False,
        )

    def test_unknown_switches_print_message_and_return_2(self):
        for flag in ("--unknown", "--no-audio", "-x"):
            with self.subTest(flag=flag):
                code, _, err, mock_analysiere = self._run_main(["anker.py", "clip.mp4", "out", flag])
                self.assertEqual(code, 2)
                self.assertIn(flag, err)
                self.assertIn("--no-speech", err)
                mock_analysiere.assert_not_called()

    def test_wrong_arg_count_prints_english_switches_in_help(self):
        code, _, err, mock_analysiere = self._run_main(["anker.py", "clip.mp4"])
        self.assertEqual(code, 2)
        for option in ("--no-speech", "--no-listening", "--no-music", "--allow-long"):
            self.assertIn(option, err)
        mock_analysiere.assert_not_called()


if __name__ == "__main__":
    unittest.main()
