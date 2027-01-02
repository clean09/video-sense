"""batch command: runs erleben.py for each video in a folder, one after another."""
import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import batch  # noqa: E402
import run as run_cli  # noqa: E402


def fake_result(code, stdout="", stderr=""):
    return subprocess.CompletedProcess([], code, stdout=stdout, stderr=stderr)


class BatchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "videos"
        self.folder.mkdir()
        for name in ("b.mp4", "a.MOV", "c.mkv"):
            (self.folder / name).write_bytes(b"x")
        (self.folder / "notes.txt").write_text("not a video", encoding="utf-8")
        (self.folder / "sub").mkdir()
        (self.folder / "sub" / "nested.mp4").write_bytes(b"x")

    def run_batch(self, *args, results=None):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            video = Path(cmd[2]).name
            if results and video in results:
                return results[video]
            return fake_result(0, stdout=f"BERICHT: {self.root / 'out' / Path(video).stem / 'bericht.md'}\n")

        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(batch.subprocess, "run", side_effect=fake_run), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = batch.main([str(self.folder), *args])
        return code, out.getvalue(), err.getvalue(), calls

    def test_folder_must_precede_options(self):
        for args in (["--measure-only", str(self.folder)], ["--measure-only"], ["--lang", "en", str(self.folder)]):
            with self.subTest(args=args), mock.patch.object(batch.subprocess, "run") as run:
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(batch.main(args), 1)
                self.assertIn("batch <folder> [options]", err.getvalue())
                run.assert_not_called()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(batch.main(["--help"]), 0)
        self.assertIn("batch <folder>", out.getvalue())

        code, _, _, calls = self.run_batch("--measure-only")
        self.assertEqual(code, 0)
        self.assertEqual([call[-1] for call in calls], ["--measure-only"] * 3)

    def test_runs_each_video_in_order_and_skips_non_videos(self):
        code, out, err, calls = self.run_batch("--nur-anker")
        self.assertEqual(code, 0)
        self.assertEqual([Path(c[2]).name for c in calls], ["a.MOV", "b.mp4", "c.mkv"])
        for call in calls:
            self.assertEqual(call[-1], "--nur-anker")
            self.assertEqual(Path(call[1]).name, "erleben.py")
        for name in ("a.MOV", "b.mp4", "c.mkv"):
            self.assertIn(name, out)
        self.assertNotIn("notes.txt", out)
        self.assertNotIn("nested.mp4", out)
        self.assertIn("out", out)

    def test_broken_video_does_not_stop_others_and_sets_exit_code(self):
        results = {"b.mp4": fake_result(1, stderr="Fehler: Video konnte nicht gelesen werden\n")}
        code, out, err, calls = self.run_batch(results=results)
        self.assertEqual(code, 1)
        self.assertEqual(len(calls), 3)
        self.assertIn("FEHLER b.mp4", out)
        self.assertIn("Video konnte nicht gelesen werden", out)
        self.assertIn("OK   a.MOV", out)
        self.assertIn("OK   c.mkv", out)

    def test_out_option_is_refused(self):
        for option in (["--out", "x"], ["--ausgabe", "x"], ["--out=x"]):
            with self.subTest(option=option):
                code, out, err, calls = self.run_batch(*option)
                self.assertEqual(code, 1)
                self.assertEqual(calls, [])
                self.assertIn("--out", err)

    def test_missing_or_empty_folder_gives_clear_message(self):
        empty = self.root / "empty"
        empty.mkdir()
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(batch.main([str(empty)]), 1)
            self.assertEqual(batch.main([str(self.root / "missing")]), 1)
        self.assertIn("Keine Videodateien", err.getvalue())
        self.assertIn("Ordner nicht gefunden", err.getvalue())

    def test_an_unknown_option_stops_before_any_video_and_keeps_the_old_overview(self):
        """#166: a mistyped option failed for every video and removed an earlier run's overview."""
        earlier = self.root / "out" / "uebersicht-videos-abc123"
        earlier.mkdir(parents=True)
        (earlier / "uebersicht.md").write_text("earlier run", encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(batch.subprocess, "run") as run, \
                mock.patch.object(batch, "overview") as write_overview, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = batch.main([str(self.folder), "--no-txt"])
        self.assertEqual(code, 1)
        run.assert_not_called()
        write_overview.assert_not_called()
        self.assertIn("--no-txt", err.getvalue())
        self.assertNotIn("FEHLER", out.getvalue())
        self.assertEqual((earlier / "uebersicht.md").read_text(encoding="utf-8"), "earlier run")

    def test_a_readable_option_still_runs_every_video(self):
        code, _, _, calls = self.run_batch("--nur-anker", "--ohne-text")
        self.assertEqual(code, 0)
        self.assertEqual([Path(c[2]).name for c in calls], ["a.MOV", "b.mp4", "c.mkv"])
        self.assertEqual(calls[0][-2:], ["--nur-anker", "--ohne-text"])

    def test_run_py_resolves_batch(self):
        script, rest = run_cli.resolve(["batch", "folder", "--nur-anker"])
        self.assertEqual(script, ROOT / "scripts" / "batch.py")
        self.assertEqual(rest, ["folder", "--nur-anker"])

    def test_skips_hidden_files(self):
        (self.folder / "._holiday.mp4").write_bytes(b"x")
        (self.folder / ".hidden.mkv").write_bytes(b"x")
        code, out, err, calls = self.run_batch("--nur-anker")
        self.assertEqual(code, 0)
        self.assertEqual([Path(c[2]).name for c in calls], ["a.MOV", "b.mp4", "c.mkv"])
        self.assertNotIn("._holiday.mp4", out)
        self.assertNotIn(".hidden.mkv", out)


if __name__ == "__main__":
    unittest.main()
