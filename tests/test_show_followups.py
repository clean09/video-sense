"""Small points of `show` and the batch overview: absolute command, single picture, stale and equally named
overviews, short English reasons, and presentation code that does not invalidate stored measurements."""
import contextlib
import io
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
sys.path.insert(0, str(ROOT / "tests"))

import batch  # noqa: E402
import erleben  # noqa: E402
import uebersicht  # noqa: E402
import zeige  # noqa: E402
from test_uebersicht import make_folder  # noqa: E402

FFMPEG = shutil.which("ffmpeg") and shutil.which("ffprobe")


class CodeVersion(unittest.TestCase):
    def test_presentation_scripts_do_not_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "scripts" / "bilddatei.py").write_text("a = 1\n", encoding="utf-8")
            with mock.patch.object(erleben, "PROJEKT", root):
                before = erleben.code_version()
                for name in ("zeige.py", "uebersicht.py"):
                    (root / "scripts" / name).write_text("b = 2\n", encoding="utf-8")
                self.assertEqual(erleben.code_version(), before)
                (root / "scripts" / "bilddatei.py").write_text("a = 3\n", encoding="utf-8")
                self.assertNotEqual(erleben.code_version(), before)


class Reasons(unittest.TestCase):
    def test_short_english_without_paths(self):
        for error, short in (
                (r"Fehler: Video konnte nicht gelesen werden (could not read video file): C:\My Videos\a (1).mp4",
                 "could not read video file"),
                ("Datei nicht gefunden: /home/u/a.mp4", "file not found"),
                (r"RuntimeError: Video enthaelt keine lesbaren Bilder: D:\x\a.mp4", "no readable frames"),
                (r"PermissionError: [Errno 13] Permission denied: 'C:\x\a.mp4'",
                 "PermissionError: [Errno 13] Permission denied"),
                ("measurement not readable: [Errno 2] No such file: '/tmp/out/anker.json'",
                 "measurement not readable: [Errno 2] No such file"),
                ("exit code 1", "exit code 1")):
            self.assertEqual(uebersicht.short_reason(error), short, error)


@unittest.skipUnless(FFMPEG, "needs ffmpeg")
class Overview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_show_command_works_from_anywhere(self):
        folder = make_folder(self.root, "alpha")
        text = uebersicht.write([("alpha.mp4", str(folder), None)], self.root / "out" / "u")[0].read_text(
            encoding="utf-8")
        base = (self.root / "out").as_posix()
        command = 'python "%s" show "%s/<folder>" <time|from-to>' % ((ROOT / "scripts" / "run.py").as_posix(), base)
        self.assertIn(command, text)
        self.assertIn("`%s/<folder>/bericht.md`" % base, text)
        self.assertNotIn("../", text)

    def test_total_failure_removes_the_earlier_overview_only(self):
        folder = make_folder(self.root, "alpha")
        target = self.root / "out" / "u"
        uebersicht.write([("alpha.mp4", str(folder), None)], target)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(uebersicht.write([("alpha.mp4", None, "failed")], target), [])
        self.assertFalse(target.exists())
        target.mkdir()
        (target / "uebersicht.md").write_text("# my notes\n", encoding="utf-8")
        uebersicht.write([("alpha.mp4", None, "failed")], target)
        self.assertTrue((target / "uebersicht.md").is_file())

    def run_batch(self, source, returncode):
        folder = self.root / "out" / "one"
        if not folder.is_dir():
            make_folder(self.root, "one")

        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess([], returncode, stdout="BERICHT: %s\n" % (folder / "bericht.md"),
                                               stderr="boom" if returncode else "")

        out = io.StringIO()
        with mock.patch.object(batch.subprocess, "run", side_effect=fake_run), \
                mock.patch.object(uebersicht, "picture", return_value=None), \
                mock.patch.dict("os.environ", {"VIDEO_SENSE_OUT": str(self.root / "out")}), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            batch.main([str(source)])
        return sorted((self.root / "out").glob("uebersicht-*"))

    def test_equally_named_folders_and_failed_rerun(self):
        sources = [self.root / part / "clips" for part in ("a", "b")]
        for source in sources:
            source.mkdir(parents=True)
            (source / "one.mp4").write_bytes(b"x")
        self.run_batch(sources[0], 0)
        both = self.run_batch(sources[1], 0)
        self.assertEqual(len(both), 2)
        self.assertEqual(self.run_batch(sources[0], 0), both)        # the same folder gets the same name again
        self.assertEqual(len(self.run_batch(sources[0], 1)), 1)


@unittest.skipUnless(FFMPEG, "needs ffmpeg")
class SinglePicture(unittest.TestCase):
    def test_range_with_one_picture_is_not_a_sheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = make_folder(Path(tmp), "alpha")            # 108x192, 2 s
            for span, count in (("0.5-1.5", 1), ("0.5-0.54", None)):
                text = zeige.show(folder, span, count=count)
                self.assertIn(", 1 picture (at ", text)
                self.assertNotIn("1 pictures", text)
                self.assertIn("(108x192)", text)

    def test_fewer_frames_than_wanted_leave_no_empty_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = make_folder(Path(tmp), "alpha")
            two = [(0.5, False), (1.0, False)]
            with mock.patch.object(zeige, "choose_times", return_value=two), \
                    mock.patch.object(zeige, "draw_sheet", wraps=zeige.draw_sheet) as sheet:
                text = zeige.show(folder, "0.5-1.5", count=8)    # fewer pictures than asked for
            self.assertIn(", 2 pictures", text)
            self.assertEqual(sheet.call_args[0][2], 2)           # two columns, not those of eight pictures


if __name__ == "__main__":
    unittest.main()
