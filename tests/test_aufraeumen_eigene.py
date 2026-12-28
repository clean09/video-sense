"""clean keeps what a user put into an output folder under names Video Sense also uses."""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import aufraeumen  # noqa: E402

MARKER = "# video-sense batch overview\n"


class OwnFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def folder(self, name, *files, **contents):
        folder = self.root / name
        folder.mkdir()
        for file in files:
            (folder / file).parent.mkdir(parents=True, exist_ok=True)
            (folder / file).write_text(contents.get("text", "x"), encoding="utf-8")
        return folder

    def clean(self, folder, only_pictures=False):
        with contextlib.redirect_stdout(io.StringIO()):
            aufraeumen.loesche(folder, only_pictures)
        return sorted(f.relative_to(folder).as_posix() for f in folder.rglob("*")) if folder.exists() else []

    def test_own_uebersicht_and_pictures_in_zeige_stay(self):
        own = ["uebersicht.md", "uebersicht.jpg", "zeige/mine.jpg", "zeige/zeige_mom.jpg"]
        for only_pictures in (False, True):
            folder = self.folder(str(only_pictures), "anker.json", "zeige/zeige_8.20.jpg",
                                 "zeige/zeige_0.00-4.00.jpg", *own)
            kept = ["anker.json"] if only_pictures else []
            self.assertEqual(self.clean(folder, only_pictures), sorted(kept + own + ["zeige"]))

    def test_zeige_with_only_our_pictures_goes(self):
        folder = self.folder("a", "anker.json", "zeige/zeige_8.20.jpg")
        self.assertEqual(self.clean(folder, True), ["anker.json"])

    def test_our_overview_goes(self):
        folder = self.folder("o", "uebersicht.jpg")
        (folder / "uebersicht.md").write_text(MARKER, encoding="utf-8")
        self.assertEqual(self.clean(folder, True), ["uebersicht.md"])
        (folder / "uebersicht.jpg").write_text("x", encoding="utf-8")
        self.assertEqual(self.clean(folder), [])

    def test_linked_folders_and_their_contents_stay(self):
        target = self.folder("elsewhere", "zeige_8.20.jpg")
        folder = self.folder("out", "anker.json", "bericht.md")
        links = [folder / "zeige", folder / "streifen"]
        for link in links:
            if os.name == "nt":
                made = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
                if made.returncode:
                    self.skipTest("no junction possible")
                self.addCleanup(os.rmdir, link)          # removes the junction only
            else:
                link.symlink_to(target, target_is_directory=True)
        for only_pictures in (True, False):
            self.clean(folder, only_pictures)
            self.assertEqual([f.name for f in target.iterdir()], ["zeige_8.20.jpg"])
            self.assertTrue(all(link.exists() for link in links))


if __name__ == "__main__":
    unittest.main()
