"""Files of the user survive --fresh and aufraeumen.py, a damaged uebersicht.npz is measured again and an
incomplete sound model is never downloaded. Run: python tests/test_fremde_dateien.py"""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import aufraeumen  # noqa: E402
import erleben  # noqa: E402
import gesamtbild  # noqa: E402
import klang  # noqa: E402
import stuecke  # noqa: E402
import tonanalyse  # noqa: E402

OWN = ["000_" + "a" * 20 + ".json", "ton_" + "b" * 24 + ".json", "spalten_001.npy", "uebersicht.npz", "tmpab12.tmp"]
FOREIGN = ["notes.txt", "001.json", "take.npy", "sub/clip.mp4"]


def fill(folder, names):
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("x", encoding="utf-8")


def files(folder):
    return sorted(f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.is_file())


def fresh(out):
    args = erleben.parse_args(["v.mp4", "--fresh"])
    with patch("anker.analysiere", side_effect=SystemExit("stop")), contextlib.suppress(SystemExit):
        erleben._messen(args, "v.mp4", out, 0.0)


def clean(out):
    (out / "anker.json").write_text("{}", encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        aufraeumen.loesche(out)


def link(target, name):
    """A junction on Windows, else a symbolic link."""
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(name), str(target)], check=True, capture_output=True)
    else:
        os.symlink(target, name, target_is_directory=True)


class Stored(unittest.TestCase):
    def test_only_own_files_go(self):
        for action in (fresh, clean):
            with self.subTest(action.__name__), tempfile.TemporaryDirectory() as t:
                folder = Path(t) / "stuecke"
                fill(folder, OWN + FOREIGN)
                action(Path(t))
                self.assertEqual(files(folder), sorted(FOREIGN))

    def test_empty_folder_goes(self):
        for action in (fresh, clean):
            with self.subTest(action.__name__), tempfile.TemporaryDirectory() as t:
                fill(Path(t) / "stuecke", OWN)
                action(Path(t))
                self.assertFalse((Path(t) / "stuecke").exists())

    def test_link_is_never_entered(self):
        for action in (fresh, clean):
            with self.subTest(action.__name__), tempfile.TemporaryDirectory() as t:
                target, out = Path(t) / "mine", Path(t) / "out"
                fill(target, OWN)
                out.mkdir()
                link(target, out / "stuecke")
                try:
                    self.assertTrue(stuecke.ist_link(out / "stuecke"))
                    action(out)
                    self.assertEqual(files(target), sorted(OWN))
                finally:            # remove the link itself before the temporary folder goes
                    (os.rmdir if os.name == "nt" else os.remove)(out / "stuecke")


class Overview(unittest.TestCase):
    def test_damaged_file_is_dropped_and_written_in_one_step(self):
        with tempfile.TemporaryDirectory() as t:
            video = Path(t) / "v.bin"
            video.write_bytes(b"video")
            gesamtbild.speichere_uebersicht(video, t, 25.0, np.zeros((5, 4, 3), np.uint8),
                                            {0: np.zeros((4, 240, 3), np.uint8)})
            data = Path(t) / "stuecke" / "uebersicht.npz"
            whole = data.read_bytes()
            self.assertEqual([f.name for f in data.parent.iterdir()], ["uebersicht.npz"])
            for broken in (whole[:len(whole) // 2], whole[:100], b"", b"garbage"):
                data.parent.mkdir(exist_ok=True)
                data.write_bytes(broken)
                self.assertIsNone(gesamtbild._lade_uebersicht(video, t, 80, 240), len(broken))
                self.assertFalse(data.exists())


class Model(unittest.TestCase):
    def test_incomplete_model(self):
        with tempfile.TemporaryDirectory() as t, patch.object(klang, "HF_CACHE", t):
            self.assertFalse(tonanalyse.klassen_modell_da())
            self.assertFalse(tonanalyse.klassen_modell_unvollstaendig())
            snapshot = Path(t) / ("models--" + klang.MODELL.replace("/", "--")) / "snapshots" / "abc"
            fill(snapshot, ["config.json", "preprocessor_config.json", "tokenizer.json"])     # no weights
            self.assertFalse(tonanalyse.klassen_modell_da())
            self.assertTrue(tonanalyse.klassen_modell_unvollstaendig())
            self.assertIsNone(tonanalyse.geraeusch_fenster("no.wav"))
            fill(snapshot, ["model.safetensors"])
            self.assertTrue(tonanalyse.klassen_modell_da())

    def test_local_only_never_downloads(self):
        calls = []

        def load(*_, **kw):
            calls.append((kw.get("local_files_only", False), os.environ.get("DISABLE_SAFETENSORS_CONVERSION")))
            raise OSError("file missing")

        part = types.SimpleNamespace(from_pretrained=load)
        fake = {"torch": types.SimpleNamespace(set_num_threads=lambda n: None),
                "transformers": types.SimpleNamespace(ClapModel=part, ClapProcessor=part)}
        with tempfile.TemporaryDirectory() as t, patch.object(klang, "HF_CACHE", t), \
                patch.dict(sys.modules, fake), patch.dict(klang._MODELL, clear=True), patch.dict(os.environ), \
                contextlib.redirect_stderr(io.StringIO()):
            os.environ.pop("DISABLE_SAFETENSORS_CONVERSION", None)
            self.assertIsNone(klang._lade_modell(nur_lokal=True))
            self.assertEqual(calls, [(True, "1")])
            self.assertNotIn("DISABLE_SAFETENSORS_CONVERSION", os.environ)
            self.assertNotIn("fehler", klang._MODELL)        # a later call may still download


if __name__ == "__main__":
    unittest.main()
