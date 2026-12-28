"""Sparing use of an AI reader's tokens: short console, short report head, one bounded overview picture.
Run: python tests/test_sparsam.py  (the CLI test needs ffmpeg, about 20 s)"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sammelbild  # noqa: E402
from scripts.bilddatei import lese_bild  # noqa: E402

KOPF_ZEICHEN = 6000         # about 1500 tokens


def kopf(bericht):
    """The report from the top to the end of 'At a glance'."""
    start = bericht.index("## At a glance")
    return bericht[:bericht.index("\n## ", start + 5)]


class WahlTest(unittest.TestCase):
    def test_marked_moments_come_first_and_the_number_is_bounded(self):
        szenen = [(i + 1, i * 2.0, 2.0) for i in range(60)]
        zeiten = sammelbild.waehle_zeiten(120.0, [(7.0, "PEAK"), (7.1, "CALM")], [50.0, 50.2], szenen, 16)
        self.assertLessEqual(len(zeiten), 16)
        self.assertEqual([t for t, _ in zeiten], sorted(t for t, _ in zeiten))
        self.assertIn((7.0, ["PEAK", "CALM"]), zeiten)
        self.assertEqual(sum("text" in tags for _, tags in zeiten), 1)
        self.assertTrue(any("scene 60" in tags for _, tags in zeiten))

    def test_one_long_scene_is_filled_with_even_frames(self):
        self.assertGreaterEqual(len(sammelbild.waehle_zeiten(30.0, [], [], [(1, 0.0, 30.0)], 15)), 12)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe not installed")
class LaufTest(unittest.TestCase):
    def test_console_head_and_overview_picture(self):
        for groesse in ("1280x720", "360x640"):
            with self.subTest(groesse=groesse), tempfile.TemporaryDirectory() as t:
                t = Path(t).resolve()
                video, ordner = t / "clip.mp4", t / "out"
                teile = []
                for i in range(12):
                    teile += ["-f", "lavfi", "-i", f"{('testsrc', 'testsrc2')[i % 2]}=size={groesse}:rate=10:duration=2"]
                subprocess.run(["ffmpeg", "-v", "error", "-y", *teile, "-f", "lavfi", "-i", "sine=duration=24",
                                "-filter_complex", "".join(f"[{i}:v]" for i in range(12)) + "concat=n=12[v]",
                                "-map", "[v]", "-map", "12:a", "-pix_fmt", "yuv420p", "-shortest", str(video)],
                               check=True)
                env = dict(os.environ, PYTHONIOENCODING="utf-8", VIDEO_SENSE_NICHT_FRAGEN="1")
                befehl = [sys.executable, str(ROOT / "erleben.py"), str(video), "--out", str(ordner),
                          "--measure-only", "--no-speech", "--no-listening", "--no-hidden", "--no-text"]
                p = subprocess.run(befehl, capture_output=True, text=True, encoding="utf-8", env=env)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                zeilen = p.stdout.splitlines()
                self.assertLessEqual(len(zeilen), 10, p.stdout)
                self.assertTrue(any(z.startswith("BERICHT: ") for z in zeilen), p.stdout)
                self.assertNotIn("Motion timing", p.stdout)

                laut = subprocess.run([*befehl, "--verbose", "--fresh"], capture_output=True, text=True,
                                      encoding="utf-8", env=env)
                self.assertIn("Motion timing", laut.stdout)

                text = (ordner / "bericht.md").read_text(encoding="utf-8")
                k = kopf(text)
                self.assertLess(len(k), KOPF_ZEICHEN)
                self.assertIn("\n1. `sammelbild.jpg`", k)
                bilder = set(re.findall(r"`([^`]+\.(?:png|jpg))`", k))
                self.assertTrue(1 <= len(bilder) <= 3, bilder)
                self.assertLess(text.index("## Motion timing"), text.index("## Szenen"))

                bild = lese_bild(ordner / "sammelbild.jpg")
                self.assertIsNotNone(bild)
                hoehe, breite = bild.shape[:2]
                self.assertLessEqual(max(hoehe, breite), sammelbild.MAX_KANTE)
                self.assertLessEqual(hoehe * breite, sammelbild.MAX_PIXEL)
                self.assertGreater(hoehe * breite, sammelbild.MAX_PIXEL // 3)


if __name__ == "__main__":
    unittest.main()
