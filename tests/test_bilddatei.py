"""Unicode paths work for the image files used in reports and motion maps."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import anker  # noqa: E402
import bewegungsbild  # noqa: E402
from scripts.bilddatei import lese_bild, schreibe_bild  # noqa: E402


class BilddateiTest(unittest.TestCase):
    def test_unicode_jpg_and_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "äöü-日本語"
            folder.mkdir()
            bild = np.full((24, 32, 3), (15, 90, 180), dtype=np.uint8)
            with patch.object(cv2, "imwrite", side_effect=AssertionError("native path write")), \
                    patch.object(cv2, "imread", side_effect=AssertionError("native path read")):
                anker.speichere_jpg(folder / "szene.jpg", bild)
                schreibe_bild(folder / "karte.png", bild)
                self.assertTrue((folder / "szene.jpg").is_file())
                self.assertTrue((folder / "karte.png").is_file())
                self.assertEqual(lese_bild(folder / "szene.jpg").shape, bild.shape)
                np.testing.assert_array_equal(lese_bild(folder / "karte.png"), bild)
                self.assertEqual(lese_bild(folder / "karte.png", cv2.IMREAD_GRAYSCALE).shape, bild.shape[:2])
                self.assertIsNone(lese_bild(folder / "missing.png"))

    def test_failed_encoding_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            ziel = Path(tmp) / "ä.png"
            with patch.object(cv2, "imencode", return_value=(False, None)):
                with self.assertRaises(OSError):
                    schreibe_bild(ziel, np.zeros((4, 4), dtype=np.uint8))
            self.assertFalse(ziel.exists())

    def test_motion_maps_in_unicode_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "clip.mp4"
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                 "testsrc2=size=96x64:rate=12", "-t", "1", "-pix_fmt", "yuv420p", str(video)],
                check=True,
            )
            folder = root / "日本語" / "bewegungsbilder"
            with patch.object(cv2, "imwrite", side_effect=AssertionError("native path write")), \
                    patch.object(cv2, "imread", side_effect=AssertionError("native path read")):
                bewegungsbild.bewegungsbild(str(video), str(folder), fenster=0)
                bewegungsbild.wechselbild(str(video), str(folder))
                for name in ("bewegungsbild.png", "bewegung_x.png", "wechselrate.png"):
                    self.assertIsNotNone(lese_bild(folder / name), name)


if __name__ == "__main__":
    unittest.main()
