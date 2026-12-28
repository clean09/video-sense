"""run.py show --text: the on-screen text of one place, read again from the video (stand-in OCR engine)."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import textbild  # noqa: E402
import zeige  # noqa: E402

FPS, W, H = 25, 320, 192


def engine(image, use_det, use_cls, use_rec):
    """Finds the white bar; its width says which word it stands for."""
    if use_det:
        ys, xs = np.nonzero(image[:, :, 0] > 128)
        if not len(xs):
            return SimpleNamespace(boxes=None)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        return SimpleNamespace(boxes=np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]))
    return SimpleNamespace(txts=["HELLO" if image.shape[1] < 120 else "GOODBYE"], scores=[0.9])


class ShowText(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path(tempfile.mkdtemp())
        video = cls.folder / "bars.mp4"
        out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for n in range(4 * FPS):                        # 2 s narrow bar, 2 s wide bar
            frame = np.zeros((H, W, 3), np.uint8)
            frame[144:164, 40:120 if n < 2 * FPS else 200] = 255
            out.write(frame)
        out.release()
        anker = {"video": {"pfad": str(video), "dauer": 4.0, "breite": W, "hoehe": H, "fps": FPS},
                 "schnitte": [], "szenen": []}
        (cls.folder / "anker.json").write_text(json.dumps(anker), encoding="utf-8")
        (cls.folder / "text.json").write_text(
            json.dumps({"events": [], "coarse": [{"start": 0.0, "end": 1.0, "every": 2.0}]}), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder, ignore_errors=True)

    def run_show(self, *args, ocr=engine):
        out = io.StringIO()
        with mock.patch.object(textbild, "load_engine", return_value=ocr), contextlib.redirect_stdout(out):
            self.assertEqual(zeige.main([str(self.folder), *args]), 0)
        return out.getvalue()

    def test_times(self):
        self.assertEqual(zeige.text_times(3.0, None), [3.0])
        self.assertEqual(zeige.text_times(0.0, 2.0), [0.0, 0.5, 1.0, 1.5])
        long = zeige.text_times(0.0, 600.0)
        self.assertEqual((len(long), long[1]), (60, 10.0))

    def test_range_merges_the_same_text(self):
        out = self.run_show("0-4", "--text")
        lines = [line for line in out.splitlines() if line.startswith("  0:")]
        self.assertEqual(len(lines), 2, out)
        self.assertIn('0:00.0-0:01.5  x 0.25 y 0.80  size 0.104  "HELLO"', lines[0])
        self.assertIn('"GOODBYE"', lines[1])
        self.assertNotIn("read coarsely", out)

    def test_single_time_and_hint_without_text(self):
        self.assertIn('"GOODBYE"', self.run_show("3", "--text"))
        plain = self.run_show("0-1")
        self.assertIn("text here was read coarsely, add --text to read it now", plain)
        self.assertNotIn("Text read now", plain)
        self.assertNotIn("read coarsely", self.run_show("2-4"))

    def test_small_print_is_searched_in_a_large_single_picture(self):
        picture = np.zeros((1080, 1920, 3), np.uint8)       # nothing found in the shrunk picture
        with mock.patch.object(zeige, "pictures", side_effect=lambda p, i, times, w: [picture] * len(times)), \
                mock.patch.object(textbild, "small_print", return_value=[]) as small:
            zeige.read_samples("x.mp4", {"breite": 1920}, [1.0], engine)
            self.assertEqual(small.call_count, 1)
            zeige.read_samples("x.mp4", {"breite": 1920}, [1.0, 1.5], engine)
            self.assertEqual(small.call_count, 1)

    def test_without_rapidocr(self):
        self.assertIn(textbild.INSTALL, self.run_show("1", "--text", ocr=None))


if __name__ == "__main__":
    unittest.main()
