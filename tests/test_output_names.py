"""Output names preserve Unicode and keep reports for different sources separate."""
import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import erleben  # noqa: E402


class OutputNamesTest(unittest.TestCase):
    def test_unicode_names(self):
        self.assertEqual(erleben.kurzname("Mein Video äöü"), "mein-video-äöü")
        self.assertEqual(erleben.kurzname("日本語"), "日本語")
        self.assertEqual(erleben.kurzname("u\u0308ni\u0308"), "ünï")
        self.assertEqual(erleben.kurzname("a b"), erleben.kurzname("a-b"))

    def test_collisions_reuse_their_own_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            basis = root / "reports"
            first, second = root / "a" / "clip.mp4", root / "b" / "clip.mp4"
            for video in (first, second):
                video.parent.mkdir()
                video.touch()
            _, a = erleben.hole_video(str(first), basis)
            a.mkdir(parents=True)
            (a / "anker.json").write_text(json.dumps({"video": {"pfad": str(first)}}), encoding="utf-8")
            _, b = erleben.hole_video(str(second), basis)
            self.assertNotEqual(a, b)
            self.assertTrue(b.name.startswith("clip-"))
            b.mkdir()
            (b / "anker.json").write_text(json.dumps({"video": {"pfad": str(second)}}), encoding="utf-8")
            self.assertEqual(erleben.hole_video(str(first), basis)[1], a)
            self.assertEqual(erleben.hole_video(str(second), basis)[1], b)
            self.assertEqual(erleben.hole_video(str(second), basis, ausgabe_fest=True)[1], a)

    def test_unreadable_report_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "clip.mp4"
            video.touch()
            report = root / "reports" / "clip"
            report.mkdir(parents=True)
            (report / "anker.json").write_text("invalid", encoding="utf-8")
            with self.assertRaises(SystemExit):
                erleben.hole_video(str(video), root / "reports")
            self.assertEqual((report / "anker.json").read_text(encoding="utf-8"), "invalid")

    def test_normalized_names_do_not_overwrite_each_other(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root / "a b.mp4", root / "a-b.mp4"
            first.touch()
            second.touch()
            _, report = erleben.hole_video(str(first), root / "reports")
            report.mkdir(parents=True)
            (report / "anker.json").write_text(json.dumps({"video": {"pfad": str(first)}}), encoding="utf-8")
            self.assertNotEqual(erleben.hole_video(str(second), root / "reports")[1], report)

    def test_plot_title_replaces_missing_glyphs(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.font_manager import FontProperties
        from anker import _plot_text

        font = FontProperties(family="DejaVu Sans", weight="bold")
        title = _plot_text("日本語 äöü", font)
        self.assertEqual(title, "??? äöü")
        fig = plt.figure()
        try:
            fig.text(0.1, 0.5, title, fontproperties=font, parse_math=False)
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message=r"Glyph .* missing from font")
                fig.canvas.draw()
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
