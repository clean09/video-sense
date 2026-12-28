"""Report and command line stay consistent: camera words, console output of "hidden", venv in a git worktree,
spread of the full hidden-shape checks, and the extra pass for small print."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import erleben
import run
import textbild


def test_camera_same_source():
    """A camera that pans through a whole video whose length does not round down is not 'still' in the table."""
    import cv2
    from anker import analysiere
    with tempfile.TemporaryDirectory() as tmp:
        video = os.path.join(tmp, "pan.avi")
        rng = np.random.default_rng(1)
        world = cv2.GaussianBlur(rng.integers(0, 255, (240, 900), np.uint8), (0, 0), 2)
        out = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 36, (320, 240))
        for i in range(95):                                       # 95 / 36 = 2.63888..., rounded up to 2.639
            out.write(cv2.cvtColor(world[:, i * 5:i * 5 + 320], cv2.COLOR_GRAY2BGR))
        out.release()
        anker = analysiere(video, os.path.join(tmp, "out"), sprache=False, klang=False, musik=False)
        arts = {k["art"] for k in anker["bewegung"]["kamera"]}
        table = [p["kamera"] for p in anker["pro_szene"]]
        assert arts == {"schwenk"} and table == ["schwenk"], (arts, table)
        bericht = erleben.schreibe_bericht(video, Path(tmp) / "out", anker, None, None).read_text(encoding="utf-8")
        assert "- Camera: moving/panning 100 %" in bericht
        row = next(z for z in bericht.splitlines() if z.startswith("| 1 |"))
        assert "| moving/panning |" in row, row


def test_no_raw_maps_on_console():
    a = np.arange(10000, dtype=np.float32).reshape(100, 100)
    w = {"bilder": 3, "kontrast": {"rate": 1.0}, "roh_a": {"rate": a, "takt": a}, "roh_b": {"rate": a}}
    out = run.without_raw_maps((str(w) + "\n").encode("utf-8"))
    assert out.strip() == b"{'bilder': 3, 'kontrast': {'rate': 1.0}}", out


def test_venv_of_main_checkout():
    exe = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    with tempfile.TemporaryDirectory() as tmp:
        main = Path(tmp).resolve() / "main"
        tree = Path(tmp).resolve() / "tree"
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.check_call(git + ["init", "-q", str(main)])
        subprocess.check_call(git + ["-C", str(main), "commit", "-q", "--allow-empty", "-m", "x"])
        subprocess.check_call(git + ["-C", str(main), "worktree", "add", "-q", str(tree)])
        (main / ".venv" / exe).parent.mkdir(parents=True)
        (main / ".venv" / exe).write_bytes(b"")
        before, env = (run.ROOT, run.Path.home), os.environ.pop("VIDEO_SENSE_VENV", None)
        try:
            run.ROOT = tree
            run.Path.home = staticmethod(lambda: Path(tmp) / "home")
            assert run.main_checkout() == main
            assert Path(run.find_python()) == main / ".venv" / exe
            run.ROOT = main
            assert run.main_checkout() is None
            # An ordinary folder inside another project's repository is not a worktree of that project.
            run.ROOT = main / "tools" / "video-sense"
            run.ROOT.mkdir(parents=True)
            assert run.main_checkout() is None
            run.ROOT = Path(tmp) / "home"
            try:
                run.find_python()
                raise AssertionError("no error without a venv")
            except SystemExit as e:
                assert "VIDEO_SENSE_VENV" in str(e)
        finally:
            run.ROOT, run.Path.home = before
            if env is not None:
                os.environ["VIDEO_SENSE_VENV"] = env


def test_full_checks_spread_over_video():
    assert erleben.verteilt(list(range(8)), 3) == [0, 4, 7]
    assert erleben.verteilt([1, 2], 3) == [1, 2]
    assert erleben.verteilt([1, 2], 0) == []


class FakeEngine:
    """Detects one box per entry of boxes(frame) and reads 'small line' everywhere."""

    def __init__(self, boxes):
        self.boxes = boxes

    def __call__(self, image, use_det, use_cls, use_rec):
        class Result:
            pass
        r = Result()
        if use_det:
            r.boxes = [np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
                       for x, y, w, h in self.boxes(image)] or None
        else:
            r.txts, r.scores = ["small line"], [0.99]
        return r


def test_small_print_from_tiles():
    assert textbild.tile_starts(720) == [0]
    assert textbild.tile_starts(1720) == [0, 760]
    frame = np.random.default_rng(2).integers(0, 255, (720, 1720, 3), np.uint8)
    # One 16 px line (too low for the shrunk picture's limit) per tile, at x=100 of the tile.
    added = textbild.small_print(FakeEngine(lambda tile: [(100, 400, 200, 16)]), frame, {}, [])
    assert [round(d["box"][0] * 1720) for d in added] == [100, 860], added
    assert [round(d["box"][1] * 720) for d in added] == [400, 400]
    # A line the full frame already gave is not added again.
    again = textbild.small_print(FakeEngine(lambda tile: [(100, 400, 200, 16)]), frame, {}, added[:1])
    assert [round(d["box"][0] * 1720) for d in again] == [860], again


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
