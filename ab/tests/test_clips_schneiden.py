"""Tests for ab/clips_schneiden.py: broken files and interrupted runs. Needs ffmpeg.

Usage: python ab/tests/test_clips_schneiden.py
"""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import clips_schneiden

PICTURE = ["-f", "lavfi", "-i", "testsrc=s=160x120:r=10:d=8", "-pix_fmt", "yuv420p"]
SOUND_ONLY = ["-f", "lavfi", "-i", "sine=d=8", "-c:a", "aac"]


def make(path, args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, str(path)], check=True)


def run(folder, out):
    """Runs main() on a folder, with all output below out. Returns what it printed."""
    text = io.StringIO()
    with mock.patch.object(clips_schneiden, "CLIPS", out / "clips"), \
            mock.patch.object(clips_schneiden, "JSON_DATEI", out / "clips.json"), \
            mock.patch.object(sys, "argv", ["clips_schneiden.py", str(folder)]), \
            contextlib.redirect_stdout(text):
        clips_schneiden.main()
    return text.getvalue()


def check_output(out, sources):
    """clips.json lists clips of exactly these sources, and exactly the files on disk."""
    clips = json.loads((out / "clips.json").read_text(encoding="utf-8"))
    assert {c["quelle"] for c in clips} == sources, clips
    assert {p.name for p in (out / "clips").iterdir()} == {f"{c['id']}.mp4" for c in clips}
    assert {p.name for p in out.iterdir()} == {"clips", "clips.json"}
    return clips


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    videos = tmp / "videos"
    videos.mkdir()
    make(videos / "a.mp4", PICTURE)
    make(videos / "b.mp4", SOUND_ONLY)
    make(videos / "c.mp4", PICTURE)
    cut = clips_schneiden.clip_schneiden

    out = tmp / "skipped"
    out.mkdir()
    printed = run(videos, out)
    assert printed.count("Uebersprungen") == 1 and "Uebersprungen b.mp4" in printed, printed
    clips = check_output(out, {"a.mp4", "c.mp4"})
    assert clips == sorted(clips, key=lambda c: c["id"])
    print("A file without a picture is skipped, the others are cut and listed.")

    before = (out / "clips.json").read_bytes()
    assert "Fertig: 0 neue Clips" in run(videos, out)
    assert (out / "clips.json").read_bytes() == before
    print("A second run changes nothing.")

    def stop_at_c(video, *args):
        if video.name == "c.mp4":
            raise KeyboardInterrupt
        cut(video, *args)

    out = tmp / "stopped"
    out.mkdir()
    with mock.patch.object(clips_schneiden, "clip_schneiden", stop_at_c):
        try:
            run(videos, out)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("Ctrl+C must stop the run")
    check_output(out, {"a.mp4"})
    print("Ctrl+C keeps the finished clips in clips.json.")

    def half_written(cmd, **kwargs):
        Path(cmd[-1]).write_bytes(b"half")
        raise subprocess.CalledProcessError(1, cmd)

    target = tmp / "clip.mp4"
    with mock.patch.object(clips_schneiden.subprocess, "run", half_written):
        try:
            cut(videos / "a.mp4", 0.0, 3.0, target)
        except subprocess.CalledProcessError:
            pass
        else:
            raise AssertionError("a failed cut must be reported")
    assert {p.name for p in tmp.iterdir()} == {"videos", "skipped", "stopped"}
    print("A half-written clip is removed.")

print("All checks passed.")
