#!/usr/bin/env python3
"""video-sense setup: create a virtual environment and install requirements.txt.

Run with any system Python 3.9+ (Windows, macOS, Linux):

    python scripts/setup.py            (Windows: py scripts/setup.py)

The venv goes to <repo>/.venv. If the repo folder is read-only (e.g. a plugin cache),
it goes to ~/.video-sense/venv instead. scripts/run.py finds either one.
Then it checks ffmpeg, yt-dlp and Ollama and prints hints. Missing optional tools are not errors.
"""
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME_VENV = Path.home() / ".video-sense" / "venv"


def ffmpeg_problem():
    """Return an actionable message if either required media tool is not on PATH."""
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if not missing:
        return None
    return ("Nicht im PATH / not on PATH: %s.\n"
            "Windows: winget install Gyan.FFmpeg   macOS: brew install ffmpeg   Linux: sudo apt install ffmpeg"
            % ", ".join(missing))


def venv_python(venv):
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def writable(path):
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_test"
        probe.write_text("x")
        probe.unlink()
        return True
    except OSError:
        return False


def main():
    if sys.version_info < (3, 9):
        sys.exit("Python 3.9 or newer is required (found %s)." % sys.version.split()[0])
    venv = ROOT / ".venv"
    if os.environ.get("VIDEO_SENSE_VENV"):
        venv = Path(os.environ["VIDEO_SENSE_VENV"])
    elif not writable(ROOT):
        venv = HOME_VENV
    py = venv_python(venv)
    if not py.exists():
        print("Creating virtual environment in %s ..." % venv)
        venv.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    print("Installing requirements (first time takes a few minutes) ...")
    subprocess.run([str(py), "-m", "pip", "install", "--quiet", "--upgrade", "pip"], check=False)
    subprocess.run([str(py), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], check=True)
    r = subprocess.run([str(py), "-c", "import numpy, scipy, cv2, librosa, soundfile, matplotlib, PIL, requests, sklearn, faster_whisper"])
    if r.returncode != 0:
        sys.exit("Import check failed. See the pip output above.")
    print("\nPython environment OK: %s" % py)
    print('Optional, to read on-screen text: "%s" -m pip install -r "%s"' % (py, ROOT / "requirements-ocr.txt"))

    print("\nExternal tools:")
    problem = ffmpeg_problem()
    if problem:
        print("  [MISSING] " + problem)
    else:
        print("  [ok]      ffmpeg / ffprobe")
    if shutil.which("yt-dlp"):
        print("  [ok]      yt-dlp (links work)")
    else:
        print("  [optional] yt-dlp not found: only needed for video links (TikTok, Instagram, YouTube ...).")
        print("            pip install yt-dlp   (or: winget install yt-dlp / brew install yt-dlp)")
    try:
        urllib.request.urlopen("http://localhost:11434", timeout=2).close()
        print("  [ok]      Ollama is running (the 'Gehoert' line needs the model: ollama pull lfm3-omni)")
    except Exception:
        print("  [optional] Ollama not reachable: the 'Gehoert' (heard) line is skipped, everything else works.")
    print("\nNote: the first run downloads the speech model 'small' of faster-whisper (~460 MB). Use --ohne-sprache to skip.")
    print("\nTry it:  python scripts/run.py <video file or URL> --nur-anker")


if __name__ == "__main__":
    main()
