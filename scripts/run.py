#!/usr/bin/env python3
"""Single entry point for video-sense on Windows, macOS and Linux.

    python scripts/run.py <video file or URL> [options]        measure a video (erleben.py), add --nur-anker
    python scripts/run.py bewegung <video> <outdir> [options]  hidden shapes in noise (bewegungsbild.py)
    python scripts/run.py echt <video> <outdir> <from> <to> [x,y,w,h] [--verlauf]   (tests/auswerten_echt.py)
    python scripts/run.py test                                 self test (tests/test_anker.py)
    python scripts/run.py aufraeumen [<outdir> ...|--aelter-als DAYS] [--nur-bilder]   list or delete output folders

Uses the venv created by scripts/setup.py (<repo>/.venv or ~/.video-sense/venv).
Output goes to <repo>/ausgabe/<name>/ (or $VIDEO_SENSE_OUT/<name>/; if the repo is read-only: ~/.video-sense/ausgabe).
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_python():
    cands = []
    if os.environ.get("VIDEO_SENSE_VENV"):
        cands.append(Path(os.environ["VIDEO_SENSE_VENV"]))
    cands += [ROOT / ".venv", Path.home() / ".video-sense" / "venv"]
    for v in cands:
        p = v / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if p.exists():
            return str(p)
    sys.exit("video-sense is not set up yet. Run once:  python %s" % (ROOT / "scripts" / "setup.py"))


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help") and len(args) == 1:
        print(__doc__)
        return
    sub = {"bewegung": "bewegungsbild.py", "echt": "tests/auswerten_echt.py", "test": "tests/test_anker.py", "aufraeumen": "aufraeumen.py"}
    if args[0] in sub:
        script, rest = ROOT / sub[args[0]], args[1:]
    else:
        script, rest = ROOT / "erleben.py", args
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    if "VIDEO_SENSE_OUT" not in env:
        try:
            probe = ROOT / "ausgabe"
            probe.mkdir(exist_ok=True)
        except OSError:
            env["VIDEO_SENSE_OUT"] = str(Path.home() / ".video-sense" / "ausgabe")
    sys.exit(subprocess.call([find_python(), str(script)] + rest, env=env))


if __name__ == "__main__":
    main()
