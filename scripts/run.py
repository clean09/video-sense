#!/usr/bin/env python3
"""Single entry point for video-sense on Windows, macOS and Linux.

    python scripts/run.py <video file or URL> [options]        analyse a video (erleben.py); --measure-only skips the video model
    python scripts/run.py batch <folder> [options]             analyse every video in a folder, one after another
    python scripts/run.py hidden <video> <outdir> [options]    hidden shapes in noise (bewegungsbild.py)
    python scripts/run.py real <video> <outdir> <from> <to> [x,y,w,h] [--verlauf]   hidden shapes in a real clip (tests/auswerten_echt.py)
    python scripts/run.py test                                 self test (tests/test_anker.py)
    python scripts/run.py clean [<outdir> ...|--older-than DAYS] [--images-only]   list or delete output folders (aufraeumen.py)

The old German subcommands (bewegung, echt, aufraeumen) and options (--aelter-als, --nur-bilder) still work.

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


SUBCOMMANDS = {"batch": "scripts/batch.py", "hidden": "bewegungsbild.py", "real": "tests/auswerten_echt.py",
               "test": "tests/test_anker.py", "clean": "aufraeumen.py"}
ALIASES = {"bewegung": "hidden", "echt": "real", "aufraeumen": "clean"}           # German names from before
CLEAN_OPTIONS = {"--older-than": "--aelter-als", "--images-only": "--nur-bilder"}  # aufraeumen.py still takes German


def resolve(args):
    """(script, arguments) for a command line; anything that is not a subcommand goes to erleben.py."""
    name = ALIASES.get(args[0], args[0])
    if name not in SUBCOMMANDS:
        return ROOT / "erleben.py", args
    rest = args[1:]
    if name == "clean":
        rest = [CLEAN_OPTIONS.get(a, a) for a in rest]
    return ROOT / SUBCOMMANDS[name], rest


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help") and len(args) == 1:
        print(__doc__)
        return
    script, rest = resolve(args)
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
