"""Analyse every video in a folder, one after another.

    python scripts/run.py batch <folder> [options]

Options are passed on to erleben.py. Files that are not videos are skipped.
At the end one overview of all of them is written: uebersicht.md (a table) and uebersicht.jpg (a tile per video),
in <output base>/uebersicht-<folder name>-<id of its path>/ (uebersicht.py), so equally named folders stay apart.
--out/--ausgabe is refused: each video keeps its own output folder.
"""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXTENSIONS = {".mp4", ".m4v", ".mov", ".mkv", ".avi", ".webm", ".wmv", ".flv", ".mpg", ".mpeg",
                    ".ts", ".mts", ".m2ts", ".3gp", ".ogv", ".vob", ".asf", ".f4v", ".rm", ".rmvb"}


def videos(folder):
    """Video files in folder, sorted by name."""
    return sorted((p for p in folder.iterdir()
                   if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in VIDEO_EXTENSIONS),
                  key=lambda p: p.name.lower())


def output_folder(stdout):
    """Output folder from erleben.py's BERICHT line, or None."""
    for line in reversed(stdout.splitlines()):
        if line.startswith("BERICHT: "):
            return str(Path(line[len("BERICHT: "):].strip()).parent)
    return None


def error_reason(result):
    """One line describing why erleben.py failed."""
    for text in (result.stderr, result.stdout):
        lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
        if lines:
            return lines[-1]
    return f"exit code {result.returncode}"


def overview(folder, measured):
    """Writes the overview next to the output folders and prints where it is. Never stops the batch."""
    base = next((Path(ordner).parent for _, ordner, error in measured if error is None and ordner), None)
    if base is None:                    # every video failed: still find and remove an earlier overview
        base = Path(os.environ.get("VIDEO_SENSE_OUT") or ROOT / "ausgabe")
    try:
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "scripts"))
        from erleben import kurzname
        import uebersicht
        source = folder.resolve()
        digest = hashlib.sha1(os.path.normcase(str(source)).encode("utf-8")).hexdigest()[:6]
        written = uebersicht.write(measured, base / ("uebersicht-%s-%s" % (kurzname(source.name), digest)))
    except Exception as e:
        print(f"Note: overview of all videos failed: {e}", file=sys.stderr)
        return []
    for path in written:
        print(f"OVERVIEW: {path}")
    return written


def readable_options(options, video):
    """Whether erleben.py reads options, which it says once here instead of for every video.

    A mistyped option used to fail for every video and take an earlier run's overview with it (#166),
    so the options are read once against the first video before the loop starts; nothing is started
    and no overview is written when they cannot be read."""
    sys.path.insert(0, str(ROOT))
    import contextlib
    import io

    import erleben
    said = io.StringIO()
    try:
        with contextlib.redirect_stderr(said):
            erleben.parse_args([str(video), *options])
    except SystemExit:
        reason = next((line for line in reversed(said.getvalue().splitlines()) if line.strip()), "")
        reason = reason.split("error: ", 1)[-1].strip()
        print(f"Fehler: {reason or 'Die Optionen stimmen nicht.'} Kein Video wurde gestartet, und die Uebersicht "
              "eines frueheren Laufs bleibt.", file=sys.stderr)
        return False
    return True


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if any(a in ("-h", "--help") for a in args):
        print(__doc__)
        return 0
    if not args:
        print(__doc__, file=sys.stderr)
        return 1
    if args[0].startswith("-"):
        print("Fehler: Zuerst den Ordner angeben: run.py batch <folder> [options]", file=sys.stderr)
        return 1
    folder = Path(args[0]).expanduser()
    options = args[1:]
    if any(a in ("--out", "--ausgabe") or a.startswith(("--out=", "--ausgabe=")) for a in options):
        print("Fehler: --out/--ausgabe wird bei batch nicht unterstuetzt; jedes Video bekommt einen eigenen Ordner.",
              file=sys.stderr)
        return 1
    if not folder.is_dir():
        print(f"Fehler: Ordner nicht gefunden: {folder}", file=sys.stderr)
        return 1
    dateien = videos(folder)
    if not dateien:
        print(f"Fehler: Keine Videodateien in {folder} gefunden.", file=sys.stderr)
        return 1
    if not readable_options(options, dateien[0]):
        return 1
    failed, measured = 0, []
    for i, video in enumerate(dateien, 1):
        print(f"[{i}/{len(dateien)}] {video.name}", flush=True)
        result = subprocess.run(
            [sys.executable, str(ROOT / "erleben.py"), str(video), *options],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode == 0:
            ordner = output_folder(result.stdout)
            measured.append((video.name, ordner, None if ordner else "no report"))
            print(f"OK   {video.name} -> {ordner or '?'}")
        else:
            failed += 1
            measured.append((video.name, None, error_reason(result)))
            print(f"FEHLER {video.name}: {error_reason(result)}")
    print(f"{len(dateien) - failed} von {len(dateien)} Videos analysiert.")
    if overview(folder, measured):
        print("Next: read uebersicht.md and look at uebersicht.jpg; open a video's own report only for an open "
              "question.")
    else:
        print('Next: read each bericht.md only up to the end of "At a glance" and look at its sammelbild.jpg.')
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
