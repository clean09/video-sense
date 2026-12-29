"""List and delete output folders when they are no longer needed.

The pictures of a run (overview, image streams, maps) often take 50 to 500 MB per video.
Usage: After describing, the agent asks the user if the output is still needed, and deletes it otherwise.

Usage:
  python aufraeumen.py                      list all output folders with size and age (deletes nothing)
  python aufraeumen.py <folder> [...]       delete exactly these output folders
  python aufraeumen.py --older-than DAYS    delete all output folders not modified for this long
  python aufraeumen.py --images-only <folder>   delete pictures, keeping text and measurement files (bericht.md, anker.json ...)

Deletes only in folders that look like an output folder (contain anker.json or bericht.md), and only what
Video Sense itself writes. Other files in the folder remain untouched.
Output root: $VIDEO_SENSE_OUT, otherwise <repo>/ausgabe.
"""
import argparse
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import stuecke

PROJEKT = Path(__file__).resolve().parent
WURZEL = Path(os.environ.get("VIDEO_SENSE_OUT") or PROJEKT / "ausgabe")
BEHALTEN = {"bericht.md", "anker.json", "quelle.json", "motion.json", "motion.md"}
EIGENE_DATEIEN = BEHALTEN | {"cache.json", "strom.json", "zeitachse.png", "gesamtbild.png", "zeitscheibe.png",
                             "sammelbild.jpg"}
EIGENE_ORDNER = {"streifen", "uebergaenge", "spuren", "bewegungsbilder",
                 "stuecke"}       # section cache of an interrupted run (bildanalyse.py)
# textbild.py: the report points to the proof pictures, so --nur-bilder keeps text_belege
BEHALTEN |= {"text.json", "text.md", "text_belege"}
EIGENE_DATEIEN |= {"text.json", "text.md", "text_uebersicht.jpg"}
EIGENE_ORDNER |= {"text_belege"}
# Written by zeitliste.py; text, so --images-only keeps them.
BEHALTEN |= {"timeline.tsv", "timeline_kurz.tsv"}
EIGENE_DATEIEN |= {"timeline.tsv", "timeline_kurz.tsv"}
# Pictures asked for with "show" (scripts/zeige.py). Only its own pictures go, the folder only when then empty.
EIGENE_ORDNER |= {"zeige"}
ZEIGE_BILD = re.compile(r"zeige_\d+\.\d\d(-\d+\.\d\d)?\.jpg")
# The overview of a batch run (scripts/uebersicht.py); these names count only if ist_uebersicht() says so.
BEHALTEN |= {"uebersicht.md"}
UEBERSICHT_DATEIEN = {"uebersicht.md", "uebersicht.jpg"}


# erleben.py: which stages of an unfinished run are done
EIGENE_DATEIEN |= {"stand.json"}


def groesse(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


def ist_ausgabe(p):
    p = Path(p)
    return p.is_dir() and ((p / "anker.json").exists() or (p / "bericht.md").exists() or ist_uebersicht(p))


def ist_uebersicht(p):
    """True for the folder of a batch overview: only its own first line counts, not the file name."""
    try:
        with open(Path(p) / "uebersicht.md", "rb") as datei:
            return datei.readline().strip() == b"# video-sense batch overview"
    except OSError:
        return False


def geaendert(p):
    """Juengste Aenderung am Ordner oder an einer Datei darin, ohne Links zu folgen.

    Ueberschriebene Dateien aendern die Ordnerzeit nicht. Was sich nicht lesen laesst, gilt als gerade geaendert.
    """
    zeiten = [p.stat().st_mtime]

    def fehlgeschlagen(fehler):
        if not isinstance(fehler, FileNotFoundError):  # inzwischen geloescht zaehlt nicht
            zeiten.append(time.time())

    for ordner, _, dateien in os.walk(p, onerror=fehlgeschlagen):
        for name in dateien:
            try:
                zeiten.append(os.lstat(os.path.join(ordner, name)).st_mtime)
            except OSError as fehler:
                fehlgeschlagen(fehler)
    return max(zeiten)


def ausgaben():
    if not WURZEL.exists():
        return []
    return sorted((p for p in WURZEL.iterdir() if ist_ausgabe(p)), key=geaendert)


def mb(b):
    return f"{b / 1e6:,.0f} MB".replace(",", ".")


def eigene(p):
    """Was Video Sense selbst in den Ordner geschrieben hat, in der obersten Ebene."""
    geladen = (p / "quelle.txt").is_file()  # nur bei einer URL: dann ist quelle.* der Download
    namen = EIGENE_DATEIEN | (UEBERSICHT_DATEIEN if ist_uebersicht(p) else set())
    for f in p.iterdir():
        if stuecke.ist_link(f):  # Video Sense legt keine Links an
            continue
        if f.is_dir():
            if f.name in EIGENE_ORDNER:
                yield f
        elif f.name in namen or (geladen and f.name.startswith("quelle.")):
            yield f


def leere_zeige(ordner):
    """Loescht die Bilder von zeige.py; eigene Dateien und dann auch der Ordner bleiben."""
    for f in list(ordner.iterdir()):
        if ZEIGE_BILD.fullmatch(f.name) and not stuecke.ist_link(f) and f.is_file():
            f.unlink()
    if not any(ordner.iterdir()):
        ordner.rmdir()


def loesche(p, nur_bilder=False):
    p = Path(p).resolve()
    if not ist_ausgabe(p):
        print(f"Skipped (not an output folder): {p}")
        return 0
    vorher = groesse(p)
    for f in list(eigene(p)):
        if nur_bilder and f.name in BEHALTEN:
            continue
        if f.name == "stuecke" and f.is_dir():
            stuecke.raeume(f)           # only our own files in it
        elif not f.is_dir():
            f.unlink()
        elif f.name == "zeige":
            leere_zeige(f)
        else:
            shutil.rmtree(f)
    if not any(p.iterdir()):
        p.rmdir()
    elif not nur_bilder:
        print(f"Kept because not written by Video Sense: {', '.join(sorted(f.name for f in p.iterdir()))}")
    frei = vorher - (groesse(p) if p.exists() else 0)
    print(f"Deleted: {p}  ({mb(frei)} freed)")
    return frei


def main():
    a = sys.argv[1:]
    if not a:
        liste = ausgaben()
        if not liste:
            print(f"No output folders in {WURZEL}")
            return
        jetzt = time.time()
        gesamt = 0
        for p in liste:
            g = groesse(p)
            gesamt += g
            print(f"{mb(g):>10}  {int((jetzt - geaendert(p)) / 86400):>4} days  {p}")
        print(f"{mb(gesamt):>10}  total in {len(liste)} folders")
        return
    parser = argparse.ArgumentParser(
        prog="aufraeumen.py",
        description="List or delete output folders of video-sense.",
        allow_abbrev=False
    )
    parser.add_argument("--images-only", "--nur-bilder", dest="nur_bilder", action="store_true",
                        help="delete pictures, keeping text and measurement files")
    parser.add_argument("--older-than", "--aelter-als", dest="aelter_als", type=float, metavar="DAYS",
                        help="delete output folders not modified for this many days")
    parser.add_argument("ordner", nargs="*", metavar="folder",
                        help="specific output folders to delete")
    args = parser.parse_intermixed_args(a)
    if args.aelter_als is not None:
        if args.ordner or not math.isfinite(args.aelter_als) or args.aelter_als < 0:
            parser.error("--older-than requires a non-negative number of days and no folders")
        grenze = time.time() - args.aelter_als * 86400
        ziele = [p for p in ausgaben() if geaendert(p) < grenze]
    elif args.ordner:
        ziele = args.ordner
    else:
        parser.error("provide folders or --older-than DAYS")
    frei = sum(loesche(p, args.nur_bilder) for p in ziele)
    print(f"Total freed: {mb(frei)}")


if __name__ == "__main__":
    main()
