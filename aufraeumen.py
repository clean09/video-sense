"""Ausgabeordner auflisten und loeschen, wenn sie nicht mehr gebraucht werden.

Die Bilder eines Laufs (Gesamtbild, Bildfolgen, Karten) brauchen pro Video oft 50 bis 500 MB.
Gedacht ist: Nach dem Beschreiben fragt der Agent den Nutzer, ob er die Ausgabe noch braucht, und loescht sie sonst.

Aufruf:
  python aufraeumen.py                      alle Ausgabeordner mit Groesse und Alter auflisten (loescht nichts)
  python aufraeumen.py <ordner> [...]       genau diese Ausgabeordner loeschen
  python aufraeumen.py --aelter-als TAGE    alle Ausgabeordner loeschen, die laenger nicht geaendert wurden
  python aufraeumen.py --nur-bilder <ordner>   Bilder loeschen, die Text- und Messdateien (bericht.md, anker.json ...) behalten

Geloescht wird nur in Ordnern, die wie ein Ausgabeordner aussehen (enthalten anker.json oder bericht.md), und dort nur,
was Video Sense selbst schreibt. Mit --ausgabe kann der Ordner auch eigene Dateien enthalten; die bleiben liegen.
Ausgabe-Wurzel: $VIDEO_SENSE_OUT, sonst <repo>/ausgabe.
"""
import argparse
import math
import os
import shutil
import sys
import time
from pathlib import Path

PROJEKT = Path(__file__).resolve().parent
WURZEL = Path(os.environ.get("VIDEO_SENSE_OUT") or PROJEKT / "ausgabe")
BEHALTEN = {"bericht.md", "anker.json", "quelle.json", "motion.json", "motion.md"}
EIGENE_DATEIEN = BEHALTEN | {"cache.json", "strom.json", "zeitachse.png", "gesamtbild.png", "zeitscheibe.png",
                             "sammelbild.jpg"}
EIGENE_ORDNER = {"streifen", "uebergaenge", "spuren", "bewegungsbilder"}
# textbild.py: the report points to the proof pictures, so --nur-bilder keeps text_belege
BEHALTEN |= {"text.json", "text.md", "text_belege"}
EIGENE_DATEIEN |= {"text.json", "text.md", "text_uebersicht.jpg"}
EIGENE_ORDNER |= {"text_belege"}
# Written by zeitliste.py; text, so --images-only keeps them.
BEHALTEN |= {"timeline.tsv", "timeline_kurz.tsv"}
EIGENE_DATEIEN |= {"timeline.tsv", "timeline_kurz.tsv"}
# Pictures asked for with "show" (scripts/zeige.py).
EIGENE_ORDNER |= {"zeige"}
# The overview of a batch run (scripts/uebersicht.py) has a folder of its own.
BEHALTEN |= {"uebersicht.md"}
EIGENE_DATEIEN |= {"uebersicht.md", "uebersicht.jpg"}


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
    for f in p.iterdir():
        if f.is_symlink():
            continue
        if f.is_dir():
            if f.name in EIGENE_ORDNER:
                yield f
        elif f.name in EIGENE_DATEIEN or (geladen and f.name.startswith("quelle.")):
            yield f


def loesche(p, nur_bilder=False):
    p = Path(p).resolve()
    if not ist_ausgabe(p):
        print(f"Uebersprungen (kein Ausgabeordner): {p}")
        return 0
    vorher = groesse(p)
    for f in list(eigene(p)):
        if nur_bilder and f.name in BEHALTEN:
            continue
        shutil.rmtree(f) if f.is_dir() else f.unlink()
    if not any(p.iterdir()):
        p.rmdir()
    elif not nur_bilder:
        print(f"Behalten, weil nicht von Video Sense: {', '.join(sorted(f.name for f in p.iterdir()))}")
    frei = vorher - (groesse(p) if p.exists() else 0)
    print(f"Geloescht: {p}  ({mb(frei)} frei)")
    return frei


def main():
    a = sys.argv[1:]
    if not a:
        liste = ausgaben()
        if not liste:
            print(f"Keine Ausgabeordner in {WURZEL}")
            return
        jetzt = time.time()
        gesamt = 0
        for p in liste:
            g = groesse(p)
            gesamt += g
            print(f"{mb(g):>10}  {int((jetzt - geaendert(p)) / 86400):>4} Tage  {p}")
        print(f"{mb(gesamt):>10}  gesamt in {len(liste)} Ordnern")
        return
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--nur-bilder", action="store_true")
    parser.add_argument("--aelter-als", type=float, metavar="TAGE")
    parser.add_argument("ordner", nargs="*")
    args = parser.parse_intermixed_args(a)
    if args.aelter_als is not None:
        if args.ordner or not math.isfinite(args.aelter_als) or args.aelter_als < 0:
            parser.error("--aelter-als braucht eine nichtnegative Zahl von Tagen und keine Ordner")
        grenze = time.time() - args.aelter_als * 86400
        ziele = [p for p in ausgaben() if geaendert(p) < grenze]
    elif args.ordner:
        ziele = args.ordner
    else:
        parser.error("Ordner oder --aelter-als TAGE angeben")
    frei = sum(loesche(p, args.nur_bilder) for p in ziele)
    print(f"Zusammen frei: {mb(frei)}")


if __name__ == "__main__":
    main()
