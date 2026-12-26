"""Ausgabeordner auflisten und loeschen, wenn sie nicht mehr gebraucht werden.

Die Bilder eines Laufs (Gesamtbild, Bildfolgen, Karten) brauchen pro Video oft 50 bis 500 MB.
Gedacht ist: Nach dem Beschreiben fragt der Agent den Nutzer, ob er die Ausgabe noch braucht, und loescht sie sonst.

Aufruf:
  python aufraeumen.py                      alle Ausgabeordner mit Groesse und Alter auflisten (loescht nichts)
  python aufraeumen.py <ordner> [...]       genau diese Ausgabeordner loeschen
  python aufraeumen.py --aelter-als TAGE    alle Ausgabeordner loeschen, die laenger nicht geaendert wurden
  python aufraeumen.py --nur-bilder <ordner>   Bilder loeschen, bericht.md und anker.json behalten

Geloescht wird nur, was wie ein Ausgabeordner aussieht (enthaelt anker.json oder bericht.md).
Ausgabe-Wurzel: $VIDEO_SENSE_OUT, sonst <repo>/ausgabe.
"""
import os
import shutil
import sys
import time
from pathlib import Path

PROJEKT = Path(__file__).resolve().parent
WURZEL = Path(os.environ.get("VIDEO_SENSE_OUT") or PROJEKT / "ausgabe")
BEHALTEN = {"bericht.md", "anker.json", "quelle.json"}


def groesse(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


def ist_ausgabe(p):
    p = Path(p)
    return p.is_dir() and ((p / "anker.json").exists() or (p / "bericht.md").exists())


def ausgaben():
    if not WURZEL.exists():
        return []
    return sorted((p for p in WURZEL.iterdir() if ist_ausgabe(p)), key=lambda p: p.stat().st_mtime)


def mb(b):
    return f"{b / 1e6:,.0f} MB".replace(",", ".")


def loesche(p, nur_bilder=False):
    p = Path(p).resolve()
    if not ist_ausgabe(p):
        print(f"Uebersprungen (kein Ausgabeordner): {p}")
        return 0
    vorher = groesse(p)
    if nur_bilder:
        for f in list(p.iterdir()):
            if f.name in BEHALTEN:
                continue
            shutil.rmtree(f) if f.is_dir() else f.unlink()
    else:
        shutil.rmtree(p)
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
            print(f"{mb(g):>10}  {int((jetzt - p.stat().st_mtime) / 86400):>4} Tage  {p}")
        print(f"{mb(gesamt):>10}  gesamt in {len(liste)} Ordnern")
        return
    nur_bilder = "--nur-bilder" in a
    a = [x for x in a if x != "--nur-bilder"]
    if a[0] == "--aelter-als":
        grenze = time.time() - float(a[1]) * 86400
        ziele = [p for p in ausgaben() if p.stat().st_mtime < grenze]
    else:
        ziele = a
    frei = sum(loesche(p, nur_bilder) for p in ziele)
    print(f"Zusammen frei: {mb(frei)}")


if __name__ == "__main__":
    main()
