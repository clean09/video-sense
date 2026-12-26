"""aufraeumen.py: loescht nur, was Video Sense selbst geschrieben hat.  Aufruf: python tests/test_aufraeumen.py"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aufraeumen import loesche

ERZEUGT = ["anker.json", "bericht.md", "strom.json", "zeitachse.png", "gesamtbild.png", "zeitscheibe.png",
           "streifen/szene_01.jpg", "uebergaenge/schnitt_01.jpg", "spuren/szene_01.jpg",
           "bewegungsbilder/a/versteckt_karte.png"]


def ordner(basis, name, dateien):
    p = Path(basis) / name
    for d in dateien:
        (p / d).parent.mkdir(parents=True, exist_ok=True)
        (p / d).write_text("x", encoding="utf-8")
    return p


def rest(p):
    return sorted(f.relative_to(p).as_posix() for f in p.rglob("*") if f.is_file())


with tempfile.TemporaryDirectory() as t:
    p = ordner(t, "normal", ERZEUGT)
    loesche(p)
    assert not p.exists(), "ein reiner Ausgabeordner verschwindet ganz"

    p = ordner(t, "url", ERZEUGT + ["quelle.txt", "quelle.mp4", "quelle.json"])
    loesche(p)
    assert not p.exists(), "der Download gehoert zur Ausgabe"

    eigene = ["urlaub.mp4", "quelle.mp4", "fotos/bild.jpg"]
    p = ordner(t, "eigener", ERZEUGT + eigene)
    loesche(p)
    assert rest(p) == sorted(eigene), rest(p)

    p = ordner(t, "bilder", ERZEUGT + eigene)
    loesche(p, nur_bilder=True)
    assert rest(p) == sorted(eigene + ["anker.json", "bericht.md"]), rest(p)

    p = ordner(t, "fremd", ["notiz.txt"])
    loesche(p)
    assert rest(p) == ["notiz.txt"], "kein Ausgabeordner"

print("aufraeumen: alles in Ordnung")
