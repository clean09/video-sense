"""aufraeumen.py: loescht nur, was Video Sense selbst geschrieben hat.  Aufruf: python tests/test_aufraeumen.py"""
import contextlib
import io
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import aufraeumen
from aufraeumen import loesche

ERZEUGT = ["anker.json", "bericht.md", "motion.json", "motion.md", "cache.json", "text.json", "text.md",
           "text_uebersicht.jpg", "text_belege/a.jpg", "strom.json", "zeitachse.png", "gesamtbild.png", "zeitscheibe.png",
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


def altern(p, tage=30):
    damals = time.time() - tage * 86400
    for f in [*p.rglob("*"), p]:
        os.utime(f, (damals, damals))


def aufruf(*argumente):
    sys.argv = ["aufraeumen.py", *argumente]
    ausgabe = io.StringIO()
    with contextlib.redirect_stdout(ausgabe):
        aufraeumen.main()
    return ausgabe.getvalue()


def verlinke(ziel, link, tage=30):
    """Alter Link auf ein neues Ziel. Die Zeit des Ordners, in dem er liegt, bleibt."""
    if os.utime not in os.supports_follow_symlinks:  # Windows kann die Zeit eines Links nicht setzen
        return
    ordnerzeit = link.parent.stat().st_mtime
    link.symlink_to(ziel, target_is_directory=ziel.is_dir())
    damals = time.time() - tage * 86400
    os.utime(link, (damals, damals), follow_symlinks=False)
    os.utime(link.parent, (ordnerzeit, ordnerzeit))


with tempfile.TemporaryDirectory() as t:
    p = ordner(t, "normal", ERZEUGT)
    loesche(p)
    assert not p.exists(), "ein reiner Ausgabeordner verschwindet ganz"

    p = ordner(t, "nur_messwerte", ["cache.json", "motion.json", "motion.md"])
    loesche(p)
    assert rest(p) == ["cache.json", "motion.json", "motion.md"], "ohne anker.json oder bericht.md kein Ausgabeordner"

    p = ordner(t, "url", ERZEUGT + ["quelle.txt", "quelle.mp4", "quelle.json"])
    loesche(p)
    assert not p.exists(), "der Download gehoert zur Ausgabe"

    eigene = ["urlaub.mp4", "quelle.mp4", "fotos/bild.jpg"]
    p = ordner(t, "eigener", ERZEUGT + eigene)
    loesche(p)
    assert rest(p) == sorted(eigene), rest(p)

    p = ordner(t, "bilder", ERZEUGT + eigene)
    loesche(p, nur_bilder=True)
    assert rest(p) == sorted(eigene + ["anker.json", "bericht.md", "motion.json", "motion.md", "text.json", "text.md", "text_belege/a.jpg"]), rest(p)

    p = ordner(t, "fremd", ["notiz.txt"])
    loesche(p)
    assert rest(p) == ["notiz.txt"], "kein Ausgabeordner"

# Ergebnisse von textbild.py: eigene Dateien verschwinden, fremde bleiben, text.json allein macht keinen Ausgabeordner.
TEXT = ["text.json", "text.md", "text_uebersicht.jpg", "text_belege/a.jpg"]
with tempfile.TemporaryDirectory() as t:
    p = ordner(t, "text", ["bericht.md", *TEXT, "urlaub.mp4"])
    loesche(p)
    assert rest(p) == ["urlaub.mp4"], rest(p)

    p = ordner(t, "text_bilder", ["bericht.md", *TEXT, "text_uebersicht_alt.jpg"])
    loesche(p, nur_bilder=True)
    assert rest(p) == ["bericht.md", "text.json", "text.md", "text_belege/a.jpg", "text_uebersicht_alt.jpg"], rest(p)

    p = ordner(t, "nur_text", TEXT)
    loesche(p)
    assert rest(p) == sorted(TEXT), "ohne anker.json oder bericht.md kein Ausgabeordner"

# Ergebnisse von zeitliste.py: werden mit geloescht, bei --nur-bilder behalten.
ZEIT = ["timeline.tsv", "timeline_kurz.tsv"]
with tempfile.TemporaryDirectory() as t:
    p = ordner(t, "zeit", ["bericht.md", "anker.json", *ZEIT])
    loesche(p)
    assert not p.exists() or rest(p) == [], rest(p)
    p = ordner(t, "zeit_bilder", ["bericht.md", "anker.json", "zeitachse.png", *ZEIT])
    loesche(p, nur_bilder=True)
    assert rest(p) == ["anker.json", "bericht.md", *ZEIT], rest(p)

# Ungueltige Aufrufe duerfen auch alte Ausgaben nicht anfassen.
with tempfile.TemporaryDirectory() as t:
    aufraeumen.WURZEL = Path(t)
    alt = ordner(t, "alt", ERZEUGT)
    altern(alt)
    for argumente in (("--aelter-als", "-1"), ("--aelter-als",), ("--aelter-als", "abc"),
                      ("--aelter-als", "nan"), ("--aelter-als", "inf"), ("--nur-bilder",),
                      (str(alt), "--aelter-als", "7")):
        fehler = io.StringIO()
        with contextlib.redirect_stderr(fehler):
            try:
                aufruf(*argumente)
            except SystemExit as e:
                assert e.code == 2, argumente
            else:
                raise AssertionError(argumente)
        assert fehler.getvalue().strip() and "Traceback" not in fehler.getvalue()
        assert rest(alt) == sorted(ERZEUGT), argumente

    aufruf("--aelter-als", "7.5", "--nur-bilder")
    assert rest(alt) == ["anker.json", "bericht.md", "motion.json", "motion.md", "text.json", "text.md", "text_belege/a.jpg"]
    neu = ordner(t, "neu", ERZEUGT)
    aufruf(str(alt), str(neu))
    assert not alt.exists() and not neu.exists()

# --aelter-als und die Liste richten sich nach der juengsten Datei, nicht nach dem Ordner selbst.
with tempfile.TemporaryDirectory() as t:
    aufraeumen.WURZEL = Path(t) / "ausgabe"
    neu_vermessen = ordner(aufraeumen.WURZEL, "neu_vermessen", ERZEUGT)
    unterordner = ordner(aufraeumen.WURZEL, "unterordner", ERZEUGT)
    alt = ordner(aufraeumen.WURZEL, "alt", ERZEUGT)
    fremd = ordner(t, "fremd", ["heute.txt"])
    for p in (neu_vermessen, unterordner, alt):
        altern(p)
    verlinke(fremd, alt / "link_ordner")
    verlinke(fremd / "heute.txt", alt / "link_datei")
    (neu_vermessen / "bericht.md").write_text("neu", encoding="utf-8")  # ueberschreiben laesst die Ordnerzeit alt
    (unterordner / "bewegungsbilder/a/versteckt_karte.png").write_text("neu", encoding="utf-8")

    tage = {Path(z.split()[-1]).name: int(z.split()[-3]) for z in aufruf().splitlines()[:-1]}
    assert tage == {"neu_vermessen": 0, "unterordner": 0, "alt": 30}, tage

    aufruf("--aelter-als", "7")
    assert neu_vermessen.exists(), "heute neu vermessen"
    assert unterordner.exists(), "heute in einem Unterordner geschrieben"
    assert not (alt / "anker.json").exists(), "alles alt: wird geloescht"
    assert (fremd / "heute.txt").exists(), "Links wird nicht gefolgt"

# Was sich nicht lesen laesst, koennte neu sein: dann wird nicht geloescht. (Nicht unter Windows oder als root.)
if hasattr(os, "geteuid") and os.geteuid() != 0:
    with tempfile.TemporaryDirectory() as t:
        aufraeumen.WURZEL = Path(t)
        p = ordner(t, "gesperrt", ERZEUGT + ["privat/heute.txt"])
        altern(p)
        (p / "privat").chmod(0)
        try:
            aufruf("--aelter-als", "7")
            assert (p / "anker.json").exists(), "nicht lesbarer Unterordner"
        finally:
            (p / "privat").chmod(0o700)

print("aufraeumen: alles in Ordnung")
