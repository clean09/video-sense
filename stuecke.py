"""Cuts a long video into sections that are measured and cached one by one.

A section ("Stueck") is technical and fixed: it bounds memory, allows parallel work and names a cache
entry. Its core [a, b) belongs to it alone; [a_rand, b_rand) is what it reads, so that a measurement
has some context on both sides. File identity for the cache: datei_kennung().
"""
import hashlib
import json
import math
import multiprocessing
import os
import re
import stat
import tempfile
import threading
from collections import namedtuple
from pathlib import Path

LAENGE_S = 300.0         # musik.MAX_DAUER_S: longer sections would leave music unheard
MAX_BILDER = 9000        # bounds the small frames held per section (30 fps: 300 s)
RAND_S = 2.0
TEIL_BYTES = 1 << 20     # read at the start, in the middle and at the end of a file


class Stueck(namedtuple("Stueck", "nr a b a_rand b_rand letzt")):
    """nr, core a..b and read range a_rand..b_rand in seconds; letzt marks the last section."""
    __slots__ = ()

    def lese(self):
        """(von_s, bis_s) for bildstrom.bloecke(); the last section reads to the real end."""
        return self.a_rand, None if self.letzt else self.b_rand

    def kern(self, t):
        """True where a time (or each time of an array) belongs to this section and no other."""
        ab = t >= self.a if self.nr else t > -math.inf
        return ab & (t < (math.inf if self.letzt else self.b))


def plan(dauer, fps, max_bilder=MAX_BILDER, rand_s=RAND_S, laenge_s=LAENGE_S):
    """Equal sections of at most laenge_s seconds and max_bilder frames. A short video is one section,
    and so is one of unknown length (read to the end)."""
    dauer = float(dauer) if dauer and math.isfinite(dauer) and dauer > 0 else 0.0
    fps = float(fps) if fps and math.isfinite(fps) and fps > 0 else 25.0
    anzahl = max(1, math.ceil(dauer / min(laenge_s, max_bilder / fps) - 1e-9))
    grenzen = [round(dauer * k / anzahl, 3) for k in range(anzahl)] + [dauer]
    return [Stueck(k, a, b, max(0.0, a - rand_s), min(dauer, b + rand_s), k == anzahl - 1)
            for k, (a, b) in enumerate(zip(grenzen, grenzen[1:]))]


# What Video Sense itself writes into <output>/stuecke/: section results (schluessel()), sound of an
# interrupted run (anker.py), pixel columns (bildanalyse.py), overview data (gesamtbild.py), temp files.
EIGEN = re.compile(r"\d{3,}_[0-9a-f]{20}\.json|ton_.*\.json|spalten_\d+\.npy|uebersicht\.npz|tmp.*\.tmp")


def ist_link(pfad):
    """True for a symbolic link and for a Windows junction (os.path.islink() misses those)."""
    try:
        s = os.lstat(pfad)
    except OSError:
        return False
    return stat.S_ISLNK(s.st_mode) or (
        getattr(s, "st_reparse_tag", 0) in (getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1),
                                            getattr(stat, "IO_REPARSE_TAG_SYMLINK", -1)))


def raeume(ordner):
    """Removes our own files from the section cache `ordner` and the folder itself if nothing is left.
    With --output it can be a folder of the user: other files stay, and a link is never followed."""
    ordner = Path(ordner)
    if ist_link(ordner) or not ordner.is_dir():
        return
    for datei in ordner.iterdir():
        if EIGEN.fullmatch(datei.name) and datei.is_file():
            try:
                datei.unlink()
            except OSError:
                pass
    try:
        ordner.rmdir()
    except OSError:
        pass


def beende_mit_eltern():
    """initializer of a process pool: the worker ends when its parent does, also if that one is killed."""
    eltern = multiprocessing.parent_process()
    if eltern is None:
        return

    def warte():
        eltern.join()
        os._exit(1)

    threading.Thread(target=warte, daemon=True).start()


def datei_kennung(pfad):
    """Identifies a file for the cache without reading all of it: size, modification time and a hash
    of its first, middle and last MiB. An edit elsewhere that keeps size and time goes unnoticed."""
    s = os.stat(pfad)
    summe = hashlib.sha256(b"%d %d\n" % (s.st_size, s.st_mtime_ns))
    with open(pfad, "rb") as datei:
        if s.st_size <= 3 * TEIL_BYTES:
            summe.update(datei.read())
        else:
            for stelle in (0, (s.st_size - TEIL_BYTES) // 2, s.st_size - TEIL_BYTES):
                datei.seek(stelle)
                summe.update(datei.read(TEIL_BYTES))
    return "file:" + summe.hexdigest()[:32]


def schluessel(kennung, stueck, version, optionen):
    """Name of the cache entry: section number and a hash of everything its result depends on."""
    inhalt = json.dumps([kennung, list(stueck), version, optionen], sort_keys=True)
    return "%03d_%s" % (stueck.nr, hashlib.sha256(inhalt.encode("utf-8")).hexdigest()[:20])


def _pfad(ordner, name):
    return Path(ordner) / "stuecke" / (name + ".json")


def lade(ordner, name):
    """The stored data, or None if there is no complete entry."""
    try:
        eintrag = json.loads(_pfad(ordner, name).read_text(encoding="utf-8"))
        return eintrag["daten"] if eintrag["schluessel"] == name else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _json(o):
    if hasattr(o, "tolist"):        # numpy arrays and scalars
        return o.tolist()
    raise TypeError(str(type(o)))


def speichere(ordner, name, daten):
    """Writes the entry in one step: an interrupted run leaves no half file behind."""
    ziel = _pfad(ordner, name)
    ziel.parent.mkdir(parents=True, exist_ok=True)
    nummer, temp = tempfile.mkstemp(dir=str(ziel.parent), suffix=".tmp")
    try:
        with os.fdopen(nummer, "w", encoding="utf-8") as datei:
            json.dump({"schluessel": name, "daten": daten}, datei, default=_json)
        os.replace(temp, ziel)
    finally:
        if os.path.exists(temp):
            os.remove(temp)
    return ziel
