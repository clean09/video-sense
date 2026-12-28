# -*- coding: utf-8 -*-
"""Test for stuecke.py (runs without pytest)."""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HIER)
sys.path.insert(0, PROJ)

import stuecke  # noqa: E402

ergebnisse = []


def pruefe(name, bedingung, detail=""):
    ergebnisse.append((name, bool(bedingung)))
    print(("OK    " if bedingung else "FEHLER"), name, detail)


def main():
    for dauer, fps, anzahl in ((1807.1, 30, 7), (7228.4, 30, 25), (7200, 24, 24), (3600, 60, 24), (300, 30, 1),
                               (301, 30, 2), (1.0, 30, 1), (0, 0, 1), (None, None, 1)):
        p = stuecke.plan(dauer, fps)
        name = "plan %s s at %s fps" % (dauer, fps)
        pruefe(name + ": %d sections" % anzahl, len(p) == anzahl, str(len(p)))
        pruefe(name + ": length and frame limit",
               all(s.b - s.a <= 300.001 and (s.b - s.a) * (fps or 25) <= 9001 for s in p))
        pruefe(name + ": cores touch", p[0].a == 0 and all(x.b == y.a for x, y in zip(p, p[1:])))
        pruefe(name + ": margin of 2 s", all(s.a_rand == max(0, s.a - 2) and s.b_rand <= s.b + 2 for s in p))
        t = np.concatenate([np.linspace(-0.05, (dauer or 10) + 5, 999), [s.a for s in p]])
        pruefe(name + ": each time in exactly one core", (sum(s.kern(t).astype(int) for s in p) == 1).all())
    p = stuecke.plan(700, 30)
    pruefe("only the last section reads to the end",
           [s.lese()[1] is None for s in p] == [False, False, True] and p[1].lese()[0] == p[1].a - 2)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        datei = tmp / "gross.bin"
        datei.write_bytes(os.urandom(5 * stuecke.TEIL_BYTES))
        stand = datei.stat()
        kennung = stuecke.datei_kennung(datei)
        pruefe("identity is stable", stuecke.datei_kennung(datei) == kennung and kennung.startswith("file:"))

        def nach(stelle):
            inhalt = bytearray(datei.read_bytes())
            inhalt[stelle] ^= 1
            datei.write_bytes(bytes(inhalt))
            os.utime(datei, ns=(stand.st_atime_ns, stand.st_mtime_ns))     # same size and time
            neu = stuecke.datei_kennung(datei)
            inhalt[stelle] ^= 1
            datei.write_bytes(bytes(inhalt))
            os.utime(datei, ns=(stand.st_atime_ns, stand.st_mtime_ns))
            return neu

        for name, stelle in (("start", 0), ("middle", 5 * stuecke.TEIL_BYTES // 2), ("end", -1)):
            pruefe("identity sees a change at the " + name, nach(stelle) != kennung)
        os.utime(datei, ns=(stand.st_atime_ns, stand.st_mtime_ns + 10 ** 9))
        pruefe("identity sees a new time stamp", stuecke.datei_kennung(datei) != kennung)
        winzig = tmp / "klein.bin"
        winzig.write_bytes(b"abc")
        pruefe("identity of a small file", stuecke.datei_kennung(winzig).startswith("file:"))

        s = p[1]
        name = stuecke.schluessel(kennung, s, "v1", {"a": 1, "b": 2})
        pruefe("key starts with the section number", name.startswith("001_"))
        pruefe("key ignores the order of options", name == stuecke.schluessel(kennung, s, "v1", {"b": 2, "a": 1}))
        anders = [stuecke.schluessel("x", s, "v1", {"a": 1, "b": 2}), stuecke.schluessel(kennung, p[0], "v1", {}),
                  stuecke.schluessel(kennung, s, "v2", {"a": 1, "b": 2}), stuecke.schluessel(kennung, s, "v1", {})]
        pruefe("key changes with video, section, version and options", name not in anders)
        pruefe("nothing stored yet", stuecke.lade(tmp, name) is None)
        stuecke.speichere(tmp, name, {"t": np.arange(3) / 2.0, "n": np.int64(4)})
        pruefe("stored data comes back", stuecke.lade(tmp, name) == {"t": [0.0, 0.5, 1.0], "n": 4})
        try:
            stuecke.speichere(tmp, name, {"x": object()})
        except TypeError:
            pass
        pruefe("a failed write keeps the old entry and no temp file",
               stuecke.lade(tmp, name)["n"] == 4 and [f.suffix for f in (tmp / "stuecke").iterdir()] == [".json"])
        (tmp / "stuecke" / (name + ".json")).write_text('{"schluessel": "', encoding="utf-8")
        pruefe("a half written entry counts as missing", stuecke.lade(tmp, name) is None)

    fehler = sum(not ok for _, ok in ergebnisse)
    print("%d checks, %d failed" % (len(ergebnisse), fehler))
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
