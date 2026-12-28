# -*- coding: utf-8 -*-
"""Test for bildstrom.py (runs without pytest). Every test video carries its frame number in the picture."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HIER)
sys.path.insert(0, PROJ)

import bildstrom  # noqa: E402
import stuecke  # noqa: E402

ergebnisse = []
BITS = 10


def pruefe(name, bedingung, detail=""):
    ergebnisse.append((name, bool(bedingung)))
    print(("OK    " if bedingung else "FEHLER"), name, detail)


def bild(nr):
    """320x180: one white or black column per bit of the frame number."""
    b = np.zeros((180, 320, 3), np.uint8)
    for k in range(BITS):
        if nr >> k & 1:
            b[:, k * 32:(k + 1) * 32] = 255
    return b


def nummer(b):
    w = b.shape[1] / float(BITS)
    return sum(1 << k for k in range(BITS) if b[:, int((k + 0.3) * w):int((k + 0.7) * w)].mean() > 127)


def schreibe(pfad, anzahl, behalten=None, extra=(), codec=("libx264", "-g", "60")):
    """Frames 0..anzahl-1 at 30 fps; `behalten` is a select expression for a variable frame rate."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "320x180", "-r", "30",
           "-i", "-"]
    if behalten:
        cmd += ["-vf", "select='%s'" % behalten, "-fps_mode", "vfr"]
    cmd += ["-c:v", *codec, "-pix_fmt", "yuv420p", *extra, str(pfad)]
    subprocess.run(cmd, input=b"".join(bild(n).tobytes() for n in range(anzahl)), check=True)


def lies(video, *grenzen, **kw):
    nummern, zeiten = [], []
    for bl in bildstrom.bloecke(str(video), *grenzen, **kw):
        nummern += [nummer(b) for b in bl.bgr]
        zeiten += list(bl.t)
    return nummern, np.array(zeiten)


def in_stuecken(video, grenzen):
    nummern, zeiten = [], []
    for von, bis in zip(grenzen, grenzen[1:]):
        n, t = lies(video, von, bis, block=7)
        nummern += n
        zeiten += list(t)
    return nummern, np.array(zeiten)


def cv2_zeiten(video):
    cap, z = cv2.VideoCapture(str(video)), []
    while cap.grab():
        z.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    cap.release()
    return np.array(z)


def teste(video, erwartet, name):
    nummern, zeiten = lies(video)
    pruefe(name + ": every frame once, in order", nummern == erwartet, "%d of %d" % (len(nummern), len(erwartet)))
    z = cv2_zeiten(video)
    pruefe(name + ": times as cv2 within one frame", len(z) == len(zeiten) and np.abs(z - zeiten).max() <= 1 / 30.0)
    # Borders on a frame, between two frames and inside a stretch without frames.
    for grenzen in ([0, 3.0, 6.0, None], [0, 2.0333333, 2.0666667, 5.5, None]):
        n, t = in_stuecken(video, grenzen)
        pruefe(name + ": sections %s add up" % grenzen[1:-1], n == erwartet and np.allclose(t, zeiten))
    return zeiten


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        mp4, vfr, ts, kurz = tmp / "a.mp4", tmp / "vfr.mkv", tmp / "a.ts", tmp / "kurz.mp4"
        schreibe(mp4, 240)
        zeiten = teste(mp4, list(range(240)), "constant rate, no audio")
        # 0..2 s every frame, 2..5 s every fifth, nothing for 2 s, then every frame again.
        behalten = "lt(n,60)+between(n,60,149)*not(mod(n,5))+gt(n,209)"
        schreibe(vfr, 240, behalten)
        teste(vfr, list(range(60)) + list(range(60, 150, 5)) + list(range(210, 240)), "variable rate")
        # MPEG-TS starts at 1.4 s and its seek can land behind the wanted time.
        schreibe(ts, 240)
        teste(ts, list(range(240)), "mpeg-ts")
        schreibe(kurz, 30)
        pruefe("1 s video", lies(kurz)[0] == list(range(30)))
        pruefe("section behind the end is empty", lies(kurz, 5, 9)[0] == [])

        plan = stuecke.plan(8.0, 30, laenge_s=3)
        n = []
        for s in plan:
            for bl in bildstrom.bloecke(str(mp4), *s.lese()):
                n += [nummer(b) for b in bl.bgr[s.kern(bl.t)]]
        pruefe("cores of a plan add up", len(plan) == 3 and n == list(range(240)))

        bl = next(bildstrom.bloecke(str(mp4), block=4))
        pruefe("block shape", bl.bgr.shape == (4, 72, 128, 3) and bl.nr0 == 0 and bl.t.shape == (4,))
        pruefe("klein and grau", bildstrom.klein(bl.bgr, 64).shape == (4, 36, 64, 3)
               and bildstrom.grau(bl.bgr).shape == (4, 72, 128))

        neben = {"ordner": str(tmp / "neben"), "seite": 320, "fps": 1.0}
        lies(mp4, 2.0, 6.0, neben=neben)
        liste = neben.get("liste", [])
        pruefe("side output: one picture per second", [round(t, 3) for t, _ in liste] == [2.0, 3.0, 4.0, 5.0],
               str([round(t, 3) for t, _ in liste]))
        gross = [cv2.imread(p) for _, p in liste]
        pruefe("side output: 320 px and the frame of that time",
               [(g.shape[1], nummer(g)) for g in gross] == [(320, 60), (320, 90), (320, 120), (320, 150)])

        for video, name in ((mp4, "mp4"), (ts, "mpeg-ts")):
            t = lies(video)[1]
            bilder = bildstrom.bilder_bei(str(video), [0.0, t[100], t[-1], 99.0])
            pruefe("bilder_bei %s: the very frames" % name,
                   [None if b is None else nummer(b) for b in bilder] == [0, 100, 239, None])
        pruefe("bilder_bei width", bildstrom.bilder_bei(str(mp4), [1.0], seite=160)[0].shape == (90, 160, 3))

        # AVI with B-frames: any seek close to the start gives a later or a broken picture.
        for name, codec in (("x264.avi", ("libx264", "-g", "60", "-bf", "3")), ("mpeg4.avi", ("mpeg4", "-bf", "2"))):
            avi = tmp / name
            schreibe(avi, 240, codec=codec)
            nummern, t = lies(avi)
            wahl = [0, 1, 2, 3, 21, 60, 61, 160, 239]
            bilder = bildstrom.bilder_bei(str(avi), [t[k] for k in wahl])
            gesehen = [None if b is None else nummer(b) for b in bilder]
            pruefe("bilder_bei %s: the very frames" % name, nummern == list(range(240)) and gesehen == wahl,
                   str(gesehen))

        for ordner in ("nb_100%", "nb_50%d"):
            neben = {"ordner": str(tmp / ordner)}
            anzahl = len(lies(mp4, 0, 3.0, neben=neben)[0])
            pruefe("side output into folder %s" % ordner, anzahl == 90 and len(neben.get("liste", [])) == 3)

        leer = tmp / "kein.mp4"
        leer.write_bytes(b"not a video")
        try:
            lies(leer)
            pruefe("unreadable file raises", False)
        except RuntimeError:
            pruefe("unreadable file raises", True)

    fehler = sum(not ok for _, ok in ergebnisse)
    print("%d checks, %d failed" % (len(ergebnisse), fehler))
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
