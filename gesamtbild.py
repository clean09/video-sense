"""The whole video at a glance: split into equally small sections and laid side by side.

Writes two images:
  gesamtbild.png   grid of frames at a fixed interval across the whole video, with timestamps;
                   a red edge on the left marks the first frame after a cut.
  zeitscheibe.png  the middle column of every frame, all side by side (left = start, right = end).
                   Shows colour, cuts (hard edges) and motion (slanted stripes) of the whole video in one image.

Usage:  python gesamtbild.py <video> <output-folder> [--tiles N]
"""
import json
import os
import sys

import cv2
import numpy as np

from erleben import zeit
from scripts.bilddatei import schreibe_bild
from scripts.videodatei import oeffne_video

SCHRITTE_S = [0.1, 0.2, 0.25, 0.5, 1, 2, 3, 5, 10, 15, 20, 30, 60]


def _schritt(dauer, kacheln):
    """Smallest round interval that yields at most `kacheln` frames."""
    for s in SCHRITTE_S:
        if dauer / s <= kacheln:
            return s
    return dauer / kacheln


def gesamtbild(video, ordner, schnitte=None, kacheln=80, spalten=10, kachel_breite=240, scheibe_hoehe=360, *, dauer=None):
    """Use the measured duration from anker when the container has no frame count."""
    os.makedirs(ordner, exist_ok=True)
    if dauer is not None and dauer <= 0:
        dauer = None
    cap, fps, n = oeffne_video(video, bis=dauer)
    if n > 0 or dauer is None:
        dauer = n / fps
    if dauer <= 0:
        cap.release()
        return None
    schritt = _schritt(dauer, kacheln)
    ziele = list(np.arange(0, dauer, schritt))
    schnitte = sorted(schnitte or [])

    bilder, zeiten, spalten_scheibe = [], [], []
    k = 0
    i_ziel = 0
    while True:
        ok, bild = cap.read()          # read sequentially: more accurate and faster than seeking
        if not ok:
            break
        t = k / fps
        h, b = bild.shape[:2]
        spalten_scheibe.append(cv2.resize(bild[:, b // 2:b // 2 + 1], (1, scheibe_hoehe), interpolation=cv2.INTER_AREA))
        if i_ziel < len(ziele) and t + 0.5 / fps >= ziele[i_ziel]:
            hk = int(kachel_breite * h / b)
            bilder.append(cv2.resize(bild, (kachel_breite, hk), interpolation=cv2.INTER_AREA))
            zeiten.append(t)
            i_ziel += 1
        k += 1
    cap.release()
    if not bilder:
        return None

    # grid
    hk = bilder[0].shape[0]
    zeilen = []
    neu_szene = set()
    for s in schnitte:
        for j, t in enumerate(zeiten):
            if t >= s:
                neu_szene.add(j)
                break
    for j, (bild, t) in enumerate(zip(bilder, zeiten)):
        kachel = bild.copy()
        text = zeit(t)
        cv2.putText(kachel, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(kachel, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if j in neu_szene:
            kachel[:, :5] = (40, 40, 230)
        zeilen.append(cv2.copyMakeBorder(kachel, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(20, 20, 20)))
    leer = np.full_like(zeilen[0], 20)
    while len(zeilen) % spalten:
        zeilen.append(leer)
    raster = np.vstack([np.hstack(zeilen[r:r + spalten]) for r in range(0, len(zeilen), spalten)])
    kopf = np.full((36, raster.shape[1], 3), 20, np.uint8)
    cv2.putText(kopf, f"{os.path.basename(str(video))}  {dauer:.1f} s  |  one frame every {schritt:g} s  |  "
                f"{len(bilder)} frames  |  red edge = first frame after a cut",
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    pfad_raster = os.path.join(ordner, "gesamtbild.png")
    schreibe_bild(pfad_raster, np.vstack([kopf, raster]))

    # time slice: bring to at most 2400 px width, cuts as red marks on top
    scheibe = np.hstack(spalten_scheibe)
    breite = min(2400, max(600, scheibe.shape[1]))
    scheibe = cv2.resize(scheibe, (breite, scheibe_hoehe), interpolation=cv2.INTER_AREA)
    leiste = np.full((40, breite, 3), 20, np.uint8)
    for s in schnitte:
        x = int(s / dauer * (breite - 1))
        leiste[24:40, max(0, x - 1):x + 2] = (40, 40, 230)
    marke = _schritt(dauer, 12)
    for t in np.arange(0, dauer, marke):
        x = int(t / dauer * (breite - 1))
        leiste[18:24, x] = (200, 200, 200)
        cv2.putText(leiste, f"{t:g}s", (x + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    pfad_scheibe = os.path.join(ordner, "zeitscheibe.png")
    schreibe_bild(pfad_scheibe, np.vstack([leiste, scheibe]))
    return {"bilder": len(bilder), "schritt_s": schritt, "gesamtbild": pfad_raster, "zeitscheibe": pfad_scheibe}


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__)
        sys.exit(1)
    schalter = next((s for s in ("--tiles", "--kacheln") if s in a), None)   # --kacheln: hidden alias
    kach = int(a[a.index(schalter) + 1]) if schalter else 80
    anker_datei = os.path.join(a[1], "anker.json")
    sch = []
    if os.path.exists(anker_datei):
        sch = [s["zeit"] if isinstance(s, dict) else s for s in json.load(open(anker_datei, encoding="utf-8")).get("schnitte", [])]
    print(gesamtbild(a[0], a[1], sch, kacheln=kach))
