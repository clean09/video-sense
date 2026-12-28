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

import bildstrom
import stuecke
from scripts.bilddatei import schreibe_bild
from scripts.videodatei import oeffne_video

SCHRITTE_S = [0.1, 0.2, 0.25, 0.5, 1, 2, 3, 5, 10, 15, 20, 30, 60]


def _schritt(dauer, kacheln):
    """Smallest round interval that yields at most `kacheln` frames."""
    for s in SCHRITTE_S:
        if dauer / s <= kacheln:
            return s
    return dauer / kacheln


def _ziel_nummern(dauer, fps, kacheln):
    """[frame number] of the tiles: the first frame from each target time on (within half a frame)."""
    nummern = []
    for ziel in np.arange(0, dauer, _schritt(dauer, kacheln)):
        k = max(0, int(np.ceil(ziel * fps - 0.5 - 1e-9)))
        nummern.append(max(k, nummern[-1] + 1) if nummern else k)    # one tile per frame at most
    return nummern


def kachel_nummern(dauer, fps, anzahl_bilder, kacheln=80):
    """The frames gesamtbild() shows by default, for a caller that decodes the video anyway."""
    return [k for k in _ziel_nummern(dauer, fps, kacheln) if k < anzahl_bilder]


def _uebersicht_datei(ordner):
    return os.path.join(str(ordner), "stuecke", "uebersicht.npz")


def speichere_uebersicht(video, ordner, fps, spalten, kacheln):
    """Keeps the middle column of every frame and the tile frames {number: picture} for the next gesamtbild()."""
    pfad = _uebersicht_datei(ordner)
    os.makedirs(os.path.dirname(pfad), exist_ok=True)
    nummern = sorted(kacheln)
    np.savez(pfad, kennung=stuecke.datei_kennung(str(video)), fps=fps, spalten=spalten,
             nummern=np.array(nummern, dtype=int), bilder=np.stack([kacheln[k] for k in nummern]))


def _lade_uebersicht(video, ordner, kacheln):
    """(fps, columns, {number: tile frame}) left by the analysis of this very file, else None. Used once."""
    pfad = _uebersicht_datei(ordner)
    try:
        with np.load(pfad) as d:
            if str(d["kennung"]) != stuecke.datei_kennung(str(video)):
                return None
            fps, spalten = float(d["fps"]), d["spalten"]
            bilder = dict(zip(d["nummern"].tolist(), d["bilder"]))
    except (OSError, ValueError, KeyError):
        return None
    if not all(k in bilder for k in kachel_nummern(len(spalten) / fps, fps, len(spalten), kacheln)):
        return None
    try:
        os.remove(pfad)
        os.rmdir(os.path.dirname(pfad))
    except OSError:
        pass
    return fps, spalten, bilder


def _dekodiere(video, ziel):
    """(columns, {number: tile frame}) from one pass over the video at 320 px."""
    spalten, bilder, k = [], {}, 0
    ziel = set(ziel)
    for block in bildstrom.bloecke(str(video), seite=320, block=64, genau=False):
        spalten.append(block.bgr[:, :, block.bgr.shape[2] // 2].copy())
        for bild in block.bgr:
            if k in ziel:
                bilder[k] = bild.copy()
            k += 1
    return (np.concatenate(spalten) if spalten else np.zeros((0, 1, 3), np.uint8)), bilder


def gesamtbild(video, ordner, schnitte=None, kacheln=80, spalten=10, kachel_breite=240, scheibe_hoehe=360, *, dauer=None):
    """Use the measured duration from anker when the container has no frame count."""
    os.makedirs(ordner, exist_ok=True)
    if dauer is not None and dauer <= 0:
        dauer = None
    from erleben import zeit
    fertig = _lade_uebersicht(video, ordner, kacheln)
    if fertig:
        fps, saeulen, alle = fertig
        dauer = len(saeulen) / fps
    else:
        cap, fps, n = oeffne_video(video, bis=dauer)
        cap.release()
        if n > 0 or dauer is None:
            dauer = n / fps
        if dauer <= 0:
            return None
        saeulen, alle = _dekodiere(video, _ziel_nummern(dauer, fps, kacheln))
    schritt = _schritt(dauer, kacheln)
    nummern = [k for k in _ziel_nummern(dauer, fps, kacheln) if k in alle]
    schnitte = sorted(schnitte or [])
    if not nummern:
        return None
    zeiten = [k / fps for k in nummern]
    h, b = alle[nummern[0]].shape[:2]
    bilder = [cv2.resize(alle[k], (kachel_breite, int(kachel_breite * h / b)), interpolation=cv2.INTER_AREA)
              for k in nummern]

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
    scheibe = saeulen.transpose(1, 0, 2)
    breite = min(2400, max(600, scheibe.shape[1]))
    # One direction at a time: INTER_AREA only averages when neither side grows.
    scheibe = cv2.resize(scheibe, (breite, scheibe.shape[0]), interpolation=cv2.INTER_AREA)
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
