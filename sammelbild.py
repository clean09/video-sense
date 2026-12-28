"""One overview picture for an AI reader: the moments that matter, each with its time.

Writes sammelbild.jpg: frames at the striking moments, at moments with on-screen text and at scene starts
(filled up with evenly spaced frames), in time order, plus the close-up of a hidden shape if there is one.
It stays within 1.2 megapixels and a long edge of 1568 px, so one look costs an AI little.

erleben.py chooses the moments; this module only draws them.
"""
import math
import os

import cv2
import numpy as np

import bildstrom
from erleben import zeit
from scripts.bilddatei import lese_bild, schreibe_bild
from scripts.videodatei import oeffne_video

DATEI = "sammelbild.jpg"
MAX_KANTE = 1568
MAX_PIXEL = 1_200_000
KACHELN_HOCH, KACHELN_QUER = 15, 16       # portrait / landscape video
BILD_SEITE = 640                          # long side of the fetched frames: more than a tile needs
SCHRIFT, KOPF = 22, 26                    # height of the caption under a frame and of the title line
GELB, WEISS, GRUND = (60, 220, 250), (235, 235, 235), (24, 24, 24)


def waehle_zeiten(dauer, punkte, texte, szenen, anzahl):
    """[(seconds, tags)] in time order: `punkte` [(t, tag)] first, then `texte` [t] (tag "text"), then the scene
    starts [(nr, start, duration)] spread over the video, then evenly spaced frames. Moments closer than the gap
    are one frame, but a frame is only labelled with a scene that it lies in."""
    gewaehlt = []                          # [seconds, [tags]]
    abstand = max(0.4, min(1.0, dauer / (2 * anzahl)))

    def nimm(t, tag, von=0.0, bis=math.inf):     # von..bis: a frame may only take this tag within these
        # A shot of one or two frames at the very end starts after dauer - 0.05: stay inside it.
        t = max(min(max(0.0, float(t)), max(0.0, dauer - 0.05)), von)
        nah = next((g for g in gewaehlt if abs(g[0] - t) < abstand and von <= g[0] < bis), None)
        if nah is None:
            if len(gewaehlt) < anzahl:
                gewaehlt.append([t, [tag] if tag else []])
        elif tag and tag not in nah[1]:
            nah[1].append(tag)

    for t, tag in punkte:
        nimm(t, tag)
    for t in texte[:anzahl // 3]:
        nimm(t, "text")
    # 0.02 s before the next cut the frame that gets drawn can already belong to the next scene
    anfaenge = [(start + min(0.4, laenge / 2), f"scene {nr}", start, start + laenge - 0.02)
                for nr, start, laenge in szenen]
    frei = anzahl - len(gewaehlt)
    if len(anfaenge) > frei > 1:           # spread evenly, first and last included
        anfaenge = [anfaenge[round(i * (len(anfaenge) - 1) / (frei - 1))] for i in range(frei)]
    for anfang in anfaenge:
        nimm(*anfang)
    n = min(anzahl, max(2, int(dauer / abstand)))
    for i in range(n):
        nimm((i + 0.5) * dauer / n, None)
    return [(t, tags) for t, tags in sorted(gewaehlt)]


def _raster(n, seite, extra):
    """(columns, tile width, tile height) with the largest tiles that keep the canvas within the limits."""
    bestes = (1, 0, 0)
    for spalten in range(1, n + 1):
        zeilen = math.ceil(n / spalten)
        for tb in range(MAX_KANTE // spalten, bestes[1], -1):
            th = round(tb / seite)
            breite, hoehe = spalten * tb, zeilen * (th + SCHRIFT) + KOPF + extra(spalten * tb)
            if hoehe <= MAX_KANTE and breite * hoehe <= MAX_PIXEL:
                bestes = (spalten, tb, th)
                break
    return bestes


def _lies_bilder(video, zeiten, fps):
    """The frames at the given times (sorted), each fetched on its own: the video is not read as a whole."""
    bilder = bildstrom.bilder_bei(str(video), [max(0.0, t - 0.5 / fps) for t in zeiten], seite=BILD_SEITE)
    for i, t in enumerate(zeiten):
        for zurueck in (0.05, 0.25, 1.0):          # behind the last frame: the nearest one before it
            if bilder[i] is not None:
                break
            bilder[i] = bildstrom.bilder_bei(str(video), [max(0.0, t - zurueck)], seite=BILD_SEITE)[0]
    letzte = None
    for i, bild in enumerate(bilder):
        letzte = bild if bild is not None else letzte
        bilder[i] = letzte                 # the container promised more than it holds
    return [] if letzte is None else bilder

def _schreibe(bild, text, x, y, farbe, breite):
    groesse = 0.46
    while groesse > 0.3 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, groesse, 1)[0][0] > breite - 8:
        groesse -= 0.02
    cv2.putText(bild, text, (x + 4, y), cv2.FONT_HERSHEY_SIMPLEX, groesse, farbe, 1, cv2.LINE_AA)


def sammelbild(video, ordner, dauer, punkte=(), texte=(), szenen=(), verborgen=None, kopf="", anzahl=None):
    """Write <ordner>/sammelbild.jpg and return its path, or None if no frame can be read.
    verborgen: (close-up image path, caption) of a hidden shape."""
    cap, fps, _ = oeffne_video(video, bis=dauer)
    breite0, hoehe0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    if dauer <= 0 or breite0 <= 0 or hoehe0 <= 0:
        return None
    anzahl = anzahl or (KACHELN_HOCH if hoehe0 > breite0 else KACHELN_QUER)
    auswahl = waehle_zeiten(dauer, list(punkte), list(texte), list(szenen), anzahl)
    bilder = _lies_bilder(video, [t for t, _ in auswahl], fps)
    if not bilder:
        return None
    nah = lese_bild(verborgen[0]) if verborgen and verborgen[0] else None

    def band_hoehe(breite):                # the close-up takes at most a quarter of the picture
        if nah is None:
            return 0
        f = min(breite / nah.shape[1], 0.25 * MAX_PIXEL / breite / nah.shape[0])
        return round(nah.shape[0] * f) + SCHRIFT

    seite = bilder[0].shape[1] / bilder[0].shape[0]
    spalten, tb, th = _raster(len(bilder), seite, band_hoehe)
    if not tb:
        return None
    breite = spalten * tb
    oben = KOPF + band_hoehe(breite)
    bild = np.full((oben + math.ceil(len(bilder) / spalten) * (th + SCHRIFT), breite, 3), GRUND, np.uint8)
    _schreibe(bild, kopf, 0, 18, WEISS, breite)
    if nah is not None:
        h = band_hoehe(breite) - SCHRIFT
        b = min(breite, round(nah.shape[1] * h / nah.shape[0]))
        _schreibe(bild, verborgen[1], 0, KOPF + 15, GELB, breite)
        bild[KOPF + SCHRIFT:KOPF + SCHRIFT + h, :b] = cv2.resize(nah, (b, h), interpolation=cv2.INTER_AREA)
    for i, ((t, tags), frame) in enumerate(zip(auswahl, bilder)):
        x, y = i % spalten * tb, oben + i // spalten * (th + SCHRIFT)
        bild[y:y + th, x:x + tb - 2] = cv2.resize(frame, (tb - 2, th), interpolation=cv2.INTER_AREA)
        wichtig = any(tag.isupper() for tag in tags)
        _schreibe(bild, "  ".join([zeit(t), *tags]), x, y + th + 15, GELB if wichtig else WEISS, tb)
    pfad = os.path.join(str(ordner), DATEI)
    schreibe_bild(pfad, bild, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return pfad
