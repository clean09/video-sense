# -*- coding: utf-8 -*-
"""Camera model of anker.py on synthetic clips with known motion (runs without pytest)."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import anker  # noqa: E402

W, H, FPS, N = 128, 72, 30, 60
ergebnisse = []


def pruefe(name, bedingung, detail=""):
    ergebnisse.append((name, bool(bedingung)))
    print(("OK    " if bedingung else "FEHLER"), name, detail)


def textur(seed=3):
    rng = np.random.default_rng(seed)
    t = cv2.resize(rng.integers(0, 256, (90, 120), dtype=np.uint8), (480, 360), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)


def bild(t, dx=0.0, dy=0.0, skala=1.0, grad=0.0):
    """Cut a W x H view out of texture t; dx/dy move the content, grad > 0 turns it clockwise."""
    m = cv2.getRotationMatrix2D((240, 180), -grad, skala)
    m[:, 2] += (W / 2 - 240 + dx, H / 2 - 180 + dy)
    return cv2.warpAffine(t, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def messe(frames, fps=FPS):
    klein = np.stack(frames)
    bew = anker.berechne_bewegung(klein, fps, [(0, len(klein))])
    anker.fuelle_ungueltige(bew)
    art, tsp = anker.bestimme_kamera(bew)
    zeit = len(klein) / fps
    return art, bew, anker.kamera_abschnitte(bew, art, tsp, [(0.0, zeit)])


def nur(art, name):
    return art.count(name) >= 0.9 * len(art)


def main():
    t = textur()

    art, bew, ab = messe([bild(t, dx=-0.6 * i) for i in range(N)])
    pruefe("pure pan: schwenk", nur(art, "schwenk"), str(set(art)))
    pruefe("pure pan: camera moves right", ab[0]["richtung"] == "rechts", str(ab[0]))
    pruefe("pure pan: speed within 10 %", abs(ab[0]["schwenk_x"] - 0.6 * FPS / W) < 0.1 * 0.6 * FPS / W,
           str(ab[0]["schwenk_x"]))
    pruefe("pure pan: high confidence", ab[0]["vertrauen"] > 0.8, str(ab[0]["vertrauen"]))

    art, bew, ab = messe([bild(t, skala=1.008 ** i) for i in range(N)])
    pruefe("zoom: zoom in", nur(art, "zoom") and ab[0]["richtung"] == "ein", str((set(art), ab[0])))
    pruefe("zoom: rate within 20 %", abs(ab[0]["zoom_rate"] - 0.24) < 0.05, str(ab[0]["zoom_rate"]))

    art, bew, ab = messe([bild(t, grad=0.6 * i) for i in range(N)])
    pruefe("rotation: drehung", nur(art, "drehung"), str(set(art)))
    pruefe("rotation: camera rolls counter-clockwise, 18 deg/s",
           ab[0]["richtung"] == "ccw" and abs(ab[0]["drehung_grad_s"] + 18) < 3, str(ab[0]))

    # 3.5 Hz handheld shake, amplitude 2.5 px (labels are sampled at 10 Hz, so 5 Hz is the limit)
    frames = [bild(t, dx=2.5 * np.sin(2 * np.pi * 3.5 * i / FPS), dy=0.5 * np.cos(2 * np.pi * 3.5 * i / FPS))
              for i in range(N)]
    art, bew, ab = messe(frames)
    pruefe("shake: wackeln", art.count("wackeln") >= 0.6 * len(art), str(art))
    hz, staerke = anker.wackel_werte(np.stack(frames), FPS, 0, N)
    pruefe("shake: about 3.5 Hz", abs(hz - 3.5) <= 0.6, str(hz))
    pruefe("shake: strength matches amplitude", 0.010 < staerke < 0.020, str(staerke))

    # flat graphic: a few solid shapes, nothing moves but one growing bar
    frames = []
    for i in range(N):
        f = np.full((H, W, 3), (40, 30, 20), np.uint8)
        cv2.putText(f, "TITLE", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.rectangle(f, (8, 50), (20 + i, 58), (40, 200, 255), -1)
        frames.append(f)
    art, bew, ab = messe(frames)
    pruefe("flat graphic: no camera motion", set(art) == {"stand"}, str(set(art)))
    pruefe("flat graphic: confidence is null with a reason, not 0.0",
           ab[0]["vertrauen"] is None and ab[0]["grund"] == "solid background", str(ab[0]))

    art, bew, ab = messe([np.full((H, W, 3), 60, np.uint8)] * N)
    pruefe("single colour: stand, confidence null, no texture",
           set(art) == {"stand"} and ab[0]["vertrauen"] is None and ab[0]["grund"] == "no texture", str(ab[0]))

    hg = bild(t)
    patch = textur(11)[:28, :28]
    frames = []
    for i in range(N):
        f = hg.copy()
        f[20:48, 5 + i:33 + i] = patch
        frames.append(f)
    art, bew, ab = messe(frames)
    pruefe("object on static textured ground: stand", nur(art, "stand"), str(set(art)))

    # soft, untextured ground (a lit wall): nothing but the object can be tracked
    wand = np.repeat(np.linspace(40, 110, W, dtype=np.uint8)[None, :], H, axis=0)
    for name, grund, soll in (("soft wall: uncertain, not schwenk", cv2.cvtColor(wand, cv2.COLOR_GRAY2BGR), "uncertain"),
                              ("solid canvas: stand", np.full((H, W, 3), 60, np.uint8), "stand")):
        frames = []
        for i in range(N):
            f = grund.copy()
            f[20:48, 5 + i:33 + i] = patch
            frames.append(f)
        art, bew, ab = messe(frames)
        pruefe("single textured object on " + name, nur(art, soll), str(set(art)))

    # 16:9 footage in a portrait frame: the black bars must not hide the pan
    frames = []
    for i in range(N):
        f = np.zeros((128, 72, 3), np.uint8)
        f[44:84] = bild(t, dx=-0.6 * i)[16:56, 28:100]
        frames.append(f)
    art, bew, ab = messe(frames)
    pruefe("letterboxed pan: schwenk", nur(art, "schwenk"), str(set(art)))

    rng = np.random.default_rng(5)
    art, bew, ab = messe([cv2.cvtColor(rng.integers(0, 256, (H, W), dtype=np.uint8), cv2.COLOR_GRAY2BGR)
                          for _ in range(N)])
    pruefe("pure noise: uncertain", nur(art, "uncertain"), str(set(art)))

    # animation on 2s: every picture of the pan is shown twice, sampled at 20 frames per second
    frames = [bild(t, dx=-1.8 * (i // 2)) for i in range(N)]
    art, bew, ab = messe(frames, fps=20)
    pruefe("pan on 2s: schwenk, not stand", nur(art, "schwenk"), str(set(art)))
    soll = 1.8 * 10 / W
    pruefe("pan on 2s: speed within 10 %", abs(ab[0]["schwenk_x"] - soll) < 0.1 * soll, str(ab[0]["schwenk_x"]))

    art, bew, ab = messe([bild(t)] * N)
    pruefe("still image: stand", set(art) == {"stand"}, str(set(art)))

    schlecht = [n for n, ok in ergebnisse if not ok]
    print("\n%d checks, %d failed" % (len(ergebnisse), len(schlecht)))
    return 1 if schlecht else 0


if __name__ == "__main__":
    sys.exit(main())
