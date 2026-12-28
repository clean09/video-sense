# -*- coding: utf-8 -*-
"""Cut detection of anker.py on synthetic clips: flash, whip pan, zoom, jump cut, cut (runs without pytest)."""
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


def textur(seed, cell=6):
    """Blocky random picture, larger than the frame so that the camera can move over it."""
    rng = np.random.default_rng(seed)
    t = cv2.resize(rng.integers(20, 200, (600 // cell, 900 // cell), dtype=np.uint8), (900, 600),
                   interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)


def bild(t, dx=0.0, scale=1.0):
    """W x H view of texture t; dx moves the camera right, scale > 1 zooms in."""
    m = cv2.getRotationMatrix2D((450, 300), 0, scale)
    m[:, 2] += (W / 2 - 450 - dx * scale, H / 2 - 300)
    return cv2.warpAffine(t, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def schnitte(frames):
    return anker.erkenne_schnitte(np.stack(frames), FPS)[0]


def person(wall, x, seed=11):
    """A textured figure (head and body) in front of a fixed wall."""
    f = bild(wall).copy()
    skin = bild(textur(seed, 3))
    mask = np.zeros((H, W), np.uint8)
    cv2.circle(mask, (x, 28), 14, 255, -1)
    cv2.rectangle(mask, (x - 24, 40), (x + 24, H), 255, -1)
    f[mask > 0] = cv2.convertScaleAbs(skin, alpha=0.6, beta=90)[mask > 0]
    return f


def main():
    a, b = bild(textur(1)), bild(textur(2))

    pruefe("real cut", schnitte([a] * 30 + [b] * 30) == [30], str(schnitte([a] * 30 + [b] * 30)))

    bright = cv2.convertScaleAbs(a, alpha=1.3, beta=45)
    got = schnitte([a] * 30 + [bright] * 4 + [a] * 26)
    pruefe("light flash on the same picture: no cut", got == [], str(got))
    got = schnitte([a] * 30 + [bright] * 30)
    pruefe("lights switched on: no cut", got == [], str(got))

    white = np.full_like(a, 250)
    got = schnitte([a] * 30 + [white] * 3 + [a] * 27)
    pruefe("full white flash that returns: no cut", got == [], str(got))
    got = schnitte([a] * 30 + [white] * 3 + [b] * 27)
    pruefe("white flash into another picture: still a cut", len(got) == 1 and 30 <= got[0] <= 33, str(got))

    wide = textur(3)
    pan = [bild(wide)] * 20 + [bild(wide, dx=25 * i) for i in range(1, 9)] + [bild(wide, dx=200)] * 20
    got = schnitte(pan)
    pruefe("whip pan: no cut", got == [], str(got))
    zoom = [bild(wide)] * 20 + [bild(wide, scale=1.15 ** i) for i in range(1, 9)] + [bild(wide, scale=1.15 ** 8)] * 20
    got = schnitte(zoom)
    pruefe("fast zoom: no cut", got == [], str(got))

    wall = textur(4, 9)
    got = schnitte([person(wall, 40)] * 30 + [person(wall, 80)] * 30)
    pruefe("jump cut in front of the same wall", got == [30], str(got))

    popup = bild(wall).copy()
    popup[44:68, 8:56] = bild(textur(5, 3))[44:68, 8:56]
    got = schnitte([bild(wall)] * 30 + [popup] * 30)
    pruefe("one graphic popping up: no cut", got == [], str(got))

    fehler = [name for name, ok in ergebnisse if not ok]
    print("\n%d/%d OK" % (len(ergebnisse) - len(fehler), len(ergebnisse)))
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
