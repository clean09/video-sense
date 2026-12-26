"""gesamtbild.py: beide Bilder entstehen, auch in Ordnern mit Umlauten.  Aufruf: python tests/test_gesamtbild.py"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gesamtbild import gesamtbild
from scripts.bilddatei import lese_bild

with tempfile.TemporaryDirectory() as t:
    video = str(Path(t) / "v.mp4")
    aus = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for k in range(20):
        aus.write(np.full((48, 64, 3), (200, 0, 0) if k < 10 else (0, 0, 200), np.uint8))
    aus.release()
    for name in ("einfach", "Müller ß 東京"):
        ordner = Path(t) / name
        r = gesamtbild(video, str(ordner), [1.0])
        assert r["bilder"] >= 19, r
        for datei in ("gesamtbild.png", "zeitscheibe.png"):
            assert (ordner / datei).is_file(), f"{name}/{datei} fehlt"
            assert lese_bild(ordner / datei) is not None

print("gesamtbild: alles in Ordnung")
