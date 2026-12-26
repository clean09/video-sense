"""gesamtbild.py: beide Bilder entstehen, auch in Ordnern mit Umlauten.  Aufruf: python tests/test_gesamtbild.py"""
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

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

    minuten_video = str(Path(t) / "minute.mp4")
    fps = 30000 / 1001
    aus = cv2.VideoWriter(minuten_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    assert aus.isOpened()
    bild = np.zeros((48, 64, 3), np.uint8)
    for _ in range(round(fps * 61)):
        aus.write(bild)
    aus.release()

    with patch.object(cv2, "putText", wraps=cv2.putText) as put_text:
        gesamtbild(minuten_video, str(Path(t) / "minute"), kachel_breite=64, scheibe_hoehe=48)
    etiketten = [call.args[1] for call in put_text.call_args_list if call.args[2] == (6, 20)]
    assert "1:00.0" in etiketten, etiketten[-4:]
    assert not any(text.endswith(":60.0") for text in etiketten)

print("gesamtbild: alles in Ordnung")
