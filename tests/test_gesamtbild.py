"""gesamtbild.py: both images are created, also in folders with umlauts.  Usage: python tests/test_gesamtbild.py"""
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import erleben
from gesamtbild import gesamtbild
from scripts.bilddatei import lese_bild

with tempfile.TemporaryDirectory() as t:
    video = str(Path(t) / "v.mp4")
    aus = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for k in range(20):
        bild = np.full((48, 64, 3), (200, 0, 0) if k < 10 else (0, 0, 200), np.uint8)
        bild[12:36, k:k + 12] = 255
        aus.write(bild)
    aus.release()
    for name in ("einfach", "Müller ß 東京"):
        ordner = Path(t) / name
        r = gesamtbild(video, str(ordner), [1.0])
        assert r["bilder"] >= 19, r
        for datei in ("gesamtbild.png", "zeitscheibe.png"):
            assert (ordner / datei).is_file(), f"{name}/{datei} is missing"
            assert lese_bild(ordner / datei) is not None

    # Without a frame count, OpenCV can report a successful seek but stay at frame 0.
    oeffnen = cv2.VideoCapture

    def ohne_bildzahl(pfad):
        cap = oeffnen(pfad)
        stream = Mock(wraps=cap)
        stream.get.side_effect = lambda key: anzahl if key == cv2.CAP_PROP_FRAME_COUNT else cap.get(key)
        stream.set.return_value = True
        return stream

    anker = {"szenen": [{"nr": 1, "start": 0, "ende": 2, "dauer": 2},
                        {"nr": 2, "start": 2, "ende": 4, "dauer": 2}]}
    for anzahl in (0, -276701161105643264):
        ordner = Path(t) / str(anzahl)
        with patch.object(cv2, "VideoCapture", side_effect=ohne_bildzahl) as capture:
            r = gesamtbild(video, str(ordner))
            assert r and r["bilder"] == 20, r
            for datei in ("gesamtbild.png", "zeitscheibe.png"):
                assert lese_bild(ordner / datei) is not None

            # With the measured duration, skip the extra pass to count frames.
            capture.reset_mock()
            r = gesamtbild(video, str(ordner), dauer=2.0)
            assert r and r["bilder"] == 20, r
            capture.assert_called_once()

            # Only the first section has frames. The second starts past EOF.
            zeilen = erleben.verborgene_bewegung(video, ordner, anker)
            assert "checked 1 sections" in zeilen[0], zeilen
            zeilen = erleben.verborgene_bewegung(video, ordner, {"szenen": anker["szenen"][1:]})
            assert "No sections checked" in zeilen[0], zeilen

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

print("gesamtbild: all good")
