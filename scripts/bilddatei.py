"""Read and write OpenCV images through Python's Unicode-aware file handling."""
from pathlib import Path

import cv2
import numpy as np


def schreibe_bild(pfad, bild, parameter=None):
    """Encode an image in memory and write it to the given path."""
    datei = Path(pfad)
    ok, daten = cv2.imencode(datei.suffix, bild, parameter or [])
    if not ok:
        raise OSError(f"Could not encode image: {datei}")
    datei.write_bytes(daten.tobytes())


def lese_bild(pfad, flags=cv2.IMREAD_COLOR):
    """Read an image from any path, returning None for an unreadable file."""
    try:
        daten = Path(pfad).read_bytes()
    except OSError:
        return None
    if not daten:
        return None
    return cv2.imdecode(np.frombuffer(daten, dtype=np.uint8), flags)
