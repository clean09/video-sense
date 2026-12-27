"""textbild.py on a generated video with known text.  Run: python tests/test_textbild.py"""
import json
import sys
import tempfile
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from textbild import events_from, load_engine, normalise, textbild

FPS, W, H = 20, 960, 540
FEHLER, ANZAHL = [], [0]


def pruefe(ok, text):
    ANZAHL[0] += 1
    if not ok:
        FEHLER.append(text)
        print("FEHLER:", text)


def schreibe(bild, text, x, y, farbe=255):
    cv2.putText(bild, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, 1.6, (farbe,) * 3, 3, cv2.LINE_AA)


def video_bauen(pfad):
    aus = cv2.VideoWriter(pfad, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert aus.isOpened()
    for k in range(8 * FPS):
        t = k / FPS
        bild = np.full((H, W, 3), 30, np.uint8)
        if 0.5 <= t < 2.0:                      # A: top, static
            schreibe(bild, "MORNING COFFEE", 300, 80)
        if 2.0 <= t < 4.0:                      # B: moves from left to right
            schreibe(bild, "SLIDING TITLE", int(40 + (t - 2.0) * 240), 300)
        if 4.0 <= t < 6.0:                      # C: one more word every 0.4 s
            woerter = ["NOW", "YOU", "CAN", "SEE"][:int((t - 4.0) / 0.4) + 1]
            schreibe(bild, " ".join(woerter), 260, 470)
        if 6.0 <= t < 8.0:                      # D: fades in over 1.2 s
            schreibe(bild, "GOODNIGHT MOON", 300, 200, int(30 + 225 * min(1, (t - 6.0) / 1.2)))
        aus.write(bild)
    aus.release()


def finde(ereignisse, text):
    treffer = [e for e in ereignisse
               if SequenceMatcher(None, normalise(e["text"]), normalise(text)).ratio() >= 0.8]
    pruefe(len(treffer) == 1, f"{text}: {len(treffer)} Ereignisse statt 1: {ereignisse}")
    return treffer[0] if treffer else None


def pruefe_zeit_box(e, name, start, ende, box):
    pruefe(abs(e["start"] - start) <= 0.4, f"{name}: Start {e['start']} statt {start}")
    pruefe(abs(e["end"] - ende) <= 0.4, f"{name}: Ende {e['end']} statt {ende}")
    ist = e["box"]
    mitte = ((ist[0] + ist[2]) / 2, (ist[1] + ist[3]) / 2)
    pruefe(box[0] <= mitte[0] <= box[2] and box[1] <= mitte[1] <= box[3],
           f"{name}: Box {ist} liegt nicht in {box}")


def pruefe_sprecher():
    """Consecutive subtitles of one speaker are separate events (no OCR needed)."""
    def zeile(text):
        return [{"text": text, "score": 0.99, "contrast": 50.0, "box": [0.3, 0.88, 0.7, 0.93]}]

    texte = ["[ANNA]: ay", "[ANNA]: ay", "[ANNA]: really now", "[ANNA]: really now"]
    ereignisse = events_from([(k / 3, zeile(x)) for k, x in enumerate(texte)], 4 / 3)
    pruefe([e["text"] for e in ereignisse] == ["[ANNA]: ay", "[ANNA]: really now"],
           f"Untertitel mit Sprechernamen verschmolzen: {ereignisse}")


def main():
    pruefe_sprecher()
    engine = load_engine()
    if engine is None:
        print("textbild: OCR-Teil uebersprungen, RapidOCR fehlt (pip install -r requirements-ocr.txt)")
        return 1 if FEHLER else 0
    with tempfile.TemporaryDirectory() as t:
        video, ziel = str(Path(t) / "v.mp4"), Path(t) / "Müller 東京"
        video_bauen(video)
        ziel.mkdir()
        (ziel / "anker.json").write_text(json.dumps({"schnitte": [2.0, 4.0]}), encoding="utf-8")
        daten = textbild(video, ziel, engine=engine)
        ereignisse = daten["events"]
        pruefe(json.loads((ziel / "text.json").read_text(encoding="utf-8")) == daten, "text.json")
        md = (ziel / "text.md").read_text(encoding="utf-8")
        pruefe("authoritative" in md and "MORNING" in md, "text.md")
        pruefe(daten["ocr_calls"] < daten["frames_sampled"],
               "unveraenderte Bilder werden nicht uebersprungen")

        a = finde(ereignisse, "MORNING COFFEE")
        if a:
            pruefe_zeit_box(a, "A", 0.5, 2.0, (0.35, 0.0, 0.65, 0.2))
            pruefe(a["appears"] == "at once", f"A: {a['appears']}")
        b = finde(ereignisse, "SLIDING TITLE")
        if b:
            pruefe_zeit_box(b, "B", 2.0, 4.0, (0.0, 0.45, 1.0, 0.62))
            pruefe(b["appears"] == "moves", f"B: {b['appears']}")
            pruefe("box_end" in b and b["box_end"][0] - b["box_start"][0] > 0.3, f"B: Weg {b}")
        c = finde(ereignisse, "NOW YOU CAN SEE")
        if c:
            pruefe_zeit_box(c, "C", 4.0, 6.0, (0.25, 0.75, 0.65, 0.92))
            pruefe(c["appears"] == "word by word", f"C: {c['appears']}")
        d = finde(ereignisse, "GOODNIGHT MOON")
        if d:
            # Faint text is only readable a little after the fade begins.
            pruefe_zeit_box(d, "D", 6.2, 8.0, (0.35, 0.25, 0.65, 0.42))
            pruefe(d["appears"] in ("fades in", "unknown"), f"D: {d['appears']}")
            print("D (Einblenden) erkannt als:", d["appears"])
        pruefe(len(ereignisse) == 4, f"4 Ereignisse erwartet: {[e['text'] for e in ereignisse]}")

        leer = str(Path(t) / "leer.mp4")
        aus = cv2.VideoWriter(leer, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 48))
        for _ in range(FPS):
            aus.write(np.zeros((48, 64, 3), np.uint8))
        aus.release()
        pruefe(textbild(leer, Path(t) / "leer", engine=engine)["events"] == [], "leeres Video")
    print(f"textbild: {ANZAHL[0]} Pruefungen, {len(FEHLER)} fehlgeschlagen")
    return 1 if FEHLER else 0


if __name__ == "__main__":
    sys.exit(main())
