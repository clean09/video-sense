"""textbild.py on a generated video with known text.  Run: python tests/test_textbild.py"""
import json
import sys
import tempfile
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from textbild import COLOURS, events_from, load_engine, normalise, textbild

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


def ebenen_video(pfad):
    """3 s: the background (with a sign) moves left, one text stays put on top of it."""
    zufall = np.random.default_rng(1)
    welt = cv2.resize(zufall.integers(40, 160, (H // 12, (W + 360) // 12), np.uint8),
                      (W + 360, H), interpolation=cv2.INTER_CUBIC)
    welt = cv2.cvtColor(welt, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(welt, (380, 180), (900, 320), (200, 200, 200), -1)
    cv2.putText(welt, "CENTRAL STATION", (400, 270), cv2.FONT_HERSHEY_DUPLEX, 1.6, (20, 20, 20),
                3, cv2.LINE_AA)
    aus = cv2.VideoWriter(pfad, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert aus.isOpened()
    for k in range(3 * FPS):
        links = k * 100 // FPS
        bild = welt[:, links:links + W].copy()
        schreibe(bild, "DAILY UPDATE", 320, 470)
        aus.write(bild)
    aus.release()


def schraeg_video(pfad):
    """A line seen at an angle: tall on the left, low on the right."""
    flach = np.full((H, W, 3), 30, np.uint8)
    cv2.putText(flach, "OPEN ALL NIGHT", (80, 300), cv2.FONT_HERSHEY_DUPLEX, 3, (235,) * 3, 6,
                cv2.LINE_AA)
    ecken = np.float32([[60, 210], [800, 210], [800, 320], [60, 320]])
    ziel = np.float32([[60, 150], [800, 240], [800, 300], [60, 390]])
    bild = cv2.warpPerspective(flach, cv2.getPerspectiveTransform(ecken, ziel), (W, H),
                               borderMode=cv2.BORDER_REPLICATE)
    aus = cv2.VideoWriter(pfad, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert aus.isOpened()
    for _ in range(2 * FPS):
        aus.write(bild)
    aus.release()


def lies_bild(pfad):
    return cv2.imdecode(np.frombuffer(pfad.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


def pruefe_beleg(ordner, e, farbe):
    """The proof picture exists and its box outline has the layer colour where the text is."""
    if "proof_image" not in e:
        pruefe(False, f"kein Beleg-Bild: {e['text']}")
        return
    bild = lies_bild(ordner / e["proof_image"])
    pruefe(bild is not None and max(bild.shape[:2]) == 640, f"Beleg {e['proof_image']}")
    h, b = bild.shape[:2]
    ecken = np.array(e["quad"]) * (b, h)
    for a, z in zip(ecken, np.roll(ecken, -1, axis=0)):
        x, y = np.round((a + z) / 2).astype(int)
        nah = bild[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4].reshape(-1, 3).astype(int)
        pruefe((np.abs(nah - farbe).sum(axis=1) < 150).any(),
               f"Box-Rahmen fehlt bei {x},{y}: {e['text']}")
    mitte = ecken.mean(axis=0) / (b, h)
    pruefe(e["box"][0] < mitte[0] < e["box"][2] and e["box"][1] < mitte[1] < e["box"][3],
           f"Ecken passen nicht zur Box: {e}")


def pruefe_ebenen(engine, t):
    video, ziel = str(Path(t) / "e.mp4"), Path(t) / "Ebenen ä"
    ebenen_video(video)
    daten = textbild(video, ziel, engine=engine)
    fest = finde(daten["events"], "DAILY UPDATE")
    schild = finde(daten["events"], "CENTRAL STATION")
    if fest and schild:
        pruefe(fest["layer"] == "overlay", f"Overlay: {fest['layer']} {fest['layer_reasons']}")
        pruefe(schild["layer"] == "scene", f"Schild: {schild['layer']} {schild['layer_reasons']}")
        pruefe_beleg(ziel, fest, COLOURS["overlay"])
        pruefe_beleg(ziel, schild, COLOURS["scene"])
        x, y = (schild["box"][0] + schild["box"][2]) / 2, (schild["box"][1] + schild["box"][3]) / 2
        # The sign text is centred at world x ~ 590, y ~ 255 and moves 100 px per second.
        soll = (590 - 100 * schild["frame_time_s"]) / W
        pruefe(abs(x - soll) < 0.05 and abs(y - 255 / H) < 0.05,
               f"Beleg-Box falsch: {x:.2f},{y:.2f} statt {soll:.2f}")
    pruefe(lies_bild(ziel / "text_uebersicht.jpg") is not None, "Kontaktbogen fehlt")
    md = (ziel / "text.md").read_text(encoding="utf-8")
    pruefe("Layer is a measured guess" in md and "| Layer | Proof |" in md and ".jpg" in md,
           "text.md ohne Ebene/Beleg")

    video = str(Path(t) / "s.mp4")
    schraeg_video(video)
    daten = textbild(video, Path(t) / "schraeg", engine=engine)
    pruefe(bool(daten["events"]), "schraeger Text nicht gelesen")
    for e in daten["events"]:
        pruefe(e["layer"] != "overlay" or e["layer_confidence"] < 0.6,
               f"schraeger Text als Overlay: {e}")
        print("Schraeger Text:", e["layer"], e["layer_reasons"])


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

        pruefe_ebenen(engine, t)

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
