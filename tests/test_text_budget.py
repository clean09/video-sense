"""Time budget and parallel reading of textbild.py, with a stand-in OCR engine.
Run: python tests/test_text_budget.py
"""
import json
import random
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import erleben
import textbild

FPS, W, H = 10, 640, 360
WORDS = "APPLE BRICK CLOUD DRUM EMBER FJORD GLOVE HONEY".split()
FEHLER, ANZAHL = [], [0]


def pruefe(ok, text):
    ANZAHL[0] += 1
    if not ok:
        FEHLER.append(text)
        print("FEHLER:", text)


class Ersatz:
    """Finds white bars; their length is the "text". Waits a random moment, so that parallel
    calls finish out of order."""

    def __init__(self, dauer=0.0):
        self.dauer = dauer

    def __call__(self, image, use_det=True, use_cls=False, use_rec=True):
        time.sleep(self.dauer + random.random() * 0.002)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if use_det:
            found = cv2.findContours((gray > 200).astype(np.uint8), cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_SIMPLE)[0]
            boxes = []
            for x, y, w, h in sorted(map(cv2.boundingRect, found)):
                boxes.append([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
            return SimpleNamespace(boxes=np.float32(boxes) if boxes else None)
        word = WORDS[round((image.shape[1] - 101) / 40) % len(WORDS)]
        return SimpleNamespace(txts=[word], scores=[0.99])


def video_bauen(pfad, sekunden=20):
    aus = cv2.VideoWriter(pfad, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert aus.isOpened()
    for k in range(sekunden * FPS):
        bild = np.full((H, W, 3), 30, np.uint8)
        nummer = k // (2 * FPS)                    # another bar every 2 s
        cv2.rectangle(bild, (60, 100), (160 + 40 * (nummer % 8), 140), (255,) * 3, -1)
        cv2.circle(bild, (20 + 7 * k % 600, 300), 5, (120,) * 3, -1)
        aus.write(bild)
    aus.release()


def kleines_video(pfad, sichtbar=lambda k: True, sekunden=10):
    """1280x720 with one small line (16 px high), and a moving shape so every sample is read."""
    aus = cv2.VideoWriter(pfad, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (1280, 720))
    assert aus.isOpened()
    for k in range(sekunden * FPS):
        bild = np.full((720, 1280, 3), 30, np.uint8)
        if sichtbar(k):
            cv2.rectangle(bild, (100, 100), (260, 116), (255,) * 3, -1)
        cv2.rectangle(bild, (100 + 7 * k, 500), (300 + 7 * k, 600), (120,) * 3, -1)
        aus.write(bild)
    aus.release()


def pruefe_kleindruck(t):
    """Small print is read less often only when the budget runs short, and stays in every
    sample: also right after cuts and as soon as it appears."""
    video = str(Path(t) / "klein.mp4")
    kleines_video(video)
    rufe = []
    original = textbild.small_print

    def zaehlen(*args, **kw):
        rufe.append(1)
        return original(*args, **kw)

    def lesen(pfad, schnitte=(), budget=None, workers=1):
        del rufe[:]
        ab = []
        samples = textbild.sample_video(pfad, Ersatz(), 3.0, list(schnitte), workers=workers,
                                        budget_s=budget, thinned=ab)[0]
        return samples, len(rufe), ab

    alt = textbild.LONG_S, textbild.pace
    textbild.small_print = zaehlen
    try:
        samples, oft, ab = lesen(video)
        pruefe(oft >= 25 and not ab, f"kurz: Kacheln immer: {oft}")
        textbild.LONG_S = 5.0
        samples, n, ab = lesen(video)
        pruefe(n >= 25 and not ab, f"lang, genug Zeit: nichts wird ausgelassen: {n}")
        # The budget "runs short" from the start, without changing the sample spacing much.
        textbild.pace = lambda step, *a: step * 1.02
        samples, n, ab = lesen(video)
        pruefe(3 <= n <= 7 and ab == [0.0], f"knapp: Kacheln seltener: {n}, ab {ab}")
        pruefe(all(len(f) == 1 for _, f in samples), "Zeile in jeder Probe")
        schnitte = [1.3 * k for k in range(1, 8)]
        for workers in (1, 4):
            samples, n, _ = lesen(video, schnitte, workers=workers)
            fehlt = [round(z, 2) for z, f in samples if not f]
            pruefe(not fehlt and 7 <= n <= 14, f"nach Schnitten fehlt die Zeile: {fehlt}, {n}")
        ohne = str(Path(t) / "ohne-klein.mp4")
        kleines_video(ohne, lambda k: False)
        samples, n, ab = lesen(ohne)
        pruefe(not ab, f"ohne Kleindruck kein Hinweis: {ab}")
        spaet = str(Path(t) / "spaet.mp4")
        kleines_video(spaet, lambda k: k >= 33)
        samples = lesen(spaet)[0]
        fehlt = [round(z, 2) for z, f in samples if z > 3.34 and not f]
        pruefe(not fehlt, f"neu erschienene Zeile fehlt: {fehlt}")
    finally:
        textbild.LONG_S, textbild.pace = alt
        textbild.small_print = original


def lauf(video, ziel, **kw):
    samples, dauer, rufe = textbild.sample_video(video, Ersatz(), 3.0, [4.0, 9.0], **kw)
    for _, funde in samples:
        for d in funde:
            d.pop("thumb")
    return samples, dauer, rufe


def pruefe_tempo():
    pruefe(textbild.parallel_plan(2) == (1, 2), "2 Kerne: ein Leser")
    pruefe(textbild.parallel_plan(12) == (6, 2), "12 Kerne: 6 Leser mit 2 Faeden")
    n, m = textbild.PACE_AFTER, textbild.MAX_EVERY
    pruefe(textbild.pace(1.0, 50.0, n - 1, 1000, 300, 1000) == 1.0, "erst messen, dann bremsen")
    pruefe(textbild.pace(1.0, 10.0, 200, 1000, 300, 1000) == 1.0, "genug Zeit: nichts aendern")
    # 200 samples in 100 s are 0.5 s each; 1000 s of video, 125 s left -> 4 s apart.
    pruefe(abs(textbild.pace(1.0, 100.0, 200, 1000, 300, 2000) - 4.0) < 1e-9, "Abstand aus Tempo")
    # Reading share used up: the same spacing for all of the rest, not MAX_EVERY at once.
    rest = [textbild.pace(1.0, 100.0, 1000, links, 100, 1000) for links in (400, 200, 50)]
    pruefe(all(abs(r - 10.0) < 1e-9 for r in rest), f"Anteil weg: gleichmaessig: {rest}")
    pruefe(textbild.pace(1.0, 400.0, 200, 1000, 300, 1000) == m, "viel zu langsam: groesster Abstand")
    pruefe(textbild.pace(40.0, 400.0, 200, 1000, 300, 1000) == 40.0, "nie dichter als verlangt")
    grob = []
    textbild.note_step(grob, 10.0, 0.33, 0.33)
    for t in (100.0, 102.0, 104.0):
        textbild.note_step(grob, t, 2.0, 0.33)
    textbild.note_step(grob, 106.0, 8.0, 0.33)
    pruefe(grob == [{"start": 100.0, "end": 106.0, "every_s": 2.0},
                    {"start": 106.0, "end": 114.0, "every_s": 8.0}], f"Bereiche: {grob}")
    satz = textbild.reading_note({"coarse": grob})
    pruefe("1:40-1:46 every 2 s" in satz and "1:46-1:54 every 8 s" in satz, satz)
    viele = [{"start": 100.0 * k, "end": 100.0 * k + (50 if k < 6 else 10), "every_s": 2.0 + (k == 7)}
             for k in range(8)]
    satz = textbild.reading_note({"coarse": viele})
    pruefe("and 2 shorter ranges between 10:00 and 11:50 (every 2-3 s)" in satz, satz)


def pruefe_schalter():
    """--budget / --text-budget, and a coarse result in the cache."""
    for wert in ("-1", "nan"):
        for aufruf in (lambda: textbild.main(["v.mp4", "aus", "--budget", wert]),
                       lambda: erleben.parse_args(["v.mp4", "--text-budget", wert])):
            try:
                aufruf()
                pruefe(False, f"{wert} angenommen")
            except SystemExit as e:
                pruefe(e.code == 2, f"{wert}: {e.code}")
    try:
        textbild.textbild("v.mp4", "aus", budget_s=-1)
        pruefe(False, "textbild() nimmt -1")
    except ValueError:
        pruefe(True, "")
    pruefe(erleben.parse_args(["v.mp4", "--text-budget", "0"]).text_budget == 0, "--text-budget 0")

    with tempfile.TemporaryDirectory() as t:
        for name in ("anker.json", "zeitachse.png", "text.json", "text.md"):
            (Path(t) / name).write_text("{}", encoding="utf-8")
        optionen = {"motion": False, "text": True}

        def treffer(grob, damals, jetzt):
            erleben.schreibe_cache(t, "k", optionen, "v", text_grob=grob, textbudget=damals)
            return erleben.lies_cache(t, "k", optionen, "v", jetzt) is not None

        pruefe(all(treffer(False, None, b) for b in (None, 0, 5)), "vollstaendig: immer wiederverwenden")
        pruefe(treffer(True, None, None) and treffer(True, 600, 600) and treffer(True, 600, 300),
               "grob: gleiches oder engeres Budget")
        pruefe(not any(treffer(True, damals, jetzt) for damals, jetzt in
                       ((None, 0), (600, 0), (600, 1200), (600, None), (None, 600))),
               "grob: ohne Grenze oder mehr Zeit liest neu")


def pruefe_zeile():
    """usual_lane is vectorised; compare it with the plain definition."""
    zufall = random.Random(3)
    ereignisse = []
    for k in range(400):
        x, y = zufall.choice([0.1, 0.3, 0.32, 0.6]), zufall.choice([0.1, 0.5, 0.52, 0.85])
        x, y = x + zufall.random() * 0.05, y + zufall.random() * 0.02
        ereignisse.append({"box": [x, y, x + 0.2, y + 0.05 + zufall.random() * 0.02],
                           "text": f"line {zufall.randrange(30)}"})

    def same(a, b):
        ha, hb = a[3] - a[1], b[3] - b[1]
        return (abs(a[1] + a[3] - b[1] - b[3]) / 2 <= 0.025 and abs(ha - hb) <= 0.25 * max(ha, hb)
                and abs(a[0] + a[2] - b[0] - b[2]) / 2 <= 0.08)

    spuren = [[e for e in ereignisse if same(s["box"], e["box"])] for s in ereignisse]
    spuren = [s for s in spuren if len({textbild.words_of(e["text"]) for e in s}) >= 4]
    soll = {id(e) for e in max(spuren, key=len)}
    pruefe(textbild.usual_lane(ereignisse) == soll, "uebliche Zeile wie ohne numpy")
    pruefe(textbild.usual_lane([]) == set(), "keine Ereignisse")


def main():
    pruefe_tempo()
    pruefe_schalter()
    pruefe_zeile()
    with tempfile.TemporaryDirectory() as t:
        video = str(Path(t) / "v.mp4")
        pruefe_kleindruck(t)
        video_bauen(video)
        einer = lauf(video, t, workers=1)
        viele = lauf(video, t, workers=4)
        pruefe(einer == viele, "parallel und nacheinander lesen das Gleiche")
        pruefe(einer[2] < len(einer[0]) and len(einer[0]) >= 60, f"Bilder/Rufe: {einer[2]}")

        daten = textbild.textbild(video, Path(t) / "kurz", engine=Ersatz())
        pruefe("coarse" not in daten and daten["frames_sampled"] >= 60, "kurz: alles gelesen")
        pruefe(len(daten["events"]) == 10, f"Balken: {[e['text'] for e in daten['events']]}")

        alt = textbild.PACE_AFTER, textbild.LONG_S
        try:
            textbild.PACE_AFTER = 5
            knapp = textbild.textbild(video, Path(t) / "knapp", engine=Ersatz(0.1), budget_s=1.0)
            pruefe(knapp.get("coarse") and knapp["frames_sampled"] < 40,
                   f"Zeitbudget: {knapp['frames_sampled']} Bilder, {knapp.get('coarse')}")
            pruefe(all(e["appears"] not in ("at once", "fades in") for e in knapp["events"]
                       if e["start"] > 6), "bei grobem Abstand keine Aussage zum Einblenden")
            md = (Path(t) / "knapp" / "text.md").read_text(encoding="utf-8")
            pruefe("sampled further apart" in md, "text.md nennt die Luecken")
            bericht = "\n".join(erleben.text_zeilen(knapp, Path(t) / "knapp"))
            pruefe("text was not read continuously" in bericht, "Bericht nennt die Luecken")
            gespeichert = json.loads((Path(t) / "knapp" / "text.json").read_text(encoding="utf-8"))
            pruefe(gespeichert["coarse"] == knapp["coarse"], "text.json: coarse")

            ohne = textbild.textbild(video, Path(t) / "ohne", engine=Ersatz(), budget_s=0)
            pruefe("coarse" not in ohne and ohne["frames_sampled"] >= 60, "budget 0: ohne Grenze")

            textbild.LONG_S = 10.0    # a "long" video gets the budget by default
            alt_budget = textbild.BUDGET_S
            textbild.BUDGET_S = 1.0
            lang = textbild.textbild(video, Path(t) / "lang", engine=Ersatz(0.1))
            textbild.BUDGET_S = alt_budget
            pruefe(lang.get("coarse") and "small_print_every_s" not in lang,
                   "lang: Standard-Budget greift, ohne Kleindruck-Hinweis")
            klein = str(Path(t) / "klein.mp4")
            lang = textbild.textbild(klein, Path(t) / "lang-klein", engine=Ersatz(0.1), budget_s=1.0)
            satz = textbild.reading_note(lang)
            pruefe("small print read only every 2 s from 0:0" in satz, satz)
        finally:
            textbild.PACE_AFTER, textbild.LONG_S = alt
    print(f"text_budget: {ANZAHL[0]} Pruefungen, {len(FEHLER)} fehlgeschlagen")
    return 1 if FEHLER else 0


if __name__ == "__main__":
    sys.exit(main())
