"""Prueft bewegungsbild.py an selbst erzeugten Rauschvideos mit bekannter versteckter Form.

Jedes Einzelbild ist reines Rauschen. Die Form steckt nur darin, dass sich die Punkte innen anders bewegen
als aussen. Gemessen wird, wie gut die aus der Bewegung gewonnene Flaeche die wahre Form trifft
(Ueberdeckung = Schnittmenge / Vereinigung, 1.0 = perfekt).

Aufruf: python tests/test_bewegungsbild.py     -> schreibt tests/aus_bb/uebersicht.png
"""
import os
import sys
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import cv2
import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HIER))
from bewegungsbild import bewegungsbild  # noqa: E402

AUS = os.path.join(HIER, "aus_bb")
B, H, FPS, SEK, KORN = 480, 320, 30, 3, 3


def form(name):
    m = np.zeros((H, B), np.uint8)
    cx, cy = B // 2, H // 2
    if name == "kreis":
        cv2.circle(m, (cx, cy), 90, 255, -1)
    elif name == "ring":
        cv2.circle(m, (cx, cy), 100, 255, 28)
    elif name == "stern":
        p = []
        for i in range(10):
            r = 120 if i % 2 == 0 else 50
            w = np.pi * i / 5 - np.pi / 2
            p.append((cx + r * np.cos(w), cy + r * np.sin(w)))
        cv2.fillPoly(m, [np.array(p, np.int32)], 255)
    elif name == "pfeil":
        p = [(90, 130), (280, 130), (280, 80), (400, 160), (280, 240), (280, 190), (90, 190)]
        cv2.fillPoly(m, [np.array(p, np.int32)], 255)
    elif name == "katze":      # Kopf mit zwei Ohren, Koerper, Schwanz
        cv2.ellipse(m, (250, 210), (110, 70), 0, 0, 360, 255, -1)
        cv2.circle(m, (150, 130), 55, 255, -1)
        cv2.fillPoly(m, [np.array([(105, 105), (115, 40), (150, 85)], np.int32)], 255)
        cv2.fillPoly(m, [np.array([(150, 85), (185, 40), (195, 105)], np.int32)], 255)
        cv2.ellipse(m, (380, 170), (60, 16), -50, 0, 360, 255, -1)
    elif name == "linien":     # duenne Strichzeichnung: Haus
        for a, b in [((140, 260), (340, 260)), ((140, 260), (140, 150)), ((340, 260), (340, 150)),
                     ((140, 150), (240, 70)), ((240, 70), (340, 150)), ((140, 150), (340, 150))]:
            cv2.line(m, a, b, 255, 14)
    elif name == "nichts":
        pass
    return m > 0


def rauschen(rng):
    klein = rng.random((H // KORN + 2, B // KORN + 2)) > 0.5
    return np.kron(klein, np.ones((KORN, KORN), bool))[:H, :B].astype(np.uint8) * 255


def erzeuge(pfad, maske, muster, rng):
    """muster: (v_innen, v_aussen) in Pixel/s als (x, y); 'flimmern' = aussen jedes Bild neu; 'wandert' = Form zieht."""
    innen, aussen = rauschen(rng), rauschen(rng)
    vw = cv2.VideoWriter(pfad, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (B, H))
    vi, va = muster["innen"], muster["aussen"]
    for k in range(FPS * SEK):
        t = k / FPS
        a = rauschen(rng) if va == "flimmern" else np.roll(aussen, (round(va[1] * t), round(va[0] * t)), (0, 1))
        i = np.roll(innen, (round(vi[1] * t), round(vi[0] * t)), (0, 1))
        m = np.roll(maske, round(muster.get("wandert", 0) * t), 1)
        bild = np.where(m, i, a).astype(np.uint8)
        vw.write(cv2.cvtColor(bild, cv2.COLOR_GRAY2BGR))
    vw.release()


def gewinne_maske(ordner):
    """Teilt die Bildpunkte nach ihrer mittleren Bewegung in zwei Gruppen (k-means auf x und y)."""
    fx = cv2.imread(os.path.join(ordner, "bewegung_x.png"), 0).astype(np.float32)
    fy = cv2.imread(os.path.join(ordner, "bewegung_y.png"), 0).astype(np.float32)
    daten = np.stack([fx.ravel(), fy.ravel()], 1)
    _, marken, _ = cv2.kmeans(daten, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3,
                              cv2.KMEANS_PP_CENTERS)
    m = marken.reshape(fx.shape) == 1
    return ~m if m.mean() > 0.5 else m          # die kleinere Gruppe gilt als Form


def ueberdeckung(a, b):
    v = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / v) if v else 1.0


MUSTER = {
    "gegenlaeufig": {"innen": (40, 0), "aussen": (-40, 0)},
    "nur innen bewegt": {"innen": (40, 0), "aussen": (0, 0)},
    "quer zueinander": {"innen": (0, -40), "aussen": (40, 0)},
    "gleiche Richtung, anderes Tempo": {"innen": (60, 0), "aussen": (25, 0)},
    "aussen flimmert": {"innen": (40, 0), "aussen": "flimmern"},
    "langsam (8 Pixel/s)": {"innen": (8, 0), "aussen": (-8, 0)},
    "Form wandert": {"innen": (40, 0), "aussen": (-40, 0), "wandert": 40},
}


def test_frame_pairs():
    def check(count, expected, von=0, bis=None, limit=240):
        # One frame per second. Exhausting the iterator catches reads beyond bis or EOF.
        end = count if bis is None else min(count, bis + 1)
        frames = iter(range(end))
        cap = Mock()
        cap.get.return_value = 0  # Seek by grabbing frames.
        cap.grab.side_effect = lambda: next(frames) >= 0

        def read():
            i = next(frames)
            frame = np.full((32, 32, 3), i % 256, np.uint8)
            x = 8 + i % 8
            frame[12:20, x:x + 8] = 255 - i % 256
            return True, frame

        cap.read.side_effect = read
        with TemporaryDirectory() as folder, \
                patch("bewegungsbild.oeffne_video", return_value=(cap, 1, count)), \
                patch("cv2.calcOpticalFlowFarneback", wraps=cv2.calcOpticalFlowFarneback) as flow:
            result = bewegungsbild("synthetic", folder, von=von, bis=bis, max_paare=limit)
        assert flow.call_count == len(expected), (count, flow.call_count, len(expected))
        for call, i in zip(flow.call_args_list, expected):
            a, b = call.args[:2]
            assert (a[0, 0], b[0, 0]) == (i % 256, (i + 1) % 256)
        if expected:
            assert result["paare"] == len(expected)
        else:
            assert result is None

    check(480, range(0, 479, 2))
    check(3, [0, 1])
    check(2, [0])
    check(10, [2, 3, 4], von=2, bis=5)
    check(10, [2, 5], von=2, bis=7, limit=2)
    check(1, [])


def main():
    test_frame_pairs()
    os.makedirs(AUS, exist_ok=True)
    rng = np.random.default_rng(7)
    faelle = [(f, "gegenlaeufig") for f in ("kreis", "ring", "stern", "pfeil", "katze", "linien", "nichts")]
    faelle += [("katze", m) for m in MUSTER if m != "gegenlaeufig"]
    zeilen, kacheln = [], []
    for name, muster in faelle:
        kurz = f"{name}__{muster}".replace(" ", "_").replace(",", "").replace("(", "").replace(")", "").replace("/", "")
        pfad, ordner = os.path.join(AUS, kurz + ".mp4"), os.path.join(AUS, kurz)
        wahr = form(name)
        erzeuge(pfad, wahr, MUSTER[muster], rng)
        d = bewegungsbild(pfad, ordner, roh=True)
        if MUSTER[muster].get("wandert"):       # Vergleich mit der Flaeche, die die Form insgesamt ueberstrichen hat
            wahr = np.any([np.roll(wahr, round(MUSTER[muster]["wandert"] * k / FPS), 1) for k in range(FPS * SEK)], 0)
        gefunden = gewinne_maske(ordner)
        if MUSTER[muster]["aussen"] == "flimmern":      # hier zaehlt die Stetigkeit, nicht die Richtung
            st = cv2.imread(os.path.join(ordner, "stetigkeit.png"), 0)
            gefunden = cv2.threshold(st, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1] > 0
        if MUSTER[muster].get("wandert"):               # ein kurzes Zeitfenster gegen die Form zu dieser Zeit
            m = np.load(os.path.join(ordner, "fenster_03.npy"))
            daten = m.reshape(-1, 2).astype(np.float32)
            _, marken, _ = cv2.kmeans(daten, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01),
                                      3, cv2.KMEANS_PP_CENTERS)
            gefunden = marken.reshape(m.shape[:2]) == 1
            gefunden = ~gefunden if gefunden.mean() > 0.5 else gefunden
            t_mitte = SEK * (2.5 / 6)
            wahr = np.roll(form(name), round(MUSTER[muster]["wandert"] * t_mitte), 1)
        if gefunden.shape != wahr.shape:
            gefunden = cv2.resize(gefunden.astype(np.uint8), (B, H), interpolation=cv2.INTER_NEAREST) > 0
        u = ueberdeckung(wahr, gefunden) if name != "nichts" else None
        zeilen.append((name, muster, u, d["trennung"], d["anteil_gegenlaeufig"], float(gefunden.mean())))
        cap = cv2.VideoCapture(pfad)
        _, einzel = cap.read()
        cap.release()
        farbe = cv2.imread(os.path.join(ordner, "bewegungsbild.png"))
        if MUSTER[muster]["aussen"] == "flimmern":
            farbe = cv2.cvtColor(cv2.imread(os.path.join(ordner, "stetigkeit.png"), 0), cv2.COLOR_GRAY2BGR)
        if MUSTER[muster].get("wandert"):
            alle = cv2.imread(os.path.join(ordner, "zeitfenster.png"))
            w = alle.shape[1] // 6
            farbe = alle[:, 2 * w:3 * w]
        farbe = cv2.resize(farbe, (B, H))
        soll = cv2.cvtColor(wahr.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
        ist = cv2.cvtColor(gefunden.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
        reihe = np.hstack([einzel, soll, farbe, ist])
        text = f"{name} / {muster}" + (f"   Ueberdeckung {u:.2f}" if u is not None else "   (keine Form versteckt)")
        kopf = np.full((34, reihe.shape[1], 3), 24, np.uint8)
        cv2.putText(kopf, text.replace("ae", "a").replace("ue", "u"), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (235, 235, 235), 2, cv2.LINE_AA)
        kacheln.append(np.vstack([kopf, reihe]))
    titel = np.full((40, kacheln[0].shape[1], 3), 24, np.uint8)
    for i, t in enumerate(["Einzelbild", "versteckte Form", "Bewegungsbild", "daraus gewonnen"]):
        cv2.putText(titel, t, (8 + i * B, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 220, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(AUS, "uebersicht.png"), cv2.resize(np.vstack([titel] + kacheln), None, fx=0.6, fy=0.6,
                                                               interpolation=cv2.INTER_AREA))
    print(f"{'Form':8} {'Muster':34} {'Ueberd.':>8} {'Trennung':>9} {'gegenl.':>8} {'Flaeche':>8}")
    for name, muster, u, tr, ga, fl in zeilen:
        print(f"{name:8} {muster:34} {('%.2f' % u) if u is not None else '   -':>8} {tr:9.2f} {ga:8.2f} {fl:8.2f}")
    print("UEBERSICHT:", os.path.join(AUS, "uebersicht.png"))
    # Mindest-Ueberdeckung je Fall, 0.05 unter den Werten aus dem CI-Lauf auf main
    # (kreis 0.99, ring 0.88, stern 0.93, pfeil 0.96, katze 0.97, linien 0.67,
    # nur innen/quer/gleiche Richtung/langsam 0.97, aussen flimmert 0.80, wandert 0.96).
    # "nichts" hat keine wahre Form und bekommt keine Schwelle.
    mindest = {
        ("kreis", "gegenlaeufig"): 0.94,
        ("ring", "gegenlaeufig"): 0.83,
        ("stern", "gegenlaeufig"): 0.88,
        ("pfeil", "gegenlaeufig"): 0.91,
        ("katze", "gegenlaeufig"): 0.92,
        ("linien", "gegenlaeufig"): 0.62,
        ("katze", "nur innen bewegt"): 0.92,
        ("katze", "quer zueinander"): 0.92,
        ("katze", "gleiche Richtung, anderes Tempo"): 0.92,
        ("katze", "aussen flimmert"): 0.75,
        ("katze", "langsam (8 Pixel/s)"): 0.92,
        ("katze", "Form wandert"): 0.91,
    }
    for name, muster, u, *_ in zeilen:
        schwelle = mindest.get((name, muster))
        if schwelle is not None:
            assert u >= schwelle
    


if __name__ == "__main__":
    main()

