"""Prueft wechselbild() an erzeugten Flimmer-Videos: Pixel gehen an und aus, nichts bewegt sich.

Aufruf: python tests/test_wechselbild.py   -> tests/aus_wb/uebersicht.png
"""
import os
import sys

import cv2
import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HIER))
sys.path.insert(0, HIER)
from bewegungsbild import wechselbild  # noqa: E402
from test_bewegungsbild import B, H, form, ueberdeckung  # noqa: E402

AUS = os.path.join(HIER, "aus_wb")
FPS, SEK = 30, 3


def rauschen(rng, korn):
    klein = rng.random((H // korn + 2, B // korn + 2)) > 0.5
    return np.kron(klein, np.ones((korn, korn), bool))[:H, :B]


def erzeuge(pfad, maske, art, rng, korn):
    vw = cv2.VideoWriter(pfad, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (B, H))
    grund = rauschen(rng, korn)
    innen, aussen = grund.copy(), grund.copy()
    for k in range(FPS * SEK):
        if art == "innen flimmert, aussen steht":
            innen = rauschen(rng, korn)
        elif art == "innen jedes Bild, aussen jedes zweite":
            innen = rauschen(rng, korn)
            if k % 2 == 0:
                aussen = rauschen(rng, korn)
        elif art == "innen jedes Bild, aussen jedes dritte":
            innen = rauschen(rng, korn)
            if k % 3 == 0:
                aussen = rauschen(rng, korn)
        elif art == "beide kippen, im Gegentakt":       # gleiche Rate, nur der Takt ist versetzt
            if k % 2 == 0:
                innen = ~innen
            else:
                aussen = ~aussen
        elif art == "innen kippt, aussen wuerfelt neu":  # beide aendern sich in jedem Bild
            innen = ~innen
            aussen = rauschen(rng, korn)
        elif art == "beide wuerfeln gleich (nichts versteckt)":
            innen = rauschen(rng, korn)
            aussen = innen
        bild = np.where(maske, innen, aussen).astype(np.uint8) * 255
        vw.write(cv2.cvtColor(bild, cv2.COLOR_GRAY2BGR))
    vw.release()


def maske_aus(karte):
    k = cv2.normalize(karte, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    m = cv2.threshold(k, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1] > 0
    return ~m if m.mean() > 0.5 else m


def main():
    os.makedirs(AUS, exist_ok=True)
    rng = np.random.default_rng(11)
    faelle = [("katze", a, 3) for a in ["innen flimmert, aussen steht", "innen jedes Bild, aussen jedes zweite",
                                         "innen jedes Bild, aussen jedes dritte", "beide kippen, im Gegentakt",
                                         "innen kippt, aussen wuerfelt neu", "beide wuerfeln gleich (nichts versteckt)"]]
    faelle += [("stern", "innen jedes Bild, aussen jedes zweite", 2), ("linien", "innen flimmert, aussen steht", 2)]
    kacheln, zeilen = [], []
    for name, art, korn in faelle:
        kurz = "".join(c if c.isalnum() else "_" for c in f"{name}_{art}_{korn}")
        pfad, ordner = os.path.join(AUS, kurz + ".mp4"), os.path.join(AUS, kurz)
        wahr = form(name)
        erzeuge(pfad, wahr, art, rng, korn)
        d = wechselbild(pfad, ordner)
        beste = max(d["kontrast"], key=d["kontrast"].get)
        gefunden = maske_aus(d["roh"][beste])
        leer = "nichts versteckt" in art
        u = None if leer else ueberdeckung(wahr, gefunden)
        # Bei "nichts versteckt" gibt es keine Form: die Maske muss aus vielen kleinen Stuecken bestehen,
        # nicht aus einer zusammenhaengenden Flaeche.
        groesste = 0.0
        if leer:
            anzahl, _, stats, _ = cv2.connectedComponentsWithStats(gefunden.astype(np.uint8), 8)
            groesste = float(stats[1:, cv2.CC_STAT_AREA].max() / gefunden.sum()) if anzahl > 1 and gefunden.sum() else 0.0
        zeilen.append((name, art, korn, beste, d["kontrast"][beste], u, groesste))
        cap = cv2.VideoCapture(pfad)
        _, einzel = cap.read()
        cap.release()
        karte = cv2.cvtColor(cv2.imread(os.path.join(ordner, {"rate": "wechselrate.png", "takt": "wechseltakt.png",
                                                              "zwei": "wechselzwei.png"}[beste]), 0), cv2.COLOR_GRAY2BGR)
        soll = cv2.cvtColor(wahr.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
        ist = cv2.cvtColor(gefunden.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
        kopf = np.full((34, 4 * B, 3), 24, np.uint8)
        text = f"{name} / {art} / Korn {korn}px / Karte {beste} (Kontrast {d['kontrast'][beste]:.0f})" + \
               ("" if u is None else f" / Treffer {u:.2f}")
        cv2.putText(kopf, text.replace("ue", "u"), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 2, cv2.LINE_AA)
        kacheln.append(np.vstack([kopf, np.hstack([einzel, soll, karte, ist])]))
    titel = np.full((40, 4 * B, 3), 24, np.uint8)
    for i, t in enumerate(["Einzelbild", "versteckte Form", "Flimmer-Karte", "daraus gewonnen"]):
        cv2.putText(titel, t, (8 + i * B, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 220, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(AUS, "uebersicht.png"), cv2.resize(np.vstack([titel] + kacheln), None, fx=0.6, fy=0.6,
                                                               interpolation=cv2.INTER_AREA))
    for z in zeilen:
        print(f"{z[0]:7} {z[1]:42} Korn {z[2]}  Karte {z[3]:5} Kontrast {z[4]:6.1f}  Treffer {('%.2f' % z[5]) if z[5] is not None else '-'}"
              + (f"  groesster Teil {z[6]:.2f}" if z[5] is None else ""))
    print("UEBERSICHT:", os.path.join(AUS, "uebersicht.png"))
    # Mindestwerte je Fall, 0.05 unter den Werten aus dem CI-Lauf auf main
    # (katze 0.99, stern 0.97, linien 0.87). "nichts versteckt" hat keine Form und bekommt keine Schwelle.
    mindest = {
        ("katze", "innen flimmert, aussen steht", 3): 0.94,
        ("katze", "innen jedes Bild, aussen jedes zweite", 3): 0.94,
        ("katze", "innen jedes Bild, aussen jedes dritte", 3): 0.94,
        ("katze", "beide kippen, im Gegentakt", 3): 0.94,
        ("katze", "innen kippt, aussen wuerfelt neu", 3): 0.94,
        ("stern", "innen jedes Bild, aussen jedes zweite", 2): 0.92,
        ("linien", "innen flimmert, aussen steht", 2): 0.82,
    }
    for name, art, korn, _, _, u, groesste in zeilen:
        if "nichts versteckt" in art:
            assert groesste < 0.8, f"{name} / {art}: eine zusammenhaengende Flaeche ({groesste:.2f}) statt Rauschen"
            continue
        schwelle = mindest[(name, art, korn)]
        assert u >= schwelle, f"{name} / {art}: Treffer {u:.2f} < {schwelle}"


if __name__ == "__main__":
    main()
