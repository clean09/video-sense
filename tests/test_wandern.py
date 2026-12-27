"""Prueft, ob eine versteckte Form verfolgt werden kann, die sich selbst durch das Rauschen bewegt.

Die Form zieht, kreist, dreht sich, waechst oder springt. Versteckt ist sie einmal durch Bewegung der Punkte
(innen gegen aussen) und einmal durch Flimmern (innen flimmert, aussen steht bzw. versetzter Takt).
Gemessen wird je kurzem Zeitfenster, wie gut die gewonnene Flaeche die Form zu genau dieser Zeit trifft.

Aufruf: python tests/test_wandern.py [fenster_sekunden]   -> tests/aus_wandern/uebersicht.png
"""
import os
import sys

import cv2
import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HIER))
sys.path.insert(0, HIER)
from bewegungsbild import bewegungsbild, wechselbild  # noqa: E402
from test_bewegungsbild import B, H, form, gewinne_maske, ueberdeckung  # noqa: E402

AUS = os.path.join(HIER, "aus_wandern")
FPS, SEK, KORN = 30, 4, 3
FENSTER_S = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2


def bewegte_form(grund, art, t):
    """Die Form zur Zeit t (Sekunden)."""
    cx, cy = B / 2, H / 2
    dx = dy = 0.0
    winkel, masstab = 0.0, 1.0
    if art == "zieht quer (60 px/s)":
        dx = -120 + 60 * t
        masstab = 0.6
    elif art == "kreist":
        dx, dy = 90 * np.cos(2 * np.pi * t / SEK), 50 * np.sin(2 * np.pi * t / SEK)
        masstab = 0.6
    elif art == "dreht sich (45 Grad/s)":
        winkel = 45 * t
    elif art == "waechst und schrumpft":
        masstab = 0.85 + 0.35 * np.sin(2 * np.pi * t / SEK)
    elif art == "springt schnell (200 px/s)":
        weg = 200 * t
        dx = -110 + (weg % 440 if (weg // 220) % 2 == 0 and weg % 440 < 220 else 220 - (weg % 220)) \
            if False else -110 + abs(((weg + 220) % 440) - 220)
        masstab = 0.55
    m = cv2.getRotationMatrix2D((cx, cy), winkel, masstab)
    m[0, 2] += dx
    m[1, 2] += dy
    return cv2.warpAffine(grund.astype(np.uint8) * 255, m, (B, H), flags=cv2.INTER_NEAREST) > 0


def rauschen(rng):
    klein = rng.random((H // KORN + 2, B // KORN + 2)) > 0.5
    return np.kron(klein, np.ones((KORN, KORN), bool))[:H, :B]


def erzeuge(pfad, grund, art, versteck, rng):
    vw = cv2.VideoWriter(pfad, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (B, H))
    innen, aussen = rauschen(rng), rauschen(rng)
    stand = rauschen(rng)
    for k in range(FPS * SEK):
        t = k / FPS
        maske = bewegte_form(grund, art, t)
        if versteck == "Punkte gegenlaeufig":
            i = np.roll(innen, round(40 * t), 1)
            a = np.roll(aussen, -round(40 * t), 1)
            bild = np.where(maske, i, a)
        elif versteck == "innen flimmert":
            bild = np.where(maske, rauschen(rng), stand)
        else:                                   # "Flimmern im Gegentakt": jeder Punkt kippt, innen und aussen versetzt
            kippt = maske if k % 2 == 0 else ~maske
            stand = np.where(kippt, ~stand, stand)
            bild = stand
        vw.write(cv2.cvtColor(bild.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR))
    vw.release()


def maske_aus(karte):
    k = cv2.normalize(karte, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    m = cv2.threshold(k, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1] > 0
    return ~m if m.mean() > 0.5 else m


def verfolge(pfad, ordner, versteck):
    """Gibt Liste (t_mitte, maske) je Zeitfenster."""
    aus = []
    t = 0.0
    while t + FENSTER_S <= SEK + 1e-6:
        unter = os.path.join(ordner, f"f_{t:05.2f}")
        if versteck == "Punkte gegenlaeufig":
            if bewegungsbild(pfad, unter, von=t, bis=t + FENSTER_S, max_paare=60, fenster=0):
                aus.append((t + FENSTER_S / 2, gewinne_maske(unter)))
        else:
            d = wechselbild(pfad, unter, von=t, bis=t + FENSTER_S)
            if d:
                beste = max(d["kontrast"], key=d["kontrast"].get)
                aus.append((t + FENSTER_S / 2, maske_aus(d["roh"][beste])))
        t += FENSTER_S
    return aus


def main():
    os.makedirs(AUS, exist_ok=True)
    rng = np.random.default_rng(3)
    arten = ["zieht quer (60 px/s)", "kreist", "dreht sich (45 Grad/s)", "waechst und schrumpft",
             "springt schnell (200 px/s)"]
    verstecke = ["Punkte gegenlaeufig", "innen flimmert", "Flimmern im Gegentakt"]
    grund = form("katze")
    kacheln, zeilen = [], []
    for versteck in verstecke:
        for art in arten:
            kurz = "".join(c if c.isalnum() else "_" for c in f"{versteck}_{art}")
            pfad, ordner = os.path.join(AUS, kurz + ".mp4"), os.path.join(AUS, kurz)
            erzeuge(pfad, grund, art, versteck, rng)
            spur = verfolge(pfad, ordner, versteck)
            werte, bilder = [], []
            for t, m in spur:
                wahr = bewegte_form(grund, art, t)
                if m.shape != wahr.shape:
                    m = cv2.resize(m.astype(np.uint8), (B, H), interpolation=cv2.INTER_NEAREST) > 0
                werte.append(ueberdeckung(wahr, m))
                bild = np.zeros((H, B, 3), np.uint8)
                bild[..., 1] = wahr * 255          # gruen: wahre Form
                bild[..., 2] = m * 255             # rot: gefunden; gelb = beides
                bilder.append(bild)
            zeilen.append((versteck, art, float(np.mean(werte)), float(np.min(werte)), len(werte)))
            wahl = [bilder[i] for i in np.linspace(0, len(bilder) - 1, 6).astype(int)]
            reihe = np.hstack([cv2.resize(b, (B // 2, H // 2)) for b in wahl])
            kopf = np.full((30, reihe.shape[1], 3), 24, np.uint8)
            cv2.putText(kopf, f"{versteck} / {art}: Treffer im Mittel {np.mean(werte):.2f}, schlechtestes Fenster "
                        f"{np.min(werte):.2f}".replace("ae", "a"), (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (235, 235, 235), 1, cv2.LINE_AA)
            kacheln.append(np.vstack([kopf, reihe]))
    titel = np.full((36, kacheln[0].shape[1], 3), 24, np.uint8)
    cv2.putText(titel, f"Sechs Zeitpunkte je Video (Fenster {FENSTER_S} s). Gelb = richtig getroffen, gruen = uebersehen, "
                "rot = zu viel", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 220, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(AUS, "uebersicht.png"), np.vstack([titel] + kacheln))
    for z in zeilen:
        print(f"{z[0]:22} {z[1]:28} Mittel {z[2]:.2f}  schlechtestes {z[3]:.2f}  ({z[4]} Fenster)")
    print("UEBERSICHT:", os.path.join(AUS, "uebersicht.png"))
    # Mindestwerte je Fall: Mittel und schlechtestes Fenster, 0.05 bzw. 0.10 unter den Werten aus dem CI-Lauf auf main.
    mindest = {
        ("Punkte gegenlaeufig", "zieht quer (60 px/s)"): (0.86, 0.79),
        ("Punkte gegenlaeufig", "kreist"): (0.84, 0.75),
        ("Punkte gegenlaeufig", "dreht sich (45 Grad/s)"): (0.90, 0.83),
        ("Punkte gegenlaeufig", "waechst und schrumpft"): (0.89, 0.78),
        ("Punkte gegenlaeufig", "springt schnell (200 px/s)"): (0.78, 0.65),
        ("innen flimmert", "zieht quer (60 px/s)"): (0.88, 0.79),
        ("innen flimmert", "kreist"): (0.84, 0.72),
        ("innen flimmert", "dreht sich (45 Grad/s)"): (0.91, 0.83),
        ("innen flimmert", "waechst und schrumpft"): (0.90, 0.77),
        ("innen flimmert", "springt schnell (200 px/s)"): (0.76, 0.59),
        ("Flimmern im Gegentakt", "zieht quer (60 px/s)"): (0.90, 0.81),
        ("Flimmern im Gegentakt", "kreist"): (0.86, 0.75),
        ("Flimmern im Gegentakt", "dreht sich (45 Grad/s)"): (0.91, 0.84),
        ("Flimmern im Gegentakt", "waechst und schrumpft"): (0.91, 0.78),
        ("Flimmern im Gegentakt", "springt schnell (200 px/s)"): (0.82, 0.66),
    }
    for versteck, art, mittel, schlechtest, _ in zeilen:
        soll_mittel, soll_schlecht = mindest[(versteck, art)]
        assert mittel >= soll_mittel, f"{versteck} / {art}: Mittel {mittel:.2f} < {soll_mittel}"
        assert schlechtest >= soll_schlecht, f"{versteck} / {art}: schlechtestes Fenster {schlechtest:.2f} < {soll_schlecht}"


if __name__ == "__main__":
    main()
