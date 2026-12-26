"""Macht sichtbar, was nur in der Bewegung steckt.

Manche Videos zeigen in jedem Einzelbild nur Rauschen; eine Form oder Schrift entsteht erst, weil sich die
Punkte innen anders bewegen als aussen. Ein Standbild zeigt davon nichts. Dieses Skript misst fuer jeden
Bildpunkt die mittlere Bewegungsrichtung ueber die Zeit und malt sie als Bild: gleiche Richtung = gleiche Farbe.

Aufruf:  python bewegungsbild.py <video> <ausgabeordner> [--ausschnitt x,y,b,h] [--von s] [--bis s] [--verlauf]
         --verlauf: viele kurze Zeitfenster nebeneinander (verlauf.png), fuer Formen, die sich selbst bewegen
Import:  from bewegungsbild import bewegungsbild; d = bewegungsbild(video, ordner)

Schreibt bewegungsbild.png (Richtung als Farbe, Staerke als Helligkeit), bewegung_x.png, bewegung_y.png
(Grauwert: hell = nach rechts bzw. unten, dunkel = nach links bzw. oben), stetigkeit.png (hell = bewegt sich
immer gleich, dunkel = flimmert) und zeitfenster.png (sechs kurze Abschnitte nebeneinander, fuer wandernde
Formen) und gibt Kennzahlen zurueck.
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

from scripts.bilddatei import lese_bild, schreibe_bild


MIN_FLUSS = 0.02    # Pixel pro Bild: darunter gilt ein Bildpunkt als ruhend (sonst ist Stetigkeit = 0/0 = Zufall)


def _halb_karten(einzeln, teil, g=3.0):
    """Bewegung und Stetigkeit nur aus einem Teil der Bildpaare (fuer die Halbierungsprobe der Tests)."""
    m = cv2.GaussianBlur(np.mean([einzeln[j] for j in teil], 0), (0, 0), g)
    bt = np.mean([np.hypot(einzeln[j][..., 0], einzeln[j][..., 1]) for j in teil], 0)
    st = cv2.GaussianBlur(np.hypot(m[..., 0], m[..., 1]) / (cv2.GaussianBlur(bt, (0, 0), g) + MIN_FLUSS), (0, 0), 2.0)
    return m[..., 0], m[..., 1], st


def bewegungsbild(video, ordner, ausschnitt=None, von=0.0, bis=None, max_paare=240, breite_max=720, fenster=6, roh=False, fein=False):
    os.makedirs(ordner, exist_ok=True)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    erstes = int(von * fps)
    letztes = min(n - 1, int(bis * fps)) if bis else n - 1
    schritt = max(1, (letztes - erstes) // max_paare)

    stand = {"pos": None, "nr": None, "bild": None}
    cap.set(cv2.CAP_PROP_POS_FRAMES, erstes)
    stand["pos"] = erstes

    def lies(i):
        """Bild i, fortlaufend gelesen (ein Sprung pro Aufruf waere bei grossen Videos viel langsamer)."""
        if stand["nr"] == i:
            return stand["bild"]
        if i < stand["pos"]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            stand["pos"] = i
        while stand["pos"] < i:
            cap.grab()
            stand["pos"] += 1
        ok, bild = cap.read()
        stand["pos"] += 1
        if not ok:
            return None
        if ausschnitt:
            x, y, b, h = ausschnitt
            bild = bild[y:y + h, x:x + b]
        grau = cv2.cvtColor(bild, cv2.COLOR_BGR2GRAY)
        if grau.shape[1] > breite_max:
            f = breite_max / grau.shape[1]
            grau = cv2.resize(grau, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        grau = cv2.GaussianBlur(grau, (0, 0), 0.7 if fein else 1.0)
        stand["nr"], stand["bild"] = i, grau
        return grau

    summe, betrag, paare, einzeln = None, None, 0, []
    for i in range(erstes, letztes - 1, schritt):
        a, b = lies(i), lies(i + 1)
        if a is None or b is None:
            break
        fluss = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 9 if fein else 21, 3, 5, 1.2, 0)
        summe = fluss.astype(np.float64) if summe is None else summe + fluss
        laenge = np.hypot(fluss[..., 0], fluss[..., 1]).astype(np.float64)
        betrag = laenge if betrag is None else betrag + laenge
        einzeln.append(fluss.astype(np.float32))
        paare += 1
    cap.release()
    if not paare:
        return None
    mittel = summe / paare                                   # Pixel pro Bild, ueber die Zeit gemittelt
    glaett = 1.5 if fein else 3.0                            # fein=True: kleineres Fenster und weniger Glaettung fuer duenne Linien
    mittel = cv2.GaussianBlur(mittel, (0, 0), glaett)
    fx, fy = mittel[..., 0], mittel[..., 1]
    staerke = np.hypot(fx, fy)
    grenze = float(np.percentile(staerke, 99)) or 1e-6
    # Stetigkeit: 1 = der Punkt bewegt sich immer gleich, 0 = er zappelt ohne Richtung (Flimmern).
    # Findet Formen auch dann, wenn aussen in jedem Bild neues Rauschen steht.
    stetig = cv2.GaussianBlur(staerke / (cv2.GaussianBlur(betrag / paare, (0, 0), 3.0) + MIN_FLUSS), (0, 0), 2.0)
    schreibe_bild(os.path.join(ordner, "stetigkeit.png"), np.clip(255 * stetig, 0, 255).astype(np.uint8))
    # Zeitfenster: dieselbe Messung in kurzen Abschnitten nebeneinander, fuer Formen, die wandern oder sich aendern.
    if fenster and paare >= 2 * fenster:
        teile = []
        for teil in np.array_split(np.arange(paare), fenster):
            m = cv2.GaussianBlur(np.mean([einzeln[j] for j in teil], 0), (0, 0), 3.0)
            st = np.hypot(m[..., 0], m[..., 1])
            h = np.zeros(m.shape[:2] + (3,), np.uint8)
            h[..., 0] = ((np.degrees(np.arctan2(m[..., 1], m[..., 0])) % 360) / 2).astype(np.uint8)
            h[..., 1] = 255
            h[..., 2] = np.clip(255 * st / (float(np.percentile(st, 99)) or 1e-6), 0, 255).astype(np.uint8)
            teile.append(cv2.cvtColor(h, cv2.COLOR_HSV2BGR))
            if roh:                                         # Rohwerte nur fuer die Tests
                np.save(os.path.join(ordner, f"fenster_{len(teile):02d}.npy"), m)
        schreibe_bild(os.path.join(ordner, "zeitfenster.png"), np.hstack(teile))

    def grau_bild(k):
        g = float(np.percentile(np.abs(k), 99)) or 1e-6
        return np.clip(127.5 + 127.5 * k / g, 0, 255).astype(np.uint8)

    hsv = np.zeros(fx.shape + (3,), np.uint8)
    hsv[..., 0] = ((np.degrees(np.arctan2(fy, fx)) % 360) / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(255 * staerke / grenze, 0, 255).astype(np.uint8)
    schreibe_bild(os.path.join(ordner, "bewegungsbild.png"), cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
    schreibe_bild(os.path.join(ordner, "bewegung_x.png"), grau_bild(fx))
    schreibe_bild(os.path.join(ordner, "bewegung_y.png"), grau_bild(fy))

    # Kennzahl: Gibt es zwei Gruppen, die sich klar verschieden bewegen (z. B. innen gegen aussen)?
    achse = fx if np.std(fx) >= np.std(fy) else fy
    schwelle = float(np.median(achse))
    oben, unten = achse[achse > schwelle], achse[achse <= schwelle]
    trennung = float((oben.mean() - unten.mean()) / (achse.std() + 1e-9)) if len(oben) and len(unten) else 0.0
    aus = {
        "paare": paare, "fps": round(fps, 2),
        "achse": "waagerecht" if achse is fx else "senkrecht",
        "mittel_px_pro_s": [round(float(fx.mean() * fps), 1), round(float(fy.mean() * fps), 1)],
        "gruppen_px_pro_s": [round(float(unten.mean() * fps), 1), round(float(oben.mean() * fps), 1)],
        "trennung": round(trennung, 2),
        "anteil_gegenlaeufig": round(float(min((achse > 0).mean(), (achse < 0).mean())), 3),
        "bild": os.path.join(ordner, "bewegungsbild.png"),
    }
    if roh:                                                  # Rohkarten fuer die Tests (Pixel pro Bild bzw. 0..1)
        aus["roh"] = {"fx": fx, "fy": fy, "stetig": stetig}
        if paare >= 4:                                       # Halbierungsprobe: gerade und ungerade Paare getrennt
            a = _halb_karten(einzeln, range(0, paare, 2), glaett)
            b = _halb_karten(einzeln, range(1, paare, 2), glaett)
            aus["roh_a"] = {"fx": a[0], "fy": a[1], "stetig": a[2]}
            aus["roh_b"] = {"fx": b[0], "fy": b[1], "stetig": b[2]}
    return aus


def wechselbild(video, ordner, ausschnitt=None, von=0.0, bis=None, max_bilder=300, fein=False, breite_max=None):
    """Macht sichtbar, was nur im Flimmern steckt (Pixel gehen an und aus, nichts bewegt sich).

    Misst je Bildpunkt ueber aufeinanderfolgende Bilder:
      wechselrate.png   wie stark er sich von Bild zu Bild aendert (hell = flimmert viel)
      wechseltakt.png   ob er eher bei geraden oder ungeraden Bildern wechselt (hell/dunkel = verschiedener Takt)
      wechselzwei.png   Aenderung ueber zwei Bilder im Verhaeltnis zur Aenderung ueber eins
                        (dunkel = kippt regelmaessig hin und her, hell = wird zufaellig neu gewuerfelt)
    fein=True glaettet weniger (2 statt 4 px): fuer duenne Linien und kleine Schrift, dafuer etwas rauschiger.
    Rueckgabe "roh_a"/"roh_b": dieselben Karten aus der ersten bzw. zweiten Haelfte der Bilder (Halbierungsprobe).
    """
    os.makedirs(ordner, exist_ok=True)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start = int(von * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    grenze_n = int(((bis - von) if bis else 1e9) * fps)
    vorhanden = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - start
    soll_n = max(4, min(max_bilder, grenze_n, vorhanden if vorhanden > 0 else max_bilder))
    halb = soll_n // 2                                     # ab hier zaehlen die Bilder zur zweiten Haelfte
    vor1 = vor2 = None
    teile = [{"rate": None, "takt": None, "zwei": None, "nr": 0, "nz": 0} for _ in range(2)]
    n = 0
    while n < min(max_bilder, grenze_n):
        ok, bild = cap.read()
        if not ok:
            break
        if ausschnitt:
            x, y, b, h = ausschnitt
            bild = bild[y:y + h, x:x + b]
        if breite_max and bild.shape[1] > breite_max:       # fuer schnelle Vorpruefungen verkleinern
            f = breite_max / bild.shape[1]
            bild = cv2.resize(bild, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(bild, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        t = teile[1 if n >= halb else 0]
        if vor1 is not None:
            d = np.abs(g - vor1)
            t["rate"] = d.copy() if t["rate"] is None else t["rate"] + d
            vorzeichen = 1.0 if n % 2 else -1.0
            t["takt"] = vorzeichen * d if t["takt"] is None else t["takt"] + vorzeichen * d
            t["nr"] += 1
        if vor2 is not None:
            d2 = np.abs(g - vor2)
            t["zwei"] = d2.copy() if t["zwei"] is None else t["zwei"] + d2
            t["nz"] += 1
        vor2, vor1 = vor1, g
        n += 1
    cap.release()
    ges = [teile[0], teile[1]]
    nr, nz = sum(t["nr"] for t in ges), sum(t["nz"] for t in ges)
    if n < 4 or nr < 1 or nz < 1:
        return None
    summe = lambda k: sum(t[k] for t in ges if t[k] is not None)       # noqa: E731
    rate, takt, zwei = summe("rate") / nr, summe("takt") / nr, summe("zwei") / nz
    weich = lambda k, s=(2.0 if fein else 4.0): cv2.GaussianBlur(k, (0, 0), s)
    r, tk = weich(rate), weich(takt)
    # Zwei-Karte: Aenderung ueber zwei Bilder, geteilt durch die groesste Rate im Bild (also linear). Als punktweises
    # Verhaeltnis zur Rate "blutete" sie ueber den Rand jeder Form hinaus (am Rand ist die Rate klein, das Verhaeltnis aber
    # wie im Inneren) und machte Formen dick.
    z = weich(zwei) / (float(np.percentile(r, 99)) + 1e-4)

    def spreize(k):
        lo, hi = np.percentile(k, 1), np.percentile(k, 99)
        return np.clip(255 * (k - lo) / (hi - lo + 1e-9), 0, 255).astype(np.uint8)

    schreibe_bild(os.path.join(ordner, "wechselrate.png"), spreize(r))
    schreibe_bild(os.path.join(ordner, "wechseltakt.png"), spreize(tk))
    schreibe_bild(os.path.join(ordner, "wechselzwei.png"), spreize(z))
    # Kontrast je Karte: Abstand der hellen und dunklen Haelfte in Einheiten des Bildrauschens in der Karte
    def kontrast(k):
        fein = k - weich(k, 12.0)
        return float((np.percentile(k, 95) - np.percentile(k, 5)) / (np.std(fein) + 1e-9))

    def karten(t):
        if t["rate"] is None or t["zwei"] is None or t["nr"] < 1 or t["nz"] < 1:
            return None
        ra = weich(t["rate"] / t["nr"])
        return {"rate": ra, "takt": weich(t["takt"] / t["nr"]),
                "zwei": weich(t["zwei"] / t["nz"]) / (float(np.percentile(r, 99)) + 1e-4)}

    aus = {"bilder": n, "fps": round(fps, 2), "mittlere_rate": round(float(rate.mean()), 3),
           "kontrast": {"rate": round(kontrast(r), 1), "takt": round(kontrast(tk), 1), "zwei": round(kontrast(z), 1)},
           "roh": {"rate": r, "takt": tk, "zwei": z}}
    ka, kb = karten(teile[0]), karten(teile[1])
    if ka and kb:
        aus["roh_a"], aus["roh_b"] = ka, kb
    return aus


def verlauf(video, ordner, ausschnitt=None, von=0.0, bis=None, fenster_s=0.2, max_fenster=16):
    """Fuer Formen, die sich selbst durchs Bild bewegen: viele kurze Zeitfenster nebeneinander.

    Schreibt verlauf.png: oben je Fenster das Bewegungsbild, unten die deutlichste Flimmer-Karte, mit Zeitstempel.
    Kurze Fenster (0.2 s) verschmieren eine schnelle Form weniger, sind dafuer etwas verrauschter.
    """
    os.makedirs(ordner, exist_ok=True)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ende = bis if bis else cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    cap.release()
    anzahl = int((ende - von) / fenster_s)
    if anzahl < 1:
        return None
    starts = [von + i * fenster_s for i in np.linspace(0, anzahl - 1, min(anzahl, max_fenster)).astype(int)]
    oben, unten = [], []
    for t in starts:
        tmp = os.path.join(ordner, "_fenster")
        b = bewegungsbild(video, tmp, ausschnitt=ausschnitt, von=t, bis=t + fenster_s, max_paare=60, fenster=0)
        w = wechselbild(video, tmp, ausschnitt=ausschnitt, von=t, bis=t + fenster_s)
        if not b or not w:
            continue
        farbe = lese_bild(os.path.join(tmp, "bewegungsbild.png"))
        beste = max(w["kontrast"], key=w["kontrast"].get)
        karte = lese_bild(os.path.join(tmp, {"rate": "wechselrate.png", "takt": "wechseltakt.png",
                                              "zwei": "wechselzwei.png"}[beste]))
        hoehe = 200
        for liste, bild in ((oben, farbe), (unten, karte)):
            k = cv2.resize(bild, (int(bild.shape[1] * hoehe / bild.shape[0]), hoehe), interpolation=cv2.INTER_AREA)
            cv2.putText(k, f"{t + fenster_s / 2:.2f}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(k, f"{t + fenster_s / 2:.2f}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            liste.append(k)
    if not oben:
        return None
    halb = (len(oben) + 1) // 2 if len(oben) > 8 else len(oben)

    def reihen(liste):
        teile = [liste[i:i + halb] for i in range(0, len(liste), halb)]
        breite = max(sum(k.shape[1] for k in teil) for teil in teile)
        aus = []
        for teil in teile:
            r = np.hstack(teil)
            aus.append(np.pad(r, ((0, 0), (0, breite - r.shape[1]), (0, 0))))
        return np.vstack(aus)

    bild = np.vstack([reihen(oben), np.full((8, reihen(oben).shape[1], 3), 60, np.uint8), reihen(unten)])
    ziel = os.path.join(ordner, "verlauf.png")
    schreibe_bild(ziel, bild)
    import shutil
    shutil.rmtree(os.path.join(ordner, "_fenster"), ignore_errors=True)
    return {"fenster": len(oben), "fenster_s": fenster_s, "bild": ziel}


# ----------------------------------------------------------------------------------------------------------------
# Ist etwas versteckt? Auswahl der verlaesslichsten Karte (Halbierungsprobe) und Pruefung, ob die Form im Einzelbild
# ohnehin zu sehen ist. Wird von erleben.py und den Tests benutzt.
# ----------------------------------------------------------------------------------------------------------------
MIN_AUSSCHLAG = {"bewegung": 0.02, "stetig": 0.02, "wechsel": 0.01}     # absolute Untergrenzen (Pixel/Bild bzw. Grauwert 0..1)
SCHWELLE_ZUVERLAESSIG = 0.9          # Halbierungsprobe: Zufallsrauschen nahe 0; normale Videos mit echter Bewegung bis ca. 0.75, versteckte Formen ab ca. 0.93
SCHWELLE_SICHTBAR_Z = 0.5            # Hell-/Farbunterschied innen/aussen im Einzelbild (in Streuungen des Bildes)
SCHWELLE_SICHTBAR_KANTE = 1.5        # Kantenstaerke am Rand der Flaeche im Verhaeltnis zum Rest des Bildes
SCHWELLE_SICHTBAR_KORR = 0.4         # |Korrelation| der Karte mit Bildmerkmalen des Einzelbilds


def _rand(form):
    """Randstreifen (px), der nicht gewertet wird: dort liefert jeder optische Fluss Unsinn."""
    return max(10, int(0.0875 * min(form[0], form[1])))


def otsu_wert(v):
    """Otsu-Schwelle und Trennschaerfe (Varianz zwischen den Klassen / Gesamtvarianz) fuer einen Wertevektor."""
    lo, hi = np.percentile(v, 0.5), np.percentile(v, 99.5)
    hist, kanten = np.histogram(np.clip(v, lo, hi), 128, range=(lo, hi + 1e-12))
    p = hist / max(1, hist.sum())
    c = 0.5 * (kanten[1:] + kanten[:-1])
    w0 = np.cumsum(p)
    mu = np.cumsum(p * c)
    mt = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = np.where((w0 > 1e-6) & (w0 < 1 - 1e-6), (mt * w0 - mu) ** 2 / (w0 * (1 - w0)), 0.0)
    i = int(np.argmax(sb))
    return float(c[i]), float(sb[i] / (np.var(np.clip(v, lo, hi)) + 1e-12))


def kontrast(k):
    """Abstand zwischen heller und dunkler Haelfte (5- bis 95-Perzentil) in Einheiten des feinen Rauschens der Karte."""
    fein = k - cv2.GaussianBlur(k, (0, 0), 12.0)
    return float((np.percentile(k, 95) - np.percentile(k, 5)) / (np.std(fein) + 1e-9))


def maske_aus_karte(k, rand=None):
    """Form aus einer Karte: Otsu, die kleinere Klasse ist die Form; danach wird im Rest noch nach einer
    schwaecheren Gruppe gesucht (Formen mit verschieden starkem Signal), nur wenn sie klar abgesetzt ist (eta >= 0,75).
    Feinschnitt: Rand jeder Form bei halber Hoehe ihres eigenen Plateaus. Gibt (maske, kontrast) zurueck."""
    R = rand or _rand(k.shape)
    kk = k[R:-R, R:-R].astype(np.float64)
    c = kontrast(kk.astype(np.float32))
    thr, _ = otsu_wert(kk.ravel())
    if (kk > thr).mean() > 0.5:
        kk = -kk
        thr, _ = otsu_wert(kk.ravel())
    fg = kk > thr
    for _ in range(2):
        rest = ~fg
        if rest.sum() < 100:
            break
        t2, e2 = otsu_wert(kk[rest])
        extra = rest & (kk > t2)
        if e2 >= 0.75 and 0.01 <= extra.mean() <= 0.3:
            fg |= extra
        else:
            break
    if fg.any() and (~fg).any():
        grund = float(np.median(kk[~fg]))
        glatt = cv2.GaussianBlur(kk, (0, 0), 1.5)
        spitze = cv2.dilate(glatt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        nah = cv2.dilate(fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
        fg = nah & (kk > grund + 0.5 * (spitze - grund)) & (spitze > grund)
    m = np.zeros(k.shape, bool)
    m[R:-R, R:-R] = fg
    return m, c


def _karten(fx, fy, stetig, wk, med):
    k = {"bewegung": np.hypot(fx - med[0], fy - med[1]).astype(np.float32), "stetig": stetig.astype(np.float32)}
    for n, v in wk.items():
        k["wechsel_" + n] = v
    return k


def zuverlaessigkeit(a, b, rand=None):
    """Halbierungsprobe: Gleichen sich die Karten aus zwei getrennten Haelften der Bilder?
    Echte Struktur ist in beiden da (Korrelation nahe 1), Zufallsrauschen nicht (nahe 0)."""
    R = rand or _rand(a.shape)
    x, y = a[R:-R, R:-R].ravel(), b[R:-R, R:-R].ravel()
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.nan_to_num(np.corrcoef(x, y)[0, 1]))


def _lies_bilder(video, von, bis, ausschnitt, n, groesse):
    """n gleichmaessig verteilte Bilder aus [von, bis], auf groesse=(breite, hoehe) gebracht (BGR, float32).
    Ein Sprung, dann fortlaufend gelesen (jeder Sprung kostet bei langen GOPs viel)."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ende = bis if bis else cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    nummern = sorted({int(t * fps) for t in np.linspace(von, max(von, ende - 1.0 / fps), n)})
    cap.set(cv2.CAP_PROP_POS_FRAMES, nummern[0])
    pos = nummern[0]
    aus = []
    for nr in nummern:
        while pos < nr:
            cap.grab()
            pos += 1
        ok, bild = cap.read()
        pos += 1
        if not ok:
            break
        if ausschnitt:
            x, y, b, h = ausschnitt
            bild = bild[y:y + h, x:x + b]
        aus.append(cv2.resize(bild, groesse, interpolation=cv2.INTER_AREA).astype(np.float32))
    cap.release()
    return aus


def textur_karte(video, von, bis, ausschnitt=None):
    """Wo das Einzelbild viele Kanten hat (Gradientenenergie, geglaettet). Bewegt sich das Rauschen als Ganzes, folgen die
    Wechsel-Karten diesem Kantenmuster -- das ist dann keine versteckte Form, sondern nur das Rauschbild selbst."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    mitte = (von + (bis if bis else cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps)) / 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(mitte * fps))
    ok, bild = cap.read()
    cap.release()
    if not ok:
        return None
    if ausschnitt:
        x, y, bb, hh = ausschnitt
        bild = bild[y:y + hh, x:x + bb]
    g = cv2.cvtColor(bild, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    e = cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2
    return cv2.GaussianBlur(e, (0, 0), 4.0)


def sichtbarkeit(video, maske, von, bis, ausschnitt=None, n=5, karte=None):
    """Ist die gefundene Flaeche schon im Einzelbild zu sehen? Bei einer versteckten Form nicht: Das Bild ist innen wie
    aussen dasselbe Rauschen. Gibt (z, kante, korr, korn) zurueck, Median aus n Bildern:
      z      groesster Unterschied zwischen innen und aussen in Streuungen (Effektstaerke) ueber diese Merkmale:
             Helligkeit je Farbkanal (leicht geglaettet), Feinkontrast (lokale Streuung) und Kantenstaerke
      kante  Kantenstaerke am Rand der Flaeche geteilt durch die Kantenstaerke im Rest des Bildes (1 = keine Kante)
      korr   groesste |Korrelation| der Karte mit Bildmerkmalen des Einzelbilds (Helligkeit, Feinkontrast, Kantenstaerke,
             geglaettet): bei versteckter Form nahe 0, in normalen Videos folgt die Karte dem sichtbaren Bild
      korn   Anteil der 16x16-Bloecke mit deutlichem Feinkontrast (Rauschen ueberall = nahe 1, glatte Bilder niedriger)"""
    h, b = maske.shape
    R = _rand(maske.shape)
    innen = np.zeros_like(maske)
    innen[R:-R, R:-R] = True
    m = maske & innen
    aussen = ~maske & innen
    if m.sum() < 50 or aussen.sum() < 50:
        return 0.0, 1.0, 0.0, 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    ring = (cv2.dilate(m.astype(np.uint8), k) > 0) & (cv2.erode(m.astype(np.uint8), k) == 0) & innen
    rest = innen & ~ring
    zs, ks, cs, rs = [], [], [], []
    kv = karte[R:-R, R:-R].ravel().astype(np.float64) if karte is not None and karte.shape == maske.shape else None

    def effekt(f):
        a, c = f[m], f[aussen]
        return abs(float(a.mean() - c.mean())) / (float(np.sqrt((a.var() + c.var()) / 2)) + 1e-6)

    for bild in _lies_bilder(video, von, bis, ausschnitt, n, (b, h)):
        g = cv2.GaussianBlur(bild, (0, 0), 2.0)
        grau1 = cv2.GaussianBlur(bild.mean(2), (0, 0), 1.0)
        mw = cv2.blur(grau1, (9, 9))
        streu = np.sqrt(np.maximum(cv2.blur(grau1 * grau1, (9, 9)) - mw * mw, 0))
        gm = np.hypot(cv2.Sobel(grau1, cv2.CV_32F, 1, 0), cv2.Sobel(grau1, cv2.CV_32F, 0, 1))
        zs.append(max([effekt(g[..., c]) for c in range(3)] + [effekt(streu), effekt(gm)]))
        ks.append(float(gm[ring].mean() / (gm[rest].mean() + 1e-6)) if ring.any() and rest.any() else 1.0)
        fe = np.abs(bild.mean(2) - cv2.GaussianBlur(bild.mean(2), (0, 0), 1.5))
        gh, gb = h // 16, b // 16
        rs.append(float((fe[:gh * 16, :gb * 16].reshape(gh, 16, gb, 16).max((1, 3)) > 12).mean()))
        if kv is not None and kv.std() > 1e-12:
            merk = [cv2.GaussianBlur(bild[..., c], (0, 0), 4.0) for c in range(3)]
            merk += [cv2.GaussianBlur(streu, (0, 0), 4.0), cv2.GaussianBlur(gm, (0, 0), 4.0)]
            cs.append(max(abs(float(np.nan_to_num(np.corrcoef(kv, f[R:-R, R:-R].ravel())[0, 1]))) for f in merk))
    if not zs:
        return 0.0, 1.0, 0.0, 0.0
    return float(np.median(zs)), float(np.median(ks)), float(np.median(cs)) if cs else 0.0, float(np.median(rs))


def _kandidaten(video, ordner, von, bis, max_paare, ausschnitt, fein, breite_max=720, max_bilder=300):
    """Alle zulaessigen Karten eines Werkzeuglaufs: dict name -> (karte, zuverlaessigkeit, kontrast)."""
    b = bewegungsbild(video, ordner, ausschnitt=ausschnitt, von=von, bis=bis, max_paare=max_paare, breite_max=breite_max,
                      fenster=0, roh=True, fein=fein)
    w = wechselbild(video, ordner, ausschnitt=ausschnitt, von=von, bis=bis, max_bilder=max_bilder, fein=fein,
                    breite_max=breite_max if breite_max < 720 else None)
    if not b or not w or "roh_a" not in b or "roh_a" not in w:
        return None
    med = (float(np.median(b["roh"]["fx"])), float(np.median(b["roh"]["fy"])))   # Hauptbewegung = Hintergrund
    voll = _karten(b["roh"]["fx"], b["roh"]["fy"], b["roh"]["stetig"], w["roh"], med)
    ha = _karten(b["roh_a"]["fx"], b["roh_a"]["fy"], b["roh_a"]["stetig"], w["roh_a"], med)
    hb = _karten(b["roh_b"]["fx"], b["roh_b"]["fy"], b["roh_b"]["stetig"], w["roh_b"], med)
    textur = textur_karte(video, von, bis, ausschnitt)
    aus = {}
    for name in voll:
        R = _rand(voll[name].shape)
        innen = voll[name][R:-R, R:-R]
        if np.percentile(innen, 99) - np.percentile(innen, 1) < MIN_AUSSCHLAG[name.split("_")[0]]:
            continue                     # praktisch flache Karte (z. B. Standbild): kein Signal, nur Zahlenrauschen
        if name in ("wechsel_rate", "wechsel_zwei") and textur is not None:
            tx = cv2.resize(textur, (voll[name].shape[1], voll[name].shape[0]), interpolation=cv2.INTER_AREA)
            if zuverlaessigkeit(voll[name], tx) > 0.5:
                continue                 # Karte folgt nur dem Kantenmuster des (als Ganzes bewegten) Rauschens
        aus[name] = (voll[name], zuverlaessigkeit(ha[name], hb[name]), kontrast(innen.copy()))
    return aus


def finde_maske(video, ordner, von=0.0, bis=None, max_paare=240, ausschnitt=None, schnell=False):
    """Probiert alle Karten des Werkzeugs, ohne Wissen ueber die Versteck-Art, und nimmt die zuverlaessigste:
    Karten aus gerade/ungeraden Bildpaaren bzw. erster/zweiter Haelfte der Bilder werden verglichen (Korrelation).
    Jede Karte gibt es normal und "fein" (weniger Glaettung, fuer duenne Teile); fein gilt, wenn es noch zuverlaessig ist.
    schnell=True: nur normal, auf 480 px Breite verkleinert, wenige Bildpaare (Vorpruefung).
    Gibt (maske, karte_name, zuverlaessigkeit, karte_bild, kontrast, kandidaten) zurueck oder None."""
    if schnell:
        grob = _kandidaten(video, ordner, von, bis, 12, ausschnitt, False, breite_max=480, max_bilder=24)
        fein = grob
    else:
        grob = _kandidaten(video, ordner, von, bis, max_paare, ausschnitt, False)
        fein = _kandidaten(video, ordner, von, bis, max_paare, ausschnitt, True)
    if grob is None or fein is None:
        return None
    kand = []
    for name in grob:
        g = grob[name]
        f = fein.get(name)
        if not schnell and f is not None and f[1] >= 0.9 and f[1] >= g[1] - 0.05:
            kand.append((name + "+fein", f[0], f[1], f[2]))
        else:
            kand.append((name, g[0], g[1], g[2]))
    beste = None
    if kand:
        rmax = max(k[2] for k in kand)
        # unter den (nahezu) gleich zuverlaessigen Karten gewinnt die mit dem groessten Kontrast
        # (eine Randlinie ist ebenfalls zuverlaessig, hat aber wenig Kontrast)
        beste = max((k for k in kand if k[2] >= rmax - 0.1), key=lambda k: k[3])
    if beste is None:
        return np.zeros((64, 64), bool), "keine", 0.0, np.zeros((64, 64), np.float32), 0.0, kand
    m, c = maske_aus_karte(beste[1])
    return m, beste[0], beste[2], beste[1], c, kand


def versteckt(video, ordner, von=0.0, bis=None, ausschnitt=None, schnell=False, max_paare=240):
    """Steckt in diesem Videoabschnitt eine Form, die nur in der Bewegung oder im Flimmern sichtbar ist?

    Urteil "wahrscheinlich" nur, wenn (1) die verlaesslichste Karte die Halbierungsprobe besteht (>= 0,5), (2) ihre Flaeche
    1 bis 70 % des Bildes ist und (3) die Flaeche im Einzelbild NICHT zu sehen ist (kein Hell-/Farbunterschied, keine Kante
    gegen das Umfeld). Normale Videos scheitern an (3): Dort ist das Bewegte ja sichtbar.
    Gibt dict zurueck: versteckt (bool), karte, zuverlaessigkeit, flaeche, kontrast, sicht_z, sicht_kante, grund,
    maske, karte_bild, kandidaten, karte_datei (nur wenn wahrscheinlich: PNG in ordner); None bei Fehlschlag."""
    r = finde_maske(video, ordner, von, bis, max_paare, ausschnitt, schnell)
    if r is None:
        return None
    m, name, rel, kb, kon, kand = r
    fl = float(m.mean())
    z, kante, korr, korn = sichtbarkeit(video, m, von, bis, ausschnitt, karte=kb) if m.any() else (0.0, 1.0, 0.0, 0.0)
    sichtbar = z >= SCHWELLE_SICHTBAR_Z or kante >= SCHWELLE_SICHTBAR_KANTE or korr >= SCHWELLE_SICHTBAR_KORR
    if rel < SCHWELLE_ZUVERLAESSIG:
        grund = "keine zuverlaessige Karte"
    elif not 0.01 <= fl <= 0.7:
        grund = f"Flaeche {100 * fl:.0f} % unplausibel"
    elif sichtbar:
        grund = "Flaeche ist im Einzelbild schon sichtbar (normales Video)"
    else:
        grund = "zuverlaessige Karte, im Einzelbild unsichtbar"
    ja = rel >= SCHWELLE_ZUVERLAESSIG and 0.01 <= fl <= 0.7 and not sichtbar
    datei = None
    if ja and not schnell:
        lo, hi = np.percentile(kb, 1), np.percentile(kb, 99)
        os.makedirs(ordner, exist_ok=True)
        datei = os.path.join(ordner, "versteckt_karte.png")
        schreibe_bild(datei, np.clip(255 * (kb - lo) / (hi - lo + 1e-12), 0, 255).astype(np.uint8))
    return {"versteckt": bool(ja), "karte": name, "zuverlaessigkeit": round(rel, 3), "flaeche": round(fl, 3),
            "kontrast": round(kon, 1), "sicht_z": round(z, 3), "sicht_kante": round(kante, 3), "sicht_korr": round(korr, 3), "korn": round(korn, 3), "grund": grund,
            "maske": m, "karte_bild": kb, "kandidaten": kand, "karte_datei": datei}


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(1, f"{self.prog}: {message}\n")


def _ausschnitt(text):
    try:
        x, y, b, h = map(int, text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("vier ganze Zahlen x,y,b,h erwartet") from None
    if x < 0 or y < 0 or b <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("x,y muessen >= 0 und b,h > 0 sein")
    return x, y, b, h


def main(argv=None):
    parser = _ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("video")
    parser.add_argument("ordner")
    parser.add_argument("--ausschnitt", type=_ausschnitt, metavar="x,y,b,h")
    parser.add_argument("--von", type=float, default=0.0, metavar="s")
    parser.add_argument("--bis", type=float, metavar="s")
    parser.add_argument("--verlauf", action="store_true")
    args = parser.parse_args(argv)
    if not os.path.isfile(args.video):
        parser.error("Videodatei nicht gefunden")
    if not math.isfinite(args.von) or args.von < 0 or (
        args.bis is not None and (not math.isfinite(args.bis) or args.bis <= args.von)
    ):
        parser.error("ungueltiger Zeitraum: 0 <= von < bis erwartet")
    cap = cv2.VideoCapture(args.video)
    try:
        if not cap.isOpened():
            parser.error("Videodatei kann nicht geoeffnet werden")
        breite = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        hoehe = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        bilder = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if args.ausschnitt:
            x, y, b, h = args.ausschnitt
            if x + b > breite or y + h > hoehe:
                parser.error("Ausschnitt liegt ausserhalb des Bildes")
        if bilder > 0 and int(args.von * fps) >= bilder:
            parser.error("Startzeit liegt ausserhalb des Videos")
    finally:
        cap.release()
    if args.verlauf:
        print(verlauf(args.video, args.ordner, ausschnitt=args.ausschnitt, von=args.von, bis=args.bis))
    else:
        print(bewegungsbild(args.video, args.ordner, ausschnitt=args.ausschnitt, von=args.von, bis=args.bis))
        w = wechselbild(args.video, args.ordner, ausschnitt=args.ausschnitt, von=args.von, bis=args.bis)
        print({k: v for k, v in (w or {}).items() if k != "roh"})


if __name__ == "__main__":
    sys.exit(main())

