"""Geschmacksmodell aus A-oder-B-Entscheidungen.

Aufruf:
    python ab/geschmack.py trainieren
    python ab/geschmack.py bewerten <clip-id oder mp4>
    python ab/geschmack.py naechste_paare [n]
    python ab/geschmack.py rangliste

Alle Befehle nehmen optional --entscheidungen, --vektoren, --modell-datei (fuer Tests).
"""
import argparse
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np

AB = Path(__file__).resolve().parent
ENTSCHEIDUNGEN = AB / "entscheidungen.jsonl"
VEKTOREN = AB / "vektoren.npz"
MODELL = AB / "geschmack.pkl"
CLIPS_JSON = AB / "clips.json"
MIN_ENTSCHEIDUNGEN = 40


# ---------------------------------------------------------------- Daten

def entscheidungen_lesen(pfad=ENTSCHEIDUNGEN, modus="clip"):
    """Liest die Datei. 'zurueck'-Zeilen nehmen die jeweils letzte noch gueltige Entscheidung zurueck.
    Gibt (paare, egal) zurueck: paare = [(gewinner, verlierer)], egal = [(a, b)]."""
    pfad = Path(pfad)
    gueltig = []
    if pfad.exists():
        for zeile in pfad.read_text(encoding="utf-8").splitlines():
            zeile = zeile.strip()
            if not zeile:
                continue
            try:
                z = json.loads(zeile)
            except json.JSONDecodeError:
                continue
            if z.get("zurueck"):
                if z.get("modus", modus) == modus and gueltig:
                    gueltig.pop()
                continue
            if z.get("modus", "clip") == modus:
                gueltig.append(z)
    paare, egal = [], []
    for z in gueltig:
        a, b, w = z.get("a"), z.get("b"), z.get("wahl")
        if not a or not b or a == b:
            continue
        if w == "a":
            paare.append((a, b))
        elif w == "b":
            paare.append((b, a))
        elif w == "egal":
            egal.append((a, b))
    return paare, egal


def vektoren_lesen(pfad=VEKTOREN):
    pfad = Path(pfad)
    if not pfad.exists():
        return [], np.zeros((0, 0), np.float32)
    d = np.load(pfad, allow_pickle=False)
    return [str(i) for i in d["ids"]], d["matrix"].astype(np.float64)


def alle_clip_ids():
    if CLIPS_JSON.exists():
        return [c["id"] for c in json.loads(CLIPS_JSON.read_text(encoding="utf-8"))]
    return []


# ---------------------------------------------------------------- Modell

def _anpassen(X_clips, paare_idx, n_pca=16, C=3.0, weissen=False):
    """Trainiert auf Clip-Vektoren X_clips (n, d) und Paaren (gewinner_idx, verlierer_idx).
    Standardisierung und PCA werden nur auf den uebergebenen Clips gelernt."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_clips)
    Z = scaler.transform(X_clips)
    k = max(1, min(n_pca, Z.shape[0] - 1, Z.shape[1]))
    pca = PCA(n_components=k, random_state=0).fit(Z)
    P = pca.transform(Z)
    skala = (P.std(axis=0) + 1e-9) if weissen else np.full(P.shape[1], P.std() + 1e-9)
    P = P / skala
    gew = np.array([p[0] for p in paare_idx])
    ver = np.array([p[1] for p in paare_idx])
    D = P[gew] - P[ver]
    X = np.vstack([D, -D])  # Symmetrie: A gegen B und B gegen A
    y = np.r_[np.ones(len(D)), np.zeros(len(D))]
    lr = LogisticRegression(C=C, fit_intercept=False, max_iter=2000).fit(X, y)
    return {"scaler": scaler, "pca": pca, "skala_pca": skala, "w": lr.coef_[0].copy()}


def _punkte(modell, X):
    """Rohwert je Vektor (hoeher = besser)."""
    P = modell["pca"].transform(modell["scaler"].transform(np.atleast_2d(X)))
    k = len(modell["w"])
    # gleiche Skalierung wie beim Training: Standardabweichung der Trainings-Clips
    return (P[:, :k] / modell["skala_pca"]) @ modell["w"]


def kreuzvalidieren(ids, X, paare, wiederholungen=80, testanteil=0.2, seed=0, **kw):
    """Trefferquote auf ungesehenen Paaren, nach Clips getrennt: Clips werden in Training und Test
    geteilt. Trainiert wird nur mit Paaren, deren BEIDE Clips im Training sind; getestet nur mit Paaren,
    deren beide Clips im Test sind. So taucht kein Clip in beiden Teilen auf (kein Leck)."""
    rng = np.random.RandomState(seed)
    pos = {c: i for i, c in enumerate(ids)}
    pi = [(pos[g], pos[v]) for g, v in paare if g in pos and v in pos]
    n = len(ids)
    treffer, gesamt, quoten = 0, 0, []
    for _ in range(wiederholungen):
        perm = rng.permutation(n)
        n_test = max(3, int(round(n * testanteil)))
        test = set(perm[:n_test].tolist())
        train_paare = [(g, v) for g, v in pi if g not in test and v not in test]
        test_paare = [(g, v) for g, v in pi if g in test and v in test]
        if len(train_paare) < 8 or not test_paare:
            continue
        train_clips = sorted({c for p in train_paare for c in p})
        remap = {c: i for i, c in enumerate(train_clips)}
        m = _anpassen(X[train_clips], [(remap[g], remap[v]) for g, v in train_paare], **kw)
        s = _punkte(m, X)
        t = sum(1 for g, v in test_paare if s[g] > s[v])
        treffer += t
        gesamt += len(test_paare)
        quoten.append(t / len(test_paare))
    if gesamt == 0:
        return None
    return {"quote": treffer / gesamt, "paare_getestet": gesamt, "streuung": float(np.std(quoten)),
            "durchlaeufe": len(quoten)}


def trainieren(entscheidungen=ENTSCHEIDUNGEN, vektoren=VEKTOREN, modell_datei=MODELL, ausgabe=True):
    ids, X = vektoren_lesen(vektoren)
    paare, egal = entscheidungen_lesen(entscheidungen)
    if len(ids) == 0:
        print("Keine Vektoren gefunden. Erst: python ab/einbetten.py")
        return None
    pos = set(ids)
    brauchbar = [(g, v) for g, v in paare if g in pos and v in pos]
    if len(paare) - len(brauchbar):
        print(f"Hinweis: {len(paare) - len(brauchbar)} Entscheidungen ohne Vektor uebersprungen.")
    if len(brauchbar) < 5:
        print(f"Zu wenige Entscheidungen ({len(brauchbar)}). Bitte erst Runden im Browser spielen.")
        return None
    if len(brauchbar) < MIN_ENTSCHEIDUNGEN:
        print(f"ACHTUNG: nur {len(brauchbar)} Entscheidungen, besser sind mindestens {MIN_ENTSCHEIDUNGEN}. "
              "Das Ergebnis ist noch unsicher.")
    cv = kreuzvalidieren(ids, X, brauchbar)
    pidx = {c: i for i, c in enumerate(ids)}
    m = _anpassen(X, [(pidx[g], pidx[v]) for g, v in brauchbar])
    roh = _punkte(m, X)
    mu, sd = float(roh.mean()), float(roh.std() + 1e-9)
    daten = {"modell": m, "mittel": mu, "streuung": sd, "ids": ids,
             "n_entscheidungen": len(brauchbar), "n_egal": len(egal), "kreuzvalidierung": cv}
    with open(modell_datei, "wb") as f:
        pickle.dump(daten, f)
    if ausgabe:
        print(f"Entscheidungen genutzt: {len(brauchbar)} (egal: {len(egal)}, nicht fuers Training), Clips: {len(ids)}")
        if cv:
            print(f"Trefferquote auf ungesehenen Paaren (nach Clips getrennt): {cv['quote'] * 100:.1f} % "
                  f"(+/- {cv['streuung'] * 100:.0f} Punkte, {cv['paare_getestet']} Testpaare, "
                  f"{cv['durchlaeufe']} Durchlaeufe). Zufall waere 50 %.")
        else:
            print("Trefferquote nicht berechenbar (zu wenige Paare je Teilung).")
        print(f"Modell gespeichert: {modell_datei}")
    return daten


def modell_laden(modell_datei=MODELL):
    if not Path(modell_datei).exists():
        return None
    with open(modell_datei, "rb") as f:
        return pickle.load(f)


def werte(daten, X):
    """Geschmackswert als z-Wert (0 = Durchschnitt der Trainings-Clips, +1 = eine Streuung besser)."""
    return (_punkte(daten["modell"], X) - daten["mittel"]) / daten["streuung"]


# ---------------------------------------------------------------- Befehle

def bewerten(ziel, vektoren=VEKTOREN, modell_datei=MODELL):
    daten = modell_laden(modell_datei)
    if daten is None:
        print("Noch kein Modell. Erst: python ab/geschmack.py trainieren")
        return None
    ids, X = vektoren_lesen(vektoren)
    if ziel in ids:
        v = X[ids.index(ziel)]
    elif Path(ziel).is_file():
        sys.path.insert(0, str(AB))
        import einbetten
        v = einbetten.einzelvektor(Path(ziel)).astype(np.float64)
    else:
        print(f"Unbekannter Clip: {ziel}")
        return None
    w = float(werte(daten, v)[0])
    print(f"Geschmackswert {ziel}: {w:+.2f}  (0 = Durchschnitt, hoeher = gefaellt dir wahrscheinlich besser)")
    return w


def rangliste(vektoren=VEKTOREN, modell_datei=MODELL, ausgabe=True):
    daten = modell_laden(modell_datei)
    if daten is None:
        print("Noch kein Modell. Erst: python ab/geschmack.py trainieren")
        return []
    ids, X = vektoren_lesen(vektoren)
    w = werte(daten, X)
    erg = sorted(zip(ids, w), key=lambda t: -t[1])
    if ausgabe:
        for i, (c, s) in enumerate(erg, 1):
            print(f"{i:3d}. {s:+.2f}  {c}")
    return erg


def naechste_paare(n=30, entscheidungen=ENTSCHEIDUNGEN, vektoren=VEKTOREN, modell_datei=MODELL,
                   clip_ids=None, seed=None):
    """Waehlt n Paare [a, b]. Mit Modell: dort, wo es unsicher ist (Wert-Abstand klein), mit etwas Zufall
    und Bevorzugung selten gezeigter Clips. Ohne Modell: zufaellig, jeder Clip etwa gleich oft."""
    rng = random.Random(seed)
    ids = list(clip_ids) if clip_ids is not None else alle_clip_ids()
    if len(ids) < 2:
        return []
    paare, egal = entscheidungen_lesen(entscheidungen)
    gesehen = {frozenset(p) for p in paare} | {frozenset(p) for p in egal}
    anzahl = {c: 0 for c in ids}
    for p in list(paare) + list(egal):
        for c in p:
            if c in anzahl:
                anzahl[c] += 1
    daten = modell_laden(modell_datei)
    w = {}
    if daten is not None:
        vids, X = vektoren_lesen(vektoren)
        if len(vids):
            w = dict(zip(vids, werte(daten, X)))
    gewaehlt, benutzt, lokal = [], set(), dict.fromkeys(ids, 0)
    n = min(n, len(ids) * (len(ids) - 1) // 2)
    while len(gewaehlt) < n:
        beste, bester_wert = None, None
        for _ in range(60):  # Kandidaten ziehen, dabei selten gezeigte Clips bevorzugen
            a = min(rng.sample(ids, min(3, len(ids))), key=lambda c: anzahl[c] + lokal[c] + rng.random())
            b = min((c for c in rng.sample(ids, min(4, len(ids))) if c != a),
                    key=lambda c: anzahl[c] + lokal[c] + rng.random(), default=None)
            if b is None:
                continue
            f = frozenset((a, b))
            if f in benutzt:
                continue
            if w and a in w and b in w:
                p = 1 / (1 + np.exp(-(w[a] - w[b])))
                unsicher = 1 - abs(2 * p - 1)  # 1 = voellig offen
            else:
                unsicher = 0.6 if w else 0.0
            wert = unsicher - 0.15 * (anzahl[a] + anzahl[b] + lokal[a] + lokal[b]) / 4 \
                - (0.5 if f in gesehen else 0) + 0.15 * rng.random()
            if bester_wert is None or wert > bester_wert:
                beste, bester_wert = (a, b), wert
        if beste is None:
            break
        a, b = beste
        if rng.random() < 0.5:
            a, b = b, a
        benutzt.add(frozenset(beste))
        lokal[a] += 1
        lokal[b] += 1
        gewaehlt.append([a, b])
    return gewaehlt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("befehl", choices=["trainieren", "bewerten", "naechste_paare", "rangliste"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--entscheidungen", default=str(ENTSCHEIDUNGEN))
    ap.add_argument("--vektoren", default=str(VEKTOREN))
    ap.add_argument("--modell-datei", default=str(MODELL))
    a = ap.parse_args()
    if a.befehl == "trainieren":
        trainieren(a.entscheidungen, a.vektoren, a.modell_datei)
    elif a.befehl == "bewerten":
        if not a.arg:
            ap.error("bewerten braucht eine Clip-ID oder eine mp4-Datei")
        bewerten(a.arg, a.vektoren, a.modell_datei)
    elif a.befehl == "naechste_paare":
        for p in naechste_paare(int(a.arg or 30), a.entscheidungen, a.vektoren, a.modell_datei):
            print(p[0], p[1])
    else:
        rangliste(a.vektoren, a.modell_datei)


if __name__ == "__main__":
    main()
