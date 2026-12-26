# -*- coding: utf-8 -*-
"""musik.py - Musikanalyse (optional) und Vergleich von Bild und Musik.

Nutzt den Analyse-Kern aus hoerbild/ (Abschnitte, Hoehepunkt, Tonart, Stimmung, Gesang) auf dem Ton, den
anker.py ohnehin schon herausgeloest hat, und setzt Schnitte und Bewegungskurve dazu in Beziehung.

Ablauf:
  1. messe(wav, dauer)                          -> kompaktes dict oder None (+ Hinweis)
  2. vergleiche(musik, schnitte, energie, hz, dauer) -> Schnitte und Bewegung je Abschnitt, Schnitte an Abschnittsgrenzen
                                                     gegen Zufall, Bewegungsspitze gegen Hoehepunkt
  3. analysiere(...)                            -> (dict | None, Hinweis): beides zusammen, bricht nie ab

Es steht nur da, was gemessen wurde. Ohne Abstand zum Zufall heisst es "kein klarer Zusammenhang", bei zu wenig Daten
"zu wenig Daten". Der Zufallsvergleich folgt tonbild.py: Schnittzeiten zyklisch verschieben, Treffer neu zaehlen.
"""
import sys

import numpy as np

from erleben import zeit as _zeit

# ---------------------------------------------------------------- Konstanten
MAX_DAUER_S = 300           # laengere Tonspuren: nur die ersten 5 Minuten (Laufzeit)
MIN_DAUER_S = 5.0           # kuerzer: keine Musikanalyse
STUMM_SCHWELLE = 0.003      # groesster Betrag im Signal darunter: praktisch kein Ton (wie tonbild.py)
KURZ_S = 30.0               # unter dieser Dauer ist Tonart/Akkord besonders unsicher
GRENZ_TOL_S = 0.25          # Schnitt "an der Grenze": naeher als ein Schlag + 0,1 s (Grenzen rasten auf Schlaege ein), mind. 0,25 s ...
GRENZ_TOL_MAX_S = 0.75      # ... und hoechstens 0,75 s; der Zufallsvergleich rechnet mit derselben Toleranz
N_ZUFALL = 300              # zyklische Verschiebungen
MIN_SHIFT_S = 1.0
MIN_SCHNITTE = 6            # darunter: zu wenig Daten
MIN_ABSCHNITTE = 3          # mindestens 2 innere Grenzen
MIN_SPANNE_DB = 3.0         # Hoehepunkt nur, wenn laut und leise sich um mind. 3 dB unterscheiden

# Zuverlaessigkeit der Musik (festgelegt vor der Auswertung an echten Videos)
SPRACHE_ANTEIL = 0.5        # Transkript deckt mind. 50 % der Dauer ab ...
PULS_SPRACHE = 0.30         # ... und der Puls ist schwach (Pulsklarheit < 0,30)
GESANG_ANTEIL = 0.60        # Stimme in mind. 60 % der Zeit ...
PULS_GESANG = 0.15          # ... ohne klaren Puls (Sprechen, Rap ohne Beat)
PULS_KEIN = 0.15            # ohne Puls und ...
OHNE_AKKORD = 0.90          # ... mit fast ohne erkennbaren Akkord: Rauschen oder Geraeusche
TON_KORR = 0.50             # Tonart sicher: Korrelation >= 0,5 ...
TON_ABSTAND = 0.10          # ... und Abstand zur zweitbesten Tonart >= 0,10 ...

# Schwellen der Einschaetzung "Schnitte an Abschnittsgrenzen" (wie tonbild.py: Abstand zum Zufall in Anteilspunkten)
GRENZ_ANTEIL = 0.30         # mind. 30 % der Schnitte an einer Grenze (und mind. 2 Treffer)
GRENZ_D = 0.25              # und mind. 25 Punkte ueber Zufall
GRENZ_Z = 3.0               # und z >= 3 (Streuung mind. 0,02)
KORR_MIN = 0.30             # Bewegung und Lautstaerke: Korrelation mind. 0,30 ...
KORR_Z = 3.0                # ... und z >= 3 gegen zyklisch verschobene Kurve


def schwellen_text():
    return ("Schnitte an Grenzen: >= 30 % der Schnitte (mind. 2) innerhalb eines Schlags + 0,1 s (0,25 bis 0,75 s), mind. 25 Punkte ueber Zufall und z >= 3; "
            "sonst kein klarer Zusammenhang; unter 6 Schnitten oder 3 Abschnitten zu wenig Daten")


def _r(x, n=2):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


# ---------------------------------------------------------------- Messen
def _stumm(wav):
    import soundfile as sf
    y, _sr = sf.read(wav, dtype="float32", always_2d=True)
    return y.size == 0 or float(np.max(np.abs(y))) < STUMM_SCHWELLE, y.shape[0] / float(_sr)


def messe(wav, sprache=None):
    """Gibt (musik, hinweis). musik = kompaktes dict oder None. Wirft nie.
    sprache: Liste {start, ende, text} aus dem Transkript (oder None / leer)."""
    from pathlib import Path
    try:
        if not wav:
            return None, "kein Ton"
        stumm, dauer = _stumm(wav)
        if stumm:
            return None, "Tonspur praktisch stumm"
        if dauer < MIN_DAUER_S:
            return None, "Ton zu kurz (unter %.0f s)" % MIN_DAUER_S
        from hoerbild import psychoacoustics as pa, semantics as se
        cfg = pa.FeatureConfig(max_duration=float(MAX_DAUER_S))
        b = se.build_report(pa.extract_features(Path(wav), cfg), cfg)
        musik = _kompakt(b, min(dauer, MAX_DAUER_S), sprache)
        musik["ton_dauer_s"] = _r(dauer, 1)
        return musik, None
    except Exception as e:  # nie die Analyse abbrechen
        print("Warnung: Musikanalyse fehlgeschlagen: %s" % e, file=sys.stderr)
        return None, "Musikanalyse fehlgeschlagen (%s)" % type(e).__name__


def _kompakt(b, dauer, sprache):
    m = b["metadaten"]
    verlauf = b.get("zeitlicher_verlauf") or []
    teile = (b.get("struktur") or {}).get("teile") or []
    rh = (m.get("rhythmus") or {}).get("messwerte") or {}
    hk = m.get("harmonik") or {}
    ta = m.get("tonart") or {}
    gs = m.get("gesang") or {}
    puls = rh.get("pulsklarheit_0_1")
    akk_ohne = hk.get("anteil_ohne_klaren_akkord")
    gesangsanteil = (gs.get("messwerte") or {}).get("gesangsanteil") if gs.get("vorhanden") else None

    abschnitte = []
    for i, seg in enumerate(verlauf):
        zs = seg["zeitspanne"]
        te = teile[i] if i < len(teile) else {}
        db = ((seg.get("dynamisches_level") or {}).get("messwerte") or {}).get("rms_dbfs")
        abschnitte.append({"nr": i + 1, "start": _r(zs["start_s"]), "ende": _r(zs["ende_s"]),
                           "label": te.get("label"), "rolle": te.get("rolle_vermutet"),
                           "pegel_db": _r(db, 1),
                           "stimmung": (seg.get("emotionale_wirkung") or {}).get("stimmung")})
    pegel = [a["pegel_db"] for a in abschnitte if a["pegel_db"] is not None]
    spanne = (max(pegel) - min(pegel)) if len(pegel) >= 2 else 0.0
    hoehe = None
    if len(abschnitte) >= 2 and pegel:
        k = int(np.argmax([a["pegel_db"] if a["pegel_db"] is not None else -999 for a in abschnitte]))
        hoehe = {"abschnitt": k + 1, "start": abschnitte[k]["start"], "ende": abschnitte[k]["ende"],
                 "pegel_db": abschnitte[k]["pegel_db"], "spanne_db": _r(spanne, 1),
                 "aussagekraeftig": bool(spanne >= MIN_SPANNE_DB),
                 "hinweis": None if spanne >= MIN_SPANNE_DB else
                 "Abschnitte unterscheiden sich um weniger als %.0f dB: kein echter Hoehepunkt" % MIN_SPANNE_DB}
    ku = b.get("kurven") or {}

    # --- Zuverlaessigkeit
    gruende = []
    sprach_anteil = None
    if sprache:
        sprach_anteil = min(1.0, sum(max(0.0, s["ende"] - s["start"]) for s in sprache) / max(dauer, 1e-6))
    if puls is not None and sprach_anteil is not None and sprach_anteil >= SPRACHE_ANTEIL and puls < PULS_SPRACHE:
        gruende.append("Ton ist ueberwiegend Sprache (Transkript deckt %d %% ab, Puls schwach)" % round(100 * sprach_anteil))
    if puls is not None and gesangsanteil is not None and gesangsanteil >= GESANG_ANTEIL and puls < PULS_GESANG:
        gruende.append("Stimme dominiert (%d %% der Zeit) ohne klaren Puls: vermutlich Sprechen oder Sprechgesang" % round(100 * gesangsanteil))
    if puls is not None and akk_ohne is not None and puls < PULS_KEIN and akk_ohne >= OHNE_AKKORD and not gruende:
        gruende.append("kein erkennbarer Puls und fast kein Akkord: Rauschen oder Geraeusche statt Musik")
    zuverlaessig = not gruende

    korr = ta.get("korrelation")
    abst = ta.get("abstand_zur_zweiten")
    sicher = bool(korr is not None and korr >= TON_KORR and (abst is None or abst >= TON_ABSTAND))
    ton_hinweis = []
    if korr is None or korr < TON_KORR:
        ton_hinweis.append("Korrelation mit dem Tonartprofil unter %.1f" % TON_KORR)
    elif abst is not None and abst < TON_ABSTAND:
        ton_hinweis.append("zweitbeste Tonart liegt nur %.2f dahinter" % abst)
    if dauer < KURZ_S:
        ton_hinweis.append("Ausschnitt unter %d s: Tonart und Akkorde sind auf so kurzer Strecke immer unsicher" % KURZ_S)
        sicher = False
    if not zuverlaessig:
        ton_hinweis.append("Musik insgesamt unzuverlaessig")
        sicher = False
    em = m.get("emotionale_gesamtwirkung") or {}
    stimme = None
    if gs.get("vorhanden"):
        stimme = {"anteil": _r(gesangsanteil), "stil": gs.get("stil"), "lage": (gs.get("stimmlage") or {}).get("name"),
                  "vortrag": gs.get("vortragsart")}
    kurve = [_r(v, 1) for v in (ku.get("lautheit_dbfs") or [])]
    ereignisse = [{"zeit_s": _r(e.get("zeit_s")), "typ": e.get("typ"), "beschreibung": e.get("beschreibung")}
                  for e in (b.get("ereignisse") or [])[:12]]
    return {
        "dauer_s": _r(dauer, 1),
        "zuverlaessig": zuverlaessig,
        "gruende_unzuverlaessig": gruende,
        "tempo_bpm": (m.get("tempo") or {}).get("bpm"),
        "pulsklarheit": _r(puls),
        "abschnitte": abschnitte,
        "hoehepunkt": hoehe,
        "energie": {"aufloesung_s": ku.get("aufloesung_s", 1.0), "lautheit_dbfs": kurve, "spanne_db": _r(spanne, 1),
                    "verlauf": (b.get("struktur") or {}).get("spannungsbogen")},
        "tonart": {"name": ta.get("name"), "korrelation": korr, "abstand_zur_zweiten": abst, "sicher": sicher,
                   "sicherheit": ta.get("sicherheit"), "hinweis": "; ".join(ton_hinweis) or None},
        "stimmung": {"stimmung": em.get("stimmung"), "assoziationen": em.get("assoziationen"),
                     "valenz": em.get("valenz"), "erregung": em.get("erregung")},
        "gesang": stimme,
        "ereignisse": ereignisse,
    }


# ---------------------------------------------------------------- Vergleich
def _toleranz(bpm):
    return float(np.clip(60.0 / bpm + 0.1, GRENZ_TOL_S, GRENZ_TOL_MAX_S)) if bpm else GRENZ_TOL_S


def _an_grenze(schnitte, grenzen, tol=GRENZ_TOL_S):
    s = np.asarray(schnitte, float)
    if len(s) == 0 or len(grenzen) == 0:
        return np.zeros(len(s), bool)
    g = np.asarray(grenzen, float)
    return np.abs(s[:, None] - g[None, :]).min(axis=1) <= tol


def _auf_raster(energie, hz, aufl, n):
    """Mittelt die Bewegungskurve (hz) auf das Raster der Lautheitskurve (aufl Sekunden, n Werte)."""
    e = np.asarray(energie, float)
    t = (np.arange(len(e)) + 0.5) / hz
    idx = np.minimum((t / aufl).astype(int), n - 1)
    s = np.bincount(idx, weights=e, minlength=n)
    c = np.bincount(idx, minlength=n)
    out = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return out


def _korr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8 or np.std(a[ok]) < 1e-9 or np.std(b[ok]) < 1e-9:
        return None
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def vergleiche(musik, schnitte, energie, hz, dauer, seed=0):
    """Bild gegen Musik. schnitte: Zeiten in s, energie: Bewegungskurve (hz Werte/s), dauer: Videodauer in s."""
    schnitte = [float(t) for t in schnitte]
    energie = np.asarray(energie if energie is not None else [], float)
    ab = musik["abschnitte"]
    T = min(float(dauer), float(musik.get("dauer_s") or dauer))
    schnitte = [t for t in schnitte if 0.0 <= t < T]
    res = {"schwellen": schwellen_text(), "abschnitte": [], "grenzen": None, "bewegung_lautstaerke": None,
           "spitze_hoehepunkt": None}
    # --- je Abschnitt
    for a in ab:
        a0, a1 = a["start"], min(a["ende"], T)
        d = max(a1 - a0, 1e-6)
        n_c = sum(1 for t in schnitte if a0 <= t < a1)
        i0, i1 = int(a0 * hz), max(int(a0 * hz) + 1, int(a1 * hz))
        bw = float(energie[i0:i1].mean()) if len(energie) > i0 else None
        res["abschnitte"].append({"nr": a["nr"], "start": a["start"], "ende": _r(a1), "pegel_db": a["pegel_db"],
                                  "schnitte": n_c, "schnitte_pro_10s": _r(n_c / d * 10.0), "bewegung_mittel": _r(bw, 3)})
    # --- Schnitte an Abschnittsgrenzen gegen Zufall
    grenzen = [a["start"] for a in ab[1:] if a["start"] < T - GRENZ_TOL_S]
    n_s = len(schnitte)
    tol = _toleranz(musik.get("tempo_bpm"))
    g = {"schnitte": n_s, "grenzen": len(grenzen), "treffer": None, "anteil": None, "zufall_anteil": None, "z": None,
         "einschaetzung": "zu wenig Daten", "grund": None}
    res["grenzen"] = g
    if n_s < MIN_SCHNITTE:
        g["grund"] = "nur %d Schnitte, ab %d wird gerechnet" % (n_s, MIN_SCHNITTE)
    elif len(ab) < MIN_ABSCHNITTE or len(grenzen) < MIN_ABSCHNITTE - 1:
        g["grund"] = "nur %d Abschnitt(e) in der Musik, ab %d wird gerechnet" % (len(ab), MIN_ABSCHNITTE)
    elif T < 2 * MIN_SHIFT_S + 1.0:
        g["grund"] = "Video zu kurz"
    else:
        tr = _an_grenze(schnitte, grenzen, tol)
        anteil = float(tr.mean())
        rng = np.random.RandomState(seed)
        s_arr = np.asarray(schnitte)
        qs = np.array([float(_an_grenze(np.mod(s_arr + rng.uniform(MIN_SHIFT_S, T - MIN_SHIFT_S), T), grenzen, tol).mean())
                       for _ in range(N_ZUFALL)])
        zuf, sd = float(qs.mean()), float(qs.std())
        z = (anteil - zuf) / max(sd, 0.02)
        d = anteil - zuf
        g.update({"treffer": int(tr.sum()), "anteil": _r(anteil, 3), "zufall_anteil": _r(zuf, 3), "z": _r(z),
                  "toleranz_s": _r(tol)})
        if tr.sum() >= 2 and anteil >= GRENZ_ANTEIL and d >= GRENZ_D and z >= GRENZ_Z:
            g["einschaetzung"] = "bezogen"
        else:
            g["einschaetzung"] = "kein klarer Zusammenhang"
    # --- Bewegung gegen Lautstaerke (Kurven, Zufall durch zyklisches Verschieben)
    lk = np.asarray(musik["energie"]["lautheit_dbfs"], float)
    aufl = float(musik["energie"]["aufloesung_s"] or 1.0)
    bl = {"korrelation": None, "z": None, "einschaetzung": "zu wenig Daten"}
    res["bewegung_lautstaerke"] = bl
    if len(lk) >= 12 and len(energie) >= 12 * hz * aufl * 0.5:
        n = min(len(lk), int(T / aufl))
        lk = lk[:n]
        bw = _auf_raster(energie, hz, aufl, n)
        k = _korr(bw, lk)
        if k is not None and n >= 12:
            rng = np.random.RandomState(seed + 1)
            lo = max(2, int(0.1 * n))
            qs = np.array([_korr(np.roll(bw, int(rng.randint(lo, n - lo + 1))), lk) or 0.0 for _ in range(N_ZUFALL)])
            z = (k - qs.mean()) / max(float(qs.std()), 0.05)
            bl.update({"korrelation": _r(k), "z": _r(z)})
            bl["einschaetzung"] = ("gleichlaufend" if k >= KORR_MIN and z >= KORR_Z else
                                   "gegenlaeufig" if k <= -KORR_MIN and z <= -KORR_Z else "kein klarer Zusammenhang")
    res["wendepunkte"] = wendepunkte(musik, schnitte, T)
    # --- Bewegungsspitze gegen Hoehepunkt
    h = musik.get("hoehepunkt")
    sp = {"einschaetzung": "zu wenig Daten"}
    res["spitze_hoehepunkt"] = sp
    if len(energie) >= int(2 * hz) and h and h.get("aussagekraeftig"):
        k = max(1, int(hz))
        glatt = np.convolve(energie, np.ones(k) / k, mode="same")
        tp = float(np.argmax(glatt) + 0.5) / hz
        h0, h1 = h["start"], min(h["ende"], T)
        drin = (h0 - 0.5) <= tp <= (h1 + 0.5)
        sp.update({"spitze_s": _r(tp), "hoehepunkt": [h["start"], _r(h1)], "anteil_der_dauer": _r((h1 - h0) / T, 3),
                   "einschaetzung": "faellt zusammen" if drin else "faellt nicht zusammen"})
    elif h and not h.get("aussagekraeftig"):
        sp["grund"] = "kein echter musikalischer Hoehepunkt"
    return res


WENDE_TYPEN = ("Einsatz/Drop", "Break/Rückzug")


def wendepunkte(musik, schnitte, T):
    """Jeder musikalische Wendepunkt einzeln (Abschnittsgrenze, Einsatz/Drop, Break) mit dem naechsten Schnitt.
    Rechnet auch bei kurzen Reels, wo der Zufallsvergleich der Grenzen zu wenig Daten hat. Zufall: Anteil der Dauer,
    der innerhalb der Toleranz um irgendeinen Schnitt liegt (so oft traefe eine beliebige Stelle einen Schnitt)."""
    tol = _toleranz(musik.get("tempo_bpm"))
    punkte = [(a["start"], "Abschnittswechsel") for a in musik["abschnitte"][1:]]
    punkte += [(e["zeit_s"], e["typ"]) for e in musik.get("ereignisse") or [] if e.get("typ") in WENDE_TYPEN]
    punkte = sorted((float(t), typ) for t, typ in punkte if t is not None and tol <= t < T - tol)
    zusammen = []                                   # Abschnittswechsel und Einsatz an fast gleicher Stelle: eine Stelle
    for t, typ in punkte:
        if zusammen and t - zusammen[-1]["zeit_s"] <= tol:
            zusammen[-1]["typ"] += " + " + typ
            continue
        zusammen.append({"zeit_s": _r(t), "typ": typ})
    s = np.asarray(schnitte, float)
    for p in zusammen:
        if len(s):
            i = int(np.argmin(np.abs(s - p["zeit_s"])))
            p["schnitt_s"], p["abstand_s"] = _r(s[i]), _r(s[i] - p["zeit_s"])
            p["treffer"] = bool(abs(s[i] - p["zeit_s"]) <= tol)
        else:
            p["schnitt_s"], p["abstand_s"], p["treffer"] = None, None, False
    raster = np.arange(0.0, T, 0.01)
    zufall = float((np.abs(raster[:, None] - s[None, :]).min(axis=1) <= tol).mean()) if len(s) and len(raster) else 0.0
    return {"toleranz_s": _r(tol), "zufall_anteil": _r(zufall, 3), "punkte": zusammen,
            "treffer": int(sum(p["treffer"] for p in zusammen))}


# ---------------------------------------------------------------- Gesamt
def analysiere(wav, schnitte, energie, hz, dauer, sprache=None):
    """Gibt (musik, hinweis). musik["vergleich"] ist der Bild-Musik-Vergleich (None, wenn die Musik unzuverlaessig ist).
    Wirft nie; ohne verwertbaren Ton (None, kurzer Hinweis)."""
    musik, hinweis = messe(wav, sprache)
    if musik is None:
        return None, hinweis
    try:
        musik["vergleich"] = vergleiche(musik, schnitte, energie, hz, dauer) if musik["zuverlaessig"] else None
    except Exception as e:
        print("Warnung: Vergleich von Bild und Musik fehlgeschlagen: %s" % e, file=sys.stderr)
        musik["vergleich"] = None
    return musik, None


def bericht_zeilen(musik, hinweis=None):
    """Zeilen fuer bericht.md (Abschnitt 'Musik'). musik None -> nur Hinweis."""
    if musik is None:
        return ["- Musik: nicht ausgewertet (%s)" % (hinweis or "keine Angabe")]
    z = []
    ab = musik["abschnitte"]
    z.append("- Musikanalyse (hoerbild): %s BPM, Pulsklarheit %s (0 = kein Puls, 1 = klar)" % (musik.get("tempo_bpm"), musik.get("pulsklarheit")))
    if (musik.get("ton_dauer_s") or 0) > MAX_DAUER_S:
        z.append("- Nur die ersten 5 Minuten der Musik wurden analysiert (Tonspur %s s)." % musik["ton_dauer_s"])
    if not musik["zuverlaessig"]:
        z.append("- **Achtung, Musik unzuverlaessig:** " + "; ".join(musik["gruende_unzuverlaessig"])
                 + ". Deshalb keine Aussagen zu Abschnitten, Hoehepunkt, Tonart, Stimmung und kein Vergleich mit dem Bild (Rohdaten stehen in anker.json).")
        g = musik.get("gesang")
        if g:
            z.append("- Stimme: in %s %% der Zeit" % round(100 * (g["anteil"] or 0)))
        return z
    z.append("- Abschnitte (%d, aus Klang und Harmonie, nicht aus dem Bild): " % len(ab)
             + "; ".join("%s-%s %s%s, %s dB" % (_zeit(a["start"]), _zeit(a["ende"]), a["label"] or "?",
                                              (" (" + a["rolle"] + ")") if a.get("rolle") else "", a["pegel_db"]) for a in ab))
    h = musik.get("hoehepunkt")
    if h:
        z.append("- Hoehepunkt: Abschnitt %d (%s-%s), %s dB, Spanne laut-leise %s dB" % (
            h["abschnitt"], _zeit(h["start"]), _zeit(h["ende"]), h["pegel_db"], h["spanne_db"])
            if h["aussagekraeftig"] else "- Hoehepunkt: keiner (%s)" % h["hinweis"])
    e = musik["energie"]
    if e.get("verlauf"):
        z.append("- Lautstaerkeverlauf: %s" % e["verlauf"])
    t = musik["tonart"]
    z.append("- Tonart %s, Korrelation %s (Einstufung des Kerns: %s): **%s**%s" % (
        t["name"], t["korrelation"], t["sicherheit"], "eher sicher" if t["sicher"] else "unsicher, nicht darauf verlassen",
        "" if t["sicher"] else " (" + t["hinweis"] + ")"))
    s = musik["stimmung"]
    if s.get("stimmung"):
        z.append("- Stimmung (nur aus Klang geschaetzt, nicht aus dem Bild): %s (Erregung %s, Valenz %s)" % (s["stimmung"], s["erregung"], s["valenz"]))
    g = musik.get("gesang")
    if g:
        z.append("- Stimme: in %s %% der Zeit, %s" % (round(100 * (g["anteil"] or 0)), g.get("stil") or g.get("vortrag") or "?"))
    if musik.get("ereignisse"):
        z.append("- Auffaellige Stellen: " + "; ".join("%s %s" % (_zeit(x["zeit_s"]), x["typ"]) for x in musik["ereignisse"]))
    v = musik.get("vergleich")
    if v:
        z += ["", "Bild und Musik:", "", "| Abschnitt | Zeit | Pegel | Schnitte | pro 10 s | Bewegung |", "|---|---|---|---|---|---|"]
        for a in v["abschnitte"]:
            z.append("| %d | %s-%s | %s dB | %d | %s | %s |" % (a["nr"], _zeit(a["start"]), _zeit(a["ende"]), a["pegel_db"],
                                                            a["schnitte"], a["schnitte_pro_10s"], a["bewegung_mittel"]))
        g = v["grenzen"]
        if g["einschaetzung"] == "zu wenig Daten":
            z.append("")
            z.append("- Schnitte an Abschnittsgrenzen: zu wenig Daten, %s" % g["grund"])
        else:
            z.append("")
            z.append("- Schnitte an Abschnittsgrenzen: **%s** - %d von %d Schnitten liegen innerhalb %.2f s einer der %d Grenzen (%d %%), "
                     "Zufall waeren %d %% (z = %s)" % (g["einschaetzung"], g["treffer"], g["schnitte"], g["toleranz_s"], g["grenzen"],
                                                      round(100 * g["anteil"]), round(100 * g["zufall_anteil"]), g["z"]))
        w = v.get("wendepunkte")
        if w and w["punkte"]:
            teile = []
            for p in w["punkte"]:
                if p["schnitt_s"] is None:
                    teile.append("%s %s: kein Schnitt" % (_zeit(p["zeit_s"]), p["typ"]))
                else:
                    teile.append("%s %s: %s (naechster Schnitt %s, %+.2f s)" % (
                        _zeit(p["zeit_s"]), p["typ"], "**Schnitt**" if p["treffer"] else "kein Schnitt",
                        _zeit(p["schnitt_s"]), p["abstand_s"]))
            z.append("- Musikalische Wendepunkte einzeln (Schnitt zaehlt innerhalb %.2f s): %s" % (w["toleranz_s"], "; ".join(teile)))
            z.append("  - %d von %d getroffen. Bei dieser Schnittdichte laege an %d %% aller Stellen zufaellig ein Schnitt so nah; "
                     "erst deutlich mehr Treffer als das spricht fuer Absicht, einzelne Treffer beweisen nichts" % (
                         w["treffer"], len(w["punkte"]), round(100 * w["zufall_anteil"])))
        elif w:
            z.append("- Musikalische Wendepunkte: keine (ein durchgehender Teil ohne Einsatz, Drop oder Break)")
        b = v["bewegung_lautstaerke"]
        if b["korrelation"] is None:
            z.append("- Bewegung und Lautstaerke: zu wenig Daten")
        else:
            z.append("- Bewegung und Lautstaerke: **%s** (Korrelation %s, z = %s gegen verschobene Kurve)" % (b["einschaetzung"], b["korrelation"], b["z"]))
        s = v["spitze_hoehepunkt"]
        if s.get("spitze_s") is not None:
            z.append("- Bewegungsspitze bei %s: %s mit dem musikalischen Hoehepunkt (%s-%s). Der Hoehepunkt nimmt %d %% der Dauer ein, "
                     "ein Zufallstreffer waere also in etwa %d %% der Faelle zu erwarten; eine einzelne Stelle beweist keinen Zusammenhang" % (
                         _zeit(s["spitze_s"]), s["einschaetzung"], _zeit(s["hoehepunkt"][0]), _zeit(s["hoehepunkt"][1]),
                         round(100 * s["anteil_der_dauer"]), round(100 * min(1.0, s["anteil_der_dauer"] + 1.0 / max(musik["dauer_s"], 1.0)))))
        else:
            z.append("- Bewegungsspitze und Hoehepunkt: %s" % s.get("grund", "zu wenig Daten"))
        z.append("- Schwellen: %s. Abschnittsgrenzen sind nur auf etwa einen Schlag genau." % v["schwellen"])
    return z
