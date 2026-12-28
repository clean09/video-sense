# -*- coding: utf-8 -*-
"""musik.py - music analysis (optional) and comparison of picture and music.

Uses the analysis core in hoerbild/ (sections, peak, key, mood, vocals) on the audio that anker.py has already
extracted, and relates cuts and the motion curve to it.

Flow:
  1. messe(wav, dauer)                          -> compact dict or None (+ note)
  2. vergleiche(musik, schnitte, energie, hz, dauer) -> cuts and motion per section, cuts at section boundaries
                                                     against chance, motion peak against musical peak
  3. analysiere(...)                            -> (dict | None, note): both together, never aborts

Only what was measured is reported. Without distance to chance the verdict is "no clear link", with too little data
"not enough data". The chance comparison follows tonbild.py: shift the cut times cyclically, count the hits again.
The verdicts and turning-point types stored in the result stay German (schema 2 will rename them); VERDICTS and
TYPES translate them for the report.
"""
import sys

import numpy as np

from erleben import zeit as _zeit

# ---------------------------------------------------------------- Constants
MAX_DAUER_S = 300           # longer audio tracks: only the first 5 minutes (runtime)
MIN_DAUER_S = 5.0           # shorter: no music analysis
STUMM_SCHWELLE = 0.003      # largest absolute sample below this: practically no sound (as in tonbild.py)
KURZ_S = 30.0               # below this duration key/chords are especially uncertain
GRENZ_TOL_S = 0.25          # cut "at the boundary": closer than one beat + 0.1 s (boundaries snap to beats), at least 0.25 s ...
GRENZ_TOL_MAX_S = 0.75      # ... and at most 0.75 s; the chance comparison uses the same tolerance
N_ZUFALL = 300              # cyclic shifts
MIN_SHIFT_S = 1.0
MIN_SCHNITTE = 6            # below this: not enough data
MIN_ABSCHNITTE = 3          # at least 2 inner boundaries
MIN_SPANNE_DB = 3.0         # a peak only if loud and quiet differ by at least 3 dB

# Reliability of the music (fixed before evaluating real videos)
SPRACHE_ANTEIL = 0.5        # transcript covers at least 50 % of the duration ...
PULS_SPRACHE = 0.30         # ... and the pulse is weak (pulse clarity < 0.30)
GESANG_ANTEIL = 0.60        # voice at least 60 % of the time ...
PULS_GESANG = 0.15          # ... without a clear pulse (speech, rap without a beat)
PULS_KEIN = 0.15            # no pulse and ...
OHNE_AKKORD = 0.90          # ... almost no recognisable chord: noise or sound effects
TON_KORR = 0.50             # key is solid: correlation >= 0.5 ...
TON_ABSTAND = 0.10          # ... and margin to the second-best key >= 0.10 ...

# Held tones: a spectral peak that stays on one frequency. Speech pitch glides, so this finds a quiet
# music bed under a voice. Measured: clean speech and noise 0 %, chords 20 dB under speech 93 %,
# 30 dB under only 5 % (too quiet to be found).
HALTE_S = 1.5               # a peak must stay this long (one frame may be missing)
HALTE_DB = 12.0             # and stand out this far from the spectrum around it
HALTE_ANTEIL = 0.20         # share of the duration from which held tones are reported as present

# Thresholds of the verdict "cuts at section boundaries" (as in tonbild.py: distance to chance in share points)
GRENZ_ANTEIL = 0.30         # at least 30 % of the cuts at a boundary (and at least 2 hits)
GRENZ_D = 0.25              # and at least 25 points above chance
GRENZ_Z = 3.0               # and z >= 3 (spread at least 0.02)
KORR_MIN = 0.30             # motion and loudness: correlation at least 0.30 ...
KORR_Z = 3.0                # ... and z >= 3 against the cyclically shifted curve


# Display text for stored values (the values themselves stay German)
VERDICTS = {"bezogen": "linked", "kein klarer Zusammenhang": "no clear link", "zu wenig Daten": "not enough data",
            "gleichlaufend": "moving together", "gegenlaeufig": "moving in opposite directions",
            "faellt zusammen": "coincides", "faellt nicht zusammen": "does not coincide"}
TYPES = {"Abschnittswechsel": "section change", "Einsatz/Drop": "entry/drop", "Break/Rückzug": "break",
         "Stille": "silence", "Akzent": "accent"}
NOTES = {"aus (--ohne-musik)": "off (--ohne-musik)", "Musikanalyse fehlgeschlagen": "music analysis failed"}  # set in anker.py


def _types(typ):
    return " + ".join(TYPES.get(t, t) for t in str(typ).split(" + "))


def schwellen_text():
    return ("Cuts at boundaries: >= 30 % of the cuts (at least 2) within one beat + 0.1 s (0.25 to 0.75 s), at least 25 points above chance and z >= 3; "
            "otherwise no clear link; under 6 cuts or 3 sections not enough data")


def _r(x, n=2):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


# ---------------------------------------------------------------- Measure
def _stumm(wav):
    import soundfile as sf
    y, _sr = sf.read(wav, dtype="float32", always_2d=True)
    return y.size == 0 or float(np.max(np.abs(y))) < STUMM_SCHWELLE, y.shape[0] / float(_sr)


def gehaltene_toene(y, sr):
    """{"anteil": share of the time with at least one held tone, "ab_s": first such moment or None}."""
    import librosa
    from scipy.ndimage import maximum_filter1d, median_filter
    n, hop = 8192 * sr // 22050, 2048 * sr // 22050
    a = 20 * np.log10(np.abs(librosa.stft(y, n_fft=n, hop_length=hop))[int(50 * n / sr):int(4000 * n / sr)] + 1e-6)
    laenge = int(round(HALTE_S * sr / hop))
    if a.shape[1] < laenge:
        return {"anteil": 0.0, "ab_s": None}
    spitze = ((a == maximum_filter1d(a, 7, axis=0)) & (a - median_filter(a, size=(61, 1)) > HALTE_DB)
              & (a > a.max() - 60))
    breit = maximum_filter1d(spitze.astype(np.uint8), 3, axis=0)        # the tone may move by one bin
    c = np.cumsum(np.pad(breit, ((0, 0), (1, 0))), axis=1, dtype=np.int32)
    lauf = (c[:, laenge:] - c[:, :-laenge]) >= laenge - 1
    halt = np.zeros(spitze.shape, bool)
    for k in range(laenge):
        halt[:, k:k + lauf.shape[1]] |= lauf
    da = (halt & spitze).any(axis=0)
    return {"anteil": _r(da.mean()), "ab_s": _r(np.argmax(da) * hop / sr, 1) if da.any() else None}


def _halte_zeile(musik):
    h = musik.get("gehaltene_toene")
    if not h:
        return []
    if h["anteil"] >= HALTE_ANTEIL:
        return ["- Held tones: **yes**, %d %% of the time, first at %s. Sustained notes, so very likely a music bed, also under "
                "any voice (a steady hum or whine would look the same)" % (round(100 * h["anteil"]), _zeit(h["ab_s"]))]
    return ["- Held tones: hardly any (%d %% of the time). This does not rule out a very quiet or purely percussive "
            "music bed" % round(100 * h["anteil"])]


def messe(wav, sprache=None):
    """Returns (musik, note). musik = compact dict or None. Never raises.
    sprache: list of {start, ende, text} from the transcript (or None / empty)."""
    from pathlib import Path
    try:
        if not wav:
            return None, "no audio"
        stumm, dauer = _stumm(wav)
        if stumm:
            return None, "audio track practically silent"
        if dauer < MIN_DAUER_S:
            return None, "audio too short (under %.0f s)" % MIN_DAUER_S
        from hoerbild import psychoacoustics as pa, semantics as se
        cfg = pa.FeatureConfig(max_duration=float(MAX_DAUER_S))
        b = se.build_report(pa.extract_features(Path(wav), cfg), cfg)
        musik = _kompakt(b, min(dauer, MAX_DAUER_S), sprache)
        musik["ton_dauer_s"] = _r(dauer, 1)
        import soundfile as sf
        y, sr = sf.read(wav, dtype="float32", always_2d=True, frames=int(MAX_DAUER_S * sf.info(wav).samplerate))
        musik["gehaltene_toene"] = gehaltene_toene(y.mean(axis=1), sr)
        return musik, None
    except Exception as e:  # never abort the analysis
        print("Warning: music analysis failed: %s" % e, file=sys.stderr)
        return None, "music analysis failed (%s)" % type(e).__name__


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
                 "sections differ by less than %.0f dB: no real peak" % MIN_SPANNE_DB}
    ku = b.get("kurven") or {}

    # --- reliability
    gruende = []
    sprach_anteil = None
    if sprache:
        sprach_anteil = min(1.0, sum(max(0.0, s["ende"] - s["start"]) for s in sprache) / max(dauer, 1e-6))
    if puls is not None and sprach_anteil is not None and sprach_anteil >= SPRACHE_ANTEIL and puls < PULS_SPRACHE:
        gruende.append("audio is mostly speech (transcript covers %d %%, weak pulse)" % round(100 * sprach_anteil))
    if puls is not None and gesangsanteil is not None and gesangsanteil >= GESANG_ANTEIL and puls < PULS_GESANG:
        gruende.append("voice dominates (%d %% of the time) without a clear pulse: probably speech or spoken-word vocals" % round(100 * gesangsanteil))
    if puls is not None and akk_ohne is not None and puls < PULS_KEIN and akk_ohne >= OHNE_AKKORD and not gruende:
        gruende.append("no recognisable pulse and hardly any chord: noise or sound effects rather than music")
    zuverlaessig = not gruende

    korr = ta.get("korrelation")
    abst = ta.get("abstand_zur_zweiten")
    sicher = bool(korr is not None and korr >= TON_KORR and (abst is None or abst >= TON_ABSTAND))
    ton_hinweis = []
    if korr is None or korr < TON_KORR:
        ton_hinweis.append("correlation with the key profile below %.1f" % TON_KORR)
    elif abst is not None and abst < TON_ABSTAND:
        ton_hinweis.append("second-best key is only %.2f behind" % abst)
    if dauer < KURZ_S:
        ton_hinweis.append("clip under %d s: key and chords are always uncertain over such a short stretch" % KURZ_S)
        sicher = False
    if not zuverlaessig:
        ton_hinweis.append("music unreliable overall")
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


# ---------------------------------------------------------------- Compare
def _toleranz(bpm):
    return float(np.clip(60.0 / bpm + 0.1, GRENZ_TOL_S, GRENZ_TOL_MAX_S)) if bpm else GRENZ_TOL_S


def _an_grenze(schnitte, grenzen, tol=GRENZ_TOL_S):
    s = np.asarray(schnitte, float)
    if len(s) == 0 or len(grenzen) == 0:
        return np.zeros(len(s), bool)
    g = np.asarray(grenzen, float)
    return np.abs(s[:, None] - g[None, :]).min(axis=1) <= tol


def _auf_raster(energie, hz, aufl, n):
    """Averages the motion curve (hz) onto the grid of the loudness curve (aufl seconds, n values)."""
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
    """Picture against music. schnitte: times in s, energie: motion curve (hz values/s), dauer: video duration in s."""
    schnitte = [float(t) for t in schnitte]
    energie = np.asarray(energie if energie is not None else [], float)
    ab = musik["abschnitte"]
    T = min(float(dauer), float(musik.get("dauer_s") or dauer))
    schnitte = [t for t in schnitte if 0.0 <= t < T]
    energie = energie[:int(np.ceil(T * hz))]
    res = {"schwellen": schwellen_text(), "abschnitte": [], "grenzen": None, "bewegung_lautstaerke": None,
           "spitze_hoehepunkt": None}
    # --- per section
    for a in ab:
        a0, a1 = a["start"], min(a["ende"], T)
        d = max(a1 - a0, 1e-6)
        n_c = sum(1 for t in schnitte if a0 <= t < a1)
        i0, i1 = int(a0 * hz), max(int(a0 * hz) + 1, int(a1 * hz))
        bw = float(energie[i0:i1].mean()) if len(energie) > i0 else None
        res["abschnitte"].append({"nr": a["nr"], "start": a["start"], "ende": _r(a1), "pegel_db": a["pegel_db"],
                                  "schnitte": n_c, "schnitte_pro_10s": _r(n_c / d * 10.0), "bewegung_mittel": _r(bw, 3)})
    # --- cuts at section boundaries against chance
    grenzen = [a["start"] for a in ab[1:] if a["start"] < T - GRENZ_TOL_S]
    n_s = len(schnitte)
    tol = _toleranz(musik.get("tempo_bpm"))
    g = {"schnitte": n_s, "grenzen": len(grenzen), "treffer": None, "anteil": None, "zufall_anteil": None, "z": None,
         "einschaetzung": "zu wenig Daten", "grund": None}
    res["grenzen"] = g
    if n_s < MIN_SCHNITTE:
        g["grund"] = "only %d cuts, computed from %d" % (n_s, MIN_SCHNITTE)
    elif len(ab) < MIN_ABSCHNITTE or len(grenzen) < MIN_ABSCHNITTE - 1:
        g["grund"] = "only %d section(s) in the music, computed from %d" % (len(ab), MIN_ABSCHNITTE)
    elif T < 2 * MIN_SHIFT_S + 1.0:
        g["grund"] = "video too short"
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
    # --- motion against loudness (curves, chance via cyclic shifting)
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
    # --- motion peak against musical peak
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
        sp["grund"] = "no real musical peak"
    return res


WENDE_TYPEN = ("Einsatz/Drop", "Break/Rückzug")


def wendepunkte(musik, schnitte, T):
    """Every musical turning point on its own (section boundary, entry/drop, break) with the nearest cut.
    Also works for short reels where the chance comparison of the boundaries has too little data. Chance: share of the
    duration that lies within the tolerance of any cut (how often an arbitrary moment would hit a cut)."""
    tol = _toleranz(musik.get("tempo_bpm"))
    punkte = [(a["start"], "Abschnittswechsel") for a in musik["abschnitte"][1:]]
    punkte += [(e["zeit_s"], e["typ"]) for e in musik.get("ereignisse") or [] if e.get("typ") in WENDE_TYPEN]
    punkte = sorted((float(t), typ) for t, typ in punkte if t is not None and tol <= t < T - tol)
    zusammen = []                                   # section change and entry at almost the same spot: one spot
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


# ---------------------------------------------------------------- Total
def analysiere(wav, schnitte, energie, hz, dauer, sprache=None):
    """Returns (musik, note). musik["vergleich"] is the picture-music comparison (None if the music is unreliable).
    Never raises; without usable audio (None, short note)."""
    musik, hinweis = messe(wav, sprache)
    if musik is None:
        return None, hinweis
    try:
        musik["vergleich"] = vergleiche(musik, schnitte, energie, hz, dauer) if musik["zuverlaessig"] else None
    except Exception as e:
        print("Warning: comparing picture and music failed: %s" % e, file=sys.stderr)
        musik["vergleich"] = None
    return musik, None


def bericht_zeilen(musik, hinweis=None):
    """Lines for bericht.md (section 'Musik'). musik None -> note only."""
    if musik is None:
        return ["- Music: not analysed (%s)" % (NOTES.get(hinweis, hinweis) or "no reason given")]
    z = []
    ab = musik["abschnitte"]
    z.append("- Music analysis (hoerbild): %s BPM, pulse clarity %s (0 = no pulse, 1 = clear)" % (musik.get("tempo_bpm"), musik.get("pulsklarheit")))
    z += _halte_zeile(musik)
    if (musik.get("ton_dauer_s") or 0) > MAX_DAUER_S:
        z.append("- Only the first 5 minutes of the music were analysed (audio track %s s)." % musik["ton_dauer_s"])
    if not musik["zuverlaessig"]:
        z.append("- **Warning, music unreliable:** " + "; ".join(musik["gruende_unzuverlaessig"])
                 + ". Therefore no statements about sections, peak, key or mood and no comparison with the picture (raw data is in anker.json).")
        g = musik.get("gesang")
        if g:
            z.append("- Voice: %s %% of the time" % round(100 * (g["anteil"] or 0)))
        return z
    z.append("- Sections (%d, from sound and harmony, not from the picture): " % len(ab)
             + "; ".join("%s-%s %s%s, %s dB" % (_zeit(a["start"]), _zeit(a["ende"]), a["label"] or "?",
                                              (" (" + a["rolle"] + ")") if a.get("rolle") else "", a["pegel_db"]) for a in ab))
    h = musik.get("hoehepunkt")
    if h:
        z.append("- Peak: section %d (%s-%s), %s dB, loud-quiet range %s dB" % (
            h["abschnitt"], _zeit(h["start"]), _zeit(h["ende"]), h["pegel_db"], h["spanne_db"])
            if h["aussagekraeftig"] else "- Peak: none (%s)" % h["hinweis"])
    e = musik["energie"]
    if e.get("verlauf"):
        z.append("- Loudness over time: %s" % e["verlauf"])
    t = musik["tonart"]
    z.append("- Key %s, correlation %s (core rating: %s): **%s**%s" % (
        t["name"], t["korrelation"], t["sicherheit"], "fairly solid" if t["sicher"] else "uncertain, do not rely on it",
        "" if t["sicher"] else " (" + t["hinweis"] + ")"))
    s = musik["stimmung"]
    if s.get("stimmung"):
        z.append("- Mood (estimated from sound only, not from the picture): %s (arousal %s, valence %s)" % (s["stimmung"], s["erregung"], s["valenz"]))
    g = musik.get("gesang")
    if g:
        z.append("- Voice: %s %% of the time, %s" % (round(100 * (g["anteil"] or 0)), g.get("stil") or g.get("vortrag") or "?"))
    if musik.get("ereignisse"):
        z.append("- Notable spots: " + "; ".join("%s %s" % (_zeit(x["zeit_s"]), _types(x["typ"])) for x in musik["ereignisse"]))
    v = musik.get("vergleich")
    if v:
        z += ["", "Picture and music:", "", "| Section | Time | Level | Cuts | per 10 s | Motion |", "|---|---|---|---|---|---|"]
        for a in v["abschnitte"]:
            z.append("| %d | %s-%s | %s dB | %d | %s | %s |" % (a["nr"], _zeit(a["start"]), _zeit(a["ende"]), a["pegel_db"],
                                                            a["schnitte"], a["schnitte_pro_10s"], a["bewegung_mittel"]))
        g = v["grenzen"]
        if g["einschaetzung"] == "zu wenig Daten":
            z.append("")
            z.append("- Cuts at section boundaries: not enough data, %s" % g["grund"])
        else:
            z.append("")
            z.append("- Cuts at section boundaries: **%s** - %d of %d cuts lie within %.2f s of one of the %d boundaries (%d %%), "
                     "chance would be %d %% (z = %s)" % (VERDICTS[g["einschaetzung"]], g["treffer"], g["schnitte"], g["toleranz_s"], g["grenzen"],
                                                      round(100 * g["anteil"]), round(100 * g["zufall_anteil"]), g["z"]))
        w = v.get("wendepunkte")
        if w and w["punkte"]:
            teile = []
            for p in w["punkte"]:
                if p["schnitt_s"] is None:
                    teile.append("%s %s: no cut" % (_zeit(p["zeit_s"]), _types(p["typ"])))
                else:
                    teile.append("%s %s: %s (nearest cut %s, %+.2f s)" % (
                        _zeit(p["zeit_s"]), _types(p["typ"]), "**cut**" if p["treffer"] else "no cut",
                        _zeit(p["schnitt_s"]), p["abstand_s"]))
            z.append("- Musical turning points one by one (a cut counts within %.2f s): %s" % (w["toleranz_s"], "; ".join(teile)))
            z.append("  - %d of %d hit. At this cut density %d %% of all moments would have a cut that close by chance; "
                     "only clearly more hits than that suggest intent, single hits prove nothing" % (
                         w["treffer"], len(w["punkte"]), round(100 * w["zufall_anteil"])))
        elif w:
            z.append("- Musical turning points: none (one continuous part without entry, drop or break)")
        b = v["bewegung_lautstaerke"]
        if b["korrelation"] is None:
            z.append("- Motion and loudness: not enough data")
        else:
            z.append("- Motion and loudness: **%s** (correlation %s, z = %s against the shifted curve)" % (VERDICTS[b["einschaetzung"]], b["korrelation"], b["z"]))
        s = v["spitze_hoehepunkt"]
        if s.get("spitze_s") is not None:
            z.append("- Motion peak at %s: %s with the musical peak (%s-%s). The peak section covers %d %% of the duration, "
                     "so a chance hit would be expected in about %d %% of cases; a single spot proves no connection" % (
                         _zeit(s["spitze_s"]), VERDICTS[s["einschaetzung"]], _zeit(s["hoehepunkt"][0]), _zeit(s["hoehepunkt"][1]),
                         round(100 * s["anteil_der_dauer"]), round(100 * min(1.0, s["anteil_der_dauer"] + 1.0 / max(musik["dauer_s"], 1.0)))))
        else:
            z.append("- Motion peak and musical peak: %s" % s.get("grund", "not enough data"))
        z.append("- Thresholds: %s. Section boundaries are only accurate to about one beat." % v["schwellen"])
    return z
