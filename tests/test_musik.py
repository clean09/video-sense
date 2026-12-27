# -*- coding: utf-8 -*-
"""Test fuer musik.py (Musikanalyse und Vergleich von Bild und Musik) mit synthetischem Video und Ton bekannter Wahrheit.

Ohne pytest lauffaehig, ohne Netzwerk, Exit-Code 1 bei Fehlern. Laufzeit etwa 1-2 Minuten.
Ton: 60 s, sechs Abschnitte zu je 10 s, abwechselnd leise (Pad) und laut (Akkorde, Bass, Schlag). Wahrheit der Grenzen:
10, 20, 30, 40, 50 s.
  (a) Schnitte auf den Grenzen            -> "bezogen"
  (b) gleicher Ton, Schnitte woanders      -> "kein klarer Zusammenhang"
  (c) stummer Ton, fehlender Ton           -> kein Absturz, musik None mit Hinweis
  (d) Rauschen, Sprache (mit Transkript)   -> als unzuverlaessig markiert, kein Bildvergleich
"""
import os
import sys
import wave
import subprocess

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HIER)
sys.path.insert(0, PROJ)
import anker  # noqa: E402
import musik  # noqa: E402

AUS = os.path.join(PROJ, "ausgabe", "_test_musik")
W, H, FPS, SR = 160, 90, 15, 22050
DAUER, ABSCHNITT = 60.0, 10.0
GRENZEN = [10.0, 20.0, 30.0, 40.0, 50.0]
CUTS_A = [4.9, 10.0, 20.0, 30.0, 40.0, 50.0, 55.1]       # fuenf Schnitte auf den Grenzen, zwei dazwischen
CUTS_B = [4.0, 14.0, 24.0, 34.0, 44.0, 54.0, 58.0]       # alle mindestens 4 s von jeder Grenze entfernt
ergebnisse = []


def pruefe(name, bedingung, detail=""):
    ergebnisse.append((name, bool(bedingung)))
    print(("OK    " if bedingung else "FEHLER"), name, detail)


# ---------------------------------------------------------------- Ton
def schreibe_wav(pfad, y):
    with wave.open(pfad, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes())


def _ton(f, d, harm=(1,)):
    t = np.arange(int(d * SR)) / SR
    return sum((1.0 / h) * np.sin(2 * np.pi * f * h * t) for h in harm)


def _stoss(seg, wert, i0):
    m = min(len(wert), len(seg) - i0)
    if m > 0:
        seg[i0:i0 + m] += wert[:m]


def baue_musik():
    rng = np.random.RandomState(3)
    pad = [[220, 261.63, 329.63], [196, 246.94, 293.66]]
    akk = [[174.61, 220, 261.63], [130.81, 164.81, 196], [196, 246.94, 293.66], [220, 261.63, 329.63]]
    kick_t = np.arange(int(0.2 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 + 90 * np.exp(-kick_t * 30)) * kick_t) * np.exp(-kick_t * 18) * 0.9
    hat_t = np.arange(int(0.05 * SR)) / SR
    y = np.zeros(int(DAUER * SR), np.float32)
    n = int(ABSCHNITT * SR)
    for k in range(int(DAUER / ABSCHNITT)):
        seg = np.zeros(n)
        if k % 2 == 0:                                    # leise: langsame Akkordflaeche
            for j in range(3):
                s = sum(_ton(f, 3.5) for f in pad[j % 2]) * 0.015
                _stoss(seg, s * np.hanning(len(s)), int(j * 3.5 * SR))
        else:                                             # laut: Akkorde, Schlag auf jedem Halbsekundenschritt
            for j in range(int(ABSCHNITT / 0.5)):
                i0 = int(j * 0.5 * SR)
                if j % 2 == 0:
                    s = sum(_ton(f, 1.0, (1, 2, 3, 4)) for f in akk[(j // 2) % 4]) * 0.12
                    _stoss(seg, s * np.exp(-np.arange(len(s)) / SR * 1.2), i0)
                _stoss(seg, kick, i0)
                if j % 2 == 1:
                    _stoss(seg, rng.randn(len(hat_t)) * np.exp(-hat_t * 80) * 0.25, i0)
        y[k * n:(k + 1) * n] = seg
    return np.clip(y, -1, 1)


def baue_rauschen(d=20.0):
    return (np.random.RandomState(5).randn(int(d * SR)) * 0.15).astype(np.float32)


def baue_sprache(d=20.0):
    """Sprachaehnlich: Stimmlippen-Obertoene mit Formanten, gleitende Tonhoehe, unregelmaessige Silben mit Pausen, kein Puls."""
    rng = np.random.RandomState(6)
    n = int(d * SR)
    t = np.arange(n) / SR
    f0 = 130 + 30 * np.sin(2 * np.pi * 0.23 * t) + 10 * np.sin(2 * np.pi * 0.7 * t)
    ph = 2 * np.pi * np.cumsum(f0) / SR
    y = np.zeros(n)
    for h in range(1, 40):
        a = sum(g * np.exp(-0.5 * ((h * f0 - fc) / 150.0) ** 2) for fc, g in ((700, 1.0), (1200, 0.6), (2600, 0.3))) + 0.02 / h
        y += a * np.sin(h * ph)
    env = np.zeros(n)
    i = 0
    while i < n:
        L = int(rng.uniform(0.12, 0.28) * SR)
        pause = int(rng.uniform(0.03, 0.5) * SR)
        if i + L <= n:
            env[i:i + L] = np.hanning(L)
        i += L + pause
    y = y * env
    return (y / (np.abs(y).max() + 1e-9) * 0.4).astype(np.float32)


# ---------------------------------------------------------------- Video
def schreibe_video(pfad, cuts, wav_pfad, dauer=DAUER, schnell_ab=None):
    """Szenen mit eigenem Hintergrund zwischen den Schnitten. Ein Balken wandert nur in den lauten Abschnitten
    (ungerade 10-s-Abschnitte), im letzten doppelt so schnell: Bewegungsspitze liegt im lautesten Abschnitt."""
    rng = np.random.RandomState(1)
    bgs = []
    for farbe in ((60, 40, 30), (30, 90, 60), (90, 60, 120), (120, 90, 30), (40, 60, 130), (100, 40, 70), (30, 110, 110), (110, 110, 40)):
        bg = np.zeros((H, W, 3), np.float32) + np.array(farbe, np.float32)
        bg += rng.randint(0, 50, (H, W, 1)).astype(np.float32)
        bgs.append(np.clip(bg, 0, 255).astype(np.uint8))
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-"]
    cmd += ["-an"] if wav_pfad is None else ["-i", wav_pfad, "-c:a", "aac", "-b:a", "128k", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", pfad]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(int(dauer * FPS)):
        t = i / FPS
        f = bgs[sum(1 for c in cuts if c <= t) % len(bgs)].copy()
        ab = int(t // ABSCHNITT)
        if schnell_ab is not None and ab % 2 == 1:
            tempo = 160.0 if ab == schnell_ab else 80.0
            x = int(5 + (t * tempo) % (W - 30))
            f[40:55, x:x + 20] = (40, 200, 255)
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0, "ffmpeg fehlgeschlagen"


def fuehre(video, name, **kw):
    return anker.analysiere(video, os.path.join(AUS, name), sprache=False, klang=False, **kw)


def main():
    os.makedirs(AUS, exist_ok=True)
    wav = os.path.join(AUS, "musik.wav")
    schreibe_wav(wav, baue_musik())

    # ---- (a) Schnitte auf den Grenzen, (b) gleicher Ton, Schnitte woanders
    va, vb = os.path.join(AUS, "a.mp4"), os.path.join(AUS, "b.mp4")
    schreibe_video(va, CUTS_A, wav, schnell_ab=5)
    schreibe_video(vb, CUTS_B, wav, schnell_ab=5)
    da = fuehre(va, "a")
    m = (da["ton"] or {}).get("musik")
    pruefe("(a) Musik gemessen, zuverlaessig", m is not None and m["zuverlaessig"], str(m and m["gruende_unzuverlaessig"]))
    if m:
        grenzen_gef = [a["start"] for a in m["abschnitte"][1:]]
        pruefe("(a) Abschnitte: 6 laut/leise, Grenzen nahe 10/20/30/40/50 s",
               len(m["abschnitte"]) == 6 and all(abs(g - w) < 1.0 for g, w in zip(grenzen_gef, GRENZEN)), str(grenzen_gef))
        pegel = [x["pegel_db"] for x in m["abschnitte"]]
        pruefe("(a) laute Abschnitte (gerade Nr.) mind. 10 dB ueber den leisen", min(pegel[1::2]) - max(pegel[0::2]) >= 10, str(pegel))
        pruefe("(a) Hoehepunkt aussagekraeftig, einer der lauten Abschnitte", bool(m["hoehepunkt"]) and m["hoehepunkt"]["aussagekraeftig"]
               and m["hoehepunkt"]["abschnitt"] % 2 == 0)
        pruefe("(a) Tonart mit Unsicherheit angegeben", "sicher" in m["tonart"] and bool(m["tonart"]["hinweis"]))
        v = m["vergleich"]
        g = v["grenzen"]
        pruefe("(a) Schnitte an Grenzen: bezogen", g["einschaetzung"] == "bezogen", str(g))
        pruefe("(a) Treffer deutlich ueber Zufall", g["treffer"] is not None and g["treffer"] >= 3 and g["anteil"] - g["zufall_anteil"] >= 0.25)
        bew = [a["bewegung_mittel"] for a in v["abschnitte"]]
        pruefe("(a) Bewegung nur in lauten Abschnitten", len(bew) == 6 and min(bew[1::2]) > max(bew[0::2]), str(bew))
        sp = v["spitze_hoehepunkt"]
        pruefe("(a) Bewegungsspitze faellt mit dem Hoehepunkt zusammen", sp["einschaetzung"] == "faellt zusammen", str(sp))
        zeilen = "\n".join(musik.bericht_zeilen(m))
        pruefe("(a) Berichtsabschnitt vorhanden", "Cuts at section boundaries" in zeilen and "**linked**" in zeilen)
    db = fuehre(vb, "b")
    mb = (db["ton"] or {}).get("musik")
    pruefe("(b) Musik gemessen", mb is not None and mb["zuverlaessig"])
    if mb:
        g = mb["vergleich"]["grenzen"]
        pruefe("(b) Schnitte woanders: kein klarer Zusammenhang", g["einschaetzung"] == "kein klarer Zusammenhang", str(g))
        pruefe("(b) keine Treffer an Grenzen", g["treffer"] == 0)

    # ---- (c) stumm und fehlend
    stumm = os.path.join(AUS, "stumm.wav")
    schreibe_wav(stumm, np.zeros(SR * 8, np.float32))
    mm, hint = musik.messe(stumm)
    pruefe("(c) stummer Ton: None mit Hinweis", mm is None and bool(hint), str(hint))
    mm, hint = musik.messe(os.path.join(AUS, "gibt_es_nicht.wav"))
    pruefe("(c) fehlende Datei: None mit Hinweis, kein Absturz", mm is None and bool(hint), str(hint))
    mm, hint = musik.analysiere(None, CUTS_A, [], 10, DAUER)
    pruefe("(c) kein Ton (None): kein Absturz", mm is None and bool(hint), str(hint))
    kurz = os.path.join(AUS, "kurz.wav")
    schreibe_wav(kurz, 0.3 * np.sin(2 * np.pi * 440 * np.arange(SR * 2) / SR).astype(np.float32))
    mm, hint = musik.messe(kurz)
    pruefe("(c) zu kurzer Ton: None mit Hinweis", mm is None and bool(hint), str(hint))
    # ganze Pipeline: Video mit stummer Tonspur, Video ohne Tonspur, Musik abgeschaltet
    vs, vo, vk = os.path.join(AUS, "c_stumm.mp4"), os.path.join(AUS, "c_ohne.mp4"), os.path.join(AUS, "c_aus.mp4")
    schreibe_video(vs, [2.0, 4.0], stumm, dauer=6.0)
    schreibe_video(vo, [2.0, 4.0], None, dauer=6.0)
    ton6 = os.path.join(AUS, "ton6.wav")
    schreibe_wav(ton6, 0.3 * np.sin(2 * np.pi * 440 * np.arange(SR * 6) / SR).astype(np.float32))
    schreibe_video(vk, [2.0, 4.0], ton6, dauer=6.0)
    ds, do, dk = fuehre(vs, "c_stumm"), fuehre(vo, "c_ohne"), fuehre(vk, "c_aus", musik=False)
    pruefe("(c) Video mit stummer Spur: Analyse laeuft, musik None", ds["schnitte"] is not None and ((ds["ton"] or {}).get("musik") is None))
    pruefe("(c) Video ohne Ton: Analyse laeuft, ton None", do["ton"] is None and len(do["szenen"]) == 3)
    pruefe("(c) --ohne-musik: musik None, Hinweis 'aus'", dk["ton"]["musik"] is None and "aus" in dk["ton"]["musik_hinweis"],
           str(dk["ton"].get("musik_hinweis")))

    # ---- (d) Rauschen und Sprache sind unzuverlaessig
    rau = os.path.join(AUS, "rauschen.wav")
    schreibe_wav(rau, baue_rauschen())
    mr, _h = musik.analysiere(rau, CUTS_A, np.zeros(200), 10, 20.0)
    pruefe("(d) Rauschen: als unzuverlaessig markiert", mr is not None and not mr["zuverlaessig"] and bool(mr["gruende_unzuverlaessig"]),
           str(mr and mr["gruende_unzuverlaessig"]))
    pruefe("(d) Rauschen: kein Bildvergleich", mr is not None and mr["vergleich"] is None)
    pruefe("(d) Rauschen: Tonart nicht als sicher", mr is not None and not mr["tonart"]["sicher"])
    spr = os.path.join(AUS, "sprache.wav")
    schreibe_wav(spr, baue_sprache())
    transkript = [{"start": 0.3, "ende": 9.0, "text": "x"}, {"start": 9.5, "ende": 19.5, "text": "y"}]
    ms, _h = musik.analysiere(spr, CUTS_A, np.zeros(200), 10, 20.0, transkript)
    pruefe("(d) Sprache mit Transkript: als unzuverlaessig markiert", ms is not None and not ms["zuverlaessig"]
           and "speech" in " ".join(ms["gruende_unzuverlaessig"]), str(ms and ms["gruende_unzuverlaessig"]))
    pruefe("(d) Sprache: kein Bildvergleich, Bericht warnt", ms is not None and ms["vergleich"] is None
           and "music unreliable" in "\n".join(musik.bericht_zeilen(ms)))
    # zu wenig Schnitte: zu wenig Daten statt Aussage
    mw = dict(m) if m else None
    if mw:
        vw = musik.vergleiche(mw, [10.0, 20.0], np.zeros(600), 10, DAUER)
        pruefe("Wenig Schnitte: zu wenig Daten", vw["grenzen"]["einschaetzung"] == "zu wenig Daten", str(vw["grenzen"]["grund"]))

    # ---- (e) Schnitte nach den analysierten 5 Minuten zaehlen nicht mit (#37)
    abschnitte_e = [{"nr": i + 1, "start": i * 100.0, "ende": (i + 1) * 100.0, "pegel_db": -20.0} for i in range(3)]
    m_lang = {"abschnitte": abschnitte_e, "dauer_s": 300.0, "ton_dauer_s": 600.0,
              "energie": {"aufloesung_s": 1.0, "lautheit_dbfs": []}, "tempo_bpm": None, "hoehepunkt": None}
    cuts_e = [100, 200, 100.1, 200.1, 99.9, 199.9]
    g_ohne = musik.vergleiche(m_lang, cuts_e, [], 10, 600.0)["grenzen"]
    g_mit = musik.vergleiche(m_lang, cuts_e + [337, 371, 413, 449, 487, 523, 561, 587], [], 10, 600.0)["grenzen"]
    pruefe("(e) Schnitte nach 300 s aendern den Grenzenvergleich nicht", g_ohne == g_mit, "%s vs %s" % (g_ohne, g_mit))
    # Bewegung nach dem analysierten Ton zaehlt auch nicht mit (#73): erst ruhig, ab 300 s stark, Spitze bei 432 s
    m_bew = dict(m_lang, energie={"aufloesung_s": 1.0, "lautheit_dbfs": [-20.0] * 299 + [-10.0]},
                 hoehepunkt={"aussagekraeftig": True, "start": 290.0, "ende": 300.0})
    ruhig = np.where(np.arange(3000) == 1500, 0.2, 0.1)
    stark = np.where(np.arange(3000) == 1320, 9.0, 5.0)
    v_ohne = musik.vergleiche(m_bew, cuts_e, ruhig, 10, 600.0)
    v_mit = musik.vergleiche(m_bew, cuts_e, np.concatenate([ruhig, stark]), 10, 600.0)
    pruefe("(e) Bewegung nach 300 s aendert nichts", v_ohne == v_mit,
           "%s vs %s" % tuple((v["bewegung_lautstaerke"], v["spitze_hoehepunkt"]) for v in (v_ohne, v_mit)))
    m_bericht = dict(m_lang, tempo_bpm=120, pulsklarheit=0.5, zuverlaessig=True, gruende_unzuverlaessig=[],
                     abschnitte=[dict(a, label="a", rolle=None) for a in abschnitte_e],
                     hoehepunkt={"aussagekraeftig": False, "hinweis": "Test"},
                     energie={"verlauf": None},
                     tonart={"name": "C", "korrelation": 0.9, "abstand_zur_zweiten": 0.2, "sicher": True,
                             "sicherheit": "hoch", "hinweis": None},
                     stimmung={}, gesang=None, ereignisse=[], vergleich=None)
    pruefe("(e) Bericht nennt die ersten 5 Minuten bei langer Tonspur",
           "first 5 minutes" in "\n".join(musik.bericht_zeilen(m_bericht)))
    m_kurz = dict(m_bericht, ton_dauer_s=240.0, dauer_s=240.0)
    pruefe("(e) Bericht ohne 5-Minuten-Hinweis bei kurzer Tonspur",
           "first 5 minutes" not in "\n".join(musik.bericht_zeilen(m_kurz)))
    # (f) Wendepunkte einzeln: Grenze bei 10 s, Einsatz bei 30 s, Break bei 50 s; Schnitte bei 10,1 und 49,8 s
    m_w = {"tempo_bpm": 120.0, "abschnitte": [{"start": 0.0}, {"start": 10.0}],
           "ereignisse": [{"zeit_s": 30.0, "typ": "Einsatz/Drop"}, {"zeit_s": 50.0, "typ": "Break/Rückzug"},
                          {"zeit_s": 40.0, "typ": "Akzent"}]}
    w = musik.wendepunkte(m_w, [10.1, 49.8], 60.0)
    pruefe("(f) Wendepunkte: drei Stellen, Akzent nicht dabei", [p["zeit_s"] for p in w["punkte"]] == [10.0, 30.0, 50.0], str(w))
    pruefe("(f) Treffer bei 10 und 50 s, keiner bei 30 s", [p["treffer"] for p in w["punkte"]] == [True, False, True] and w["treffer"] == 2)
    pruefe("(f) Zufall = Anteil der Dauer nahe einem Schnitt", abs(w["zufall_anteil"] - 2 * 2 * 0.6 / 60.0) < 0.01, str(w["zufall_anteil"]))
    m_z = dict(m_w, abschnitte=[{"start": 0.0}, {"start": 30.2}])
    pruefe("(f) Grenze und Einsatz an fast gleicher Stelle werden eine Stelle",
           len(musik.wendepunkte(m_z, [], 60.0)["punkte"]) == 2)
    import json as _json
    _json.dumps(w)  # muss ohne numpy-Typen speicherbar sein
    pruefe("(f) Ergebnis ist als JSON speicherbar", True)
    pruefe("(f) Report translates stored turning-point types",
           musik._types("Abschnittswechsel + Einsatz/Drop") == "section change + entry/drop"
           and musik._types("Break/Rückzug") == "break")
    schlecht = [n for n, ok in ergebnisse if not ok]
    print("\n%d Pruefungen, %d fehlgeschlagen" % (len(ergebnisse), len(schlecht)))
    return 1 if schlecht else 0


if __name__ == "__main__":
    sys.exit(main())
