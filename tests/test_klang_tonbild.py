# -*- coding: utf-8 -*-
"""Known-answer tests for klang.messwerte() and tonbild.ton_ereignisse()/ist_stumm().

Synthetic signals with a known answer, plain NumPy arrays: no video, no model,
no ffmpeg, no network. Without pytest; exit code 1 if a check fails.
"""
import os
import sys

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HIER)
sys.path.insert(0, PROJ)

import klang  # noqa: E402
import tonbild  # noqa: E402

SR = 22050
ergebnisse = []


def pruefe(name, bedingung, detail=""):
    ergebnisse.append((name, bool(bedingung)))
    print(("OK    " if bedingung else "FEHLER"), name, detail)


def sinus(freq, dauer=4.0, amplitude=0.5):
    t = np.arange(int(dauer * SR)) / SR
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def main():
    # ---- Brightness and bass share: a pure sine has all its energy at one
    # frequency, so the spectral centroid sits there and the bass share
    # (energy below 150 Hz) is ~1 below that line and ~0 above it.
    tief = klang.messwerte(sinus(80), SR)
    pruefe("80 Hz sine: dunkel", tief["helligkeit"] == "dunkel", str(tief))
    pruefe("80 Hz sine: centroid near 80 Hz", abs(tief["helligkeit_hz"] - 80) <= 50,
           str(tief["helligkeit_hz"]))
    pruefe("80 Hz sine: bass_anteil about 1.0", tief["bass_anteil"] >= 0.95,
           str(tief["bass_anteil"]))

    hoch = klang.messwerte(sinus(5000), SR)
    pruefe("5000 Hz sine: hell", hoch["helligkeit"] == "hell", str(hoch))
    pruefe("5000 Hz sine: centroid near 5000 Hz", abs(hoch["helligkeit_hz"] - 5000) <= 250,
           str(hoch["helligkeit_hz"]))
    pruefe("5000 Hz sine: bass_anteil about 0.0", hoch["bass_anteil"] <= 0.05,
           str(hoch["bass_anteil"]))

    # Between the two brightness thresholds (1800 and 3200 Hz): mittel, no bass.
    mitte = klang.messwerte(sinus(2500), SR)
    pruefe("2500 Hz sine: mittel", mitte["helligkeit"] == "mittel", str(mitte))
    pruefe("2500 Hz sine: bass_anteil about 0.0", mitte["bass_anteil"] <= 0.05,
           str(mitte["bass_anteil"]))

    # A steady sine is harmonic, not percussive, and has no dynamics.
    pruefe("steady sine: perkussiv_anteil low", tief["perkussiv_anteil"] < 0.1,
           str(tief["perkussiv_anteil"]))
    pruefe("steady sine: dynamik gleichmaessig", tief["dynamik"] == "gleichmaessig"
           and tief["dynamik_db"] < 6, str(tief["dynamik_db"]))

    # Event density is only reported when a count is passed in.
    pruefe("no event count: ereignisse_pro_s is None", tief["ereignisse_pro_s"] is None)
    dichte = klang.messwerte(sinus(440), SR, ton_ereignisse_zahl=8, dauer=4.0)
    pruefe("8 events in 4 s: ereignisse_pro_s == 2.0", dichte["ereignisse_pro_s"] == 2.0,
           str(dichte["ereignisse_pro_s"]))

    # ---- Silence
    stille = np.zeros(4 * SR, np.float32)
    pruefe("4 s of zeros: ist_stumm", tonbild.ist_stumm(stille))
    pruefe("4 s of zeros: ton_ereignisse is None", tonbild.ton_ereignisse(stille, SR) is None)
    pruefe("4 s of zeros: klang.beschreibe is None", klang.beschreibe(stille, SR) is None)
    pruefe("None: ist_stumm", tonbild.ist_stumm(None))
    pruefe("empty signal: ist_stumm", tonbild.ist_stumm(np.zeros(0, np.float32)))

    # Silence threshold boundary: peak strictly below 0.003 counts as silent,
    # a peak at or above it does not.
    pruefe("STUMM_SCHWELLE is 0.003", tonbild.STUMM_SCHWELLE == 0.003,
           str(tonbild.STUMM_SCHWELLE))
    for amplitude, erwartet in ((0.0029, True), (0.003, False), (0.0031, False)):
        y = np.zeros(1000)  # float64, so 0.003 is exactly the threshold value
        y[0] = amplitude
        pruefe("peak %s: ist_stumm == %s" % (amplitude, erwartet),
               tonbild.ist_stumm(y) == erwartet)

    # ---- Onsets: four short noise bursts in silence at known times.
    rng = np.random.RandomState(42)
    y = np.zeros(4 * SR, np.float32)
    erwartet = [0.5, 1.5, 2.5, 3.5]
    for t0 in erwartet:
        i = int(t0 * SR)
        y[i:i + 200] += (rng.randn(200) * 0.5).astype(np.float32)
    ton = tonbild.ton_ereignisse(y, SR)
    zeiten = [] if ton is None else [float(t) for t in ton["zeiten"]]
    pruefe("four bursts: 4 onsets found", len(zeiten) == 4, str(zeiten))
    pruefe("four bursts: onsets within 30 ms of 0.5/1.5/2.5/3.5 s",
           len(zeiten) == 4 and all(abs(t - w) <= 0.030 for t, w in zip(zeiten, erwartet)),
           str(zeiten))

    # ---- Assessment thresholds (einschaetzung): exact boundary values count
    # as meeting the threshold, just below does not.
    pruefe("eng at the exact thresholds (60 %, +25 points, z = 3)",
           tonbild.einschaetzung(10, 10, 0.60, 0.35, 3.0) == "eng")
    pruefe("eng via more than +40 points alone, despite low z",
           tonbild.einschaetzung(10, 10, 0.65, 0.20, 0.5) == "eng")
    pruefe("locker at the exact thresholds (40 %, +10 points, z = 2)",
           tonbild.einschaetzung(10, 10, 0.40, 0.30, 2.0) == "locker")
    pruefe("just below locker share: kaum",
           tonbild.einschaetzung(10, 10, 0.39, 0.0, 5.0) == "kaum")
    pruefe("enough hits but not above chance: kaum",
           tonbild.einschaetzung(10, 10, 0.90, 0.85, 5.0) == "kaum")
    pruefe("fewer than 6 picture events: zu wenig Ereignisse",
           tonbild.einschaetzung(5, 10, 1.0, 0.0, 9.0) == "zu wenig Ereignisse")
    pruefe("fewer than 2 sound events: zu wenig Ereignisse",
           tonbild.einschaetzung(10, 1, 1.0, 0.0, 9.0) == "zu wenig Ereignisse")

    fehler = [n for n, ok in ergebnisse if not ok]
    print("\n%d/%d geprueft, %d Fehler." % (len(ergebnisse) - len(fehler), len(ergebnisse),
                                            len(fehler)))
    sys.exit(1 if fehler else 0)


if __name__ == "__main__":
    main()
