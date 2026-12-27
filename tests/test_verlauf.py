# -*- coding: utf-8 -*-
"""Test fuer anker.klassifiziere_verlauf und anker.verlauf_satz (ohne pytest lauffaehig)."""
import os
import sys

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HIER)
sys.path.insert(0, PROJ)
import anker  # noqa: E402

ergebnisse = []


def pruefe(name, bedingung, detail=""):
    ergebnisse.append((name, bool(bedingung)))
    print(("OK    " if bedingung else "FEHLER"), name, detail)


VERLAUF_FAELLE = [
    ([], "ruhig"),
    ([0.02] * 20, "ruhig"),
    ([0.3] * 20, "gleichmaessig"),
    (np.linspace(0.05, 0.5, 20), "anschwellend"),
    (np.linspace(0.5, 0.05, 20), "abklingend"),
    ([0.5, 0.5] + [0] * 18, "stoss_dann_ruhe"),
    ([0.5] * 5 + [0.4, 0.3, 0.2, 0.15, 0.12, 0.11] + [0] * 9, "bewegung_dann_stillstand"),
    ([0.5, 0.05] * 10, "unruhig"),
]

SATZ_FAELLE = [
    ([0.01] * 9, "Praktisch kein Ton."),
    ([0.05] * 9, "Sehr leise durchgehend."),
    ([0.1, 0.1, 0.5], "Wird zum Ende hin lauter."),
    ([0.5, 0.5, 0.1], "Beginnt laut und wird zum Ende hin leiser."),
    ([0.1, 0.5, 0.1], "Hoehepunkt in der Mitte."),
    ([0.1, 0.1, 0.1], "Gleichbleibende Lautstaerke."),
    ([0.5, 0.1, 0.5], "Schwankende Lautstaerke."),
]


def main():
    for i, (werte, erwartet) in enumerate(VERLAUF_FAELLE):
        tatsaechlich = anker.klassifiziere_verlauf(werte)
        pruefe("klassifiziere_verlauf Fall %d" % i, tatsaechlich == erwartet,
               "" if tatsaechlich == erwartet else "got %r, want %r" % (tatsaechlich, erwartet))
    for i, (werte, erwartet) in enumerate(SATZ_FAELLE):
        tatsaechlich = anker.verlauf_satz(werte)
        pruefe("verlauf_satz Fall %d" % i, tatsaechlich == erwartet,
               "" if tatsaechlich == erwartet else "got %r, want %r" % (tatsaechlich, erwartet))

    schlecht = [n for n, ok in ergebnisse if not ok]
    print("\n%d Pruefungen, %d fehlgeschlagen" % (len(ergebnisse), len(schlecht)))
    return 1 if schlecht else 0


if __name__ == "__main__":
    sys.exit(main())
