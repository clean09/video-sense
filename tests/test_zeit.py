# -*- coding: utf-8 -*-
"""Test fuer erleben.zeit() und musik._zeit() (ohne pytest lauffaehig)."""
import os
import sys

HIER = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HIER)
sys.path.insert(0, PROJ)

import erleben  # noqa: E402
import musik  # noqa: E402

ergebnisse = []


def pruefe(name, bedingung, detail=""):
    ergebnisse.append((name, bool(bedingung)))
    print(("OK    " if bedingung else "FEHLER"), name, detail)


# Rule: round to 0.1 s using Python's round() (half-to-even) before splitting
# into minutes and seconds, so e.g. 61.25 -> 1:01.2 and 59.97 -> 1:00.0.
FAELLE = [
    (0, "0:00.0"),
    (-0.01, "0:00.0"),
    (59.94, "0:59.9"),
    (59.95, "1:00.0"),
    (59.97, "1:00.0"),
    (60.0, "1:00.0"),
    (61.25, "1:01.2"),
    (119.96, "2:00.0"),
    (3599.97, "60:00.0"),
]


def main():
    pruefe("musik._zeit shares erleben.zeit", musik._zeit is erleben.zeit)
    for label, fn in (("erleben.zeit", erleben.zeit), ("musik._zeit", musik._zeit)):
        for wert, erwartet in FAELLE:
            tatsaechlich = fn(wert)
            pruefe(
                f"{label}({wert})",
                tatsaechlich == erwartet,
                f"-> {tatsaechlich!r} (erwartet {erwartet!r})",
            )

    fehler = [n for n, ok in ergebnisse if not ok]
    print(f"\n{len(ergebnisse) - len(fehler)}/{len(ergebnisse)} geprueft, {len(fehler)} Fehler.")
    sys.exit(1 if fehler else 0)


if __name__ == "__main__":
    main()
