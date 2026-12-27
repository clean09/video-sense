#!/usr/bin/env python3
"""Export cuts and beats of a finished analysis as a CSV table.

    python scripts/export.py <output folder> --format csv

Reads <output folder>/anker.json and writes <output folder>/ereignisse.csv with
one row per event, sorted by time: type (cut or beat), seconds, frame.
"""
import argparse
import csv
import json
import sys
from pathlib import Path


def lies_messungen(ordner):
    """Read anker.json and return (cuts, beats, fps). Only place with the German keys."""
    datei = Path(ordner) / "anker.json"
    try:
        daten = json.loads(datei.read_text(encoding="utf-8"))
    except FileNotFoundError:
        sys.exit("No measurements found: %s is missing. Run an analysis first." % datei)
    except (OSError, ValueError) as e:
        sys.exit("Could not read measurements %s: %s" % (datei, e))
    if not isinstance(daten, dict):
        sys.exit("Broken measurements file %s: expected a JSON object." % datei)
    try:
        cuts = daten.get("schnitte") or []
        ton = daten.get("ton") or {}
        beats = ton.get("beats") or []
        fps = (daten.get("video") or {}).get("fps")
        return [float(t) for t in cuts], [float(t) for t in beats], fps
    except (TypeError, ValueError, AttributeError) as e:
        sys.exit("Broken measurements file %s: %s" % (datei, e))


def ereignisse(cuts, beats, fps):
    """All events as (type, seconds, frame), sorted by time."""
    zeilen = [("cut", t) for t in cuts] + [("beat", t) for t in beats]
    zeilen.sort(key=lambda z: z[1])
    return [(typ, t, int(round(t * fps)) if fps else "") for typ, t in zeilen]


def exportiere(ordner, format_="csv"):
    if format_ != "csv":
        sys.exit("Unsupported format: %s (only csv is supported)." % format_)
    cuts, beats, fps = lies_messungen(ordner)
    ziel = Path(ordner) / "ereignisse.csv"
    with open(ziel, "w", encoding="utf-8", newline="") as fh:
        schreiber = csv.writer(fh)
        schreiber.writerow(["type", "seconds", "frame"])
        for typ, t, frame in ereignisse(cuts, beats, fps):
            schreiber.writerow([typ, t, frame])
    return ziel


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ordner", help="output folder of a finished analysis (contains anker.json)")
    p.add_argument("--format", default="csv", help="output format (csv)")
    a = p.parse_args()
    ziel = exportiere(a.ordner, a.format)
    print(ziel)


if __name__ == "__main__":
    main()
