#!/usr/bin/env python3
"""Export cuts and beats of a finished analysis as CSV, or scenes as a CMX3600 EDL.

    python scripts/export.py <output folder> --format csv
    python scripts/export.py <output folder> --format edl

CSV reads <output folder>/anker.json and writes <output folder>/ereignisse.csv with
one row per event, sorted by time: type (cut or beat), seconds, frame. Like the EDL,
CSV uses the exact rate mapped back from rounded NTSC values (24000/1001,
30000/1001, 60000/1001) so exported frame numbers agree between both formats.

EDL writes <output folder>/schnitte.edl with one event per scene, for Premiere Pro
and DaVinci Resolve. Timecode is HH:MM:SS:FF on a whole-number frame base
(round(fps): 24 for 23.98, 30 for 29.97, 60 for 59.94). Stored frame rates are
rounded to two decimals, so 23.98 / 29.97 / 59.94 are mapped back to the exact
NTSC rates 24000/1001, 30000/1001 and 60000/1001 before seconds become frames.
Each scene boundary is converted to a frame once and reused as the end of one
event and the start of the next, so events never overlap and never leave gaps.
When the measurements name a video file, each event is followed by
`* FROM CLIP NAME: <file name>` (file name only, never the full path).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

# anker.json stores fps rounded to two decimals (23.976 becomes 23.98).
NTSC_FPS = (
    (23.98, 24000 / 1001),
    (23.976, 24000 / 1001),
    (29.97, 30000 / 1001),
    (59.94, 60000 / 1001),
)


def dateiname(pfad):
    """Last path component, accepting both POSIX `/` and Windows `\\` separators."""
    if pfad is None:
        return ""
    text = str(pfad).strip().replace("\\", "/").rstrip("/")
    if not text:
        return ""
    return text.rsplit("/", 1)[-1].replace("\n", " ")


def lies_messungen(ordner):
    """Read anker.json and return (cuts, beats, fps, scenes, clip). Only place with the German keys.

    scenes is a list of (start, ende) in seconds. clip is the video file name, or "".
    """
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
        video = daten.get("video") or {}
        fps = video.get("fps")
        clip = dateiname(video.get("pfad"))
        szenen = daten.get("szenen") or []
        scenes = [(float(s["start"]), float(s["ende"])) for s in szenen]
        return [float(t) for t in cuts], [float(t) for t in beats], fps, scenes, clip
    except (TypeError, ValueError, AttributeError, KeyError) as e:
        sys.exit("Broken measurements file %s: %s" % (datei, e))


def ereignisse(cuts, beats, fps):
    """All events as (type, seconds, frame), sorted by time."""
    rate = echte_fps(fps) if fps else None
    zeilen = [("cut", t) for t in cuts] + [("beat", t) for t in beats]
    zeilen.sort(key=lambda z: z[1])
    return [(typ, t, int(round(t * rate)) if rate else "") for typ, t in zeilen]


def echte_fps(fps):
    """Map a stored (possibly rounded) frame rate back to the exact rate."""
    fps = float(fps)
    for gerundet, exact in NTSC_FPS:
        if abs(fps - gerundet) < 0.005:
            return exact
    return fps


def timecode_basis(fps):
    """Whole-number frame base for HH:MM:SS:FF (24 for 23.98, 30 for 29.97)."""
    return max(1, int(round(float(fps))))


def sekunden_zu_frame(sekunden, fps):
    return int(round(float(sekunden) * float(fps)))


def timecode(frame, basis):
    frame = max(0, int(frame))
    ff = frame % basis
    total = frame // basis
    ss = total % 60
    mm = (total // 60) % 60
    hh = total // 3600
    return "%02d:%02d:%02d:%02d" % (hh, mm, ss, ff)


def scene_boundary_frames(scenes, fps):
    """Convert each scene boundary to a frame once: starts, then the last end."""
    if not scenes:
        return []
    zeiten = [start for start, _ende in scenes] + [scenes[-1][1]]
    return [sekunden_zu_frame(t, fps) for t in zeiten]


def edl_text(titel, scenes, fps, clip=""):
    rate = echte_fps(fps)
    basis = timecode_basis(fps)
    frames = scene_boundary_frames(scenes, rate)
    zeilen = ["TITLE: %s" % titel, "FCM: NON-DROP FRAME", ""]
    nr = 1
    for start, ende in zip(frames, frames[1:]):
        if ende <= start:
            continue
        ein, aus = timecode(start, basis), timecode(ende, basis)
        zeilen.append("%03d  %-8s V     C        %s %s %s %s" % (nr, "AX", ein, aus, ein, aus))
        if clip:
            zeilen.append("* FROM CLIP NAME: %s" % clip)
        nr += 1
    zeilen.append("")
    return "\n".join(zeilen)


def write_error(ziel, error):
    message = "Could not write %s: %s" % (ziel, error.strerror or error)
    if isinstance(error, PermissionError):
        message += ". Is it open in another program?"
    sys.exit(message)


def exportiere_csv(ordner, cuts, beats, fps):
    ziel = Path(ordner) / "ereignisse.csv"
    try:
        with open(ziel, "w", encoding="utf-8", newline="") as fh:
            schreiber = csv.writer(fh)
            schreiber.writerow(["type", "seconds", "frame"])
            for typ, t, frame in ereignisse(cuts, beats, fps):
                schreiber.writerow([typ, t, frame])
    except OSError as e:
        write_error(ziel, e)
    return ziel


def exportiere_edl(ordner, scenes, fps, clip=""):
    if not scenes:
        sys.exit("No scenes found in the measurements. Run an analysis first.")
    if not fps:
        sys.exit("No frame rate (fps) found in the measurements.")
    if timecode_basis(fps) > 100:
        sys.exit("EDL cannot represent %s fps with two frame digits. Use --format csv instead." % fps)
    ziel = Path(ordner) / "schnitte.edl"
    titel = Path(ordner).name.replace("\n", " ").strip() or "video-sense"
    try:
        ziel.write_text(edl_text(titel, scenes, fps, clip), encoding="utf-8")
    except OSError as e:
        write_error(ziel, e)
    return ziel


def exportiere(ordner, format_="csv"):
    cuts, beats, fps, scenes, clip = lies_messungen(ordner)
    if format_ == "csv":
        return exportiere_csv(ordner, cuts, beats, fps)
    if format_ == "edl":
        return exportiere_edl(ordner, scenes, fps, clip)
    sys.exit("Unsupported format: %s (csv or edl)." % format_)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ordner", help="output folder of a finished analysis (contains anker.json)")
    p.add_argument("--format", default="csv", help="output format (csv or edl)")
    a = p.parse_args()
    ziel = exportiere(a.ordner, a.format)
    print(ziel)


if __name__ == "__main__":
    main()
