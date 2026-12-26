"""Schneidet kurze Clips (2-4 s) aus Videos, bevorzugt rund um harte Schnitte.

Aufruf:
    python ab/clips_schneiden.py <video | ordner | url> [...] [--pro-video 6] [--laenge 3.0]

- Ordner: alle .mp4/.mov/.mkv/.webm darin.
- URL: wird mit yt-dlp nach ab/quellen/ geladen.
- Ausgabe: ab/clips/<id>.mp4 und ab/clips.json (wird ergaenzt, keine Dubletten).
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

AB = Path(__file__).resolve().parent
CLIPS = AB / "clips"
QUELLEN = AB / "quellen"
JSON_DATEI = AB / "clips.json"
ENDUNGEN = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}


def dauer_von(video):
    """Laenge des Videos in Sekunden."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def schnitte_finden(video, dauer, fps=10, breite=96, hoehe=54):
    """Harte Schnitte per Bilddifferenz auf kleinen Graubildern. Gibt Zeiten (s) zurueck."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-vf",
           f"fps={fps},scale={breite}:{hoehe},format=gray", "-f", "rawvideo", "-"]
    roh = subprocess.run(cmd, capture_output=True).stdout
    n = len(roh) // (breite * hoehe)
    if n < 3:
        return []
    bilder = np.frombuffer(roh[: n * breite * hoehe], np.uint8).reshape(n, hoehe, breite).astype(np.float32)
    diff = np.abs(np.diff(bilder, axis=0)).mean(axis=(1, 2))  # Differenz Bild i -> i+1
    typisch = np.median(diff) + 1e-3
    zeiten = []
    for i, d in enumerate(diff):
        lokal = np.median(diff[max(0, i - 6): i + 7]) + 1e-3
        if d > 14 and d > 4 * lokal and d > 2 * typisch:
            zeiten.append((i + 1) / fps)
    # Schnitte, die zu dicht beieinander liegen, zusammenfassen
    ergebnis = []
    for t in zeiten:
        if not ergebnis or t - ergebnis[-1] > 1.0:
            ergebnis.append(t)
    return [t for t in ergebnis if 0.5 < t < dauer - 0.5]


def starts_waehlen(dauer, schnitte, laenge, maximal):
    """Waehlt Startzeiten: erst um Schnitte herum, dann gleichmaessig auffuellen."""
    if dauer <= laenge + 0.2:
        return [0.0]
    kandidaten = []
    for t in schnitte:
        kandidaten.append(min(max(0.0, t - laenge * 0.4), dauer - laenge))
    mindestens = min(maximal, max(3, int(dauer // (laenge + 1))))
    gleich = np.linspace(0, dauer - laenge, mindestens + 2)[1:-1] if mindestens > 0 else []
    kandidaten += list(gleich)
    gewaehlt = []
    for s in kandidaten:
        if all(abs(s - g) >= laenge * 0.8 for g in gewaehlt):
            gewaehlt.append(round(float(s), 2))
        if len(gewaehlt) >= maximal:
            break
    return sorted(gewaehlt)


def clip_id(quelle, start):
    stamm = re.sub(r"[^a-z0-9]+", "-", Path(quelle).stem.lower()).strip("-")[:28]
    kurz = hashlib.sha1(str(quelle).encode("utf-8")).hexdigest()[:4]
    return f"{stamm}-{kurz}-{int(round(start * 10)):04d}"


def clip_schneiden(video, start, laenge, ziel):
    """Schneidet einen Clip. Unter dem Namen ziel steht nur ein fertiger Clip."""
    teil = ziel.with_name(f"teil-{ziel.name}")
    vf = "scale='if(gte(iw,ih),min(720,iw),-2)':'if(gte(iw,ih),-2,min(720,ih))',scale=trunc(iw/2)*2:trunc(ih/2)*2"
    try:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.2f}", "-t", f"{laenge:.2f}", "-i", str(video),
             "-vf", vf, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(teil)], check=True)
        teil.replace(ziel)
    finally:
        teil.unlink(missing_ok=True)


def liste_speichern(liste):
    """Schreibt clips.json erst unter anderem Namen: Ein Abbruch laesst die alte Liste heil."""
    teil = CLIPS / f"teil-{JSON_DATEI.name}"  # ab/clips/ steht in .gitignore
    teil.write_text(json.dumps(sorted(liste, key=lambda c: c["id"]), indent=1, ensure_ascii=False), encoding="utf-8")
    teil.replace(JSON_DATEI)


def quellen_sammeln(eingaben):
    videos = []
    for e in eingaben:
        if re.match(r"https?://", e):
            QUELLEN.mkdir(exist_ok=True)
            print(f"Lade {e} ...")
            try:
                # yt-dlp sagt selbst, welche Datei es geschrieben hat (auch wenn
                # sie schon da war); alles andere in QUELLEN gehoert nicht dazu.
                lauf = subprocess.run(
                    ["yt-dlp", "-f", "mp4/best", "--no-simulate",
                     "--print", "after_move:filepath",
                     "-o", str(QUELLEN / "%(id)s.%(ext)s"), e],
                    check=True, capture_output=True, text=True)
            except FileNotFoundError:
                print(f"yt-dlp nicht gefunden, uebersprungen: {e}", file=sys.stderr)
                continue
            except subprocess.CalledProcessError:
                print(f"Download fehlgeschlagen: {e}", file=sys.stderr)
                continue
            geladen = [Path(zeile.strip()) for zeile in lauf.stdout.splitlines() if zeile.strip()]
            geladen = [p for p in geladen if p.is_file() and p.suffix.lower() in ENDUNGEN]
            if not geladen:
                print(f"Download fehlgeschlagen: {e}", file=sys.stderr)
                continue
            videos += geladen
            continue
        p = Path(e)
        if p.is_dir():
            videos += sorted(x for x in p.iterdir() if x.suffix.lower() in ENDUNGEN)
        elif p.is_file():
            videos.append(p)
        else:
            print(f"Nicht gefunden: {e}", file=sys.stderr)
    return list(dict.fromkeys(v.resolve() for v in videos))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eingaben", nargs="+")
    ap.add_argument("--pro-video", type=int, default=6, help="hoechstens so viele Clips je Video")
    ap.add_argument("--laenge", type=float, default=3.0, help="Cliplaenge in Sekunden (2 bis 4)")
    a = ap.parse_args()
    laenge = min(4.0, max(2.0, a.laenge))

    CLIPS.mkdir(exist_ok=True)
    liste = json.loads(JSON_DATEI.read_text(encoding="utf-8")) if JSON_DATEI.exists() else []
    vorhanden = {c["id"] for c in liste}
    neu = 0
    for video in quellen_sammeln(a.eingaben):
        try:
            d = dauer_von(video)
        except Exception as e:  # defekte Datei ueberspringen
            print(f"Uebersprungen {video.name}: {e}")
            continue
        schnitte = schnitte_finden(video, d)
        starts = starts_waehlen(d, schnitte, laenge, a.pro_video)
        print(f"{video.name}: {d:.1f} s, {len(schnitte)} Schnitte, {len(starts)} Clips")
        for s in starts:
            ende = min(d, s + laenge)
            cid = clip_id(video.name, s)
            ziel = CLIPS / f"{cid}.mp4"
            if cid in vorhanden and ziel.exists():
                continue
            try:
                clip_schneiden(video, s, ende - s, ziel)
            except subprocess.CalledProcessError:
                print(f"Uebersprungen {video.name}: ffmpeg konnte den Clip ab {s:.1f} s nicht schneiden")
                break
            liste = [c for c in liste if c["id"] != cid]
            liste.append({"id": cid, "quelle": video.name, "start": round(s, 2), "ende": round(ende, 2)})
            vorhanden.add(cid)
            neu += 1
            liste_speichern(liste)  # nach jedem Clip, damit ein Abbruch nichts Fertiges verliert
    liste_speichern(liste)
    print(f"Fertig: {neu} neue Clips, insgesamt {len(liste)}.")


if __name__ == "__main__":
    main()
