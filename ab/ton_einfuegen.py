"""Setzt den Originalton der Quellvideos unter die (stummen) Clips.

Fuer jeden Clip aus clips.json, dessen Quelle unter quellen/fremd/ liegt und eine Tonspur hat,
entsteht clips_ton/<id>.mp4: Videospur unveraendert aus clips/<id>.mp4, Ton aus start..ende (AAC,
je 0,08 s Ein- und Ausblendung). Vorhandene Dateien werden uebersprungen; clips/ bleibt unberuehrt.

Start:  python ab/ton_einfuegen.py
"""
import json
import subprocess
import sys
from pathlib import Path

AB = Path(__file__).resolve().parent
BLENDE = 0.08


def dauer(pfad):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(pfad)],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def hat_ton(pfad):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type",
                        "-of", "csv=p=0", str(pfad)], capture_output=True, text=True)
    return "audio" in r.stdout


def main():
    clips = json.loads((AB / "clips.json").read_text(encoding="utf-8"))
    ziel = AB / "clips_ton"
    ziel.mkdir(exist_ok=True)
    neu = da = ohne = fehler = 0
    for c in clips:
        quelle = AB / "quellen" / "fremd" / c["quelle"]
        clip = AB / "clips" / f"{c['id']}.mp4"
        aus = ziel / f"{c['id']}.mp4"
        if aus.exists():
            da += 1
            continue
        if not quelle.is_file() or not clip.is_file() or not hat_ton(quelle):
            ohne += 1
            continue
        laenge = dauer(clip) or (c["ende"] - c["start"])
        af = f"afade=t=in:st=0:d={BLENDE},afade=t=out:st={max(0, laenge - BLENDE):.3f}:d={BLENDE}"
        tmp = ziel / f"{c['id']}.tmp.mp4"
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-ss", f"{c['start']}", "-t", f"{laenge:.3f}",
               "-i", str(quelle), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
               "-af", af, "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-t", f"{laenge:.3f}",
               "-movflags", "+faststart", str(tmp)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not tmp.exists():
            fehler += 1
            print("Fehler bei", c["id"], r.stderr.strip()[:200])
            tmp.unlink(missing_ok=True)
            continue
        tmp.replace(aus)
        neu += 1
    print(f"neu: {neu}, schon da: {da}, ohne Ton/Quelle uebersprungen: {ohne}, Fehler: {fehler}")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
