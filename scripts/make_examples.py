"""Builds the example images in docs/ from videos this script generates itself (no third-party footage).

Usage:  python scripts/run.py ... is not needed; run with the project venv:
        .venv/bin/python scripts/make_examples.py      (Windows: .venv\\Scripts\\python scripts\\make_examples.py)

Writes:
  docs/example-overview.png       overview grid and time slice of the same clip (top of the README)
  docs/example-timeline.png       timeline of a generated 12 s clip with cuts, motion and a beat
  docs/example-strip.png          frame strip of one scene of that clip
  docs/example-hidden-shape.png   single noise frame next to the flicker map that reveals the hidden word
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bewegungsbild import wechselbild  # noqa: E402
from gesamtbild import gesamtbild  # noqa: E402

DOCS = os.path.join(ROOT, "docs")
W, H, FPS = 960, 540, 30


def demo_clip(path, backgrounds=None):
    """12 s: four scenes, each with a different kind of motion, hard cuts on the beat (120 BPM)."""
    stumm = path.replace(".mp4", "_stumm.mp4")
    vw = cv2.VideoWriter(stumm, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    farben = [(40, 40, 230), (230, 160, 30), (60, 200, 90), (30, 30, 30)]
    if backgrounds is None:
        backgrounds = [(18, 18, 18), (70, 40, 20), (25, 25, 60), (235, 235, 235)]
    for k in range(12 * FPS):
        t = k / FPS
        szene = min(int(t // 3), 3)
        u = (t % 3) / 3
        bild = np.full((H, W, 3), backgrounds[szene], np.uint8)
        f = farben[szene]
        if szene == 0:                                   # square slides in from the left and stops
            x = int(-200 + 560 * min(1.0, u * 1.6))
            cv2.rectangle(bild, (x, 170), (x + 200, 370), f, -1)
        elif szene == 1:                                 # circle pulses on every beat
            r = int(80 + 60 * abs(np.sin(np.pi * t * 2)))
            cv2.circle(bild, (W // 2, H // 2), r, f, -1)
        elif szene == 2:                                 # bars race across, fast
            for i in range(6):
                x = int((u * 2400 + i * 180) % (W + 200)) - 100
                cv2.rectangle(bild, (x, 60 + i * 75), (x + 140, 110 + i * 75), f, -1)
        else:                                            # word fades in, almost still
            a = min(1.0, u * 2)
            cv2.putText(bild, "video-sense", (150, 300), cv2.FONT_HERSHEY_DUPLEX, 3, tuple(int(c * a) for c in f), 6,
                        cv2.LINE_AA)
        vw.write(bild)
    vw.release()
    sr = 44100
    t = np.arange(12 * sr) / sr
    ton = 0.4 * np.sin(2 * np.pi * 110 * t) * np.exp(-8 * (t % 0.5)) + 0.15 * np.sin(2 * np.pi * 440 * t) * (t >= 9)
    wav = path.replace(".mp4", ".wav")
    sf.write(wav, ton.astype(np.float32), sr)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", stumm, "-i", wav, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", path], check=True)
    os.remove(wav)
    os.remove(stumm)


def noise_clip(path, wort="HIDDEN"):
    """4 s of noise: inside the word the pixels flicker every frame, outside they stand still."""
    rng = np.random.default_rng(7)
    maske = np.zeros((H // 2, W // 2), np.uint8)
    cv2.putText(maske, wort, (40, 170), cv2.FONT_HERSHEY_DUPLEX, 3, 255, 14)
    maske = maske > 0
    korn = 3
    def rauschen():
        k = rng.random((H // 2 // korn + 1, W // 2 // korn + 1)) > 0.5
        return np.kron(k, np.ones((korn, korn), bool))[:H // 2, :W // 2]
    stand = rauschen()
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W // 2, H // 2))
    for _ in range(4 * FPS):
        bild = np.where(maske, rauschen(), stand).astype(np.uint8) * 255
        vw.write(cv2.cvtColor(bild, cv2.COLOR_GRAY2BGR))
    vw.release()


def overview(video, anker_json, ziel):
    """Overview grid (one frame every 0.5 s) with the time slice below it, without the grid's header line."""
    with open(anker_json, encoding="utf-8") as fh:
        schnitte = [s["zeit"] if isinstance(s, dict) else s for s in json.load(fh)["schnitte"]]
    with tempfile.TemporaryDirectory() as tmp:
        g = gesamtbild(video, tmp, schnitte, kacheln=24, spalten=6, scheibe_hoehe=180)
        raster = cv2.imread(g["gesamtbild"])[36:]
        scheibe = cv2.imread(g["zeitscheibe"])
    scheibe = cv2.resize(scheibe, (raster.shape[1], round(scheibe.shape[0] * raster.shape[1] / scheibe.shape[1])),
                         interpolation=cv2.INTER_AREA)
    trenner = np.full((10, raster.shape[1], 3), 20, np.uint8)
    cv2.imwrite(ziel, np.vstack([raster, trenner, scheibe]), [cv2.IMWRITE_PNG_COMPRESSION, 9])


def main():
    os.makedirs(DOCS, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="video-sense-")
    try:
        demo = os.path.join(tmp, "demo.mp4")
        demo_clip(demo)
        aus = os.path.join(tmp, "demo_out")
        subprocess.run([sys.executable, os.path.join(ROOT, "erleben.py"), demo, "--nur-anker", "--ohne-sprache",
                        "--ohne-klang", "--ohne-verborgen", "--ausgabe", aus], check=True)
        overview(demo, os.path.join(aus, "anker.json"), os.path.join(DOCS, "example-overview.png"))
        shutil.copy(os.path.join(aus, "zeitachse.png"), os.path.join(DOCS, "example-timeline.png"))
        streifen = sorted(os.listdir(os.path.join(aus, "streifen")))
        shutil.copy(os.path.join(aus, "streifen", streifen[min(2, len(streifen) - 1)]),
                    os.path.join(DOCS, "example-strip.png"))

        rausch = os.path.join(tmp, "noise.mp4")
        noise_clip(rausch)
        karten = os.path.join(tmp, "noise_out")
        wechselbild(rausch, karten)
        cap = cv2.VideoCapture(rausch)
        _, einzel = cap.read()
        cap.release()
        karte = cv2.imread(os.path.join(karten, "wechselrate.png"))
        karte = cv2.resize(karte, (einzel.shape[1], einzel.shape[0]))
        kopf = np.full((40, einzel.shape[1] * 2 + 10, 3), 24, np.uint8)
        cv2.putText(kopf, "single frame: only noise", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 2,
                    cv2.LINE_AA)
        cv2.putText(kopf, "flicker map: the hidden word", (einzel.shape[1] + 20, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (235, 235, 235), 2, cv2.LINE_AA)
        zeile = np.hstack([einzel, np.full((einzel.shape[0], 10, 3), 24, np.uint8), karte])
        cv2.imwrite(os.path.join(DOCS, "example-hidden-shape.png"), np.vstack([kopf, zeile]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("written:", ", ".join(sorted(os.listdir(DOCS))))


if __name__ == "__main__":
    main()
