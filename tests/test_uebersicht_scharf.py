"""The tiles and the time slice of an upright video are made from frames large enough for them: nothing
gesamtbild.py shows is scaled up from the small frames the strips are drawn from.
Run: python tests/test_uebersicht_scharf.py  (needs ffmpeg, about 15 s)"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bildanalyse  # noqa: E402
import gesamtbild  # noqa: E402

W, H, FPS = 540, 960, 10
N = 30 * FPS
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("OK    " if ok else "FAIL  ", name, "" if ok else detail)


def write_video(path):
    """Fine detail: blocks of 3 px, which a detour over a 180 px wide frame cannot keep."""
    rng = np.random.default_rng(1)
    noise = cv2.resize(rng.integers(0, 256, (H // 3, W // 3 + 100), np.uint8), (W + 300, H),
                       interpolation=cv2.INTER_NEAREST)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for i in range(N):
        out.write(cv2.merge([noise[:, i:i + W]] * 3))
    out.release()


def sharpness(picture):
    return cv2.Laplacian(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def compare(name, columns, tiles, frames, exact):
    check(name + ": one column per frame at the height of the slice", columns.shape == (N, 360, 3), columns.shape)
    wanted = {k: gesamtbild.kachel(frames[k], W, H) for k in tiles}
    check(name + ": tiles at full tile width", tiles and all(t.shape == (426, 240, 3) for t in tiles.values()),
          {t.shape for t in tiles.values()})
    if not tiles or any(tiles[k].shape != wanted[k].shape for k in tiles):
        return
    if exact:
        check(name + ": tiles as from the original frames", all(np.array_equal(tiles[k], wanted[k]) for k in tiles))
        check(name + ": columns as from the original frames",
              np.array_equal(columns, np.stack([gesamtbild.spalte(f) for f in frames])))
    else:
        ratio = min(sharpness(tiles[k]) / sharpness(wanted[k]) for k in tiles)
        check(name + ": tiles about as sharp as from the original frames", ratio > 0.8, ratio)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        video = str(Path(tmp) / "upright.avi")
        write_video(video)
        cap = cv2.VideoCapture(video)
        frames = [cap.read()[1] for _ in range(N)]
        cap.release()
        for name, seconds, exact in (("one section", 1000, True), ("sections", 10, False)):
            folder = str(Path(tmp) / name)
            with bildanalyse.Analyse(video, folder, laenge_s=seconds) as a:
                a.messen()
                a.zeichne([])
            data = gesamtbild._lade_uebersicht(video, folder, 80, 240)
            check(name + ": overview data kept", data)
            if data:
                compare(name, data[1], data[2], frames, exact)
        columns, tiles = gesamtbild._dekodiere(video, gesamtbild.kachel_nummern(N / FPS, FPS, N), 240, 360)
        compare("own pass", columns, tiles, frames, False)
    print("%d/%d" % (sum(results), len(results)))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
