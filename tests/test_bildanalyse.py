"""bildanalyse.py: a video measured in sections gives what one pass over all frames gives, also with cuts and a
flash on the section boundaries; finished sections are kept until the run succeeds.
Run: python tests/test_bildanalyse.py  (needs ffmpeg, about 30 s)"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import anker  # noqa: E402
import bildanalyse  # noqa: E402
import gesamtbild  # noqa: E402
import tonbild  # noqa: E402

W, H, FPS = 160, 90, 20
N = 60 * FPS                                   # three sections of 20 s: boundaries at frame 400 and 800
CUTS = [200, 400, 1000, 1100]                  # one on a boundary; 400..1000 is longer than a section
FLASH = range(798, 802)                        # across the second boundary
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("OK    " if ok else "FAIL  ", name, "" if ok else detail)


def write_video(path):
    scenes = []
    for seed in range(len(CUTS) + 1):
        rng = np.random.default_rng(seed)
        noise = cv2.resize(rng.integers(0, 90, (20, 60), np.uint8), (480, 90), interpolation=cv2.INTER_CUBIC)
        scenes.append(np.clip(cv2.merge([noise] * 3).astype(int) + rng.integers(0, 120, 3), 0, 255).astype(np.uint8))
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for i in range(N):
        k = sum(i >= c for c in CUTS)
        j = min(i, 790) if i < 812 else i - 22   # the camera pans and rests around the flash
        x = 100 + int(60 * np.sin(j / 25.0))
        frame = scenes[k][:, x:x + W]
        if i in FLASH:
            frame = np.full_like(frame, 250)
        out.write(frame)
    out.release()


def measure(video, folder, seconds):
    with bildanalyse.Analyse(str(video), str(folder), laenge_s=seconds) as a:
        m = a.messen()
        borders = [0] + m["schnitte"] + [m["n"]]
        m["farben"] = a.farben(list(zip(borders, borders[1:])))
        m["sections"] = len(a.plan)
    return m


def same(whole, parts, label):
    check(label + ": frames and cuts", (parts["n"], parts["schnitte"]) == (whole["n"], whole["schnitte"]),
          "%s %s / %s %s" % (parts["n"], parts["schnitte"], whole["n"], whole["schnitte"]))
    a, b = whole["bewegung"], parts["bewegung"]
    check(label + ": every motion sample measured", a["nb"] == b["nb"] and (a["gueltig"] == b["gueltig"]).all()
          and (a["szene_von_bin"] == b["szene_von_bin"]).all())
    if a["nb"] == b["nb"]:
        for key, limit in (("energie", 0.02), ("tx", 0.02), ("zoom", 0.05)):
            diff = float(np.percentile(np.abs(a[key] - b[key]), 99))
            check(label + ": " + key, diff <= limit, diff)
    hell = max(abs(x[1] - y[1]) for x, y in zip(whole["farben"], parts["farben"]))
    check(label + ": colours of every scene", len(whole["farben"]) == len(parts["farben"]) and hell < 0.02, hell)
    x, y = (tonbild.bild_spitzen(*m["bildkurve"]) for m in (whole, parts))
    check(label + ": picture events", x["hz"] == y["hz"] and len(x["kurve"]) == len(y["kurve"])
          and np.allclose(x["zeiten"], y["zeiten"]), "%s / %s" % (x["zeiten"], y["zeiten"]))


def test_sections(tmp, video):
    whole = measure(video, tmp / "whole", 1000)
    check("one section is exactly today's pass over all frames",
          whole["sections"] == 1 and whole["schnitte"] == CUTS
          and whole["schnitte"] == anker.erkenne_schnitte(anker.lies_klein(str(video), None)[0], FPS)[0],
          whole["schnitte"])
    klein = anker.lies_klein(str(video), None)[0]
    picture = tonbild.bild_ereignisse(klein, FPS)
    check("curve and peaks give bild_ereignisse()",
          np.allclose(picture["zeiten"], tonbild.bild_spitzen(*whole["bildkurve"])["zeiten"]))
    parts = measure(video, tmp / "parts", 20)
    check("three sections, in worker processes", parts["sections"] == 3, parts["sections"])
    same(whole, parts, "3 sections")
    check("no section cache left after success", not (tmp / "parts" / "stuecke").exists())
    return whole


def test_resume(tmp, video, whole):
    folder, calls, real = tmp / "resume", [], bildanalyse.miss_stueck
    workers, bildanalyse.MAX_ARBEITER = bildanalyse.MAX_ARBEITER, 1       # in this process
    try:
        def fails_in_third(video_, section, *rest, **kw):
            if section.nr == 2:
                raise KeyboardInterrupt
            return real(video_, section, *rest, **kw)
        bildanalyse.miss_stueck = fails_in_third
        try:
            measure(video, folder, 20)
        except KeyboardInterrupt:
            pass
        check("interrupted run keeps the finished sections", len(list((folder / "stuecke").glob("*.json"))) == 2)

        def counts(video_, section, *rest, **kw):
            calls.append(section.nr)
            return real(video_, section, *rest, **kw)
        bildanalyse.miss_stueck = counts
        resumed = measure(video, folder, 20)
        check("next run measures only the missing section", calls == [2], calls)
        same(whole, resumed, "resumed")
    finally:
        bildanalyse.miss_stueck, bildanalyse.MAX_ARBEITER = real, workers


def test_whole_analysis(tmp, video):
    """anker.analysiere() on sections: same anker.json keys and pictures, overview data reused once."""
    before = anker.analysiere(str(video), str(tmp / "a1"), sprache=False, klang=False, musik=False)
    short, longest = bildanalyse.LAENGE_S, bildanalyse.LAENGE_MAX_S
    bildanalyse.LAENGE_S = bildanalyse.LAENGE_MAX_S = 20.0
    try:
        after = anker.analysiere(str(video), str(tmp / "a3"), sprache=False, klang=False, musik=False)
    finally:
        bildanalyse.LAENGE_S, bildanalyse.LAENGE_MAX_S = short, longest
    check("same keys, cuts and scenes", sorted(before) == sorted(after) and before["schnitte"] == after["schnitte"]
          and before["szenen"] == after["szenen"])
    for sub in ("streifen", "uebergaenge", "spuren"):
        a, b = (sorted(os.listdir(tmp / d / sub)) for d in ("a1", "a3"))
        check("same files in " + sub, a == b, (a, b))
    data = tmp / "a3" / "stuecke" / "uebersicht.npz"
    check("columns and tiles kept for gesamtbild", data.is_file() and len(list(data.parent.iterdir())) == 1)
    pictures = {}
    for name in ("a1", "a3"):
        r = gesamtbild.gesamtbild(str(video), str(tmp / name), after["schnitte"], dauer=after["video"]["dauer"])
        pictures[name] = [cv2.imread(r[k]).astype(int) for k in ("gesamtbild", "zeitscheibe")]
    check("overview data used up", not data.parent.exists())
    for a, b, label in zip(pictures["a1"], pictures["a3"], ("gesamtbild", "zeitscheibe")):
        check(label + " looks the same from the kept data", a.shape == b.shape and np.abs(a - b).mean() < 4,
              (a.shape, b.shape))


def main():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t).resolve()
        video = tmp / "clip.avi"
        write_video(video)
        whole = test_sections(tmp, video)
        test_resume(tmp, video, whole)
        test_whole_analysis(tmp, video)
    print("\n%d checks, %d failed" % (len(results), results.count(False)))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
