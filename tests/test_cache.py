"""Result cache: a second run on the same video with the same options reuses the measurement,
--fresh and other options measure again, a changed file is not mistaken for the old one.
Run: python tests/test_cache.py  (needs ffmpeg, about a minute)"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import erleben  # noqa: E402

if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
    print("skipped: ffmpeg/ffprobe not installed")
    sys.exit(0)

UMGEBUNG = dict(os.environ, PYTHONIOENCODING="utf-8", VIDEO_SENSE_NICHT_FRAGEN="1")


def clip(ziel, farbe):
    """4 s, 160x120, a moving test pattern, a hard cut to a colour and a tone."""
    subprocess.run(["ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25:duration=2",
                    "-f", "lavfi", "-i", f"color=c={farbe}:size=160x120:rate=25:duration=2",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
                    "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", "-map", "2:a",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(ziel)],
                   check=True)


def lauf(video, aus, *mehr):
    t = time.perf_counter()
    p = subprocess.run([sys.executable, str(ROOT / "erleben.py"), str(video), "--out", str(aus), "--measure-only",
                        "--no-speech", "--no-listening", *mehr],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=UMGEBUNG)
    assert p.returncode == 0, p.stdout + p.stderr
    return time.perf_counter() - t, p.stdout, (Path(aus) / "bericht.md").read_text(encoding="utf-8")


def kern(bericht):
    """The report without the folder path, which differs between test folders."""
    return bericht.replace(str(aus), "<out>")


with tempfile.TemporaryDirectory() as t:
    t = str(Path(t).resolve())  # tempfile may give a short or symlinked path
    video, aus = Path(t) / "clip.mp4", Path(t) / "aus"
    clip(video, "red")

    t1, out1, bericht1 = lauf(video, aus)
    assert "cache: reused" not in out1, out1
    gespeichert = json.loads((aus / erleben.CACHE_DATEI).read_text(encoding="utf-8"))
    assert gespeichert["video"].startswith("sha256:") and gespeichert["options"]["motion"], gespeichert

    t2, out2, bericht2 = lauf(video, aus)
    assert f"cache: reused {aus}" in out2, out2
    assert kern(bericht2) == kern(bericht1), "report differs when the cache is used"
    assert t2 < 0.6 * t1, f"second run not clearly faster: {t1:.1f} s, then {t2:.1f} s"

    t3, out3, bericht3 = lauf(video, aus, "--fresh")
    assert "cache: reused" not in out3, out3
    assert kern(bericht3) == kern(bericht1)

    # Other options change what is measured, so the fingerprint no longer fits.
    _, out4, bericht4 = lauf(video, aus, "--no-motion")
    assert "cache: reused" not in out4 and "## Motion timing" not in bericht4, out4
    _, out5, _ = lauf(video, aus, "--no-motion")
    assert "cache: reused" in out5, out5

    # Same name, new content: measured again.
    clip(video, "blue")
    _, out6, _ = lauf(video, aus, "--no-motion")
    assert "cache: reused" not in out6, out6

    # A missing picture means the stored result is incomplete.
    (aus / "zeitachse.png").unlink()
    _, out7, _ = lauf(video, aus, "--no-motion")
    assert "cache: reused" not in out7, out7

# A part that failed must not be cached: the next run has to try it again.
import bewegungsbild  # noqa: E402
import klang  # noqa: E402
import motion  # noqa: E402
import musik  # noqa: E402
import textbild  # noqa: E402
import tonanalyse  # noqa: E402


def kaputt(*a, **k):
    raise RuntimeError("broken on purpose")


def im_prozess(video, aus, ersetzt, *mehr):
    """erleben.main() in this process with some functions replaced; returns the printed text."""
    standard = [(tonanalyse, "erste_runde", lambda *a, **k: ([], [])),
                (tonanalyse, "gesang_runde", lambda audio, liste, woerter, *a, **k: (liste, woerter)),
                (klang, "gehoert", lambda y, sr: ("a tone", "fake")), (klang, "hoer_modell_da", lambda: True)]
    alt, argv = {}, sys.argv
    for modul, name, neu in standard + ersetzt:
        alt.setdefault((modul, name), getattr(modul, name))
        setattr(modul, name, neu)
    sys.argv = ["erleben.py", str(video), "--out", str(aus), "--measure-only", *mehr]
    try:
        with contextlib.redirect_stdout(io.StringIO()) as aus_text, contextlib.redirect_stderr(io.StringIO()):
            erleben.main()
    finally:
        sys.argv = argv
        for (modul, name), wert in alt.items():
            setattr(modul, name, wert)
    return aus_text.getvalue()


os.environ["VIDEO_SENSE_NICHT_FRAGEN"] = "1"
with tempfile.TemporaryDirectory() as t:
    t = str(Path(t).resolve())  # tempfile may give a short or symlinked path
    video, aus = Path(t) / "clip.mp4", Path(t) / "aus"
    clip(video, "red")
    ausfaelle = {
        "speech recognition": (tonanalyse, "erste_runde", kaputt),
        "hidden shape search": (bewegungsbild, "versteckt", kaputt),
        "music analysis": (musik, "messe", kaputt),
        # A real error inside musik.messe: analysiere() swallows it and only reports it in its note.
        "music analysis ": (musik, "_lies", kaputt),
        "motion timing": (motion, "analyse", kaputt),
        "on-screen text": (textbild, "textbild", kaputt),
        "listening model": (klang, "gehoert", lambda y, sr: (None, None)),
    }
    for name, ersatz in ausfaelle.items():
        text = im_prozess(video, aus, [ersatz])
        assert "not cached" in text and name.strip() in text, (name, text)
        assert not (aus / erleben.CACHE_DATEI).exists(), name
        if name == "hidden shape search":
            assert "search for hidden shapes is incomplete" in (aus / "bericht.md").read_text(encoding="utf-8")

    # The English note of musik.py counts as a failure too.
    english = [(musik, "messe", lambda *a, **k: (None, "music analysis failed (RuntimeError)"))]
    assert "not cached" in im_prozess(video, aus, english)

    assert "cache: reused" not in im_prozess(video, aus, [])
    assert "cache: reused" in im_prozess(video, aus, [])

    # Without RapidOCR: a note, no error, cached; measured again once it is installed. --no-text: not read.
    ohne_ocr = [(textbild, "load_engine", lambda: None)]
    text = im_prozess(video, aus, ohne_ocr, "--fresh")
    assert "needs RapidOCR" in text and "not cached" not in text, text
    fehlt_zeile = "On-screen text: not measured (install requirements-ocr.txt)"
    assert fehlt_zeile in (aus / "bericht.md").read_text(encoding="utf-8")
    assert "cache: reused" in im_prozess(video, aus, ohne_ocr)
    assert fehlt_zeile in (aus / "bericht.md").read_text(encoding="utf-8")
    if textbild.load_engine() is not None:
        assert "cache: reused" not in im_prozess(video, aus, [])
        assert "## On-screen text" in (aus / "bericht.md").read_text(encoding="utf-8")
        assert "cache: reused" in im_prozess(video, aus, [])
        assert "## On-screen text" in (aus / "bericht.md").read_text(encoding="utf-8")
    assert "cache: reused" not in im_prozess(video, aus, [], "--no-text")
    assert "## On-screen text" not in (aus / "bericht.md").read_text(encoding="utf-8")

    # No listening model set up: cached all the same, but measured again once the model can be reached.
    fehlt = [(klang, "gehoert", lambda y, sr: (None, None)), (klang, "hoer_modell_da", lambda: False)]
    assert "not cached" not in im_prozess(video, aus, fehlt, "--fresh")
    assert "cache: reused" in im_prozess(video, aus, fehlt)
    assert "cache: reused" not in im_prozess(video, aus, [])

print(f"ok: result cache (first run {t1:.1f} s, cached {t2:.1f} s, --fresh {t3:.1f} s)")
