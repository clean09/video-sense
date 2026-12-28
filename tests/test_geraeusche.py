# -*- coding: utf-8 -*-
"""Test for geraeusche.py (speech, singing, music, silence per window).

Runs without pytest, without network and without the CLAP model (the two model calls are replaced), exit code 1
on errors. It checks the logic around the model, not how well CLAP hears.
"""
import os
import sys
import tempfile
import threading
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import geraeusche as g  # noqa: E402

results = []


def check(name, condition, detail=""):
    results.append(bool(condition))
    print(("OK    " if condition else "FEHLER"), name, detail)


def write_wav(path, samples, sr=16000):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


# ---- margins: a sound that matches the prompts of one class is found, co-occurring classes both
axis = np.eye(8, dtype=np.float32)
text = {"speech": axis[[0]], "singing": axis[[1]], "music": axis[[2]]}
other = axis[3:]
audio = g._unit(np.array([axis[0], axis[0] + axis[2], axis[3], axis[2]]))
m = g.score(audio, text, other)
found = [sorted(n for n, _ in g.classes_of({k: v[i] for k, v in m.items()})) for i in range(len(audio))]
check("speech alone", found[0] == ["speech"], found[0])
check("speech over music gives both", found[1] == ["music", "speech"], found[1])
check("another sound gives none", found[2] == [], found[2])
check("music alone", found[3] == ["music"], found[3])
values = g.classes_of({"speech": 0.5, "singing": 0.0, "music": 0.0})
check("values between 0.5 and 1, strongest first", [v for _, v in values] == sorted([v for _, v in values],
      reverse=True) and all(0.5 <= v <= 1.0 for _, v in values), values)

# ---- silence
check("digital silence", g.is_silent(np.zeros(16000, np.float32)))
check("-40 dBFS is not silent", not g.is_silent(np.full(16000, 0.01, np.float32)))

# ---- singing stretches
windows = [{"start": s, "ende": s + 10.0, "klassen": [(n, 0.9) for n in names]}
           for s, names in ((0.0, ["music", "singing"]), (10.0, ["singing"]), (20.0, ["music"]), (30.0, ["singing"]))]
check("touching singing windows are merged", g.gesang_fenster(windows) == [(0.0, 20.0), (30.0, 40.0)],
      g.gesang_fenster(windows))
check("no result, no stretches", g.gesang_fenster(None) == [])

# ---- windows from a file, model replaced
batches = []


def fake_audio(mod, proz, chunks):
    batches.append(len(chunks))
    return np.repeat(axis[[2]], len(chunks), axis=0)


g.klang._lade_modell = lambda: (None, None)
g._text_embeddings = lambda mod, proz: (text, other)
g._audio_embeddings = fake_audio

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "sound.wav")
    sr = 16000
    tone = 0.3 * np.sin(2 * np.pi * 440 * np.arange(sr * 10) / sr)
    write_wav(path, np.concatenate([tone, np.zeros(sr * 10), np.tile(tone, 10), tone[:sr * 3]]), sr)

    r = g.fenster(path)
    check("13 windows, the rest of 3 s kept", len(r) == 13 and abs(r[-1]["ende"] - 123.0) < 0.05,
          (len(r), r[-1]["ende"]))
    check("silent window", r[1]["klassen"] == [("silence", 1.0)], r[1]["klassen"])
    check("sounding windows", all([n for n, _ in w["klassen"]] == ["music"] for i, w in enumerate(r) if i != 1))
    check("silent window is not sent to the model, batches of 8", batches == [8, 4], batches)

    r = g.fenster(path, von=20, bis=45, schritt_s=10)
    check("von and bis", [(w["start"], round(w["ende"])) for w in r] == [(20.0, 30), (30.0, 40), (40.0, 45)],
          [(w["start"], w["ende"]) for w in r])

    try:
        g.fenster(path, schritt_s=10.5)
        check("step over 10 s is refused", False)
    except ValueError:
        check("step over 10 s is refused", True)

    # a 48 kHz stereo source and the 22050 Hz WAV the analysis writes from it give the same samples
    source, small = os.path.join(folder, "source.wav"), os.path.join(folder, "small.wav")
    write_wav(source, 0.3 * np.random.default_rng(0).standard_normal(48000 * 12), 48000)
    g.subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", source, "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le",
                      small], check=True)
    a = np.concatenate([s for _, s in g._read_windows(source, 0.0, None, 10.0)])
    b = np.concatenate([s for _, s in g._read_windows(small, 0.0, None, 10.0)])
    check("same samples from source and analysis WAV", len(a) == len(b) and np.abs(a - b).max() < 1e-4,
          (len(a), len(b)))

    # a damaged track writes megabytes of errors before the sound ends; an unread pipe would block for good
    noisy = ("import sys; sys.stderr.write('x' * 4000000); sys.stderr.flush();"
             "sys.stdout.buffer.write(bytes(4 * 48000 * 2))")
    real_popen, got = g.subprocess.Popen, []

    def noisy_ffmpeg(cmd, **kwargs):
        return real_popen([sys.executable, "-c", noisy], **kwargs)

    def read_noisy():
        got.extend(len(s) for _, s in g._read_windows(path, 0.0, None, 10.0))

    g.subprocess.Popen = noisy_ffmpeg
    reader = threading.Thread(target=read_noisy, daemon=True)
    reader.start()
    reader.join(60)
    g.subprocess.Popen = real_popen
    check("much error output does not block", not reader.is_alive() and got == [96000], got)

    check("command line", g.main([path, "--to", "20"]) == 0)
    check("missing file", g.main([os.path.join(folder, "missing.wav")]) == 1)
    try:
        g.fenster(path, schritt_s=0)
        check("step 0 is refused", False)
    except ValueError:
        check("step 0 is refused", True)

    g.klang._lade_modell = lambda: None
    check("no model: None", g.fenster(path, bis=10) is None)

print("%d/%d OK" % (sum(results), len(results)))
sys.exit(0 if all(results) else 1)
