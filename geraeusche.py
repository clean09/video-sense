# -*- coding: utf-8 -*-
"""geraeusche.py - Which kind of sound is heard when: speech, singing, music, silence per window.

Uses the CLAP model that klang.py already loads (laion/clap-htsat-unfused, Apache-2.0); nothing new is
downloaded or installed. Silence comes from the signal level, the other three from CLAP zero-shot scores.
All classes are estimates; singing is the least reliable one.

Usage: python geraeusche.py <video|wav> [--from S] [--to S] [--step S]
"""
import argparse
import subprocess
import sys
import tempfile

import numpy as np

import klang

SR = klang.CLAP_SR
# Every input is first turned into the WAV the analysis works on (mono, 16 bit, 22050 Hz; the 16 bit step also
# fixes how surround sound is mixed down), so that a video and a WAV of its sound give the same classes.
BAND_SR = 22050
MAX_STEP_S = klang.FENSTER_S  # CLAP cuts longer pieces at a random place
STEP_S = 10.0            # window length; the thresholds below were set on 10 s windows
MIN_WINDOW_S = 1.0       # a shorter rest at the end is dropped
BATCH = 8
SILENCE_DBFS = -55.0     # RMS of the whole window

CLASSES = ("speech", "singing", "music", "silence")

# Prompts of the reported classes.
PROMPTS = {
    "speech": ["a person speaking", "people talking", "a man talking", "a woman talking", "dialogue in a movie",
               "speech"],
    "singing": ["a person singing", "a song with vocals", "a woman singing", "a man singing",
                "singing voice with music", "a rapper rapping over a beat", "rap music with vocals"],
    "music": ["music", "background music", "an orchestra playing", "instrumental music", "a film score"],
}
# Other sounds. Never reported (too few real examples to check them), they only serve as competitors.
OTHER_PROMPTS = [
    "gunshots", "an explosion", "gunfire", "a loud bang", "a person screaming", "a woman screaming",
    "a car engine", "a vehicle driving", "a helicopter flying", "a dog barking", "hammering on wood", "knocking",
    "wind blowing", "the sound of a storm", "silence", "noise", "sound effects", "footsteps", "an animal", "rain",
    "machine noise", "a crowd", "ambient sound",
]
# Classes that often sound at the same time must not compete with each other.
NOT_AGAINST = {"speech": {"singing"}, "singing": {"music"}, "music": {"singing"}}
# A class counts as present when its margin is above this value. Set on 210 hand-labelled windows of
# Sintel, Tears of Steel, Night of the Living Dead and a mixed 30 min clip reel, with the files as input.
# Precision/recall on those windows: speech 0.98/0.95, singing 0.89/0.89, music 0.99/0.97. On films left out
# of the fit singing drops to about 0.7 (only 28 sung windows).
THRESHOLDS = {"speech": -0.167, "singing": 0.211, "music": -0.064}
STRONGEST = 5            # margin = own similarity minus the mean of the 5 strongest competitors

_TEXT = {}


def _value(margin, threshold):
    """Margin as 0..1, 0.5 at the threshold. Not a probability."""
    return round(float(1.0 / (1.0 + np.exp(-20.0 * (margin - threshold)))), 3)


def score(audio_emb, text_emb, other_emb):
    """Margins per class. audio_emb: (n, d), text_emb: {class: (k, d)}, other_emb: (m, d); all unit length."""
    out = {}
    for name, own in text_emb.items():
        rivals = [emb for other, emb in text_emb.items() if other != name and other not in NOT_AGAINST[name]]
        rival_sim = np.sort(audio_emb @ np.vstack(rivals + [other_emb]).T, axis=-1)[:, -STRONGEST:]
        out[name] = (audio_emb @ own.T).mean(axis=-1) - rival_sim.mean(axis=-1)
    return out


def classes_of(margins):
    """[(name, value)] of all classes above their threshold, strongest first."""
    found = [(n, _value(m, THRESHOLDS[n])) for n, m in margins.items() if m > THRESHOLDS[n]]
    return sorted(found, key=lambda x: -x[1])


def is_silent(samples):
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) if len(samples) else 0.0
    return rms < 10.0 ** (SILENCE_DBFS / 20.0)


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _text_embeddings(mod, proz):
    if "text" not in _TEXT:
        import torch
        with torch.no_grad():
            def embed(prompts):
                inputs = proz(text=prompts, return_tensors="pt", padding=True)
                return _unit(klang._als_tensor(mod.get_text_features(**inputs)).numpy())
            _TEXT["text"] = ({n: embed(p) for n, p in PROMPTS.items()}, embed(OTHER_PROMPTS))
    return _TEXT["text"]


def _audio_embeddings(mod, proz, chunks):
    import torch
    with torch.no_grad():
        inputs = proz(audio=chunks, sampling_rate=SR, return_tensors="pt")
        return _unit(klang._als_tensor(mod.get_audio_features(**inputs)).numpy())


def _read_windows(path, start, end, step):
    """Yields (start_s, samples) window by window through an ffmpeg pipe, so memory does not grow with length."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if start > 0:
        cmd += ["-ss", "%.3f" % start]
    cmd += ["-i", path]
    if end is not None:
        cmd += ["-t", "%.3f" % max(0.0, end - start)]
    cmd += ["-vn", "-map", "0:a:0", "-af",
            "aformat=sample_fmts=s16:channel_layouts=mono:sample_rates=%d,aresample=%d" % (BAND_SR, SR),
            "-f", "f32le", "-"]
    size = int(round(step * SR)) * 4
    # stderr goes to a file: a damaged track writes so much that an unread pipe would block ffmpeg for good
    errors = tempfile.TemporaryFile()
    proc = None
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors)
        i = 0
        while True:
            raw = proc.stdout.read(size)
            samples = np.frombuffer(raw[:len(raw) - len(raw) % 4], dtype=np.float32)
            if len(samples) >= MIN_WINDOW_S * SR:
                yield start + i * step, samples
            if len(raw) < size:
                break
            i += 1
        if proc.wait() != 0:
            errors.seek(max(0, errors.seek(0, 2) - 1000))
            error = errors.read().decode("utf-8", "replace").strip()
            raise RuntimeError("ffmpeg could not read the sound of %s: %s" % (path, error[-300:]))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            proc.stdout.close()
            proc.wait()
        errors.close()


def fenster(wav, von=0.0, bis=None, schritt_s=STEP_S, nur_lokal=False):
    """Sound classes per window of schritt_s seconds between von and bis (seconds; bis=None: to the end).

    Returns [{"start", "ende", "klassen": [(name, value), ...]}]; a window can have several classes or none.
    nur_lokal=True never downloads the model.
    "silence" never comes together with another class. Returns None if the model cannot be loaded.
    Raises RuntimeError if the sound cannot be read (for example a video without audio).
    """
    if not MIN_WINDOW_S <= schritt_s <= MAX_STEP_S:
        raise ValueError("step must be between %g and %g s" % (MIN_WINDOW_S, MAX_STEP_S))
    result, pending = [], []

    def flush():
        if not pending:
            return True
        model = klang._lade_modell(nur_lokal=True) if nur_lokal else klang._lade_modell()
        if model is None:
            return False
        text, other = _text_embeddings(*model)
        margins = score(_audio_embeddings(model[0], model[1], [s for _, s in pending]), text, other)
        for j, (entry, _) in enumerate(pending):
            entry["klassen"] = classes_of({n: m[j] for n, m in margins.items()})
        del pending[:]
        return True

    for start, samples in _read_windows(wav, float(von), bis, float(schritt_s)):
        entry = {"start": round(start, 3), "ende": round(start + len(samples) / float(SR), 3), "klassen": []}
        result.append(entry)
        if is_silent(samples):
            entry["klassen"] = [("silence", 1.0)]
            continue
        pending.append((entry, samples))
        if len(pending) >= BATCH and not flush():
            return None
    return result if flush() else None


def gesang_fenster(ergebnis):
    """[(start, end)] of the stretches with singing, touching windows merged. For a second lyrics pass."""
    spans = []
    for w in ergebnis or []:
        if not any(name == "singing" for name, _ in w["klassen"]):
            continue
        if spans and w["start"] - spans[-1][1] < 0.01:
            spans[-1] = (spans[-1][0], w["ende"])
        else:
            spans.append((w["start"], w["ende"]))
    return spans


def _mmss(s):
    return "%d:%02d" % divmod(int(s), 60)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Speech, singing, music and silence per window.")
    ap.add_argument("file", help="video or audio file")
    ap.add_argument("--from", dest="start", type=float, default=0.0, help="start in seconds")
    ap.add_argument("--to", dest="end", type=float, default=None, help="end in seconds")
    ap.add_argument("--step", type=float, default=STEP_S, help="window length in seconds, 1 to 10 (default 10)")
    args = ap.parse_args(argv)
    try:
        result = fenster(args.file, args.start, args.end, args.step)
    except (RuntimeError, ValueError, OSError) as e:
        print("Error: %s" % e, file=sys.stderr)
        return 1
    if result is None:
        print("Error: sound model not available.", file=sys.stderr)
        return 1
    for w in result:
        names = ", ".join("%s %.2f" % c for c in w["klassen"]) or "-"
        print("%s-%s  %s" % (_mmss(w["start"]), _mmss(w["ende"]), names))
    spans = gesang_fenster(result)
    if spans:
        print("singing: " + ", ".join("%s-%s" % (_mmss(a), _mmss(b)) for a, b in spans))
    return 0


if __name__ == "__main__":
    sys.exit(main())
