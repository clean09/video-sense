"""motion.py on long videos: many events, and audio worked on block by block.  Run: python tests/test_motion_lang.py"""
import sys
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import motion

errors = []


def pruefe(ok, text):
    print(("ok      " if ok else "FAILED  ") + text)
    if not ok:
        errors.append(text)


def exact_tail(hits, n, percent):
    """The same probability in whole numbers, for p = percent / 100."""
    term, total = (100 - percent) ** n, 0          # term = comb(n, k) * percent**k * (100-percent)**(n-k)
    for k in range(n + 1):
        if k >= hits:
            total += term
        term = term * (n - k) * percent // ((k + 1) * (100 - percent))
    return total / 100 ** n


# --- beat timing statistics with many events (a long video)
for n, hits, percent in ((20, 9, 22), (200, 60, 22), (200, 110, 50), (5000, 1200, 22), (5000, 2500, 50)):
    got, want = motion.binomial_tail(hits, n, percent / 100), exact_tail(hits, n, percent)
    pruefe(abs(got - want) <= 1e-9, "binomial tail n=%d, %d hits, p=%d%%: %.12f (exact %.12f)"
           % (n, hits, percent, got, want))
pruefe(motion.binomial_tail(0, 5000, 0.2) == 1.0 and motion.binomial_tail(5001, 5000, 0.2) == 0.0
       and motion.binomial_tail(3, 0, 0.2) is None, "binomial tail at the edges")
rows = [{"offset_ms": (-20 if i % 3 else 30), "grid": "1/4" if i % 4 == 0 else None} for i in range(6000)]
summary = motion.summarize(rows, 0.22, 0.43, 0.5, 30.0)
pruefe(summary["count"] == 6000 and summary["tendency"] == "early" and 0 <= summary["p_quarter"] <= 1,
       "6000 events are summarised: %s" % summary["tendency"])

# --- block by block gives the same numbers as all at once
rng = np.random.default_rng(1)
sr = motion.AUDIO_SR
samples = (0.01 * rng.standard_normal(20 * sr)).astype(np.float32)
k = np.arange(600)
for i in range(int(0.3 * sr), len(samples) - 600, sr // 2):        # clicks at 120 BPM
    samples[i:i + 600] += (0.8 * np.sin(2 * np.pi * 1000 * k / sr + np.pi / 2) * np.exp(-k / 100)).astype(np.float32)
motion.BLOCK = 64                                                   # many block borders in 20 s
whole = librosa.onset.onset_strength(y=samples, sr=sr)
blocks = motion.onset_envelope(samples)
pruefe(whole.shape == blocks.shape and np.allclose(whole, blocks, atol=1e-5), "onset envelope in blocks")
pruefe(np.allclose(motion.tempo_of(blocks), librosa.feature.tempo(onset_envelope=whole, sr=sr)), "tempo in blocks")
_, want = librosa.beat.beat_track(onset_envelope=whole, sr=sr, units="time")
beats = motion.librosa_beats(samples)
pruefe(len(beats) > 30 and np.array_equal(beats, want), "same beats as librosa: %d" % len(beats))
shift = motion.beat_shift(samples, beats)
motion.BLOCK = 10 ** 9
pruefe(shift != 0.0 and shift == motion.beat_shift(samples, beats), "beat shift in blocks: %.3f s" % shift)
pruefe(len(motion.librosa_beats(np.zeros(5 * sr, np.float32))) == 0, "silence: no beats")

if errors:
    print("motion long: %d checks FAILED" % len(errors))
    sys.exit(1)
print("motion long: all checks passed")
