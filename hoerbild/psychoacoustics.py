# Taken from Hoerbild (https://github.com/clean09/hoerbild, MIT license). Only the analysis core: no interface,
# no player, no lyrics download, no networking. Differs from the original: imported as a package, without the drawing/command-line part.
"""
psychoacoustics.py – analysis core

Turns an audio file (MP3, WAV, FLAC, OGG ...) into features modelled on human
hearing and prepares them as input for neural networks (CNN/Transformer).

Pipeline:
    1. Load (mono, fixed sample rate)
    2. STFT + A-weighting (equal-loudness curves, approximated)
    3. Mel spectrogram + decibel scale
    4. Chromagram (12 semitones, octave-independent)
    5. Onset strength, tempo (BPM), beat positions
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.ndimage import median_filter
import librosa
import soundfile as sf

log = logging.getLogger("psychoacoustics")

# Type for progress callbacks: (fraction 0..1, text)
ProgressFn = Callable[[float, str], None]


def _noop(_p: float, _msg: str) -> None:
    pass


# --------------------------------------------------------------------------- #
# Configuration and result containers
# --------------------------------------------------------------------------- #
@dataclass
class FeatureConfig:
    """All parameters in one place. Same hop_length for all features,
    so that the time axes (frames) line up exactly."""
    sr: int = 22050            # target sample rate in Hz
    mono: bool = True          # mix stereo -> mono
    n_fft: int = 2048          # FFT window (~93 ms at 22050 Hz)
    hop_length: int = 512      # hop size (~23 ms)
    n_mels: int = 128          # number of mel bands
    fmin: float = 20.0         # lower limit of hearing
    fmax: Optional[float] = None  # None = Nyquist (sr/2)
    top_db: float = 80.0       # dynamic range for the dB conversion
    a_weighting: bool = True   # A-weighting on/off (for comparison)
    offset: float = 0.0        # start point in seconds
    max_duration: Optional[float] = None  # seconds, None = whole file
    pyin_resolution: float = 0.1   # pitch grid of pYIN in semitones; coarser is much faster


@dataclass
class PerceptualFeatures:
    mel_db: np.ndarray          # (n_mels, T) mel spectrogram in dB
    chroma: np.ndarray          # (12, T) chromagram
    onset_env: np.ndarray       # (T,) onset strength
    tempo_bpm: float            # global tempo
    beat_frames: np.ndarray     # beat positions as frame indices
    beat_times: np.ndarray      # beat positions in seconds
    sr: int
    hop_length: int
    duration_s: float
    y: Optional[np.ndarray] = None   # preprocessed signal (for WAV export)
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# 1. Loading
# --------------------------------------------------------------------------- #
def load_audio(path: Path, cfg: FeatureConfig) -> Tuple[np.ndarray, int]:
    """Loads the file as a mono signal with a fixed sample rate."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Not a file path: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"File is empty: {path}")

    try:
        y, sr = librosa.load(str(path), sr=cfg.sr, mono=cfg.mono,
                             offset=cfg.offset, duration=cfg.max_duration)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Could not decode audio: {exc}") from exc

    if y.ndim > 1:  # if mono=False was chosen
        y = np.mean(y, axis=0)
    if y.size < cfg.n_fft:
        raise ValueError("The signal is too short to analyse.")
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y)
    return y.astype(np.float32), sr


# --------------------------------------------------------------------------- #
# 2. A-weighting
# --------------------------------------------------------------------------- #
def perceptual_weighted_power(y: np.ndarray, sr: int,
                              cfg: FeatureConfig) -> np.ndarray:
    """STFT power spectrum with A-weighting.

    The A curve approximates the 40-phon equal-loudness curve (ISO 226):
    low (< ~500 Hz) and very high (> ~10 kHz) frequencies are attenuated,
    1–5 kHz (where the ear is most sensitive) stays almost unchanged.
    """
    stft = librosa.stft(y, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
                        window="hann", center=True)
    power = np.abs(stft) ** 2
    if not cfg.a_weighting:
        return power
    freqs = librosa.fft_frequencies(sr=sr, n_fft=cfg.n_fft)
    with np.errstate(divide="ignore"):  # 0 Hz -> log(0)
        a_db = librosa.A_weighting(freqs, min_db=-80.0)
    return power * librosa.db_to_power(a_db)[:, np.newaxis]


# --------------------------------------------------------------------------- #
# 3. Mel + dB
# --------------------------------------------------------------------------- #
def mel_spectrogram_db(weighted_power: np.ndarray, sr: int,
                       cfg: FeatureConfig) -> np.ndarray:
    """Mel scale (perceived pitch) + log scale (perceived loudness)."""
    mel = librosa.feature.melspectrogram(
        S=weighted_power, sr=sr, n_fft=cfg.n_fft, n_mels=cfg.n_mels,
        fmin=cfg.fmin, fmax=cfg.fmax or sr / 2, power=2.0)
    return librosa.power_to_db(mel, ref=np.max, top_db=cfg.top_db)


# --------------------------------------------------------------------------- #
# HPSS
# --------------------------------------------------------------------------- #
def median_lines(a: np.ndarray, size: int, axis: int) -> np.ndarray:
    """Median filter of a 2-D array along one axis, line by line. Same values as
    median_filter with a one-line footprint, but scipy's 1-D filter is about 10x faster."""
    b = np.ascontiguousarray(a if axis == 1 else a.T)
    out = np.empty_like(b)
    for i in range(len(b)):
        median_filter(b[i], size=size, output=out[i], mode="reflect")
    return out if axis == 1 else out.T


def _softmask(x: np.ndarray, ref: np.ndarray, split_zeros: bool) -> np.ndarray:
    """librosa.util.softmask with power=2 (same values), in a third of the memory. Destroys ref."""
    z = np.maximum(x, ref)
    bad = z < np.finfo(z.dtype).tiny
    z[bad] = 1
    mask = x / z
    mask *= mask
    ref /= z
    ref *= ref
    ref += mask
    ref[bad] = 1
    mask /= ref
    mask[bad] = 0.5 if split_zeros else 0.0
    return mask


def hpss(S: np.ndarray, margin: float = 1.0, percussive: bool = True):
    """librosa.decompose.hpss with its default kernel (31) and power (2). Same values, but faster and with
    less memory: no separate phase array, and the percussive part only if asked for (else None)."""
    mag = np.abs(S) if np.iscomplexobj(S) else S
    harm = median_lines(mag, 31, 1)     # along time
    perc = median_lines(mag, 31, 0)     # along frequency
    zeros = margin == 1
    out_p = None
    if percussive:
        out_p = S * _softmask(perc, harm * margin, zeros)
    perc *= margin
    mask = _softmask(harm, perc, zeros)
    del mag, harm, perc
    return S * mask, out_p


# --------------------------------------------------------------------------- #
# 4. Chroma
# --------------------------------------------------------------------------- #
def chromagram(y: np.ndarray, sr: int, cfg: FeatureConfig) -> np.ndarray:
    """12 pitch classes. The harmonic part is separated first (HPSS) so that
    drums do not blur chord recognition."""
    y_harm = librosa.istft(hpss(librosa.stft(y), margin=3.0, percussive=False)[0], dtype=y.dtype, length=len(y))
    try:
        return librosa.feature.chroma_cqt(y=y_harm, sr=sr,
                                          hop_length=cfg.hop_length)
    except Exception as exc:  # noqa: BLE001
        log.warning("chroma_cqt failed (%s), using chroma_stft.", exc)
        return librosa.feature.chroma_stft(y=y_harm, sr=sr, n_fft=cfg.n_fft,
                                           hop_length=cfg.hop_length)


# --------------------------------------------------------------------------- #
# 5. Rhythm
# --------------------------------------------------------------------------- #
def rhythm_features(y: np.ndarray, sr: int, cfg: FeatureConfig):
    onset_env = librosa.onset.onset_strength(y=y, sr=sr,
                                             hop_length=cfg.hop_length)
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env, sr=sr, hop_length=cfg.hop_length,
        units="frames")
    tempo_bpm = float(np.atleast_1d(tempo)[0])  # newer librosa: array
    beat_times = librosa.frames_to_time(beat_frames, sr=sr,
                                        hop_length=cfg.hop_length)
    return onset_env, tempo_bpm, np.asarray(beat_frames), beat_times


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def extract_features(path: Path, cfg: FeatureConfig,
                     progress: ProgressFn = _noop) -> PerceptualFeatures:
    progress(0.05, "Loading audio …")
    y, sr = load_audio(path, cfg)
    duration = len(y) / sr

    progress(0.25, "STFT + A-weighting …")
    weighted = perceptual_weighted_power(y, sr, cfg)

    progress(0.40, "Mel spectrogram …")
    mel_db = mel_spectrogram_db(weighted, sr, cfg)

    progress(0.55, "Chromagram (harmony) …")
    chroma = chromagram(y, sr, cfg)

    progress(0.80, "Onsets, Tempo, Beats …")
    onset_env, tempo, beat_frames, beat_times = rhythm_features(y, sr, cfg)

    # bring all time axes to the same length
    t = min(mel_db.shape[-1], chroma.shape[-1], onset_env.shape[-1])
    mel_db, chroma, onset_env = mel_db[:, :t], chroma[:, :t], onset_env[:t]
    keep = beat_frames < t

    progress(1.0, "Done")
    return PerceptualFeatures(
        mel_db=mel_db.astype(np.float32),
        chroma=chroma.astype(np.float32),
        onset_env=onset_env.astype(np.float32),
        tempo_bpm=tempo,
        beat_frames=beat_frames[keep].astype(np.int32),
        beat_times=beat_times[keep].astype(np.float32),
        sr=sr, hop_length=cfg.hop_length, duration_s=duration, y=y,
        meta={"source": str(path), "n_fft": cfg.n_fft, "n_mels": cfg.n_mels,
              "a_weighting": cfg.a_weighting},
    )


# --------------------------------------------------------------------------- #
# Preparation for neural networks and export
# --------------------------------------------------------------------------- #
def to_model_input(feats: PerceptualFeatures,
                   layout: str = "cnn") -> dict[str, np.ndarray]:
    """cnn:         mel (1, n_mels, T), chroma (1, 12, T)
    transformer: mel (T, n_mels),    chroma (T, 12)
    Plus: onset (T,), beat_mask (T,), tempo_bpm (1,). All in [0, 1]."""
    mel = (feats.mel_db - feats.mel_db.min()) / (np.ptp(feats.mel_db) + 1e-8)
    chroma = feats.chroma
    onset = feats.onset_env / (feats.onset_env.max() + 1e-8)
    beat_mask = np.zeros(mel.shape[-1], dtype=np.float32)
    beat_mask[feats.beat_frames] = 1.0

    if layout == "transformer":
        mel_out, chroma_out = mel.T, chroma.T
    elif layout == "cnn":
        mel_out, chroma_out = mel[np.newaxis], chroma[np.newaxis]
    else:
        raise ValueError(f"Unknown layout: {layout!r}")

    return {"mel": mel_out.astype(np.float32),
            "chroma": chroma_out.astype(np.float32),
            "onset": onset.astype(np.float32),
            "beat_mask": beat_mask,
            "tempo_bpm": np.array([feats.tempo_bpm], dtype=np.float32)}


def save_npz(feats: PerceptualFeatures, model_input: dict, out: Path) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, mel_db=feats.mel_db, chroma_raw=feats.chroma,
        onset_env=feats.onset_env, beat_frames=feats.beat_frames,
        beat_times=feats.beat_times, sr=feats.sr,
        hop_length=feats.hop_length, duration_s=feats.duration_s,
        **{f"nn_{k}": v for k, v in model_input.items()})


def save_wav(feats: PerceptualFeatures, out: Path) -> None:
    if feats.y is None:
        raise ValueError("No signal available.")
    sf.write(str(out), feats.y, feats.sr)
