# Taken from Hoerbild (https://github.com/clean09/hoerbild, MIT license). Analysis core only: no user interface,
# no player, no lyrics download, no network. Differences from the original: package imports, no drawing/command line part.
"""
semantics.py – translates psychoacoustic measurements into language for LLMs

A language model cannot do anything with a 128×10,000 matrix. It does,
however, understand sentences like "from 0:47 it suddenly gets loud, bright
and dense – sounds like a drop" very well. This module builds exactly that
bridge:

    numbers (librosa)  →  rules (if/else)  →  terms  →  JSON + prose

Layout of the output (JSON; the keys are still German for now):
    schema / hinweise_fuer_llm   – how the LLM should read the file
    metadaten                    – tempo, key, overall dynamics, sound, emotion
    struktur                     – form (A B A' C …), climax, energy arc
    zeitlicher_verlauf           – one object per segment with
                                   zeitspanne, dynamisches_level, frequenz_charakter,
                                   rhythmische_aktivitaet, harmonische_wirkung,
                                   emotionale_wirkung, veraenderung_zum_vorherigen,
                                   beschreibung
    ereignisse                   – drops, breaks, pauses, strongest accents
    kurven                       – 1 value per second (loudness, brightness …)
    zusammenfassung_fuer_llm     – prose
    glossar / methodik           – terms and limits of the analysis

All translation rules are readable threshold tables in the `beschreibe_*`
functions. They were calibrated on real pop music, but they are heuristics –
not the truth. The JSON says so too.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import librosa

from . import psychoacoustics as pa
from . import vocals as vo

log = logging.getLogger("semantics")
SCHEMA_VERSION = "2.0"
ProgressFn = Callable[[float, str], None]

EPS = 1e-12

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class SemanticConfig:
    segment_modus: str = "auto"        # "auto" (structure + energy) | "fest" (fixed windows)
    fenster_s: float = 15.0            # window length in "fest" mode
    min_segment_s: float = 8.0         # shortest allowed section (auto)
    max_segment_s: float = 40.0        # longer sections are split
    kernel_beats: int = 16             # size of the structure detector (4 bars)
    kurven_aufloesung_s: float = 1.0   # sampling of the time curves
    max_akkorde_pro_segment: int = 24  # length of the chord sequence in the JSON


# --------------------------------------------------------------------------- #
# Musical constants
# --------------------------------------------------------------------------- #
# Frequency bands as sound engineers describe them (Hz)
BAENDER = [
    # key,            name,         from,    to,   effect
    ("sub_bass",      "Sub-bass",       20,    60, "rumble you feel in your body more than you hear it"),
    ("bass",          "Bass",           60,   250, "foundation, warmth, pressure, kick and bass line"),
    ("untere_mitten", "Low mids",      250,   500, "body and fullness; too much sounds dull or muddy"),
    ("mitten",        "Mids",          500,  2000, "core of voice and instruments, fundamentals"),
    ("obere_mitten",  "Upper mids",   2000,  4000, "presence, intelligibility, bite – the ear is most sensitive here"),
    ("praesenz",      "Presence",     4000,  6000, "clarity, closeness, consonants, attacks"),
    ("brillanz",      "Brilliance/air", 6000, 11025, "shine, airiness, cymbals, hi-hats, sibilance"),
]

TOENE_INT = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Krumhansl-Kessler key profiles (perceived stability of each tone)
KK_DUR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MOLL = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# Chord templates: (symbol, intervals, name, tension 0..1, weight)
AKKORDTYPEN = [
    ("",     (0, 4, 7),     "major",            0.0, 1.00),
    ("m",    (0, 3, 7),     "minor",            0.1, 1.00),
    ("7",    (0, 4, 7, 10), "dominant seventh", 0.5, 0.93),
    ("maj7", (0, 4, 7, 11), "major seventh",    0.3, 0.92),
    ("m7",   (0, 3, 7, 10), "minor seventh",    0.3, 0.93),
    ("sus4", (0, 5, 7),     "suspended fourth", 0.4, 0.90),
    ("sus2", (0, 2, 7),     "suspended second", 0.3, 0.88),
    ("dim",  (0, 3, 6),     "diminished",       0.9, 0.88),
    ("aug",  (0, 4, 8),     "augmented",        0.9, 0.86),
]


def _akkord_schablonen():
    namen, typen, matrix = [], [], []
    for root in range(12):
        for kurz, iv, name, spannung, gewicht in AKKORDTYPEN:
            v = np.zeros(12)
            v[[(root + i) % 12 for i in iv]] = 1.0
            matrix.append(v / np.linalg.norm(v))
            namen.append(TOENE_INT[root] + kurz)
            typen.append((name, spannung, gewicht))
    return namen, typen, np.array(matrix)


AKKORD_NAMEN, AKKORD_TYPEN, AKKORD_MATRIX = _akkord_schablonen()


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _r(x, n: int = 2):
    """Rounds and makes NumPy numbers JSON-safe."""
    if x is None:
        return None
    x = float(x)
    if not np.isfinite(x):
        return None
    return round(x, n)


def _db(power) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(power, EPS))


def _mmss(t: float) -> str:
    t = max(0.0, float(t))
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _stufe(wert: float, tabelle: Sequence[tuple]) -> tuple:
    """Returns the first table entry whose limit is > wert.
    Table: [(limit, ...), ..., (inf, ...)] – reads like an if/elif chain."""
    for zeile in tabelle:
        if wert < zeile[0]:
            return zeile[1:]
    return tabelle[-1][1:]


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _norm(x: float, lo: float, hi: float) -> float:
    return _clip01((x - lo) / (hi - lo))


# --------------------------------------------------------------------------- #
# 1. TRANSLATION RULES (number → term)
# --------------------------------------------------------------------------- #
# Each function is a readable if/else ladder. Limits = upper bound.

def beschreibe_tempo(bpm: float) -> dict:
    stufe, ital, gefuehl = _stufe(bpm, [
        (60,  "very slow", "Largo/Grave", "heavy, solemn, meditative, almost floating"),
        (80,  "slow", "Adagio/Andante", "calm, intimate, stately"),
        (100, "moderate", "Andante/Moderato", "relaxed, strolling, thoughtful – typical for boom bap, soul and groovy ballads"),
        (120, "medium", "Moderato/Allegretto", "moderate walking pace, easy, natural"),
        (130, "lively", "Allegro", "upbeat, danceable – classic pop and house tempo"),
        (150, "fast", "Allegro/Vivace", "high-energy, driving"),
        (170, "very fast", "Presto", "rushed, euphoric or aggressive; often bobbed to at half tempo"),
        (np.inf, "extremely fast", "Prestissimo", "frantic; usually felt as half-time (drum and bass, punk, hardcore)"),
    ])
    hinweis = None
    if bpm >= 150:
        hinweis = f"The body often nods along at half tempo (≈{bpm / 2:.0f} BPM)."
    elif bpm < 75:
        hinweis = f"The pulse may be felt at double tempo (≈{bpm * 2:.0f} BPM) (hi-hats, double-time)."
    return {"bpm": _r(bpm, 1), "stufe": stufe, "italienisch": ital,
            "gefuehl": gefuehl, "alternative_wahrnehmung": hinweis}


def beschreibe_lautstaerke(rms_dbfs: float) -> dict:
    """Absolute loudness (digital level). Modern masters are loud."""
    kuerzel, name, bild = _stufe(rms_dbfs, [
        (-46, "ppp", "Pianississimo", "at the threshold of hearing, almost silence"),
        (-36, "pp",  "Pianissimo",    "a whisper, very intimate"),
        (-28, "p",   "Piano",         "quiet, held back, close"),
        (-22, "mp",  "Mezzopiano",    "subdued conversation level"),
        (-17, "mf",  "Mezzoforte",    "strong conversation level"),
        (-13, "f",   "Forte",         "loud, present, room-filling"),
        (-9,  "ff",  "Fortissimo",    "very loud, powerful, rousing"),
        (np.inf, "fff", "Fortississimo", "explosive outburst, maximum loudness"),
    ])
    return {"stufe": kuerzel, "name": name, "bild": bild}


def beschreibe_relative_lautstaerke(diff_db: float) -> str:
    return _stufe(diff_db, [
        (-10, "much quieter than the rest of the song – pull-back, breather"),
        (-4,  "quieter than average – held back"),
        (-1.5, "slightly quieter than average"),
        (1.5, "the song's average loudness"),
        (4,   "slightly louder than average"),
        (8,   "louder than average – raised energy"),
        (np.inf, "much louder – climax, outburst"),
    ])[0]


def beschreibe_verlauf(aenderung_db: float) -> str:
    return _stufe(aenderung_db, [
        (-8, "strong decrescendo – drops off clearly, fades away"),
        (-3, "decrescendo – gradually getting quieter"),
        (3,  "steady loudness"),
        (8,  "crescendo – building up"),
        (np.inf, "strong crescendo – massive rise (build-up)"),
    ])[0]


def beschreibe_kompression(crest_db: float) -> str:
    """Crest factor = peak minus average. Small = squashed flat."""
    return _stufe(crest_db, [
        (8,  "very heavily compressed and limited – mastered loud, hardly any micro-dynamics, dense and fatiguing"),
        (11, "heavily compressed – typical of modern pop, rap and EDM: punchy and even"),
        (14, "moderately compressed – punch with noticeable accents"),
        (18, "natural dynamics – attacks and accents breathe (rock, jazz, acoustic)"),
        (np.inf, "very wide dynamics – uncompressed, like classical or film music"),
    ])[0]


def beschreibe_dynamikumfang(lra_db: float) -> str:
    return _stufe(lra_db, [
        (3,  "practically no loud-quiet contrast, a constant wall"),
        (6,  "little contrast, fairly uniform"),
        (10, "moderate contrast between calm and loud parts"),
        (15, "clear contrasts, dramaturgically shaped"),
        (np.inf, "dramatic contrasts between whisper and outburst"),
    ])[0]


def beschreibe_helligkeit(centroid_hz: float) -> str:
    """Spectral centroid ≈ perceived brightness (timbre)."""
    return _stufe(centroid_hz, [
        (900,  "very dark and muffled – as if heard through a wall"),
        (1400, "dark, warm and soft"),
        (2000, "warm-balanced, rather round"),
        (2700, "balanced and natural"),
        (3500, "bright, clear, present"),
        (4500, "very bright and brilliant, partly sharp"),
        (np.inf, "piercing, hissing, treble-heavy"),
    ])[0]


def beschreibe_bass_hoehen(verhaeltnis_db: float) -> str:
    """Perceived (A-weighted) ratio of low (<250 Hz) to high (>2 kHz)
    frequencies in dB. Positive = bass dominates."""
    return _stufe(verhaeltnis_db, [
        (-15, "lots of upper mids and highs – clarity, presence, brightness, rather lean low end"),
        (-10, "treble-leaning – airy, clear, rather light-footed"),
        (-5,  "balanced between low end and highs"),
        (0,   "bass-leaning – warm, full, grounded"),
        (np.inf, "dominant, physically felt bass – darkness, weight, the low end is in the foreground"),
    ])[0]


def beschreibe_textur(flatness: float) -> str:
    """Spectral flatness: 0 = pure tones, 1 = white noise."""
    return _stufe(flatness, [
        (0.005, "very tonal – clear tones and harmonies, hardly any noise"),
        (0.02,  "mostly tonal with slight noise content"),
        (0.06,  "mixed – tones plus clear noise, breath or percussion content"),
        (0.15,  "noise-leaning – lots of percussion, distortion or hiss"),
        (np.inf, "mostly noise/hiss, hardly any recognizable pitch"),
    ])[0]


def beschreibe_durchhoerbarkeit(kontrast_db: float) -> str:
    """Spectral contrast: distance between peaks and valleys in the spectrum."""
    return _stufe(kontrast_db, [
        (16, "dense, fused wall of sound – details are hard to pick out"),
        (20, "compact mix, elements partly fused"),
        (24, "easy to follow, elements clearly separated"),
        (np.inf, "very transparent and airy, individual sounds stand free"),
    ])[0]


def beschreibe_dichte(onsets_pro_s: float) -> str:
    return _stufe(onsets_pro_s, [
        (0.5, "almost no new sound onsets – sustained, static"),
        (1.5, "sparse onsets – calm, lots of space"),
        (3.0, "moderate rhythmic activity"),
        (4.5, "lively, many onsets"),
        (6.0, "very dense and busy"),
        (np.inf, "hectic, extremely dense stream of events (fast hi-hats, rolls, rap syllables)"),
    ])[0]


def beschreibe_puls(klarheit: float) -> str:
    return _stufe(klarheit, [
        (0.15, "no tangible pulse – free, floating, rubato"),
        (0.30, "weak pulse, rather flowing"),
        (0.50, "recognizable pulse"),
        (0.70, "clear pulse that is easy to bob to"),
        (np.inf, "very clear, machine-precise pulse – invites dancing"),
    ])[0]


def beschreibe_synkopierung(verhaeltnis: float) -> str:
    """Strength of the onsets between the beats relative to those on the beats."""
    return _stufe(verhaeltnis, [
        (0.35, "straight – accents almost only on the beats (march-like, four-on-the-floor)"),
        (0.60, "mostly on the beat with occasional offbeats"),
        (0.85, "clearly syncopated – groovy, bouncy"),
        (np.inf, "heavily syncopated – offbeats as strong as the beats (funk, trap, reggae, Latin)"),
    ])[0]


def beschreibe_perkussivitaet(anteil: float) -> str:
    return _stufe(anteil, [
        (0.15, "hardly any percussion – sustained, melodic, floating"),
        (0.30, "percussion subtle in the background"),
        (0.45, "balanced mix of drums and tonal material"),
        (0.60, "percussion-driven – drums are up front"),
        (np.inf, "dominated by percussion – rhythm and beats rule everything"),
    ])[0]


def beschreibe_tanzbarkeit(score: float) -> str:
    return _stufe(score, [
        (0.25, "hardly danceable – more for listening"),
        (0.45, "only somewhat danceable, more head-nodding"),
        (0.65, "danceable, invites you to move along"),
        (np.inf, "very danceable – club material"),
    ])[0]


def beschreibe_harmonische_bewegung(wechsel_pro_takt: float) -> str:
    return _stufe(wechsel_pro_takt, [
        (0.20, "harmonic stillness – static, almost a standing sound (pedal point, drone, one-chord loop)"),
        (0.45, "calm – slow harmonic rhythm, chords are held long"),
        (0.80, "moderate – about one chord change per bar, typical of pop"),
        (1.50, "moving – frequent chord changes, emotional dynamics"),
        (np.inf, "very restless – fast changes, high tension and dynamics"),
    ])[0]


def beschreibe_tonale_klarheit(entropie: float) -> str:
    """Normalized entropy of the 12 pitch classes: 0 = one tone, 1 = all equally strong."""
    return _stufe(entropie, [
        (0.92, "very clearly defined tonality – few tones dominate"),
        (0.95, "clear tonality"),
        (0.97, "tonality recognizable, but enriched or dense"),
        (0.985, "tonally diffuse – many tones at once, cluster-like or noisy"),
        (np.inf, "hardly any tonality – speech, percussion or noise dominate"),
    ])[0]


def beschreibe_tonart_sicherheit(korrelation: float) -> str:
    return _stufe(korrelation, [
        (0.45, "uncertain – possibly modal, atonal, or heavy on spoken vocals or percussion"),
        (0.60, "probable"),
        (0.75, "clear"),
        (np.inf, "very clear"),
    ])[0]


def beschreibe_spannung(spannung: float) -> str:
    return _stufe(spannung, [
        (0.15, "consonant and resolved – harmonically relaxed"),
        (0.30, "mostly consonant with light colouring"),
        (0.45, "colourful – sevenths and suspensions create longing or a jazz flair"),
        (np.inf, "full of tension – many dissonant, unresolved sounds"),
    ])[0]


def beschreibe_emotion(valenz: float, erregung: float) -> dict:
    """Russell's circumplex model: valence (negative↔positive) × arousal (calm↔excited)."""
    if erregung >= 0.6 and valenz >= 0.55:
        stimmung, worte = "euphoric", "happy, exuberant, celebratory, triumphant"
    elif erregung >= 0.6 and valenz < 0.45:
        stimmung, worte = "aggressive", "tense, angry, menacing, dark and driving"
    elif erregung >= 0.6:
        stimmung, worte = "energetic", "pumped up, powerful, self-assured"
    elif erregung < 0.4 and valenz >= 0.55:
        stimmung, worte = "relaxed", "content, warm, peaceful, at ease"
    elif erregung < 0.4 and valenz < 0.45:
        stimmung, worte = "melancholic", "sad, thoughtful, lonely, gloomy"
    elif erregung < 0.4:
        stimmung, worte = "calm", "composed, restrained, contemplative"
    elif valenz >= 0.55:
        stimmung, worte = "upbeat", "optimistic, easygoing, friendly"
    elif valenz < 0.45:
        stimmung, worte = "serious", "brooding, tense, cool"
    else:
        stimmung, worte = "neutral", "balanced, unexcited"
    return {"stimmung": stimmung, "assoziationen": worte,
            "valenz": _r(valenz), "erregung": _r(erregung),
            "hinweis": "Estimated from tempo, loudness, density, brightness, mode and dissonance – without lyrics or voice."}


# --------------------------------------------------------------------------- #
# 2. RAW MEASUREMENTS (once for the whole song, frame by frame)
# --------------------------------------------------------------------------- #
class _Messungen:
    """Computes all frame curves that the segments evaluate later."""

    def __init__(self, feats: pa.PerceptualFeatures, cfg: pa.FeatureConfig):
        if feats.y is None:
            raise ValueError("The audio signal is missing from the features.")
        y, sr, hop, n_fft = feats.y, feats.sr, feats.hop_length, cfg.n_fft
        self.y, self.sr, self.hop, self.n_fft = y, sr, hop, n_fft
        T = feats.mel_db.shape[1]
        self.T = T
        self.times = librosa.frames_to_time(np.arange(T), sr=sr, hop_length=hop)
        self.dauer = len(y) / sr

        stft = librosa.stft(y, n_fft=n_fft, hop_length=hop)[:, :T]
        S = (np.abs(stft) ** 2).astype(np.float32)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        with np.errstate(divide="ignore"):
            a_gain = librosa.db_to_power(librosa.A_weighting(freqs, min_db=-80.0))
        self.freqs = freqs

        # Energy per frequency band (physical and A-weighted / "as heard")
        self.band = np.zeros((len(BAENDER), T), dtype=np.float32)
        self.band_a = np.zeros_like(self.band)
        for i, (_, _, lo, hi, _) in enumerate(BAENDER):
            m = (freqs >= lo) & (freqs < min(hi, sr / 2 + 1))
            if m.any():
                self.band[i] = S[m].sum(axis=0)
                self.band_a[i] = (S[m] * a_gain[m, None]).sum(axis=0)

        # Timbre
        mag = np.sqrt(S)
        self.centroid = librosa.feature.spectral_centroid(S=mag, sr=sr)[0]
        self.rolloff = librosa.feature.spectral_rolloff(S=mag, sr=sr, roll_percent=0.85)[0]
        self.flatness = librosa.feature.spectral_flatness(S=mag)[0]
        self.contrast = librosa.feature.spectral_contrast(S=mag, sr=sr).mean(axis=0)

        # Loudness
        self.rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop)[0][:T]
        self.rms = np.pad(self.rms, (0, T - len(self.rms)), mode="edge")
        self.rms_db = 20 * np.log10(np.maximum(self.rms, 1e-6))
        self.a_level_db = _db(self.band_a.sum(axis=0))  # relative, for perception

        # Harmonic vs. percussive
        H, P = pa.hpss(stft)
        Hp, Pp = np.abs(H) ** 2, np.abs(P) ** 2
        self.e_harm = Hp.sum(axis=0)
        self.e_perc = Pp.sum(axis=0)
        # For the vocal analysis (vocals.py)
        self.stft_h = H
        vb = (freqs >= 250) & (freqs <= 4000)
        self.vb_h, self.vb_p = Hp[vb].sum(axis=0), Pp[vb].sum(axis=0)
        self.e_300_1k = S[(freqs >= 300) & (freqs < 1000)].sum(axis=0)
        self.e_2k_4k = S[(freqs >= 2000) & (freqs < 4000)].sum(axis=0)

        self.pyin_resolution = cfg.pyin_resolution

        # Rhythm
        self.onset_env = feats.onset_env
        self.onsets = librosa.onset.onset_detect(
            onset_envelope=self.onset_env, sr=sr, hop_length=hop, units="frames")
        self.beats = feats.beat_frames
        self.tempo = feats.tempo_bpm

        # Harmony
        self.chroma = feats.chroma
        self.mfcc = librosa.feature.mfcc(S=feats.mel_db, n_mfcc=20)

        # Chords per beat
        self.einheiten = self._zeiteinheiten()
        self.akkorde = self._akkorde_schaetzen()

    # ---------------------------------------------------------------- Grid
    def _zeiteinheiten(self) -> np.ndarray:
        """Boundaries of the analysis units (frames). Normally beats; without a
        clear beat a 0.5 s grid."""
        b = self.beats
        if len(b) >= 16 and np.median(np.diff(b)) * self.hop / self.sr < 2.0:
            grenzen = np.unique(np.concatenate([[0], b, [self.T]]))
        else:
            step = max(1, int(0.5 * self.sr / self.hop))
            grenzen = np.unique(np.concatenate([np.arange(0, self.T, step), [self.T]]))
        return grenzen[np.diff(np.concatenate([grenzen, [grenzen[-1] + 1]])) > 0]

    def frame_zu_zeit(self, f) -> np.ndarray:
        return librosa.frames_to_time(f, sr=self.sr, hop_length=self.hop)

    # --------------------------------------------------------------- Chords
    def _akkorde_schaetzen(self, wechsel_strafe: float = 0.12) -> list[dict]:
        """Template matching per beat + Viterbi smoothing: a chord change costs
        a small penalty so that short misdetections disappear (in real music
        chords usually last several beats)."""
        g = self.einheiten
        gew = np.array([t[2] for t in AKKORD_TYPEN])
        n_k = len(AKKORD_NAMEN)
        scores = np.zeros((len(g) - 1, n_k + 1))
        for i, (a, b) in enumerate(zip(g[:-1], g[1:])):
            c = self.chroma[:, a:b].mean(axis=1)
            nrm = np.linalg.norm(c)
            leise = float(self.rms[a:b].mean()) < 10 ** (-50 / 20)
            if nrm > EPS and not leise:
                scores[i, :n_k] = (AKKORD_MATRIX @ (c / nrm)) * gew
            scores[i, n_k] = 0.62  # "N" wins if no template fits well
        # Viterbi (maximizes the sum of scores minus change penalties)
        n = len(scores)
        if n == 0:
            return []
        best = scores[0].copy()
        zurueck = np.zeros((n, n_k + 1), dtype=np.int32)
        for i in range(1, n):
            k_max = int(np.argmax(best))
            bleiben = best
            wechseln = best[k_max] - wechsel_strafe
            nimm_wechsel = wechseln > bleiben
            zurueck[i] = np.where(nimm_wechsel, k_max, np.arange(n_k + 1))
            best = np.maximum(bleiben, wechseln) + scores[i]
        pfad = np.zeros(n, dtype=np.int32)
        pfad[-1] = int(np.argmax(best))
        for i in range(n - 1, 0, -1):
            pfad[i - 1] = zurueck[i, pfad[i]]
        out = []
        for i, (a, b) in enumerate(zip(g[:-1], g[1:])):
            k = int(pfad[i])
            if k == n_k:
                out.append({"start": a, "ende": b, "akkord": "N", "score": float(scores[i, k]),
                            "spannung": None})
            else:
                out.append({"start": a, "ende": b, "akkord": AKKORD_NAMEN[k],
                            "score": float(scores[i, k]), "spannung": AKKORD_TYPEN[k][1]})
        return out


# --------------------------------------------------------------------------- #
# 3. SEGMENTATION
# --------------------------------------------------------------------------- #
def _einheiten_merkmale(m: _Messungen) -> np.ndarray:
    """Per time unit (beat) a feature vector of timbre + harmony."""
    g = m.einheiten
    mf = librosa.util.sync(m.mfcc[1:14], g, aggregate=np.mean, pad=False)
    ch = librosa.util.sync(m.chroma, g, aggregate=np.mean, pad=False)
    mf = (mf - mf.mean(axis=1, keepdims=True)) / (mf.std(axis=1, keepdims=True) + 1e-6)
    ch = (ch - ch.mean(axis=1, keepdims=True)) / (ch.std(axis=1, keepdims=True) + 1e-6)
    X = np.vstack([mf, 0.8 * ch])
    return X / (np.linalg.norm(X, axis=0, keepdims=True) + 1e-9)


def _foote_novelty(X: np.ndarray, L: int) -> np.ndarray:
    """Novelty curve after Foote (2000): a checkerboard kernel slides along the
    diagonal of the self-similarity matrix. High values = transition between
    two sections that are each homogeneous."""
    S = X.T @ X
    n, h = S.shape[0], max(2, L // 2)
    g = np.hanning(2 * h + 2)[1:-1]
    taper = np.outer(g, g)
    sign = np.kron(np.array([[1, -1], [-1, 1]]), np.ones((h, h)))
    K = taper * sign
    Sp = np.pad(S, h, mode="constant", constant_values=float(S.mean()))
    nov = np.array([np.sum(K * Sp[i:i + 2 * h, i:i + 2 * h]) for i in range(n)])
    nov = np.maximum(nov, 0)
    return nov / (nov.max() + EPS)


def _energie_novelty(m: _Messungen, h: int = 8) -> np.ndarray:
    """How much does loudness change before/after each unit? (dB, scaled to 0..1)"""
    g = m.einheiten
    e = np.array([_db(np.mean(m.rms[a:b] ** 2)) for a, b in zip(g[:-1], g[1:])])
    n = len(e)
    out = np.zeros(n)
    for i in range(1, n):
        vor = e[max(0, i - h):i]
        nach = e[i:min(n, i + h)]
        out[i] = abs(nach.mean() - vor.mean())
    return np.clip(out / 6.0, 0, 1)


def segmentieren(m: _Messungen, scfg: SemanticConfig) -> tuple[list[tuple[float, float]], dict]:
    """Returns a list of (start_s, end_s) and information about the method."""
    dauer = m.dauer
    if scfg.segment_modus == "fest" or dauer < 2 * scfg.min_segment_s:
        w = max(2.0, scfg.fenster_s if scfg.segment_modus == "fest" else dauer)
        grenzen = list(np.arange(0, dauer, w)) + [dauer]
        if len(grenzen) > 2 and grenzen[-1] - grenzen[-2] < w / 3:
            grenzen.pop(-2)  # attach a too-short last piece
        return list(zip(grenzen[:-1], grenzen[1:])), {
            "methode": f"fixed time windows of {w:g} s"}

    X = _einheiten_merkmale(m)
    nov_s = _foote_novelty(X, scfg.kernel_beats)
    nov_e = _energie_novelty(m)
    k = min(len(nov_s), len(nov_e))
    nov = 0.65 * nov_s[:k] + 0.35 * nov_e[:k]
    zeit = m.frame_zu_zeit(m.einheiten[:k])

    # Local maxima as candidates
    kand = [i for i in range(1, k - 1)
            if nov[i] >= nov[max(0, i - 4):i + 5].max() and nov[i] > 0.12]
    kand.sort(key=lambda i: -nov[i])
    gewaehlt = [0.0, dauer]
    for i in kand:
        t = float(zeit[i])
        if all(abs(t - g) >= scfg.min_segment_s for g in gewaehlt):
            gewaehlt.append(t)
    gewaehlt.sort()

    # Split sections that are too long into equal parts
    final = [gewaehlt[0]]
    for a, b in zip(gewaehlt[:-1], gewaehlt[1:]):
        teile = int(np.ceil((b - a) / scfg.max_segment_s))
        for j in range(1, teile):
            final.append(a + j * (b - a) / teile)
        final.append(b)
    segs = list(zip(final[:-1], final[1:]))
    return segs, {
        "methode": "automatic: timbre/harmony changes (Foote novelty at beat level) "
                   "combined with loudness jumps",
        "min_segment_s": scfg.min_segment_s, "max_segment_s": scfg.max_segment_s,
        "_novelty": nov, "_novelty_zeit": zeit, "_X": X}


# --------------------------------------------------------------------------- #
# 4. MEASUREMENTS PER SEGMENT
# --------------------------------------------------------------------------- #
def _frames(m: _Messungen, t0: float, t1: float) -> slice:
    a = int(librosa.time_to_frames(t0, sr=m.sr, hop_length=m.hop))
    b = int(librosa.time_to_frames(t1, sr=m.sr, hop_length=m.hop))
    return slice(max(0, a), max(a + 1, min(m.T, b)))


def _messe_dynamik(m: _Messungen, sl: slice, t0: float, t1: float) -> dict:
    rms = m.rms[sl]
    rms_db = _db(np.mean(rms ** 2))
    y = m.y[int(t0 * m.sr):max(int(t0 * m.sr) + 1, int(t1 * m.sr))]
    peak = 20 * np.log10(max(np.max(np.abs(y)), 1e-6))
    aktiv = m.rms_db[sl][m.rms_db[sl] > -70]
    umfang = float(np.percentile(aktiv, 95) - np.percentile(aktiv, 10)) if aktiv.size > 4 else 0.0
    # Loudness trend: linear regression over time
    t = m.times[sl]
    if len(t) > 4:
        steigung = np.polyfit(t - t[0], m.rms_db[sl], 1)[0]
        aenderung = float(steigung * (t[-1] - t[0]))
    else:
        aenderung = 0.0
    return {"rms_dbfs": rms_db, "peak_dbfs": peak, "crest_db": peak - rms_db,
            "umfang_db": umfang, "aenderung_db": aenderung,
            "a_pegel_db": float(_db(np.mean(10 ** (m.a_level_db[sl] / 10))))}


def _messe_frequenz(m: _Messungen, sl: slice) -> dict:
    band = m.band[:, sl].mean(axis=1)
    band_a = m.band_a[:, sl].mean(axis=1)
    gewicht = m.rms[sl] ** 2 + EPS
    tief_a = band_a[0] + band_a[1]
    hoch_a = band_a[4] + band_a[5] + band_a[6]
    return {
        "anteile": band / (band.sum() + EPS),
        "anteile_a": band_a / (band_a.sum() + EPS),
        "centroid_hz": float(np.average(m.centroid[sl], weights=gewicht)),
        "rolloff_hz": float(np.average(m.rolloff[sl], weights=gewicht)),
        "flatness": float(np.median(m.flatness[sl])),
        "kontrast_db": float(np.mean(m.contrast[sl])),
        "bass_hoehen_db": float(_db(tief_a) - _db(hoch_a)),
    }


def _messe_rhythmus(m: _Messungen, sl: slice, t0: float, t1: float) -> dict:
    dauer = max(t1 - t0, 1e-3)
    env = m.onset_env[sl]
    ons = m.onsets[(m.onsets >= sl.start) & (m.onsets < sl.stop)]
    dichte = len(ons) / dauer

    # Pulse clarity: autocorrelation of the onset curve in the 40–200 BPM range
    e = env - env.mean()
    klarheit = 0.0
    if len(e) > 32 and np.dot(e, e) > EPS:
        ac = np.correlate(e, e, mode="full")[len(e) - 1:]
        ac /= ac[0]
        lo = int(60 / 200 * m.sr / m.hop)
        hi = min(len(ac) - 1, int(60 / 40 * m.sr / m.hop))
        if hi > lo:
            klarheit = float(np.max(ac[lo:hi]))

    # Syncopation: onset strength between the beats vs. on the beats
    beats = m.beats[(m.beats >= sl.start) & (m.beats < sl.stop)]
    synk, regel, lokal = None, None, None
    if len(beats) >= 4:
        def stark(f):
            f = int(f)
            return float(m.onset_env[max(0, f - 1):f + 2].max())
        auf = [stark(b) for b in beats]
        zw = [stark((a + b) // 2) for a, b in zip(beats[:-1], beats[1:])]
        synk = float(np.mean(zw) / (np.mean(auf) + EPS))
        ibi = np.diff(beats)
        regel = float(np.std(ibi) / (np.mean(ibi) + EPS))
        lokal = 60.0 / (np.median(ibi) * m.hop / m.sr)

    perc = float(m.e_perc[sl].sum() / (m.e_perc[sl].sum() + m.e_harm[sl].sum() + EPS))
    return {"onsets_pro_s": dichte, "pulsklarheit": klarheit,
            "synkopierung": synk, "beat_schwankung": regel,
            "lokales_tempo": lokal, "perkussiv_anteil": perc,
            "anzahl_beats": int(len(beats))}


def schaetze_tonart(chroma_mittel: np.ndarray) -> dict:
    """Krumhansl-Schmuckler: correlation with 24 key profiles."""
    c = chroma_mittel
    if np.std(c) < EPS:
        return {"name": "undetermined", "korrelation": 0.0}
    ergebnisse = []
    for root in range(12):
        for modus, profil in (("major", KK_DUR), ("minor", KK_MOLL)):
            r = float(np.corrcoef(c, np.roll(profil, root))[0, 1])
            ergebnisse.append((r, root, modus))
    # "major" < "minor" sorts like the former "Dur" < "Moll", so ties resolve as before
    ergebnisse.sort(reverse=True)
    r, root, modus = ergebnisse[0]
    alt = [f"{TOENE_INT[x[1]]} {x[2]} ({x[0]:.2f})" for x in ergebnisse[1:4]]
    if modus == "major":
        parallel = f"{TOENE_INT[(root + 9) % 12]} minor"
    else:
        parallel = f"{TOENE_INT[(root + 3) % 12]} major"
    return {
        "name": f"{TOENE_INT[root]} {modus}",
        "international": f"{TOENE_INT[root]} {modus}",
        "grundton": TOENE_INT[root], "modus": modus, "root_index": root,
        "korrelation": r, "sicherheit": beschreibe_tonart_sicherheit(r),
        "alternativen": alt, "paralleltonart": parallel,
        "abstand_zur_zweiten": r - ergebnisse[1][0],
    }


def _messe_harmonie(m: _Messungen, sl: slice, scfg: SemanticConfig) -> dict:
    chroma = m.chroma[:, sl]
    mittel = chroma.mean(axis=1)
    p = mittel / (mittel.sum() + EPS)
    entropie = float(-(p * np.log2(p + EPS)).sum() / np.log2(12))

    akk = [a for a in m.akkorde if a["start"] >= sl.start and a["start"] < sl.stop]
    folge, zeiten = [], []
    for a in akk:
        if not folge or folge[-1] != a["akkord"]:
            folge.append(a["akkord"])
            zeiten.append(float(m.frame_zu_zeit(a["start"])))
    erkannt = [a for a in akk if a["akkord"] != "N"]
    wechsel = sum(1 for x, y in zip(akk[:-1], akk[1:]) if x["akkord"] != y["akkord"])
    takte = max(len(akk) / 4.0, 1e-3)
    spannung = float(np.mean([a["spannung"] for a in erkannt])) if erkannt else None
    haeufig = {}
    for a in erkannt:
        haeufig[a["akkord"]] = haeufig.get(a["akkord"], 0) + 1
    top = sorted(haeufig.items(), key=lambda kv: -kv[1])[:5]

    # How much does the chroma move from beat to beat? (0 = identical)
    sync = [m.chroma[:, a["start"]:a["ende"]].mean(axis=1) for a in akk]
    fluss = 0.0
    if len(sync) > 1:
        V = np.array(sync)
        V /= np.linalg.norm(V, axis=1, keepdims=True) + EPS
        fluss = float(np.mean(1 - np.sum(V[1:] * V[:-1], axis=1)))

    return {"chroma_mittel": mittel, "entropie": entropie,
            "tonart": schaetze_tonart(mittel),
            "folge": folge[:scfg.max_akkorde_pro_segment],
            "folge_zeiten": zeiten[:scfg.max_akkorde_pro_segment],
            "wechsel_pro_takt": wechsel / takte,
            "anteil_ohne_akkord": 1 - len(erkannt) / max(len(akk), 1),
            "spannung": spannung, "haeufigste": top, "chroma_fluss": fluss,
            "anzahl_akkorde": len(set(a["akkord"] for a in erkannt))}


# --------------------------------------------------------------------------- #
# 5. STRUCTURE: similarity, labels (A B A' …), presumed role
# --------------------------------------------------------------------------- #
def _segment_aehnlichkeit(m: _Messungen, segs, info) -> np.ndarray:
    """Similarity 0..1 between segments from timbre, harmony, energy."""
    vek = []
    for t0, t1 in segs:
        sl = _frames(m, t0, t1)
        mf = m.mfcc[1:14, sl].mean(axis=1)
        mf_sd = m.mfcc[1:14, sl].std(axis=1)
        ch = m.chroma[:, sl].mean(axis=1)
        ch = ch / (ch.sum() + EPS)
        e = _db(np.mean(m.rms[sl] ** 2))
        vek.append(np.concatenate([mf, 0.5 * mf_sd, 60 * ch, [e]]))
    V = np.array(vek)
    V = (V - V.mean(axis=0)) / (V.std(axis=0) + 1e-6)
    n = len(segs)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            D[i, j] = np.sqrt(np.mean((V[i] - V[j]) ** 2))
    return np.exp(-D ** 2 / 2.0)  # distance → similarity


def strukturiere(segs, mess, A: np.ndarray) -> list[dict]:
    """Assigns letters to recurring parts and guesses their function."""
    n = len(segs)
    labels, basis = [None] * n, [None] * n
    naechster = 0
    for i in range(n):
        kand = [(A[i, j], j) for j in range(i) if A[i, j] >= 0.55]
        if kand:
            s, j = max(kand)
            root = basis[j] if basis[j] is not None else j
            basis[i] = root
            labels[i] = labels[root].rstrip("'") + ("" if s >= 0.75 else "'")
        else:
            labels[i] = chr(ord("A") + naechster % 26)
            naechster += 1

    energie = np.array([d["dyn"]["rms_dbfs"] for d in mess])
    med = np.median(energie)
    stamm = [l.rstrip("'") for l in labels]
    zaehl = {l: stamm.count(l) for l in set(stamm)}
    wiederholt = [l for l, c in zaehl.items() if c >= 2]
    lautester_wdh = max(wiederholt, key=lambda l: np.mean(
        [energie[i] for i in range(n) if stamm[i] == l])) if wiederholt else None

    rollen = []
    for i in range(n):
        dur = segs[i][1] - segs[i][0]
        e = energie[i]
        aend = mess[i]["dyn"]["aenderung_db"]
        # vocals.py looks for "Refrain" (English: chorus) in these role texts; keep that word.
        if i == 0 and (e < med - 2 or dur < 20) and n > 2:
            r = "Intro"
        elif i == n - 1 and n > 2 and (e < med - 2 or aend < -4):
            r = "Outro"
        elif stamm[i] == lautester_wdh and e >= med - 1:
            r = "Refrain/Hook candidate (recurring, high-energy)"
        elif i + 1 < n and stamm[i + 1] == lautester_wdh and aend > 2 and stamm[i] != lautester_wdh:
            r = "Pre-Chorus/Build-up (rises before the Refrain)"
        elif zaehl[stamm[i]] >= 2:
            r = "Verse candidate (recurring)"
        elif e < med - 4 and 0 < i < n - 1:
            r = "Breakdown/Bridge (calmer contrasting part)"
        elif 0 < i < n - 1:
            r = "Bridge/Interlude (appears once)"
        else:
            r = "standalone part"
        aehnl = None
        if n > 1:
            j = int(np.argmax([A[i, k] if k != i else -1 for k in range(n)]))
            aehnl = {"segment": j + 1, "aehnlichkeit": _r(A[i, j])}
        rollen.append({"label": labels[i], "rolle_vermutet": r,
                       "aehnlichstes_segment": aehnl,
                       "wiederholung_von_segment": (basis[i] + 1) if basis[i] is not None else None})
    return rollen


# --------------------------------------------------------------------------- #
# 6. BUILDING THE SEGMENT OBJECTS
# --------------------------------------------------------------------------- #
def _bauen_dynamik(d: dict, song_db: float) -> dict:
    stufe = beschreibe_lautstaerke(d["rms_dbfs"])
    rel = d["rms_dbfs"] - song_db
    return {
        "stufe": stufe["stufe"], "bezeichnung": stufe["name"],
        "beschreibung": stufe["bild"],
        "relativ_zum_song": beschreibe_relative_lautstaerke(rel),
        "verlauf_im_segment": beschreibe_verlauf(d["aenderung_db"]),
        "kompression": beschreibe_kompression(d["crest_db"]),
        "messwerte": {"rms_dbfs": _r(d["rms_dbfs"], 1), "peak_dbfs": _r(d["peak_dbfs"], 1),
                      "crest_faktor_db": _r(d["crest_db"], 1),
                      "differenz_zum_songmittel_db": _r(rel, 1),
                      "pegel_aenderung_im_segment_db": _r(d["aenderung_db"], 1),
                      "schwankungsbreite_db": _r(d["umfang_db"], 1)},
    }


def _bauen_frequenz(f: dict, song_f: dict) -> dict:
    anteile = {BAENDER[i][0]: {"band": f"{BAENDER[i][1]} ({BAENDER[i][2]}–{BAENDER[i][3]} Hz)",
                               "physikalisch_prozent": _r(100 * f["anteile"][i], 1),
                               "wahrgenommen_prozent": _r(100 * f["anteile_a"][i], 1)}
               for i in range(len(BAENDER))}
    schwer = int(np.argmax(f["anteile_a"]))
    auff = []
    a, aa = f["anteile"], f["anteile_a"]
    if a[0] > 0.12:
        auff.append("deep sub-bass (e.g. 808 or synth bass) – physically felt in a club")
    if aa[2] > 0.20:
        auff.append("lots of energy in the low mids – dense, slightly muddy")
    if aa[4] > 0.30:
        auff.append("pronounced upper mids – biting, aggressive, cuts through")
    if aa[6] > 0.15:
        auff.append("lots of brilliance – shiny, airy, hissing hi-hats or cymbals")
    if f["rolloff_hz"] < 2500:
        auff.append("highs largely missing – muffled, filtered or lo-fi")
    # Comparison with the song. build_report filters on "song average" and "rest of the song".
    dz = f["centroid_hz"] - song_f["centroid_hz"]
    if dz > 400:
        auff.append(f"much brighter than the song average (+{dz:.0f} Hz)")
    elif dz < -400:
        auff.append(f"much darker than the song average ({dz:.0f} Hz)")
    db_diff = f["bass_hoehen_db"] - song_f["bass_hoehen_db"]
    if db_diff > 4:
        auff.append("more bass-heavy than the rest of the song")
    elif db_diff < -4:
        auff.append("less bass than the rest of the song (e.g. filter, breakdown)")

    hell = beschreibe_helligkeit(f["centroid_hz"])
    bh = beschreibe_bass_hoehen(f["bass_hoehen_db"])
    return {
        "zusammenfassung": f"{hell}; {bh}.",
        "helligkeit": hell,
        "bass_vs_hoehen": bh,
        "wahrnehmungsschwerpunkt": f"{BAENDER[schwer][1]} – {BAENDER[schwer][4]}",
        "klangtextur": beschreibe_textur(f["flatness"]),
        "durchhoerbarkeit": beschreibe_durchhoerbarkeit(f["kontrast_db"]),
        "auffaelligkeiten": auff,
        "frequenzbaender": anteile,
        "messwerte": {"spektraler_schwerpunkt_hz": _r(f["centroid_hz"], 0),
                      "rolloff_85_hz": _r(f["rolloff_hz"], 0),
                      "bass_zu_hoehen_wahrgenommen_db": _r(f["bass_hoehen_db"], 1),
                      "spektrale_flachheit": _r(f["flatness"], 4),
                      "spektraler_kontrast_db": _r(f["kontrast_db"], 1)},
    }


def _tanzbarkeit(r: dict, tempo: float) -> float:
    tempo_fit = np.exp(-((tempo - 120) / 35) ** 2)
    if r["synkopierung"] is None:
        return 0.2 * tempo_fit
    return _clip01(0.35 * _norm(r["pulsklarheit"], 0.15, 0.7) + 0.25 * tempo_fit
                   + 0.2 * _norm(r["perkussiv_anteil"], 0.15, 0.6)
                   + 0.2 * _norm(r["onsets_pro_s"], 1, 4))


def _bauen_rhythmus(r: dict, tempo_global: float) -> dict:
    tempo_hinweis = None
    if r["lokales_tempo"]:
        q = r["lokales_tempo"] / tempo_global
        if 0.45 < q < 0.55:
            tempo_hinweis = "half-time feel – feels half as fast"
        elif 1.8 < q < 2.2:
            tempo_hinweis = "double-time feel – feels twice as fast"
        elif abs(q - 1) > 0.06:
            tempo_hinweis = f"tempo differs ({r['lokales_tempo']:.0f} instead of {tempo_global:.0f} BPM)"
        else:
            tempo_hinweis = "matches the base tempo"
    elif r["anzahl_beats"] < 4:
        tempo_hinweis = "no recognizable beat (free, ambient or very short)"

    tanz = _tanzbarkeit(r, tempo_global)
    dichte = beschreibe_dichte(r["onsets_pro_s"])
    puls = beschreibe_puls(r["pulsklarheit"])
    synk = beschreibe_synkopierung(r["synkopierung"]) if r["synkopierung"] is not None else "cannot be determined"
    perc = beschreibe_perkussivitaet(r["perkussiv_anteil"])
    stabil = None
    if r["beat_schwankung"] is not None:
        stabil = _stufe(r["beat_schwankung"], [
            (0.03, "metronomically exact (programmed/click track)"),
            (0.08, "very stable, played live or slightly human"),
            (0.15, "slightly fluctuating, lively"),
            (np.inf, "free/rubato or tempo changes"),
        ])[0]
    return {
        "zusammenfassung": f"{dichte}; {puls}.",
        "dichte": dichte, "puls": puls, "synkopierung": synk,
        "perkussivitaet": perc, "tempo_stabilitaet": stabil,
        "lokales_tempo": tempo_hinweis,
        "tanzbarkeit": {"wert_0_1": _r(tanz), "beschreibung": beschreibe_tanzbarkeit(tanz)},
        "messwerte": {"einsaetze_pro_sekunde": _r(r["onsets_pro_s"], 2),
                      "pulsklarheit_0_1": _r(r["pulsklarheit"]),
                      "offbeat_zu_onbeat": _r(r["synkopierung"]),
                      "perkussiver_energieanteil": _r(r["perkussiv_anteil"]),
                      "beat_intervall_variation": _r(r["beat_schwankung"], 3),
                      "lokales_tempo_bpm": _r(r["lokales_tempo"], 1),
                      "beats_im_segment": r["anzahl_beats"]},
    }


def _bauen_harmonie(h: dict, tonart_global: dict) -> dict:
    t = h["tonart"]
    bew = beschreibe_harmonische_bewegung(h["wechsel_pro_takt"])
    klar = beschreibe_tonale_klarheit(h["entropie"])
    spann = beschreibe_spannung(h["spannung"]) if h["spannung"] is not None else "cannot be determined"
    if h["anteil_ohne_akkord"] > 0.6:
        bew = ("hardly any clear chords – spoken vocals, percussion or noise "
               "shape the section; " + bew)
    modulation = None
    if t.get("name") not in (None, "undetermined") and t["korrelation"] >= 0.55 \
            and t["name"] != tonart_global.get("name") and tonart_global.get("korrelation", 0) >= 0.45:
        if t["name"] == tonart_global.get("paralleltonart"):
            modulation = f"shift to the relative key {t['name']} – change of colour with the same tone material"
        else:
            modulation = f"locally in {t['name']} instead of {tonart_global['name']} – modulation or brief detour"
    if t.get("modus") == "major":
        farbe = "Major colouring: tends to be bright, open, confident"
    elif t.get("modus") == "minor":
        farbe = "Minor colouring: tends to be dark, serious, melancholic or tense"
    else:
        farbe = "Mode unclear"
    folge = [{"zeit": _mmss(z), "akkord": a} for a, z in zip(h["folge"], h["folge_zeiten"])]
    return {
        "zusammenfassung": f"{bew.split(' – ')[0]}; {farbe.split(':')[0]}.",
        "stabilitaet": bew,
        "tonalitaet": klar,
        "lokale_tonart": {"name": t.get("name"), "international": t.get("international"),
                          "sicherheit": t.get("sicherheit"), "korrelation": _r(t.get("korrelation"))},
        "tongeschlecht_wirkung": farbe,
        "modulation": modulation,
        "spannung": spann,
        "akkordfolge_geschaetzt": folge,
        "haeufigste_akkorde": [a for a, _ in h["haeufigste"]],
        "staerkste_tonklassen": [TOENE_INT[i] for i in np.argsort(-h["chroma_mittel"])[:4]],
        "messwerte": {"akkordwechsel_pro_takt": _r(h["wechsel_pro_takt"]),
                      "anteil_ohne_klaren_akkord": _r(h["anteil_ohne_akkord"]),
                      "tonklassen_entropie_0_1": _r(h["entropie"], 3),
                      "chroma_bewegung_0_1": _r(h["chroma_fluss"], 3),
                      "mittlere_akkordspannung_0_1": _r(h["spannung"]),
                      "verschiedene_akkorde": h["anzahl_akkorde"]},
    }


def _emotion_werte(dyn: dict, f: dict, r: dict, h: dict, tempo: float) -> tuple[float, float]:
    erregung = np.mean([
        _norm(tempo, 60, 170),
        _norm(dyn["rms_dbfs"], -30, -8),
        _norm(r["onsets_pro_s"], 0.5, 6),
        _norm(f["centroid_hz"], 1000, 3800),
        _norm(r["perkussiv_anteil"], 0.1, 0.6),
    ])
    t = h["tonart"]
    modus = 0.0
    if t.get("modus"):
        sicher = _norm(t["korrelation"], 0.3, 0.8)
        modus = (1 if t["modus"] == "major" else -1) * sicher
    spannung = h["spannung"] if h["spannung"] is not None else 0.3
    valenz = 0.5 + 0.22 * modus + 0.12 * (_norm(tempo, 70, 150) - 0.5) \
        + 0.10 * (_norm(f["centroid_hz"], 1000, 3800) - 0.5) - 0.25 * (spannung - 0.25) \
        - 0.08 * (_norm(f["bass_hoehen_db"], -15, 5) - 0.5)
    return _clip01(valenz), _clip01(erregung)


def _vergleich(vor: dict, jetzt: dict) -> str:
    teile = []
    de = jetzt["dyn"]["rms_dbfs"] - vor["dyn"]["rms_dbfs"]
    if de > 6:
        teile.append(f"suddenly louder (+{de:.1f} dB) – feels like an outburst/drop")
    elif de > 2.5:
        teile.append(f"louder (+{de:.1f} dB)")
    elif de < -6:
        teile.append(f"much quieter ({de:.1f} dB) – pull-back or break")
    elif de < -2.5:
        teile.append(f"quieter ({de:.1f} dB)")
    dc = jetzt["freq"]["centroid_hz"] - vor["freq"]["centroid_hz"]
    if dc > 350:
        teile.append("brighter/more brilliant")
    elif dc < -350:
        teile.append("darker/more muffled")
    db = jetzt["freq"]["bass_hoehen_db"] - vor["freq"]["bass_hoehen_db"]
    if db > 4:
        teile.append("more bass weight")
    elif db < -4:
        teile.append("less bass (filtered/thinned out)")
    dd = jetzt["rhy"]["onsets_pro_s"] - vor["rhy"]["onsets_pro_s"]
    if dd > 1.0:
        teile.append("rhythmically denser")
    elif dd < -1.0:
        teile.append("rhythmically calmer")
    dp = jetzt["rhy"]["perkussiv_anteil"] - vor["rhy"]["perkussiv_anteil"]
    if dp > 0.12:
        teile.append("drums come further forward")
    elif dp < -0.12:
        teile.append("drums step back")
    dw = jetzt["har"]["wechsel_pro_takt"] - vor["har"]["wechsel_pro_takt"]
    if dw > 0.4:
        teile.append("harmonically busier")
    elif dw < -0.4:
        teile.append("harmonically calmer")
    tv, tj = vor["har"]["tonart"].get("name"), jetzt["har"]["tonart"].get("name")
    if tv != tj and jetzt["har"]["tonart"].get("korrelation", 0) > 0.55 \
            and vor["har"]["tonart"].get("korrelation", 0) > 0.55:
        teile.append(f"key change {tv} → {tj}")
    if not teile:
        return "Hardly any change – continues what came before."
    # Only the first letter: str.capitalize() would turn "C major" into "c major" and "dB" into "db".
    text = ", ".join(teile)
    return text[0].upper() + text[1:] + "."


def _segment_text(seg: dict) -> str:
    z, s = seg["zeitspanne"], seg["struktur"]
    d, f = seg["dynamisches_level"], seg["frequenz_charakter"]
    r, h, e = seg["rhythmische_aktivitaet"], seg["harmonische_wirkung"], seg["emotionale_wirkung"]
    akk = " – ".join(a["akkord"] for a in h["akkordfolge_geschaetzt"][:8] if a["akkord"] != "N")
    t = (f"{z['text']} (part {s['label']}, presumably {s['rolle_vermutet'].split(' (')[0]}): "
         f"{d['bezeichnung']} ({d['stufe']}) – {d['beschreibung']}, {d['relativ_zum_song']}; "
         f"{d['verlauf_im_segment']}. Sound: {f['helligkeit']}, {f['bass_vs_hoehen'].split(' – ')[0]}. "
         f"Rhythm: {r['dichte']}, {r['puls']}, {r['perkussivitaet'].split(' – ')[0]}. "
         f"Harmony: {h['stabilitaet'].split(' – ')[0]}")
    if h["lokale_tonart"]["name"] and h["lokale_tonart"]["sicherheit"] != beschreibe_tonart_sicherheit(0):
        t += f", around {h['lokale_tonart']['name']}"
    if akk:
        t += f" (estimated: {akk})"
    t += f". Effect: {e['stimmung']} – {e['assoziationen']}."
    if seg.get("gesang_details", {}).get("vorhanden"):
        t += f" Vocals: {seg['gesangs_charakter']}"
    syn = seg.get("text_musik_synergie")
    if syn and syn.get("beschreibung"):
        t += f" Lyrics/music: {syn['beschreibung']}"
    return t


# --------------------------------------------------------------------------- #
# 7. EVENTS AND CURVES
# --------------------------------------------------------------------------- #
def _kurzzeit_lautheit(m: _Messungen, fenster_s: float) -> tuple[np.ndarray, np.ndarray]:
    n = max(1, int(round(fenster_s * m.sr / m.hop)))
    k = m.T // n
    if k == 0:
        return np.array([0.0]), np.array([_db(np.mean(m.rms ** 2))])
    e = (m.rms[:k * n] ** 2).reshape(k, n).mean(axis=1)
    t = (np.arange(k) + 0.5) * n * m.hop / m.sr
    return t, _db(e)


def finde_ereignisse(m: _Messungen) -> list[dict]:
    # The "typ" values stay German: musik.py filters on them (schema 2 will rename them).
    ev = []
    # Jumps in the 1 s loudness (drops, breaks)
    t, l = _kurzzeit_lautheit(m, 1.0)
    if len(l) > 4:
        vor = np.convolve(l, np.ones(2) / 2, mode="same")
        sprung = np.zeros_like(l)
        for i in range(2, len(l) - 2):
            sprung[i] = l[i:i + 2].mean() - l[i - 2:i].mean()
        idx = np.argsort(-np.abs(sprung))
        genommen = []
        for i in idx[:30]:
            if abs(sprung[i]) < 6 or any(abs(i - g) < 4 for g in genommen):
                continue
            genommen.append(i)
            zeit = t[i] - 0.5
            if sprung[i] > 0:
                ev.append({"zeit": _mmss(zeit), "zeit_s": _r(zeit, 1), "typ": "Einsatz/Drop",
                           "beschreibung": f"sudden rise in energy of {sprung[i]:.1f} dB – entry, drop or start of a chorus"})
            else:
                ev.append({"zeit": _mmss(zeit), "zeit_s": _r(zeit, 1), "typ": "Break/Rückzug",
                           "beschreibung": f"abrupt fall in energy of {abs(sprung[i]):.1f} dB – break, pause or end of a part"})
            if len(genommen) >= 8:
                break
        _ = vor
    # Pauses/silence (≥ 0.4 s below -50 dBFS)
    still = m.rms_db < -50
    i, mind = 0, int(0.4 * m.sr / m.hop)
    while i < m.T:
        if still[i]:
            j = i
            while j < m.T and still[j]:
                j += 1
            if j - i >= mind and i > 0 and j < m.T:
                ev.append({"zeit": _mmss(m.times[i]), "zeit_s": _r(m.times[i], 1), "typ": "Stille",
                           "beschreibung": f"pause/silence of {(j - i) * m.hop / m.sr:.1f} s – deliberate moment of suspense"})
            i = j
        else:
            i += 1
    # Strongest accents
    if len(m.onsets):
        st = m.onset_env[m.onsets]
        gewaehlt = []
        for f in m.onsets[np.argsort(-st)]:
            if all(abs(m.times[f] - m.times[g]) > 10 for g in gewaehlt):
                gewaehlt.append(f)
            if len(gewaehlt) >= 3:
                break
        for f in gewaehlt:
            ev.append({"zeit": _mmss(m.times[f]), "zeit_s": _r(m.times[f], 2), "typ": "Akzent",
                       "beschreibung": "one of the three strongest single hits of the song"})
    ev.sort(key=lambda e: e["zeit_s"])
    return ev


def berechne_kurven(m: _Messungen, schritt: float) -> dict:
    n = max(1, int(round(schritt * m.sr / m.hop)))
    k = max(1, m.T // n)
    def blk(x, f=np.mean):
        return [f(x[i * n:(i + 1) * n]) for i in range(k)]
    laut = [_r(_db(np.mean(m.rms[i * n:(i + 1) * n] ** 2)), 1) for i in range(k)]
    hell = [_r(v, 0) for v in blk(m.centroid, np.median)]
    tief = m.band_a[0] + m.band_a[1]
    bass = [_r(100 * np.sum(tief[i * n:(i + 1) * n]) / (np.sum(m.band_a[:, i * n:(i + 1) * n]) + EPS), 1)
            for i in range(k)]
    on = np.zeros(m.T)
    on[m.onsets] = 1
    dichte = [_r(v * (m.sr / m.hop), 1) for v in blk(on)]
    perc = [_r(np.sum(m.e_perc[i * n:(i + 1) * n]) /
               (np.sum(m.e_perc[i * n:(i + 1) * n]) + np.sum(m.e_harm[i * n:(i + 1) * n]) + EPS), 2)
            for i in range(k)]
    akk = []
    for i in range(k):
        mitte = (i + 0.5) * n
        a = next((x["akkord"] for x in m.akkorde if x["start"] <= mitte < x["ende"]), "N")
        akk.append(a)
    return {"aufloesung_s": schritt,
            "erklaerung": "Index i corresponds to the time i × aufloesung_s seconds.",
            "lautheit_dbfs": laut, "helligkeit_hz": hell,
            "bassanteil_wahrgenommen_prozent": bass,
            "einsaetze_pro_sekunde": dichte, "perkussiv_anteil": perc,
            "akkord_geschaetzt": akk}


# --------------------------------------------------------------------------- #
# 8. FULL REPORT
# --------------------------------------------------------------------------- #
GLOSSAR = {
    "dBFS": "Decibels relative to the digital maximum (0 dBFS). -10 is loud, -40 quiet. Digital level, not sound pressure in the room.",
    "RMS": "Root mean square – average energy, roughly matches perceived loudness.",
    "Crest factor": "Distance from peak level to average. Small = heavily compressed/flat, large = dynamic.",
    "A-weighting": "Filter following the human hearing curve: low and very high frequencies count less, 1–5 kHz fully.",
    "Spectral centroid": "Mean frequency of the sound – the most important measure of perceived brightness.",
    "Spectral flatness": "0 = pure tones, 1 = noise.",
    "Spectral contrast": "Distance between peaks and valleys in the spectrum – high = clearly separated sounds.",
    "Onset": "Moment at which a new sound starts (attack, syllable, drum hit).",
    "Pulse clarity": "How regularly the onsets repeat (0–1).",
    "Syncopation": "Accents between the beats instead of on them – creates groove.",
    "Chroma": "Energy of the 12 pitch classes regardless of octave.",
    "Pitch-class entropy": "0 = one tone dominates, 1 = all 12 tones equally strong (atonal/noise).",
    "Valence/arousal": "Russell's emotion model: valence = negative↔positive, arousal = calm↔agitated (0–1 each).",
    "Labels A/B/A'": "Same letter = similar section (repetition), prime = variant.",
    "N (chord)": "No clear chord recognizable.",
}

METHODIK = [
    "Audio is analysed as mono at a fixed sample rate, so stereo width and spatial effect are missing.",
    "Loudness is the digital level (dBFS) – how loud it sounds depends on the playback.",
    "Frequency perception uses A-weighting (equal-loudness curve at about 40 phon); at high listening levels bass is felt more strongly.",
    "Key by Krumhansl-Schmuckler, chords by template matching at beat level – estimates with typical confusions (relative key, fifth, major/minor).",
    "Tempo by beat tracking; half/double tempo is a known problem.",
    "Segment boundaries from timbre and harmony changes plus loudness jumps; roles (chorus, verse …) are guesses.",
    "No lyrics, no instrument or voice recognition, no genre classifier.",
    "Emotions are heuristics from music psychology rules of thumb, not measured feelings.",
]

HINWEISE_LLM = (
    "This file describes a piece of music the way a human listener would "
    "perceive it. Fields with words are interpretations by fixed rules; "
    "'messwerte' (measurements) contain the underlying numbers. 'zeitlicher_verlauf' "
    "tells the song chronologically; 'kurven' gives 1 value per second for "
    "finer questions. Everything marked 'geschaetzt' (estimated) or 'vermutet' "
    "(presumed) is uncertain. Answer questions about the music on this basis and "
    "point out uncertainties."
)


def build_report(feats: pa.PerceptualFeatures, cfg: pa.FeatureConfig,
                 scfg: Optional[SemanticConfig] = None,
                 progress: ProgressFn = lambda p, m: None,
                 lyrics: Optional["vo.Lyrics"] = None) -> dict:
    """Main function: features → complete LLM report (dict)."""
    scfg = scfg or SemanticConfig()
    progress(0.0, "Measuring sound, loudness, rhythm …")
    m = _Messungen(feats, cfg)

    progress(0.35, "Segmenting the song …")
    segs, seg_info = segmentieren(m, scfg)

    progress(0.42, "Analysing vocals (pitch, presence) …")
    gk = vo.gesangs_kurven(m)
    if lyrics is not None and lyrics.leer:
        lyrics = None
    if lyrics is not None:
        vo.verteile_ohne_zeiten(lyrics, gk.aktiv, m.times, m.dauer)
    hooks = vo.finde_hooks(lyrics) if lyrics else {}
    fr = m.sr / m.hop

    progress(0.5, "Evaluating segments …")
    mess = []
    for t0, t1 in segs:
        sl = _frames(m, t0, t1)
        mess.append({"dyn": _messe_dynamik(m, sl, t0, t1),
                     "freq": _messe_frequenz(m, sl),
                     "rhy": _messe_rhythmus(m, sl, t0, t1),
                     "har": _messe_harmonie(m, sl, scfg)})

    ganz = slice(0, m.T)
    g_dyn = _messe_dynamik(m, ganz, 0, m.dauer)
    g_freq = _messe_frequenz(m, ganz)
    g_rhy = _messe_rhythmus(m, ganz, 0, m.dauer)
    g_har = _messe_harmonie(m, ganz, SemanticConfig(max_akkorde_pro_segment=10_000))
    tonart = g_har["tonart"]

    progress(0.7, "Detecting structure and repetitions …")
    A = _segment_aehnlichkeit(m, segs, seg_info)
    rollen = strukturiere(segs, mess, A)

    progress(0.8, "Translating into language …")
    verlauf = []
    for i, ((t0, t1), d) in enumerate(zip(segs, mess)):
        val, err = _emotion_werte(d["dyn"], d["freq"], d["rhy"], d["har"], m.tempo)
        seg = {
            "index": i + 1,
            "zeitspanne": {"start": _mmss(t0), "ende": _mmss(t1),
                           "text": f"{_mmss(t0)}–{_mmss(t1)}",
                           "start_s": _r(t0, 2), "ende_s": _r(t1, 2), "dauer_s": _r(t1 - t0, 2)},
            "struktur": rollen[i],
            "dynamisches_level": _bauen_dynamik(d["dyn"], g_dyn["rms_dbfs"]),
            "frequenz_charakter": _bauen_frequenz(d["freq"], g_freq),
            "rhythmische_aktivitaet": _bauen_rhythmus(d["rhy"], m.tempo),
            "harmonische_wirkung": _bauen_harmonie(d["har"], tonart),
            "emotionale_wirkung": beschreibe_emotion(val, err),
            "veraenderung_zum_vorherigen": _vergleich(mess[i - 1], d) if i else "Start of the piece.",
        }
        # ---- Vocals, lyrics, synergy
        sl = _frames(m, t0, t1)
        zeilen = vo.zeilen_im_segment(lyrics, t0, t1)
        g = vo.messe_gesang(gk, sl, fr)
        ges = vo.beschreibe_gesang(g, gk.referenz["f0_median"], bool(zeilen))
        gesungen = sum(min(z.ende, t1) - max(z.start, t0) for z, _ in zeilen)
        text = vo.analysiere_text([z for z, _ in zeilen], gesungen, set(hooks)) if zeilen else None
        lyr, detail = vo.lyrics_feld(lyrics, zeilen, hooks, ges["vorhanden"])
        seg["gesungene_lyrics"] = lyr
        seg["lyrics_details"] = detail
        seg["gesangs_charakter"] = ges["gesangs_charakter"]
        seg["gesang_details"] = ges
        seg["text_analyse"] = _text_feld(text)
        seg["text_musik_synergie"] = vo.text_musik_synergie(
            val, err, ges, text, rollen[i]["rolle_vermutet"], m.tempo)
        seg["beschreibung"] = _segment_text(seg)
        verlauf.append(seg)

    # ---------- Overall values
    t_lra, l_lra = _kurzzeit_lautheit(m, 3.0)
    aktiv = l_lra[l_lra > -60]
    lra = float(np.percentile(aktiv, 95) - np.percentile(aktiv, 10)) if aktiv.size > 3 else 0.0
    gval, gerr = _emotion_werte(g_dyn, g_freq, g_rhy, g_har, m.tempo)
    seg_tempi = [d["rhy"]["lokales_tempo"] for d in mess if d["rhy"]["lokales_tempo"]]
    tempo_stab = "stable across the whole song"
    if seg_tempi and (max(seg_tempi) - min(seg_tempi)) > 0.08 * m.tempo:
        tempo_stab = f"changing ({min(seg_tempi):.0f}–{max(seg_tempi):.0f} BPM per section)"

    energie = np.array([d["dyn"]["rms_dbfs"] for d in mess])
    hoch, tief = int(np.argmax(energie)), int(np.argmin(energie))
    form = " ".join(r["label"] for r in rollen)
    bogen = _spannungsbogen(energie, segs)

    stufe = beschreibe_lautstaerke(g_dyn["rms_dbfs"])
    tempo = beschreibe_tempo(m.tempo)
    haeufig = [a for a, _ in g_har["haeufigste"]]

    metadaten = {
        "datei": Path(feats.meta.get("source", "")).name,
        "dauer": {"sekunden": _r(m.dauer, 1), "text": _mmss(m.dauer)},
        "analyse": {"datum": _dt.datetime.now().isoformat(timespec="seconds"),
                    "sample_rate_hz": m.sr, "a_gewichtung_im_mel": cfg.a_weighting,
                    "segmentierung": seg_info["methode"]},
        "tempo": {**tempo, "beats_gesamt": int(len(m.beats)), "stabilitaet": tempo_stab},
        "tonart": {k: (_r(v, 3) if isinstance(v, float) else v) for k, v in tonart.items()
                   if k not in ("root_index",)},
        "tongeschlecht_wirkung": ("Major: tends to be bright, open, confident" if tonart.get("modus") == "major"
                                  else "Minor: tends to be dark, serious, melancholic or tense"
                                  if tonart.get("modus") == "minor" else "undetermined"),
        "gesamtdynamik": {
            "stufe": stufe["stufe"], "bezeichnung": stufe["name"], "beschreibung": stufe["bild"],
            "kompression": beschreibe_kompression(g_dyn["crest_db"]),
            "laut_leise_kontraste": beschreibe_dynamikumfang(lra),
            "messwerte": {"rms_dbfs": _r(g_dyn["rms_dbfs"], 1), "peak_dbfs": _r(g_dyn["peak_dbfs"], 1),
                          "crest_faktor_db": _r(g_dyn["crest_db"], 1),
                          "dynamikumfang_db_p95_p10_3s": _r(lra, 1)},
        },
        "klangcharakter": _bauen_frequenz(g_freq, g_freq),
        "rhythmus": _bauen_rhythmus(g_rhy, m.tempo),
        "harmonik": {
            "bewegung": beschreibe_harmonische_bewegung(g_har["wechsel_pro_takt"]),
            "tonalitaet": beschreibe_tonale_klarheit(g_har["entropie"]),
            "spannung": beschreibe_spannung(g_har["spannung"]) if g_har["spannung"] is not None else "cannot be determined",
            "akkordvorrat_geschaetzt": haeufig,
            "anzahl_verschiedener_akkorde": g_har["anzahl_akkorde"],
            "anteil_ohne_klaren_akkord": _r(g_har["anteil_ohne_akkord"]),
        },
        "emotionale_gesamtwirkung": beschreibe_emotion(gval, gerr),
    }
    g_ges = vo.beschreibe_gesang(vo.messe_gesang(gk, ganz, fr), gk.referenz["f0_median"], False)
    g_ges["gesangsanteil_im_song"] = _r(float(gk.aktiv.mean()))
    metadaten["gesang"] = g_ges
    if lyrics is not None:
        alle = vo.analysiere_text(lyrics.zeilen, sum((z.ende or 0) - (z.start or 0) for z in lyrics.zeilen), set(hooks))
        top_hooks = sorted(hooks.items(), key=lambda kv: -kv[1])[:3]
        metadaten["lyrics"] = {
            "quelle": lyrics.quelle, "format": lyrics.format,
            "zeiten": "from file" if lyrics.format in ("lrc", "srt", "text_mit_zeiten")
                      else "spread automatically over the detected vocal passages (imprecise)",
            "zeilen": len(lyrics.zeilen), "woerter": alle["woerter"],
            "titel_laut_datei": lyrics.meta.get("ti"), "kuenstler_laut_datei": lyrics.meta.get("ar"),
            **_text_feld(alle),
            "wiederkehrende_zeilen": [{"text": next((z.text for z in lyrics.zeilen if vo._schluessel(z.text) == k), k),
                                       "anzahl": v} for k, v in top_hooks],
        }
    else:
        metadaten["lyrics"] = {"quelle": None, "hinweis": "No lyrics loaded – text fields stay empty."}
    metadaten["klangcharakter"]["auffaelligkeiten"] = [
        a for a in metadaten["klangcharakter"]["auffaelligkeiten"] if "song average" not in a and "rest of the song" not in a]

    struktur = {
        "formschema": form,
        "anzahl_segmente": len(segs),
        "teile": [{"segment": i + 1, "zeit": verlauf[i]["zeitspanne"]["text"], "label": r["label"],
                   "rolle_vermutet": r["rolle_vermutet"]} for i, r in enumerate(rollen)],
        "hoehepunkt": {"segment": hoch + 1, "zeit": verlauf[hoch]["zeitspanne"]["text"],
                       "rms_dbfs": _r(energie[hoch], 1)},
        "ruhigster_teil": {"segment": tief + 1, "zeit": verlauf[tief]["zeitspanne"]["text"],
                           "rms_dbfs": _r(energie[tief], 1)},
        "spannungsbogen": bogen,
        "energiekurve_segmente_0_1": [_r(_norm(e, energie.min(), energie.max() + 1e-6)) for e in energie],
        "aehnlichkeitsmatrix": [[_r(x) for x in zeile] for zeile in A],
    }

    progress(0.9, "Events and curves …")
    bericht = {
        "schema": {"name": "hoerbild-llm", "version": SCHEMA_VERSION, "sprache": "en"},
        "hinweise_fuer_llm": HINWEISE_LLM,
        "metadaten": metadaten,
        "struktur": struktur,
        "zeitlicher_verlauf": verlauf,
        "ereignisse": finde_ereignisse(m),
        "kurven": berechne_kurven(m, scfg.kurven_aufloesung_s),
        "glossar": GLOSSAR,
        "methodik": METHODIK,
        "konfiguration": {"features": {k: v for k, v in asdict(cfg).items()},
                          "semantik": asdict(scfg)},
    }
    bericht["zusammenfassung_fuer_llm"] = _zusammenfassung(bericht)
    # Move the summary to the front (reads better)
    reihenfolge = ["schema", "hinweise_fuer_llm", "zusammenfassung_fuer_llm", "metadaten",
                   "struktur", "zeitlicher_verlauf", "ereignisse", "kurven", "glossar",
                   "methodik", "konfiguration"]
    progress(1.0, "Report done")
    return {k: bericht[k] for k in reihenfolge}


def _text_feld(t: Optional[dict]) -> Optional[dict]:
    if not t:
        return None
    return {"themen": t["themen"], "wirkung": vo.beschreibe_text_wirkung(t),
            "perspektive": t["perspektive"], "vortragsdichte": t["vortragsdichte"],
            "enthaelt_hook": bool(t["hook_zeilen"]),
            "messwerte": {"woerter": t["woerter"], "silben": t["silben"],
                          "silben_pro_s": _r(t["silben_pro_s"], 2), "ausrufe": t["ausrufe"],
                          "fragen": t["fragen"], "text_valenz_0_1": _r(t["valenz"]),
                          "text_erregung_0_1": _r(t["erregung"]),
                          "wortfeld_treffer": {k: v for k, v in t["treffer"].items() if v}}}


def _spannungsbogen(energie: np.ndarray, segs) -> str:
    n = len(energie)
    if n < 3:
        return "too short for an energy arc"
    hoch = int(np.argmax(energie))
    lage = hoch / (n - 1)
    spann = energie.max() - energie.min()
    if spann < 3:
        return ("constant energy level without a clear climax – "
                "more a loop, groove or state than a narrative")
    teile = []
    if lage < 0.25:
        teile.append("early climax – the song starts strong, then eases off or holds the level")
    elif lage > 0.75:
        teile.append("late climax – a long build towards the finale")
    else:
        teile.append("climax in the middle – classic arc of build-up, climax, wind-down")
    wechsel = np.sum(np.abs(np.diff(energie)) > 3)
    if wechsel >= max(3, n // 2):
        teile.append("frequent switching between calm and high-energy parts (verse/chorus contrast)")
    if energie[-1] < energie.max() - 6:
        teile.append("winds down clearly at the end")
    elif energie[-1] >= energie.max() - 1.5:
        teile.append("ends on a high energy level")
    return "; ".join(teile) + f" (energy range {spann:.1f} dB)."


def _zusammenfassung(b: dict) -> str:
    md, st = b["metadaten"], b["struktur"]
    t, k, dyn = md["tempo"], md["tonart"], md["gesamtdynamik"]
    em, kl, rh, ha = md["emotionale_gesamtwirkung"], md["klangcharakter"], md["rhythmus"], md["harmonik"]
    s = [f"The piece \"{md['datei']}\" lasts {md['dauer']['text']} minutes."]
    s.append(f"At about {t['bpm']:.0f} BPM it is {t['stufe']} ({t['italienisch']}) – {t['gefuehl']}.")
    if t.get("alternative_wahrnehmung"):
        s.append(t["alternative_wahrnehmung"])
    if k.get("name") and k["name"] != "undetermined":
        s.append(f"Key: {k['name']} (certainty: {k['sicherheit']}); "
                 f"{md['tongeschlecht_wirkung'].split(': ')[-1]}.")
    s.append(f"Overall {dyn['bezeichnung']} ({dyn['stufe']}): {dyn['beschreibung']}; {dyn['kompression']}. "
             f"Loud-quiet: {dyn['laut_leise_kontraste']}.")
    s.append(f"Sound: {kl['helligkeit']}; {kl['bass_vs_hoehen']}. Texture: {kl['klangtextur']}.")
    s.append(f"Rhythm: {rh['dichte']}, {rh['puls']}; {rh['synkopierung']}; {rh['perkussivitaet']}. "
             f"Danceability: {rh['tanzbarkeit']['beschreibung']}.")
    s.append(f"Harmony: {ha['bewegung']}; {ha['tonalitaet']}.")
    if ha["akkordvorrat_geschaetzt"]:
        s.append(f"Most frequent (estimated) chords: {', '.join(ha['akkordvorrat_geschaetzt'])}.")
    s.append(f"Form: {st['formschema']} ({st['anzahl_segmente']} sections). {st['spannungsbogen']} "
             f"Climax at {st['hoehepunkt']['zeit']}, calmest part at {st['ruhigster_teil']['zeit']}.")
    ges = md.get("gesang", {})
    if ges.get("vorhanden"):
        s.append(f"Vocals (share ≈ {100 * (ges.get('gesangsanteil_im_song') or 0):.0f} %): {ges['gesangs_charakter']}")
    ly = md.get("lyrics", {})
    if ly.get("quelle"):
        s.append(f"Lyrics ({ly['format']}, {ly['zeilen']} lines): themes {', '.join(ly.get('themen') or ['unclear'])}; "
                 f"effect {ly.get('wirkung')}; {ly.get('perspektive')}.")
    s.append(f"Overall emotional effect (estimated): {em['stimmung']} – {em['assoziationen']}.")
    drops = [e for e in b["ereignisse"] if e["typ"] == "Einsatz/Drop"]
    if drops:
        s.append("Striking entries at " + ", ".join(e["zeit"] for e in drops) + ".")
    return " ".join(s)


# --------------------------------------------------------------------------- #
# 9. EXPORT
# --------------------------------------------------------------------------- #
def to_json(bericht: dict, kompakt: bool = False) -> str:
    """kompakt=True leaves out the curves and the similarity matrix (saves tokens)."""
    b = bericht
    if kompakt:
        b = json.loads(json.dumps(bericht))
        b.pop("kurven", None)
        b.pop("konfiguration", None)
        b["struktur"].pop("aehnlichkeitsmatrix", None)
        for s in b["zeitlicher_verlauf"]:
            s["frequenz_charakter"].pop("frequenzbaender", None)
    return json.dumps(b, ensure_ascii=False, indent=2)


def to_markdown(b: dict) -> str:
    """Readable prose for pasting straight into a chat."""
    md = b["metadaten"]
    zeilen = [f"# Hörbild: {md['datei']}", "", "## Summary", b["zusammenfassung_fuer_llm"], "",
              "## Key facts",
              f"- Duration: {md['dauer']['text']}",
              f"- Tempo: {md['tempo']['bpm']} BPM – {md['tempo']['stufe']}, {md['tempo']['gefuehl']}",
              f"- Key: {md['tonart'].get('name')} ({md['tonart'].get('sicherheit', '')})",
              f"- Dynamics: {md['gesamtdynamik']['bezeichnung']} – {md['gesamtdynamik']['kompression']}",
              f"- Sound: {md['klangcharakter']['zusammenfassung']}",
              f"- Mood: {md['emotionale_gesamtwirkung']['stimmung']} – {md['emotionale_gesamtwirkung']['assoziationen']}",
              f"- Form: {b['struktur']['formschema']}", "",
              "## Timeline"]
    for s in b["zeitlicher_verlauf"]:
        zeilen.append(f"### {s['zeitspanne']['text']} · part {s['struktur']['label']} · "
                      f"{s['struktur']['rolle_vermutet']}")
        zeilen.append(s["beschreibung"])
        zeilen.append(f"*Lyrics:* {s['gesungene_lyrics']}")
        zeilen.append(f"*Lyrics/music:* {s['text_musik_synergie']['beschreibung']}")
        zeilen.append(f"*Change:* {s['veraenderung_zum_vorherigen']}")
        zeilen.append("")
    if b["ereignisse"]:
        zeilen.append("## Events")
        zeilen += [f"- {e['zeit']} – {e['typ']}: {e['beschreibung']}" for e in b["ereignisse"]]
        zeilen.append("")
    zeilen.append("## Limits of the analysis")
    zeilen += [f"- {x}" for x in b["methodik"]]
    return "\n".join(zeilen)


def save_report(bericht: dict, json_pfad: Path, md_pfad: Optional[Path] = None) -> None:
    Path(json_pfad).write_text(to_json(bericht), encoding="utf-8")
    if md_pfad:
        Path(md_pfad).write_text(to_markdown(bericht), encoding="utf-8")
