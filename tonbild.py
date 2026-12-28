# -*- coding: utf-8 -*-
"""tonbild.py - Match between picture and sound.

Measures whether things in the picture (onsets, flashes, cuts, word overlays) happen at the same
times as things in the sound (onsets: beats, syllables, clicks).

Flow:
  1. bild_ereignisse(klein, fps)  -> points in time when something starts in the picture
     (in parts: bild_kurve() per section, bild_spitzen() over the whole video)
  2. ton_ereignisse(y, sr)        -> onset envelope + onset times
  3. passung(...)                 -> offset (cross-correlation), hits, random comparison, assessment

All times in seconds, picture and sound on the same time base (video start = 0).
"""
import math

import numpy as np

# ---------------------------------------------------------------- Constants
BILD_MAX_HZ = 30.0          # picture difference at most 30 frames per second
MIN_ABSTAND = 0.12          # minimum distance between two picture events (s)
TON_MIN_ABSTAND = 0.05      # minimum distance between two sound events (s)
TON_PROM = 0.35             # minimum prominence of onset peaks as a fraction of the 99% mark of the envelope (0.12 gave 6-8 events/s,
                            # then almost every random match hits; 0.35 gives about 4-5/s with dense music)
BILD_PROM_REL = 0.15        # minimum prominence of picture peaks: 15 % of the 99% mark of the rise curve, at least 3 gray values
TON_N_FFT = 512             # short window -> temporally accurate onsets (~12 ms)
TON_HOP = 128               # 5.8 ms at 22050 Hz
GRID_HZ = 100               # time grid of the cross-correlation (10 ms)
VERSATZ_MAX_MS = 150        # search range for the offset
TOLERANZ_S = 0.070          # hit when sound event is within +-70 ms (after subtracting the offset)
# Random comparison with the offset estimated ONCE (False) or with a newly estimated offset per shift (True).
# Chosen (on synthetic videos, before evaluation on user data): False. With True, a strictly
# periodic beat-on-beat cut (120 BPM, flash on every click) would count as "kaum", because every
# shifted phase can be laid back on the beat via +-150 ms offset. Disadvantage of False: the offset is
# adapted to the real data, not to the random data; with dense, independent sound the real rate
# is therefore slightly too high (synthetically dense-independent: z about 1.6, hence lenient only from z >= 2).
NULL_NEU_SCHAETZEN = False
N_ZUFALL = 300              # cyclic random shifts
MIN_SHIFT_S = 0.3
MIN_BILD_EREIGNISSE = 6
STUMM_SCHWELLE = 0.003      # largest magnitude in the signal below this: practically no sound

# ---------------------------------------------------------------- Assessment thresholds
# Fixed BEFORE evaluation on user decisions, not changed afterwards.
# d = treffer_anteil - zufall_anteil (distance from random in percentage points)
#   "eng" (tight):    treffer_anteil >= 0.60 and d >= 0.25 and (z >= 3 or d >= 0.40)
#   "locker" (loose): treffer_anteil >= 0.40 and d >= 0.10 and z >= 2.0   (synthetically independent + dense gives z about 1.6)
#   else:             "kaum" (hardly)
#   fewer than 6 picture events (or no sound events): "zu wenig Ereignisse" (too few events)
# Rationale for "d >= 0.40" as an alternative to z: strictly periodic patterns (beat on beat) can
# take only a few different phases through cyclic shifting; z stays small there, although
# the distance from random is large. The distance alone is never enough without a minimum hit rate.
ENG = {"anteil": 0.60, "d": 0.25, "z": 3.0, "d_allein": 0.40}
LOCKER = {"anteil": 0.40, "d": 0.10, "z": 2.0}


def schwellen_text():
    return ("eng (tight): hits >= 60 %, at least 25 points above chance and (z >= 3 or 40 points above chance); "
            "locker (loose): hits >= 40 %, at least 10 points above chance and z >= 2; otherwise kaum (hardly)")


# ---------------------------------------------------------------- Picture events
def bild_kurve(klein, fps, versatz=0, ab=0):
    """Picture difference between sampled frames, at most BILD_MAX_HZ per second.

    klein may be a section of a video whose first frame is number `versatz`. Samples are the frames whose
    number in the video is a multiple of the step, from local frame `ab` on; each value compares a sample
    with the one before it (0 for the first). Returns (frame numbers in the video, differences, rate in Hz)."""
    schritt = max(1, int(math.ceil(fps / BILD_MAX_HZ - 1e-6)))
    idx = np.arange(ab + (-(versatz + ab)) % schritt, len(klein), schritt)
    d = np.zeros(len(idx), np.float32)
    vorher = None
    if len(idx) and idx[0] >= schritt:
        vorher = klein[idx[0] - schritt].astype(np.float32).mean(axis=2)
    for k, i in enumerate(idx):
        grau = klein[i].astype(np.float32).mean(axis=2)
        if vorher is not None:
            d[k] = np.abs(grau - vorher).mean()
        vorher = grau
    return idx + versatz, d, fps / schritt


def bild_spitzen(d, hz):
    """Picture events from the difference curve of the whole video (bild_kurve), one value per 1/hz second.
    Returns dict: zeiten (np.array, s), staerke (np.array), kurve (rise curve), hz (effective rate)."""
    d = np.asarray(d, np.float32)
    if len(d) < 3:
        return {"zeiten": np.zeros(0), "staerke": np.zeros(0), "kurve": np.zeros(0), "hz": hz}
    # positive rise: onset, not duration
    rise = np.zeros_like(d)
    rise[1:] = np.maximum(0.0, d[1:] - d[:-1])
    # minimum prominence: relative to the strength of the strongest onsets in the video (the MAD is 0 for calm videos)
    prom = max(3.0, BILD_PROM_REL * float(np.percentile(rise, 99)))
    from scipy.signal import find_peaks
    pk, _ = find_peaks(rise, prominence=prom)
    # minimum distance 0.12 s: the EARLIER peak wins, unless the later one is clearly stronger
    # (1.6x). Thus for a short flash (on/off) the onset counts, not the end.
    wahl = []
    for i in pk:
        if wahl and (i - wahl[-1]) / hz < MIN_ABSTAND - 1e-6:
            if rise[i] > 1.6 * rise[wahl[-1]]:
                wahl[-1] = i
            continue
        wahl.append(i)
    pk = np.array(wahl, dtype=int)
    zeiten = pk / float(hz) if len(pk) else np.zeros(0)
    return {"zeiten": zeiten, "staerke": rise[pk], "kurve": rise, "hz": hz}


def bild_ereignisse(klein, fps):
    """klein: (n, h, w, 3) uint8 images (all frames of the video), fps: frame rate. See bild_spitzen()."""
    _, d, hz = bild_kurve(klein, fps)
    return bild_spitzen(d, hz)


# ---------------------------------------------------------------- Sound events
def ist_stumm(y):
    return y is None or len(y) == 0 or float(np.max(np.abs(y))) < STUMM_SCHWELLE


def ton_ereignisse(y, sr):
    """Onset envelope (librosa) and onset times. Returns dict or None (silent)."""
    import librosa
    from scipy.signal import find_peaks
    if ist_stumm(y):
        return None
    env = librosa.onset.onset_strength(y=y, sr=sr, n_fft=TON_N_FFT, hop_length=TON_HOP, n_mels=40,
                                       center=True)
    if len(env) < 4 or float(env.max()) <= 1e-9:
        return None
    hz = sr / float(TON_HOP)
    p99 = float(np.percentile(env, 99))
    med = float(np.median(env))
    mad = float(np.median(np.abs(env - med))) * 1.4826
    prom = max(TON_PROM * p99, 3.0 * mad)
    dist = max(1, int(round(TON_MIN_ABSTAND * hz)))
    pk, _ = find_peaks(env, prominence=prom, distance=dist)
    zeiten = pk / hz
    return {"zeiten": zeiten, "kurve": env, "hz": hz}


# ---------------------------------------------------------------- Offset
def _gauss(x, sigma):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(x, sigma, mode="constant")


def _grid_len(dauer):
    return int(math.ceil(dauer * GRID_HZ)) + 2 * int(VERSATZ_MAX_MS / 1000.0 * GRID_HZ) + 4


def _bild_huelle(zeiten, staerke, n):
    h = np.zeros(n)
    if len(zeiten):
        w = np.sqrt(np.asarray(staerke, float) / (np.max(staerke) + 1e-9)) if len(staerke) else np.ones(len(zeiten))
        i = np.clip(np.round(np.asarray(zeiten) * GRID_HZ).astype(int), 0, n - 1)
        np.add.at(h, i, w)
    h = _gauss(h, 2.0)                 # 20 ms
    s = h.std()
    return (h - h.mean()) / s if s > 1e-12 else h


def _ton_huelle(ton, n):
    t = np.arange(n) / float(GRID_HZ)
    kurve = np.asarray(ton["kurve"], float)
    kt = np.arange(len(kurve)) / ton["hz"]
    h = np.interp(t, kt, kurve, right=0.0)
    h = np.maximum(0.0, h - np.median(h))
    h = _gauss(h, 2.0)
    s = h.std()
    return (h - h.mean()) / s if s > 1e-12 else h


def schaetze_versatz(bild_h, ton_h):
    """Cross-correlation in the range +-VERSATZ_MAX_MS. Positive = sound comes LATER than the picture.
    Returns (versatz_ms, korrelation)."""
    m = int(VERSATZ_MAX_MS / 1000.0 * GRID_HZ)
    n = len(bild_h)
    werte = []
    for lag in range(-m, m + 1):
        if lag >= 0:
            a, b = bild_h[:n - lag], ton_h[lag:]
        else:
            a, b = bild_h[-lag:], ton_h[:n + lag]
        werte.append(float(np.dot(a, b)) / max(1, len(a)))
    werte = np.array(werte)
    k = int(np.argmax(werte))
    off = float(k - m)
    if 0 < k < len(werte) - 1:                      # parabolic refinement
        y0, y1, y2 = werte[k - 1], werte[k], werte[k + 1]
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-12:
            off += 0.5 * (y0 - y2) / den
    return off * 1000.0 / GRID_HZ, float(werte[k])


def _treffer(zeiten, ton_z, versatz_s):
    if len(zeiten) == 0 or len(ton_z) == 0:
        return np.zeros(len(zeiten), bool)
    ton_z = np.sort(ton_z)
    ziel = np.asarray(zeiten) + versatz_s
    i = np.searchsorted(ton_z, ziel)
    links = np.abs(ziel - ton_z[np.clip(i - 1, 0, len(ton_z) - 1)])
    rechts = np.abs(ziel - ton_z[np.clip(i, 0, len(ton_z) - 1)])
    return np.minimum(links, rechts) <= TOLERANZ_S


# ---------------------------------------------------------------- Match
def einschaetzung(n_bild, n_ton, anteil, zufall, z):
    if n_bild < MIN_BILD_EREIGNISSE or n_ton < 2 or anteil is None:
        return "zu wenig Ereignisse"
    d = anteil - zufall
    if anteil >= ENG["anteil"] and d >= ENG["d"] and (z >= ENG["z"] or d >= ENG["d_allein"]):
        return "eng"
    if anteil >= LOCKER["anteil"] and d >= LOCKER["d"] and z >= LOCKER["z"]:
        return "locker"
    return "kaum"


def passung(bild, ton, dauer, seed=0):
    """bild: result of bild_ereignisse, ton: result of ton_ereignisse (or None), dauer: video duration (s).
    Returns the field ton["bild_ton"] (dict) or None for a silent track."""
    if ton is None:
        return None
    bz, bs = np.asarray(bild["zeiten"], float), np.asarray(bild["staerke"], float)
    tz = np.asarray(ton["zeiten"], float)
    n_b, n_t = len(bz), len(tz)
    res = {"bild_ereignisse": int(n_b), "ton_ereignisse": int(n_t), "treffer_anteil": None, "zufall_anteil": None,
           "z": None, "versatz_ms": None, "korrelation": None, "einschaetzung": "zu wenig Ereignisse",
           "ereignisse": [{"t": round(float(t), 3), "treffer": False} for t in bz]}
    if n_b == 0 or n_t == 0:
        return res
    n = _grid_len(dauer)
    th = _ton_huelle(ton, n)
    bh = _bild_huelle(bz, bs, n)
    versatz_ms, korr = schaetze_versatz(bh, th)
    vs = versatz_ms / 1000.0
    tr = _treffer(bz, tz, vs)
    anteil = float(tr.mean())
    res["treffer_anteil"] = round(anteil, 3)
    res["versatz_ms"] = int(round(versatz_ms))
    res["korrelation"] = round(korr, 3)
    res["ereignisse"] = [{"t": round(float(t), 3), "treffer": bool(h)} for t, h in zip(bz, tr)]
    # random comparison: shift picture events cyclically by at least 0.3 s (see NULL_NEU_SCHAETZEN).
    T = float(dauer)
    if T < 2 * MIN_SHIFT_S + 0.2:
        res["einschaetzung"] = "zu wenig Ereignisse"
        return res
    rng = np.random.RandomState(seed)
    qs = []
    for _ in range(N_ZUFALL):
        s = rng.uniform(MIN_SHIFT_S, T - MIN_SHIFT_S)
        zz = np.mod(bz + s, T)
        bh2 = _bild_huelle(zz, bs, n)
        if NULL_NEU_SCHAETZEN:
            v2, _k = schaetze_versatz(bh2, th)
        else:
            v2 = versatz_ms
        qs.append(float(_treffer(zz, tz, v2 / 1000.0).mean()))
    qs = np.array(qs)
    zuf, sd = float(qs.mean()), float(qs.std())
    sd_eff = max(sd, 0.02)
    z = (anteil - zuf) / sd_eff
    res["zufall_anteil"] = round(zuf, 3)
    res["zufall_streuung"] = round(sd, 3)
    res["z"] = round(float(z), 2)
    res["einschaetzung"] = einschaetzung(n_b, n_t, anteil, zuf, z)
    return res


def bild_ton_fuer_video(video, wav_ton=None):
    """Complete for one video file (without images/Whisper/CLAP): returns dict with hat_ton, dauer, bild_ton,
    bild_zeiten (all picture events), ton_zeiten. For ab/passung_pruefen.py."""
    import os
    import subprocess
    import tempfile
    import shutil
    import librosa
    import anker
    info = anker.sonde(video)
    klein, fps, _b, _h = anker.lies_klein(video, info["fps"])
    dauer = len(klein) / fps
    bild = bild_ereignisse(klein, fps)
    out = {"dauer": dauer, "hat_ton": bool(info["hat_ton"]), "bild_ton": None, "bild": bild, "ton": None}
    del klein
    if not info["hat_ton"]:
        return out
    tmp = tempfile.mkdtemp(prefix="tonbild_")
    try:
        wav = os.path.join(tmp, "ton.wav")
        p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vn", "-ac", "1", "-ar", "22050",
                            "-c:a", "pcm_s16le", wav], capture_output=True, text=True, timeout=300)
        if p.returncode != 0 or not os.path.exists(wav) or os.path.getsize(wav) < 100:
            return out
        y, sr = librosa.load(wav, sr=22050, mono=True)
        ton = ton_ereignisse(y, sr)
        out["ton"] = ton
        out["bild_ton"] = passung(bild, ton, dauer)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out
