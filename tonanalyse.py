# -*- coding: utf-8 -*-
"""tonanalyse.py - the sound of a video over its whole length, window by window.

analysiere_ton() returns the same dict as anker.analysiere_ton(), plus
  "abschnitte": one entry per window of 300 s (tempo, key, music reliable, share of speech, loudness,
                held tones), and "sprache" (language code) on every word and speech segment.
With geraeusche=True, tracks of more than one window also get "geraeusche" (sound classes per 10 s,
geraeusche.py); anker moves that key to the top level of anker.json.

Beats and sound events are computed per window with 10 s of context on both sides and joined, so memory
does not grow with a spectrogram of the whole track. Speech runs once over the whole track, one segment
after the other. The second pass for sung lyrics (no voice filter) starts like in anker when there are
almost no words, but only runs on the stretches in which geraeusche.py heard singing, or without it on the
windows in which the music analysis heard a voice or music. Music windows run in parallel processes.

    python tonanalyse.py video.mp4 [out.json]
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading

import numpy as np

import anker
import musik as musik_modul

SR = 22050
FENSTER_S = musik_modul.FENSTER_S
KONTEXT_S = 10.0
RASTER = 512                # windows start on a multiple of this, so all frame grids line up
NAHT_S = 8.0                # beats of two windows are joined within this distance of the boundary
NAHT_GLEICH_S = 0.035       # two beats this close are the same beat
# second speech pass only where the window holds one of these
STIMME_ANTEIL = 0.15        # voice according to the music analysis
HALTE_ANTEIL = 0.20         # held tones
PULS_MUSIK = 0.15           # pulse clarity
GESANG_RAND_S = 2.0         # the sung stretches of geraeusche.py are widened by this for the second pass
TEIL_S = 600.0              # speech: pieces of about this length, cut in a pause (memory grows with length)
PAUSE_SUCHE_S = 20.0        # the pause is searched this far around the planned cut
BLOCK = 4096                # RMS frames worked on at a time


def _raster(t):
    return int(round(t * SR / RASTER)) * RASTER


def fuege_beats(links, rechts, grenze):
    """Joins the beats of two neighbouring windows. Both heard the audio around the boundary: switch at a
    beat they agree on, so there is no jump in phase. Without one (the tempo changes), cut at the boundary."""
    a = links[(links > grenze - NAHT_S) & (links < grenze + NAHT_S)]
    b = rechts[(rechts > grenze - NAHT_S) & (rechts < grenze + NAHT_S)]
    if len(a) and len(b):
        d = np.abs(a[:, None] - b[None, :])
        i, j = np.nonzero(d <= NAHT_GLEICH_S)
        if len(i):
            k = int(np.argmin(np.abs(a[i] - grenze)))
            x, y = a[i[k]], b[j[k]]
            return np.concatenate([links[links <= x], rechts[rechts > y]])
    vorn, hinten = links[links < grenze], rechts[rechts >= grenze]
    if len(vorn) and len(hinten) > 1 and hinten[0] - vorn[-1] < 0.6 * float(np.median(np.diff(hinten))):
        hinten = hinten[1:]
    return np.concatenate([vorn, hinten])


def takt_und_einsaetze(y, teile):
    """Beats, tempo per window and the onset envelope for the sound events, window by window.
    Returns (tempo, tempi, beats, ton_ev)."""
    import librosa
    import tonbild
    beats, tempi, huellen = np.zeros(0), [], []
    for k, (a, e) in enumerate(teile):
        i0, i1 = _raster(a), len(y) if k == len(teile) - 1 else _raster(e)
        lo, hi = max(0, i0 - _raster(KONTEXT_S)), min(len(y), i1 + _raster(KONTEXT_S))
        seg = y[lo:hi]
        env = librosa.onset.onset_strength(y=seg, sr=SR)
        kern = env[(i0 - lo) // 512:len(env) if i1 == len(y) else (i1 - lo) // 512]
        tempo, b = 0.0, np.zeros(0)
        if len(kern) > 1 and kern.max() > 0:
            bpm = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=kern, sr=SR))[0])
            if np.isfinite(bpm) and bpm > 0:
                _t, fr = librosa.beat.beat_track(onset_envelope=env, sr=SR, bpm=bpm)
                b = lo / float(SR) + librosa.frames_to_time(fr, sr=SR)
                tempo = bpm if len(b) >= 2 else 0.0
        tempi.append(tempo or None)
        beats = b if k == 0 else fuege_beats(beats, b, i0 / float(SR))
        hop = tonbild.TON_HOP
        fein = librosa.onset.onset_strength(y=seg, sr=SR, n_fft=tonbild.TON_N_FFT, hop_length=hop,
                                            n_mels=40, center=True)
        huellen.append(fein[(i0 - lo) // hop:len(fein) if i1 == len(y) else (i1 - lo) // hop])
    werte = sorted((t, e - a) for t, (a, e) in zip(tempi, teile) if t)
    tempo = None
    if werte:
        cum = np.cumsum([g for _t, g in werte])
        tempo = werte[int(np.searchsorted(cum, cum[-1] / 2.0))][0]      # median by duration
    # as in tonbild.ton_ereignisse: no sound events out of the noise floor of a practically silent track
    ton_ev = None if tonbild.ist_stumm(y) else _einsaetze(np.concatenate(huellen))
    return tempo, tempi, beats, ton_ev


def _einsaetze(env):
    """The peak picking of tonbild.ton_ereignisse on an envelope that was built window by window."""
    import tonbild
    from scipy.signal import find_peaks
    if len(env) < 4 or float(env.max()) <= 1e-9:
        return None
    hz = SR / float(tonbild.TON_HOP)
    med = float(np.median(env))
    mad = float(np.median(np.abs(env - med))) * 1.4826
    prom = max(tonbild.TON_PROM * float(np.percentile(env, 99)), 3.0 * mad)
    pk, _ = find_peaks(env, prominence=prom, distance=max(1, int(round(tonbild.TON_MIN_ABSTAND * hz))))
    return {"zeiten": pk / hz, "kurve": env, "hz": hz}


def lautstaerke_rms(y, hop):
    """librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0], block by block."""
    import librosa
    rand, n = 1024, 1 + len(y) // hop
    teile = []
    for i in range(0, n, BLOCK):
        von, bis = i * hop - rand, (min(i + BLOCK, n) - 1) * hop + rand
        teil = np.pad(y[max(0, von):min(len(y), bis)], (max(0, -von), max(0, bis - len(y))))
        teile.append(librosa.feature.rms(y=teil, frame_length=2048, hop_length=hop, center=False)[0])
    return np.concatenate(teile)


# ---------------------------------------------------------------- Speech
class _Sprachen:
    """Stands in for the CTranslate2 model and remembers the language it detected last. faster-whisper
    detects it per 30 s chunk when multilingual, but does not put it on the segments."""

    def __init__(self, modell):
        self.modell, self.letzte = modell, None

    def __getattr__(self, name):
        return getattr(self.modell, name)

    def detect_language(self, *a, **kw):
        ergebnis = self.modell.detect_language(*a, **kw)
        self.letzte = ergebnis[0][0][0][2:-2]
        return ergebnis


def _listen(segments, info, horcher, sung=False, ab=0.0):
    """anker._segment_lists() plus the language of every segment and word, times shifted by ab."""
    liste, woerter = [], []
    for sg in segments:
        sprache = (horcher.letzte if horcher else None) or info.language
        neu, w = anker._segment_lists([sg], sung=sung)
        for x in neu + w:
            x["start"], x["ende"] = anker.r(x["start"] + ab, 2), anker.r(x["ende"] + ab, 2)
            x["sprache"] = sprache
        liste += neu
        woerter += w
    return liste, woerter


def _whisper():
    from faster_whisper import WhisperModel
    if "m" not in anker._WHISPER:
        anker._WHISPER["m"] = WhisperModel("small", device="cpu", compute_type="int8")
    return anker._WHISPER["m"]


def sprech_teile(audio):
    """[(start, end), ...] in samples (16 kHz): pieces of about TEIL_S, each cut at the quietest 0.5 s nearby."""
    n, grenzen, fenster = int(TEIL_S * 16000), [0], 8000
    while len(audio) - grenzen[-1] > n * 1.25:
        lo = grenzen[-1] + n - int(PAUSE_SUCHE_S * 16000)
        stueck = audio[lo:lo + 2 * int(PAUSE_SUCHE_S * 16000)]
        stueck = stueck[:len(stueck) // fenster * fenster].reshape(-1, fenster)
        grenzen.append(lo + int(np.argmin((stueck ** 2).mean(axis=1))) * fenster + fenster // 2)
    return list(zip(grenzen, grenzen[1:] + [len(audio)]))


def erste_runde(audio, mehrsprachig):
    """The same pass as anker.erkenne_sprache_woerter, over the whole length in pieces, with languages."""
    modell = _whisper()
    horcher, echt = None, getattr(modell, "model", None)
    if mehrsprachig and echt is not None:
        horcher = modell.model = _Sprachen(echt)
    liste, woerter = [], []
    try:
        for a, e in sprech_teile(audio):
            segs, info = modell.transcribe(audio[a:e], vad_filter=True, beam_size=1, word_timestamps=True,
                                           **({"multilingual": True} if horcher else {}))
            s, w = _listen(segs, info, horcher, ab=a / 16000.0)
            liste += s
            woerter += w
        return liste, woerter
    finally:
        if horcher is not None:
            modell.model = echt


def hat_stimme_oder_musik(eintrag):
    """eintrag: one window of musik["fenster"], or None if the music was not measured."""
    if eintrag is None:
        return True
    return ((eintrag.get("gesang_anteil") or 0) >= STIMME_ANTEIL
            or (eintrag.get("gehaltene_anteil") or 0) >= HALTE_ANTEIL
            or bool(eintrag.get("zuverlaessig") and (eintrag.get("pulsklarheit") or 0) >= PULS_MUSIK))


def gesang_stellen(spannen, laenge):
    """The sung stretches widened by GESANG_RAND_S, overlapping ones joined."""
    stellen = []
    for a, e in spannen:
        a, e = max(0.0, a - GESANG_RAND_S), min(laenge, e + GESANG_RAND_S)
        if stellen and a <= stellen[-1][1]:
            stellen[-1] = (stellen[-1][0], e)
        else:
            stellen.append((a, e))
    return stellen


def gesang_runde(audio, liste, woerter, teile, fenster_musik, gesungen=None):
    """Second pass without voice filter if the first found almost no words (sung voices drop out of it),
    the same trigger as in anker. A single window: the whole track. Longer: only the stretches `gesungen`
    (from geraeusche.py; None = not measured, then the windows with a voice or music), one by one.
    Returns (liste, woerter)."""
    if len(woerter) >= anker.SUNG_BELOW_WORDS:
        return liste, woerter
    neu_liste, neu_woerter = [], []
    if len(teile) > 1 and gesungen is not None:
        stellen = gesang_stellen(gesungen, teile[-1][1])
    else:
        stellen = [(a, e) for k, (a, e) in enumerate(teile) if len(teile) == 1
                   or hat_stimme_oder_musik(fenster_musik[k] if fenster_musik else None)]
    for a, e in stellen:
        ton = audio if len(teile) == 1 else audio[int(a * 16000):int(e * 16000)]
        segs, info = _whisper().transcribe(ton, vad_filter=False, beam_size=5, word_timestamps=True,
                                           temperature=anker.SUNG_TEMPERATURES)
        sung = anker.plausible_lyrics(segs)
        if sung:
            s, w = _listen(sung, info, None, sung=True, ab=0.0 if len(teile) == 1 else a)
            neu_liste += s
            neu_woerter += w
    return (neu_liste, neu_woerter) if neu_liste else (liste, woerter)


def haupt_sprache(woerter):
    zahl = {}
    for w in woerter:
        zahl[w["sprache"]] = zahl.get(w["sprache"], 0) + 1
    return max(zahl, key=zahl.get) if zahl else None


# ---------------------------------------------------------------- Sound classes
def _klassen_modell_ordner():
    import klang
    return os.path.join(klang.HF_CACHE, "models--" + klang.MODELL.replace("/", "--"))


def klassen_modell_da():
    """True if the CLAP model of geraeusche.py is completely on disk: the analysis never downloads it."""
    snapshots = os.path.join(_klassen_modell_ordner(), "snapshots")
    for stand in os.listdir(snapshots) if os.path.isdir(snapshots) else []:
        def da(*namen):
            return all(os.path.isfile(os.path.join(snapshots, stand, n)) for n in namen)
        if (da("config.json", "preprocessor_config.json") and (da("pytorch_model.bin") or da("model.safetensors"))
                and (da("tokenizer.json") or da("vocab.json", "merges.txt"))):
            return True
    return False


def klassen_modell_unvollstaendig():
    """True if a download of the model was started but files are missing."""
    return os.path.isdir(_klassen_modell_ordner()) and not klassen_modell_da()


class _Nebenher:
    """Runs a function that never raises in a second thread; ergebnis() waits for it. The sound classes and
    the speech model both release the interpreter, so they can work at the same time."""

    def __init__(self, funktion, *args):
        self.wert = None

        def lauf():
            self.wert = funktion(*args)

        self.faden = threading.Thread(target=lauf)
        self.faden.start()

    def ergebnis(self):
        self.faden.join()
        return self.wert


def geraeusch_fenster(wav):
    """geraeusche.fenster() over the whole track, or None if the model is missing or fails. The model is
    released afterwards: speech and music need the memory."""
    if not klassen_modell_da():
        return None
    try:
        import geraeusche
        import klang
        try:
            ergebnis = geraeusche.fenster(wav, nur_lokal=True)
        finally:
            klang._MODELL.clear()
        if ergebnis is None:
            anker.AUSFAELLE.append("sound classes")
        return ergebnis
    except Exception as e:
        print("Warnung: Geraeuschklassen fehlgeschlagen: %s" % e, file=sys.stderr)
        anker.AUSFAELLE.append("sound classes")
        return None


# ---------------------------------------------------------------- Total
def _anteil_sprache(liste, a, e):
    s = sum(max(0.0, min(x["ende"], e) - max(x["start"], a)) for x in liste if not x.get("gesungen"))
    return min(1.0, s / max(e - a, 1e-6))


def analysiere_ton(video, schnitte, dauer, sprache, bild=None, klang=True, bewegung=None, musik=True,
                   stuecke=None, mehrsprachig=None, geraeusche=False):
    """Like anker.analysiere_ton (same dict, None without sound) plus "abschnitte".
    stuecke: [(start, end), ...] in seconds for the windows; default 300 s windows over the whole track.
    mehrsprachig: detect the language of every 30 s; default only for tracks of more than one window, a
    single window is transcribed exactly like in anker."""
    import librosa
    import soundfile as sf
    tmp = tempfile.mkdtemp(prefix="ton_")
    wav = os.path.join(tmp, "ton.wav")
    try:
        p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vn", "-ac", "1", "-ar", str(SR),
                            "-c:a", "pcm_s16le", wav], capture_output=True, text=True,
                           timeout=max(300, int(dauer or 0)))
        if p.returncode != 0 or not os.path.exists(wav) or os.path.getsize(wav) < 100:
            return None
        y, _ = sf.read(wav, dtype="float32")
        if len(y) < SR // 5:
            return None
        laenge = len(y) / float(SR)
        teile = [(float(a), min(float(e), laenge)) for a, e in stuecke or musik_modul.fenster(laenge)
                 if a < laenge]
        teile[-1] = (teile[-1][0], laenge)

        tempo, tempi, beats, ton_ev = None, [None] * len(teile), np.zeros(0), None
        try:
            tempo, tempi, beats, ton_ev = takt_und_einsaetze(y, teile)
        except Exception as e:
            print("Warnung: Takt und Toneinsaetze fehlgeschlagen: %s" % e, file=sys.stderr)
            anker.AUSFAELLE.append("beat")
        if len(beats) < 2:
            tempo, beats = None, np.array([])
        hop = SR // anker.HZ
        rms = lautstaerke_rms(y, hop)
        mx = float(rms.max()) if len(rms) else 0.0
        wert = rms / mx if mx > 1e-6 else np.zeros_like(rms)
        tol = 0.08
        anteil = None
        if len(schnitte) and len(beats):
            anteil = sum(1 for t in schnitte if float(np.min(np.abs(beats - t))) <= tol) / len(schnitte)

        bild_ton, klang_feld = None, None
        if ton_ev and bild is not None:
            try:
                import tonbild
                bild_ton = tonbild.passung(bild, ton_ev, dauer)
            except Exception as e:
                print("Warnung: Passung von Bild und Ton fehlgeschlagen: %s" % e, file=sys.stderr)
                anker.AUSFAELLE.append("picture/sound match")
        try:
            import klang as klang_modul
            nz = len(ton_ev["zeiten"]) if ton_ev else None
            klang_feld = klang_modul.beschreibe(y, SR, nz, dauer, mit_modell=klang)
        except Exception as e:
            print("Warnung: Klangbeschreibung fehlgeschlagen: %s" % e, file=sys.stderr)
            anker.AUSFAELLE.append("sound description")
        del y

        if mehrsprachig is None:
            mehrsprachig = len(teile) > 1
        nebenher = _Nebenher(geraeusch_fenster, wav) if geraeusche and len(teile) > 1 else None

        liste, woerter, fehler, audio = [], [], None, None
        if sprache:
            try:
                from faster_whisper.audio import decode_audio
                audio = decode_audio(wav, sampling_rate=16000)
                liste, woerter = erste_runde(audio, mehrsprachig)
            except Exception as e:
                print("Warnung: Spracherkennung nicht moeglich: %s" % e, file=sys.stderr)
                fehler = " ".join(str(e).split())[:160] or type(e).__name__

        klassen = nebenher.ergebnis() if nebenher else None     # before music, which needs the memory

        musik_feld, musik_hinweis = None, "aus (--ohne-musik)"
        if musik:
            if len(teile) > 1:
                anker._WHISPER.clear()      # about 0.5 GB that the music processes need; reloaded if wanted
            gesprochen = [s for s in liste if not s.get("gesungen")] if sprache else None
            try:
                if len(teile) == 1:
                    musik_feld, musik_hinweis = musik_modul.messe(wav, gesprochen)
                else:
                    musik_feld, musik_hinweis = musik_modul.messe_fenster(wav, teile, gesprochen)
            except Exception as e:      # the rest of the sound stays usable
                print("Warnung: Musikanalyse fehlgeschlagen: %s" % e, file=sys.stderr)
                musik_hinweis = "music analysis failed (%s)" % type(e).__name__
        fenster_musik = None
        if musik_feld:
            fenster_musik = musik_feld.get("fenster") or [{
                "tonart": musik_feld["tonart"]["name"], "zuverlaessig": musik_feld["zuverlaessig"],
                "gehaltene_anteil": musik_feld["gehaltene_toene"]["anteil"]}]
            try:
                musik_feld["vergleich"] = musik_modul.vergleiche(
                    musik_feld, schnitte, bewegung, anker.HZ, dauer) if musik_feld["zuverlaessig"] else None
            except Exception as e:
                print("Warning: comparing picture and music failed: %s" % e, file=sys.stderr)
                musik_feld["vergleich"] = None
                anker.AUSFAELLE.append("music analysis")
        elif str(musik_hinweis).startswith("music analysis failed"):
            anker.AUSFAELLE.append("music analysis")

        if sprache and audio is not None and fehler is None:
            try:
                gesungen = None
                if klassen is not None:
                    from geraeusche import gesang_fenster
                    gesungen = gesang_fenster(klassen)
                liste, woerter = gesang_runde(audio, liste, woerter, teile, fenster_musik, gesungen)
            except Exception as e:
                print("Warnung: Spracherkennung nicht moeglich: %s" % e, file=sys.stderr)
                fehler = " ".join(str(e).split())[:160] or type(e).__name__
                liste, woerter = [], []

        abschnitte = []
        for k, (a, e) in enumerate(teile):
            m = fenster_musik[k] if fenster_musik else {}
            stueck = rms[int(a * anker.HZ):int(np.ceil(e * anker.HZ))]
            db = 20 * np.log10(max(float(np.sqrt(np.mean(stueck ** 2))) if len(stueck) else 0.0, 1e-6))
            abschnitte.append({"start": anker.r(a, 2), "ende": anker.r(e, 2),
                               "tempo_bpm": anker.r(tempi[k], 1) if tempi[k] else None,
                               "tonart": m.get("tonart"), "musik_zuverlaessig": m.get("zuverlaessig"),
                               "sprache_anteil": anker.r(_anteil_sprache(liste, a, e), 2) if sprache else None,
                               "lautheit_dbfs": anker.r(db, 1), "gehaltene_toene": m.get("gehaltene_anteil")})
        ergebnis = {
            "tempo_bpm": anker.r(tempo, 1) if tempo else None,
            "beats": [anker.r(t, 2) for t in beats],
            "lautstaerke": {"hz": anker.HZ, "wert": [anker.r(v, 3) for v in wert]},
            "schnitte_auf_beat": {"anteil": anker.r(anteil, 3) if anteil is not None else None,
                                  "toleranz_s": tol},
            "energie_verlauf": anker.verlauf_satz(wert),
            "sprache": liste,
            "sprache_sprache": haupt_sprache(woerter),
            "sprache_aktiv": sprache,
            "sprache_fehler": fehler,
            "woerter": woerter,
            "bild_ton": bild_ton,
            "klang": klang_feld,
            "musik": musik_feld,
            "musik_hinweis": musik_hinweis,
            "abschnitte": abschnitte,
        }
        if klassen is not None:
            ergebnis["geraeusche"] = klassen
        return ergebnis
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv):
    from anker import sonde
    if len(argv) < 2:
        sys.exit("usage: python tonanalyse.py video [out.json]")
    info = sonde(argv[1])
    ton = analysiere_ton(argv[1], [], info["dauer"], True)
    text = json.dumps(ton, ensure_ascii=False, default=anker._json_default)
    if len(argv) > 2:
        with open(argv[2], "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main(sys.argv)
