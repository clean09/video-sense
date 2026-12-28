# -*- coding: utf-8 -*-
"""klang.py - Describe the sound: measurements (librosa) and keywords (CLAP zero-shot).

Model: laion/clap-htsat-unfused (CLAP, audio-text model, about 0.6 billion parameters, file about 0.6 GB,
license Apache-2.0). Cache: modelle/hf in the project folder. Only this one model is downloaded from
huggingface.co; nothing is uploaded. All keywords are estimates.
"""
import os
import sys
import urllib.error

import numpy as np

PROJEKT = os.path.dirname(os.path.abspath(__file__))
HF_CACHE = os.path.join(PROJEKT, "modelle", "hf")
MODELL = "laion/clap-htsat-unfused"
LIZENZ = "Apache-2.0"
CLAP_SR = 48000
FENSTER_S = 10.0
MAX_FENSTER = 4
PERK_STUECKE = 120     # percussive share: at most this many short pieces ...
PERK_STUECK_S = 3.0    # ... of this length, spread over the track (HPSS over hours needs gigabytes).
# Off by at most 0.013 from the whole track on four tracks of 12 to 96 minutes; 6 pieces of 10 s: up to 0.09.
BLOCK = 4096           # STFT frames worked on at a time

# ---------------------------------------------------------------- Keyword lists (model prompt word -> label)
GRUPPEN = {
    "gattung": ("This is {} music.", {
        "hip hop": "Hip-Hop", "trap": "Trap", "r&b": "R&B", "pop": "Pop", "rock": "Rock",
        "electronic dance": "Electronic/Dance", "house": "House", "techno": "Techno", "ambient": "Ambient",
        "jazz": "Jazz", "lo-fi": "Lo-Fi", "classical": "Classical", "phonk": "Phonk",
        "drum and bass": "Drum and Bass", "reggaeton": "Reggaeton", "heavy metal": "Metal", "folk": "Folk",
        "cinematic orchestral": "Film score/Orchestral", "synthwave": "Synthwave", "funk": "Funk",
        "dubstep": "Dubstep", "indie": "Indie"}),
    "stimme": ("This is a recording with {}.", {
        "rap vocals": "rap", "sung female vocals": "female singing", "sung male vocals": "male singing",
        "spoken voice": "spoken voice", "no vocals": "no vocals"}),
    "charakter": ("This sound is {}.", {
        "dark": "dark", "bright": "bright", "dreamy": "dreamy", "aggressive": "aggressive", "calm": "calm",
        "melancholic": "melancholic", "playful": "playful", "heavy bass": "heavy bass", "distorted": "distorted",
        "energetic": "energetic", "warm": "warm", "cold and sterile": "cold", "romantic": "romantic",
        "mysterious": "mysterious", "epic": "epic", "minimal": "minimal", "groovy": "groovy"}),
    "art": ("This is the sound of {}.", {
        "music": "music", "speech only": "speech only", "sound effects": "sound effects", "silence": "silence",
        "noise": "noise"}),
}
MIN_WERT = 0.10        # show a keyword only with at least a 10 % share in its group (the best one always)

_MODELL = {}


# ---------------------------------------------------------------- Measurements
def _spektren(y):
    """The power spectrogram of librosa.stft(y, n_fft=2048, hop_length=512), block by block."""
    import librosa
    rand = 1024
    n = 1 + len(y) // 512
    for i in range(0, n, BLOCK):
        von, bis = i * 512 - rand, (min(i + BLOCK, n) - 1) * 512 + rand
        teil = y[max(0, von):min(len(y), bis)]
        teil = np.pad(teil, (max(0, -von), max(0, bis - len(y))))      # zeros, as with center=True
        yield np.abs(librosa.stft(teil, n_fft=2048, hop_length=512, center=False)) ** 2


def perkussiv_anteil(y, sr):
    """Percussive share of the energy (HPSS), from a sample if the track is longer than the sample."""
    import librosa
    from hoerbild.psychoacoustics import hpss
    n = int(PERK_STUECK_S * sr)
    teile = [y] if len(y) <= PERK_STUECKE * n else [y[s:s + n] for s in
                                                    np.linspace(0, len(y) - n, PERK_STUECKE).astype(int)]
    h = p = 0.0
    for teil in teile:
        H, P = hpss(np.abs(librosa.stft(teil, n_fft=2048, hop_length=512)) ** 2)
        h, p = h + float(H.sum()), p + float(P.sum())
    return p / (h + p + 1e-12)


def messwerte(y, sr, ton_ereignisse_zahl=None, dauer=None):
    import librosa
    y = np.asarray(y, np.float32)
    dauer = dauer or len(y) / float(sr)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    rms, cent, ges, tief = [], [], 0.0, 0.0
    for S in _spektren(y):
        mag = np.sqrt(S)
        rms.append(librosa.feature.rms(S=mag, frame_length=2048)[0])
        cent.append(librosa.feature.spectral_centroid(S=mag, sr=sr, n_fft=2048)[0])
        ges += float(S.sum(dtype=np.float64))
        tief += float(S[freqs < 150.0].sum(dtype=np.float64))
    rms, cent = np.concatenate(rms), np.concatenate(cent)
    aktiv = rms > 0.1 * float(np.percentile(rms, 95)) if len(rms) else np.zeros(0, bool)
    # brightness: spectral centroid, only over frames with signal
    c = float(np.median(cent[aktiv])) if aktiv.any() else float(np.median(cent))
    wort = "dark" if c < 1800 else ("medium" if c < 3200 else "bright")
    # bass share: energy below 150 Hz relative to total energy
    bass = tief / (ges + 1e-12)
    perk = perkussiv_anteil(y, sr)
    # dynamics: loud (95 %) vs. quiet (10 %) in dB over active frames
    if aktiv.sum() >= 5:
        db = 20.0 * np.log10(np.maximum(rms[aktiv], 1e-6))
        dyn = float(np.percentile(db, 95) - np.percentile(db, 10))
    else:
        dyn = 0.0
    dyn_wort = "steady" if dyn < 6 else ("medium" if dyn < 14 else "strongly varying")
    dichte = (ton_ereignisse_zahl / dauer) if (ton_ereignisse_zahl is not None and dauer) else None
    return {
        "helligkeit_hz": round(c), "helligkeit": wort,
        "bass_anteil": round(bass, 3),
        "perkussiv_anteil": round(perk, 3),
        "ereignisse_pro_s": round(dichte, 2) if dichte is not None else None,
        "dynamik_db": round(dyn, 1), "dynamik": dyn_wort,
    }


# ---------------------------------------------------------------- CLAP
def _lade_modell(nur_lokal=False):
    if "m" in _MODELL:
        return _MODELL["m"]
    if _MODELL.get("fehler"):
        return None
    try:
        import torch
        from transformers import ClapModel, ClapProcessor
        try:
            torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) // 2)))
        except Exception:
            pass
        os.makedirs(HF_CACHE, exist_ok=True)
        vorher = os.environ.get("DISABLE_SAFETENSORS_CONVERSION")
        if nur_lokal:   # else transformers asks the Hub for converted weights, despite local_files_only
            os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
        try:   # local files first, so nothing goes online if the model is already there
            proz = ClapProcessor.from_pretrained(MODELL, cache_dir=HF_CACHE, local_files_only=True)
            mod = ClapModel.from_pretrained(MODELL, cache_dir=HF_CACHE, local_files_only=True)
        except Exception as e:
            if nur_lokal:       # no download, and a later call may still do one
                print("Warning: sound model incomplete: %s" % e, file=sys.stderr)
                return None
            proz = ClapProcessor.from_pretrained(MODELL, cache_dir=HF_CACHE)
            mod = ClapModel.from_pretrained(MODELL, cache_dir=HF_CACHE)
        finally:
            if nur_lokal and vorher is None:
                os.environ.pop("DISABLE_SAFETENSORS_CONVERSION", None)
        mod.eval()
        _MODELL["m"] = (mod, proz)
        return _MODELL["m"]
    except Exception as e:
        _MODELL["fehler"] = str(e)
        print("Warning: could not load the sound model: %s" % e, file=sys.stderr)
        return None


def _als_tensor(x):
    import torch
    if isinstance(x, torch.Tensor):
        return x
    for k in ("pooler_output", "text_embeds", "audio_embeds"):
        v = getattr(x, k, None)
        if v is not None:
            return v
    raise TypeError("unexpected return type %s" % type(x))


def _audio_fenster(y, sr):
    import librosa
    if sr != CLAP_SR:
        y = librosa.resample(np.asarray(y, np.float32), orig_sr=sr, target_sr=CLAP_SR)
    n = int(FENSTER_S * CLAP_SR)
    if len(y) <= n:
        return [y]
    k = min(MAX_FENSTER, int(np.ceil(len(y) / float(n))))
    starts = np.linspace(0, len(y) - n, k).astype(int)
    return [y[s:s + n] for s in starts]


def stichworte(y, sr):
    """Returns (keywords_dict, model_name) or (None, None)."""
    import torch
    m = _lade_modell()
    if m is None:
        return None, None
    mod, proz = m
    try:
        fenster = _audio_fenster(y, sr)
        with torch.no_grad():
            ai = proz(audio=fenster, sampling_rate=CLAP_SR, return_tensors="pt")
            ae = _als_tensor(mod.get_audio_features(**ai))
            ae = ae / ae.norm(dim=-1, keepdim=True)
            ae = ae.mean(dim=0, keepdim=True)
            ae = ae / ae.norm(dim=-1, keepdim=True)
            scale = float(mod.logit_scale_a.exp()) if hasattr(mod, "logit_scale_a") else 33.0
            out = {}
            for gruppe, (vorlage, woerter) in GRUPPEN.items():
                en = list(woerter)
                ti = proz(text=[vorlage.format(w) for w in en], return_tensors="pt", padding=True)
                te = _als_tensor(mod.get_text_features(**ti))
                te = te / te.norm(dim=-1, keepdim=True)
                p = torch.softmax(scale * (ae @ te.T)[0], dim=-1).numpy()
                ordnung = np.argsort(-p)[:3]
                liste = [{"wort": woerter[en[i]], "en": en[i], "wert": round(float(p[i]), 3)}
                         for j, i in enumerate(ordnung) if j == 0 or p[i] >= MIN_WERT]
                out[gruppe] = liste
        return out, MODELL
    except Exception as e:
        print("Warning: sound keywords failed: %s" % e, file=sys.stderr)
        return None, None


# ---- Listening model: LFM3-Omni via Ollama (replaces the CLAP keywords since 2026-12-05) --------------------
# Test on 2026-12-05 with five audio tracks: gets the rough category right (speaker, rap, singing, kind of music),
# but often names the same instruments and says "no change" for every clip. Therefore: use it only for a rough
# classification and always label it as estimated.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
HOER_MODELL = os.environ.get("VIDEOERLEBEN_HOER_MODELL", "lfm3-omni")
HOER_SR = 16000
HOER_MAX_S = 60.0
HOER_FRAGE = (
    "Listen to this audio from a short video and answer in at most five short sentences. "
    "1) Is it music, speech, or both? 2) If there is a voice: spoken, sung or rapped, male or female, "
    "and quote a few words only if they are clearly audible. 3) Kind of music and the two or three most "
    "obvious instruments or sounds. 4) Character of the sound, for example dark, warm, harsh, soft, clean, gritty. "
    "Only say what you actually hear. Do not describe song structure."
)


def gehoert(y, sr):
    """Asks the listening model in Ollama. Returns (text, model_name) or (None, None); never aborts."""
    try:
        import base64
        import io
        import json
        import urllib.request
        import wave

        import librosa
        import numpy as np

        x = np.asarray(y, dtype=np.float32)[: int(HOER_MAX_S * sr)]
        if sr != HOER_SR:
            x = librosa.resample(x, orig_sr=sr, target_sr=HOER_SR)
        x = x[: int(HOER_MAX_S * HOER_SR)]
        spitze = float(np.max(np.abs(x))) if len(x) else 0.0
        if spitze > 0:
            x = x / spitze * 0.9
        puffer = io.BytesIO()
        with wave.open(puffer, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(HOER_SR)
            w.writeframes((x * 32767).astype("<i2").tobytes())
        koerper = {
            "model": HOER_MODELL, "temperature": 0.2, "max_tokens": 220, "modalities": ["text"],
            "messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": base64.b64encode(puffer.getvalue()).decode(),
                                                        "format": "wav"}},
                {"type": "text", "text": HOER_FRAGE}]}],
        }
        anfrage = urllib.request.Request(OLLAMA_URL + "/v1/chat/completions", data=json.dumps(koerper).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(anfrage, timeout=180) as antwort:
            daten = json.loads(antwort.read())
        text = (daten["choices"][0]["message"].get("content") or "").strip()
        return (" ".join(text.split()), HOER_MODELL) if text else (None, None)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            # Ollama is running, only the model was never pulled.
            print("Note: listening model '%s' is not installed in Ollama. "
                  "Get it with 'ollama pull %s'; only the measurements are used."
                  % (HOER_MODELL, HOER_MODELL), file=sys.stderr)
        else:
            print("Note: listening model not reachable (%s), only the measurements are used." % e, file=sys.stderr)
        return None, None
    except Exception as e:
        print("Note: listening model not reachable (%s), only the measurements are used." % e, file=sys.stderr)
        return None, None


def hoer_modell_da():
    """True if Ollama is running and lists the listening model. Never raises."""
    try:
        import json
        import urllib.request
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=2) as antwort:
            namen = [m.get("name", "") for m in json.loads(antwort.read()).get("models", [])]
        return HOER_MODELL in namen or HOER_MODELL + ":latest" in namen
    except Exception:
        return False


def beschreibe(y, sr, ton_ereignisse_zahl=None, dauer=None, mit_modell=True):
    """Returns the field ton["klang"]. "gehoert" is the description by the listening model (or None)."""
    from tonbild import ist_stumm
    if ist_stumm(y):
        return None
    k = {"messwerte": messwerte(y, sr, ton_ereignisse_zahl, dauer), "stichworte": {}, "modell": None,
         "gehoert": None, "hinweis": "estimated"}
    if mit_modell:
        text, name = gehoert(y, sr)
        if text:
            k["gehoert"], k["modell"] = text, name
    return k
