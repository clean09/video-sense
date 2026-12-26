# -*- coding: utf-8 -*-
"""klang.py - Klang beschreiben: Messwerte (librosa) und Stichworte (CLAP zero-shot).

Modell: laion/clap-htsat-unfused (CLAP, Audio-Text-Modell, ca. 0,6 Mrd. Parameter, Datei ca. 0,6 GB,
Lizenz Apache-2.0). Cache: modelle/hf im Projektordner. Nur dieses eine Modell wird von huggingface.co
geladen; es wird nichts hochgeladen. Alle Stichworte sind geschaetzt.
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

# ---------------------------------------------------------------- Stichwortlisten (englisch -> deutsch)
GRUPPEN = {
    "gattung": ("This is {} music.", {
        "hip hop": "Hip-Hop", "trap": "Trap", "r&b": "R&B", "pop": "Pop", "rock": "Rock",
        "electronic dance": "Elektro/Dance", "house": "House", "techno": "Techno", "ambient": "Ambient",
        "jazz": "Jazz", "lo-fi": "Lo-Fi", "classical": "Klassik", "phonk": "Phonk",
        "drum and bass": "Drum and Bass", "reggaeton": "Reggaeton", "heavy metal": "Metal", "folk": "Folk",
        "cinematic orchestral": "Filmmusik/Orchester", "synthwave": "Synthwave", "funk": "Funk",
        "dubstep": "Dubstep", "indie": "Indie"}),
    "stimme": ("This is a recording with {}.", {
        "rap vocals": "Rap", "sung female vocals": "gesungen weiblich", "sung male vocals": "gesungen maennlich",
        "spoken voice": "gesprochene Stimme", "no vocals": "keine Stimme"}),
    "charakter": ("This sound is {}.", {
        "dark": "dunkel", "bright": "hell", "dreamy": "traeumerisch", "aggressive": "aggressiv", "calm": "ruhig",
        "melancholic": "melancholisch", "playful": "verspielt", "heavy bass": "viel Bass", "distorted": "verzerrt",
        "energetic": "energisch", "warm": "warm", "cold and sterile": "kalt", "romantic": "romantisch",
        "mysterious": "geheimnisvoll", "epic": "episch", "minimal": "minimal", "groovy": "groovig"}),
    "art": ("This is the sound of {}.", {
        "music": "Musik", "speech only": "nur Sprache", "sound effects": "Soundeffekte", "silence": "Stille",
        "noise": "Rauschen/Geraeusch"}),
}
MIN_WERT = 0.10        # Stichwort nur zeigen, wenn mindestens 10 % Anteil in seiner Gruppe (das beste immer)

_MODELL = {}


# ---------------------------------------------------------------- Messwerte
def messwerte(y, sr, ton_ereignisse_zahl=None, dauer=None):
    import librosa
    y = np.asarray(y, np.float32)
    dauer = dauer or len(y) / float(sr)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    rms = librosa.feature.rms(S=np.sqrt(S), frame_length=2048)[0]
    aktiv = rms > 0.1 * float(np.percentile(rms, 95)) if len(rms) else np.zeros(0, bool)
    # Helligkeit: spektraler Schwerpunkt, nur ueber Frames mit Signal
    cent = librosa.feature.spectral_centroid(S=np.sqrt(S), sr=sr, n_fft=2048)[0]
    c = float(np.median(cent[aktiv])) if aktiv.any() else float(np.median(cent))
    wort = "dunkel" if c < 1800 else ("mittel" if c < 3200 else "hell")
    # Bass-Anteil: Energie unter 150 Hz an der Gesamtenergie
    ges = float(S.sum()) + 1e-12
    bass = float(S[freqs < 150.0].sum()) / ges
    # perkussiver Anteil (HPSS)
    H, P = librosa.decompose.hpss(S)
    perk = float(P.sum()) / (float(H.sum() + P.sum()) + 1e-12)
    # Dynamik: laut (95 %) zu leise (10 %) in dB ueber aktive Frames
    if aktiv.sum() >= 5:
        db = 20.0 * np.log10(np.maximum(rms[aktiv], 1e-6))
        dyn = float(np.percentile(db, 95) - np.percentile(db, 10))
    else:
        dyn = 0.0
    dyn_wort = "gleichmaessig" if dyn < 6 else ("mittel" if dyn < 14 else "stark schwankend")
    dichte = (ton_ereignisse_zahl / dauer) if (ton_ereignisse_zahl is not None and dauer) else None
    return {
        "helligkeit_hz": round(c), "helligkeit": wort,
        "bass_anteil": round(bass, 3),
        "perkussiv_anteil": round(perk, 3),
        "ereignisse_pro_s": round(dichte, 2) if dichte is not None else None,
        "dynamik_db": round(dyn, 1), "dynamik": dyn_wort,
    }


# ---------------------------------------------------------------- CLAP
def _lade_modell():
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
        try:   # zuerst nur lokal, damit nichts ins Netz geht, wenn das Modell schon da ist
            proz = ClapProcessor.from_pretrained(MODELL, cache_dir=HF_CACHE, local_files_only=True)
            mod = ClapModel.from_pretrained(MODELL, cache_dir=HF_CACHE, local_files_only=True)
        except Exception:
            proz = ClapProcessor.from_pretrained(MODELL, cache_dir=HF_CACHE)
            mod = ClapModel.from_pretrained(MODELL, cache_dir=HF_CACHE)
        mod.eval()
        _MODELL["m"] = (mod, proz)
        return _MODELL["m"]
    except Exception as e:
        _MODELL["fehler"] = str(e)
        print("Warnung: Klang-Modell nicht ladbar: %s" % e, file=sys.stderr)
        return None


def _als_tensor(x):
    import torch
    if isinstance(x, torch.Tensor):
        return x
    for k in ("pooler_output", "text_embeds", "audio_embeds"):
        v = getattr(x, k, None)
        if v is not None:
            return v
    raise TypeError("unerwarteter Rueckgabetyp %s" % type(x))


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
    """Gibt (stichworte_dict, modellname) oder (None, None)."""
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
        print("Warnung: Klang-Stichworte fehlgeschlagen: %s" % e, file=sys.stderr)
        return None, None


# ---- Hoer-Modell: LFM3-Omni ueber Ollama (seit 5.12.2026 statt der CLAP-Stichworte) -------------------------
# Test am 5.12.2026 an fuenf Tonspuren: ordnet die grobe Art richtig ein (Sprecher, Rap, Gesang, Art der Musik),
# nennt aber oft dieselben Instrumente und sagt bei jedem Clip "keine Veraenderung". Deshalb: nur grobe
# Einordnung, immer als "geschaetzt" kennzeichnen.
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
    """Fragt das Hoer-Modell in Ollama. Gibt (text, modellname) oder (None, None); bricht nie ab."""
    try:
        import base64
        import io
        import json
        import urllib.request
        import wave

        import librosa
        import numpy as np

        x = np.asarray(y, dtype=np.float32)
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
            print("Hinweis: Hoer-Modell '%s' ist in Ollama nicht installiert. "
                  "Mit 'ollama pull %s' laden; es bleibt bei den Messwerten."
                  % (HOER_MODELL, HOER_MODELL), file=sys.stderr)
        else:
            print("Hinweis: Hoer-Modell nicht erreichbar (%s), es bleibt bei den Messwerten." % e, file=sys.stderr)
        return None, None
    except Exception as e:
        print("Hinweis: Hoer-Modell nicht erreichbar (%s), es bleibt bei den Messwerten." % e, file=sys.stderr)
        return None, None


def beschreibe(y, sr, ton_ereignisse_zahl=None, dauer=None, mit_modell=True):
    """Gibt das Feld ton["klang"]. "gehoert" ist die Beschreibung des Hoer-Modells (oder None)."""
    from tonbild import ist_stumm
    if ist_stumm(y):
        return None
    k = {"messwerte": messwerte(y, sr, ton_ereignisse_zahl, dauer), "stichworte": {}, "modell": None,
         "gehoert": None, "hinweis": "geschaetzt"}
    if mit_modell:
        text, name = gehoert(y, sr)
        if text:
            k["gehoert"], k["modell"] = text, name
    return k
