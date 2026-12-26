"""Erlebnisstrom: Ein lokales Videomodell schaut das Video in kurzen Clips und schreibt fortlaufend mit.

Jeder Clip bekommt die gemessenen Fakten (Anker) und den bisherigen Strom mit.
Drei Spuren pro Clip: was passiert, wie es sich anfuehlt, woran es erinnert.
Am Ende ein zweiter Durchgang ueber das ganze Video (Bogen, Wendepunkte, Stimmung).

Aufruf: python strom.py <video> <ausgabeordner>      (anker.json muss im Ausgabeordner liegen)
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROJEKT = Path(__file__).resolve().parent
MODELL = PROJEKT / "modelle" / "Qwen3-VL-8B-Instruct-int4-ov"
PROFIL = PROJEKT / "profil" / "profil.md"          # optional: Geschmacksprofil des Nutzers
BEISPIELE = PROJEKT / "profil" / "beispiele.json"  # optional: bestaetigte Saetze als Vorbilder

FPS_CLIP = 8          # Bilder pro Sekunde, die das Modell sieht
MAX_FRAMES = 28
LANGE_SEITE = 448     # Pixel
CLIP_ZIEL, CLIP_MIN, CLIP_MAX = 3.0, 1.5, 4.0


# ---------------------------------------------------------------- Hilfen

def lies_frames(video, start, dauer, n, breite, hoehe):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dauer:.3f}", "-i", str(video),
         "-vf", f"fps={n / dauer:.4f},scale={breite}:{hoehe}", "-frames:v", str(n),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    k = len(raw) // (breite * hoehe * 3)
    return np.frombuffer(raw[: k * breite * hoehe * 3], np.uint8).reshape(k, hoehe, breite, 3).copy()


def zielgroesse(b, h, lange_seite):
    f = lange_seite / max(b, h)
    return max(2, int(round(b * f / 2)) * 2), max(2, int(round(h * f / 2)) * 2)


def baue_clips(anker):
    """Fenster von etwa 3 s; Grenzen liegen wenn moeglich auf Schnitten."""
    dauer = anker["video"]["dauer"]
    grenzen = sorted(set(round(s["ende"], 3) for s in anker["szenen"]))
    clips, t = [], 0.0
    while t < dauer - 0.05:
        kandidaten = [g for g in grenzen if t + CLIP_MIN <= g <= t + CLIP_MAX]
        ende = min(kandidaten, key=lambda g: abs(g - (t + CLIP_ZIEL))) if kandidaten else min(t + CLIP_ZIEL, dauer)
        if dauer - ende < 1.0:
            ende = dauer
        clips.append((round(t, 3), round(ende, 3)))
        t = ende
    return clips


def mittel_im_fenster(reihe, hz, a, b):
    if not reihe:
        return None
    teil = reihe[int(a * hz): max(int(a * hz) + 1, int(b * hz))]
    return float(np.mean(teil)) if teil else None


def stufe(wert, alle, worte):
    """Ordnet einen Wert relativ zur Verteilung im ganzen Video ein."""
    if wert is None or not alle:
        return None
    q = [np.quantile(alle, x) for x in np.linspace(0, 1, len(worte) + 1)[1:-1]]
    return worte[int(np.searchsorted(q, wert))]


def fakten_fuer_clip(anker, a, b):
    """Gemessene Fakten als kurze Saetze (englisch, weil das Modell so am genauesten liest)."""
    z, daten = [f"Clip length: {b - a:.1f} s."], {}
    schnitte = [round(s - a, 2) for s in anker.get("schnitte", []) if a + 0.05 < s < b - 0.05]
    daten["schnitte"] = [round(s + a, 2) for s in schnitte]
    z.append(f"Hard cuts inside this clip at {', '.join(f'{s:.1f}s' for s in schnitte)}." if schnitte
             else "No hard cut inside this clip.")
    bew = anker.get("bewegung", {})
    e = mittel_im_fenster(bew.get("energie"), bew.get("hz", 10), a, b)
    # feste Schwellen: die Energie ist auf 0..1 normiert, Schnitt-Spitzen wuerden Quantile verzerren
    st = None if e is None else ["almost none", "low", "medium", "high", "very high"][int(np.searchsorted([0.01, 0.05, 0.15, 0.3], e))]
    if st:
        z.append(f"Measured motion level: {st}.")
        daten["bewegung"] = st
    wort = {"ruhig": "calm, hardly any motion", "gleichmaessig": "steady, constant motion",
            "anschwellend": "motion builds up", "abklingend": "motion fades out",
            "stoss_dann_ruhe": "a fast burst of motion, then it stands still",
            "bewegung_dann_stillstand": "motion in the first part, then it comes to a complete standstill",
            "unruhig": "restless, irregular motion"}
    verl = []
    for s, ps in zip(anker["szenen"], anker.get("pro_szene", [])):
        if s["ende"] > a + 0.1 and s["start"] < b - 0.1 and s["dauer"] >= 0.5:
            verl.append(ps.get("verlauf"))
            kam = ps.get("kamera")
            kam = kam if isinstance(kam, str) else (kam or {}).get("art")
            stopp = ""
            en, hz = bew.get("energie") or [], bew.get("hz", 10)
            teil = en[int(s["start"] * hz): int(s["ende"] * hz)]
            if s["dauer"] >= 1.0 and teil and max(teil) >= 0.03:
                aktiv = [i for i, x in enumerate(teil) if x >= 0.2 * max(teil)]
                if (len(teil) - aktiv[-1]) / hz >= 0.5:
                    stopp = f" Motion stops at about {s['start'] + (aktiv[-1] + 1) / hz - a:.1f}s, after that the image is still."
            z.append(f"Shot {max(0, s['start'] - a):.1f}-{min(b, s['ende']) - a:.1f}s: "
                     f"{wort.get(ps.get('verlauf'), ps.get('verlauf'))}; camera: {kam or 'unknown'}.{stopp}")
    daten["verlauf"] = verl
    ton = anker.get("ton")
    if ton:
        l = mittel_im_fenster(ton["lautstaerke"]["wert"], ton["lautstaerke"].get("hz", 10), a, b)
        lst = stufe(l, ton["lautstaerke"]["wert"], ["very quiet", "quiet", "medium", "loud", "very loud"])
        beats = [x for x in ton.get("beats", []) if a <= x < b]
        werte = ton["lautstaerke"]["wert"]
        hz_ton = ton["lautstaerke"].get("hz", 10)
        teil = werte[int(a * hz_ton): max(int(a * hz_ton) + 1, int(b * hz_ton))]
        still = bool(teil) and all(v == 0 for v in teil)
        if still:
            z.append("Audio: silent.")
        elif lst:
            beat_text = (f", {len(beats)} beats at about {ton.get('tempo_bpm') or '?'} BPM"
                         if ton.get("tempo_bpm") or ton.get("beats") else "")
            z.append(f"Audio (you cannot hear it, this is measured): loudness {lst}{beat_text}.")
        gesagt = " ".join(s["text"].strip() for s in ton.get("sprache", []) if s["ende"] > a and s["start"] < b)
        if gesagt:
            z.append(f'Spoken words in this clip: "{gesagt}"')
            daten["sprache"] = gesagt
    return " ".join(z), daten


FELDER = ["PASSIERT", "BEWEGUNG", "GEFUEHL", "ERINNERT", "IDEE"]


def zerlege_felder(text, felder):
    """Split a model answer into the named fields.

    Models often wrap field names in markdown bold, as ``**PASSIERT:**`` or
    ``**PASSIERT**:``; the stars are accepted around the name and the colon,
    both where a field starts and where the previous one ends.
    """
    namen = "|".join(felder)
    aus = {}
    for f in felder:
        m = re.search(
            rf"\*{{0,2}}\s*{f}\s*\*{{0,2}}\s*:\s*\*{{0,2}}\s*(.*?)"
            rf"(?=\n\s*\*{{0,2}}\s*(?:{namen})\s*\*{{0,2}}\s*:|\Z)",
            text, re.S | re.I)
        aus[f.lower()] = re.sub(r"\s+", " ", m.group(1)).strip(" *") if m else ""
    return aus


def zerlege(text):
    aus = zerlege_felder(text, FELDER)
    if not any(aus.values()):
        aus["passiert"] = re.sub(r"\s+", " ", text).strip()
    return aus


KEIN_SCHNITT_RE = re.compile(r"\b(?:kein(?:e|en)?|ohne)\s+(?:einen\s+)?(?:harte[rn]?\s+)?schnitt(?:e|en)?\b")


def widersprueche(e, daten):
    """Markiert Aussagen, die den Messwerten widersprechen."""
    t = (e["passiert"] + " " + e["bewegung"]).lower()
    w = []
    if daten.get("bewegung") in ("high", "very high") and re.search(r"statisch|keine bewegung|unbewegt|steht still|bewegt sich nicht", t) \
            and not re.search(r"dann|danach|anschlie", t):
        w.append("Modell sagt 'keine Bewegung', gemessen ist viel Bewegung.")
    if {"stoss_dann_ruhe", "bewegung_dann_stillstand"} & set(daten.get("verlauf", [])) and re.search(r"langsam|gleichm|allm[aä]hlich|stetig", t) \
            and not re.search(r"schnell|ruckartig|pl[oö]tzlich|sto[sß]", t):
        w.append("Modell sagt 'langsam/gleichmaessig', gemessen ist Bewegung, die abbricht und dann stillsteht.")
    if not daten.get("schnitte") and re.search(r"\bschnitt(e|en)?\b|harter wechsel|schneidet", t) \
            and not KEIN_SCHNITT_RE.search(t):
        w.append("Modell nennt einen Schnitt, gemessen ist keiner in diesem Clip.")
    if daten.get("schnitte") and KEIN_SCHNITT_RE.search(t):
        w.append(f"Modell sagt 'kein Schnitt', gemessen sind {len(daten['schnitte'])}.")
    return w


# ---------------------------------------------------------------- Hauptablauf

def erlebe(video, ausgabe, frage=None, log=print):
    import openvino as ov
    import openvino_genai as ov_genai

    ausgabe = Path(ausgabe)
    anker = json.loads((ausgabe / "anker.json").read_text(encoding="utf-8"))
    v = anker["video"]
    breite, hoehe = zielgroesse(v["breite"], v["hoehe"], LANGE_SEITE)

    profil = PROFIL.read_text(encoding="utf-8").strip() if PROFIL.exists() else ""
    beispiele = json.loads(BEISPIELE.read_text(encoding="utf-8")) if BEISPIELE.exists() else []
    vorbild = ""
    if beispiele:
        vorbild = ("\nSo klingt eine treffende GEFUEHL-Zeile fuer diesen Zuschauer:\n"
                   + "\n".join(f"- {b}" for b in beispiele[-8:]) + "\n")

    t0 = time.time()
    pipe = ov_genai.VLMPipeline(str(MODELL), "GPU")
    log(f"Modell geladen in {time.time() - t0:.0f} s")

    def frag(prompt, frames, fps, temperatur=0.4, tokens=380):
        md = ov_genai.VideoMetadata()
        md.fps = fps
        md.frames_indices = list(range(len(frames)))
        r = pipe.generate(prompt, videos=[ov.Tensor(frames)], videos_metadata=[md], max_new_tokens=tokens,
                          do_sample=True, temperature=temperatur, top_p=0.9, repetition_penalty=1.05)
        return r.texts[0].strip()

    eintraege, bisher = [], []
    for nr, (a, b) in enumerate(baue_clips(anker), 1):
        n = int(min(MAX_FRAMES, max(8, round((b - a) * FPS_CLIP))))
        frames = lies_frames(video, a, b - a, n, breite, hoehe)
        fakten, daten = fakten_fuer_clip(anker, a, b)
        kontext = " ".join(bisher[-3:]) or "(Das ist der Anfang des Videos.)"
        prompt = (
            "Du schaust ein Video, Stueck fuer Stueck, und schreibst mit, wie ein aufmerksamer Mensch es erlebt. "
            f"Das ist der Abschnitt {a:.1f}-{b:.1f} s von {v['dauer']:.1f} s.\n\n"
            f"Bisher gesehen: {kontext}\n\n"
            f"Gemessene Fakten zu diesem Abschnitt (verlaesslich, widersprich ihnen nicht): {fakten}\n"
            + (f"\nDer Zuschauer, fuer den du schreibst: {profil}\n" if profil else "") + vorbild +
            "\nAntworte auf Deutsch in genau diesem Format, jede Zeile hoechstens zwei kurze Saetze:\n"
            "PASSIERT: Was ist zu sehen und was geschieht, in der richtigen Reihenfolge. Nur Sichtbares.\n"
            "BEWEGUNG: Was bewegt sich wie (Richtung, Tempo, Beschleunigung, Schrift, Uebergaenge). Nutze die Messwerte.\n"
            "GEFUEHL: Wie fuehlt sich dieser Moment an, auch im Vergleich zum Abschnitt davor (Erwartung, Ueberraschung, Druck, Ruhe).\n"
            "ERINNERT: Woran erinnert das, welche Gedanken oder Bilder loest es aus. Das darf frei sein.\n"
            "IDEE: Welcher gestalterische Kniff steckt darin, den man uebernehmen koennte.")
        t1 = time.time()
        roh = frag(prompt, frames, n / (b - a))
        e = zerlege(roh)
        e.update({"nr": nr, "start": a, "ende": b, "frames": int(len(frames)), "gemessen": daten,
                  "widerspruch": [], "sekunden": round(time.time() - t1, 1)})
        e["widerspruch"] = widersprueche(e, daten)
        eintraege.append(e)
        bisher.append(f"[{a:.0f}-{b:.0f}s] {e['passiert']}")
        log(f"Clip {nr}: {a:.1f}-{b:.1f}s, {len(frames)} Bilder, {e['sekunden']} s"
            + (f", {len(e['widerspruch'])} Widerspruch" if e["widerspruch"] else ""))

    # Zweiter Durchgang: das ganze Video auf einmal, grob
    n = int(min(32, max(12, round(v["dauer"] * 1.5))))
    b2, h2 = zielgroesse(v["breite"], v["hoehe"], 336)
    frames = lies_frames(video, 0, v["dauer"], n, b2, h2)
    rh = anker.get("schnittrhythmus", {})
    ton = anker.get("ton") or {}
    verlauf = "\n".join(f"[{e['start']:.0f}-{e['ende']:.0f}s] {e['passiert']} | Gefuehl: {e['gefuehl']}" for e in eintraege)
    prompt = (
        f"Du hast dieses Video ({v['dauer']:.1f} s) gerade Stueck fuer Stueck gesehen. Jetzt siehst du es noch einmal als Ganzes.\n\n"
        f"Deine Notizen:\n{verlauf}\n\n"
        f"Gemessen: {rh.get('anzahl', '?')} Schnitte, Schnittrhythmus {rh.get('einschaetzung', '?')}"
        + (f", Musik etwa {ton.get('tempo_bpm')} BPM, {round(100 * ((ton.get('schnitte_auf_beat') or {}).get('anteil') or 0))} % der Schnitte auf dem Beat" if ton.get('tempo_bpm') else ", kein hoerbarer Ton")
        + ".\n" + (f"\nDer Zuschauer: {profil}\n" if profil else "")
        + (f"\nFrage des Zuschauers: {frage}\n" if frage else "") +
        "\nAntworte auf Deutsch in genau diesem Format:\n"
        "BOGEN: Wie ist das Video aufgebaut (Anfang, Steigerung, Hoehepunkt, Ende), in zwei bis drei Saetzen.\n"
        "WENDEPUNKTE: Die zwei bis drei wichtigsten Momente mit ungefaehrer Zeit.\n"
        "STIMMUNG: Die Gesamtstimmung in zwei Saetzen.\n"
        "HANDSCHRIFT: Was macht den Stil dieses Videos aus (Schnitt, Bewegung, Farbe, Schrift).\n"
        + ("ANTWORT: Antwort auf die Frage des Zuschauers.\n" if frage else ""))
    roh = frag(prompt, frames, n / v["dauer"], temperatur=0.5, tokens=450)
    namen = ["BOGEN", "WENDEPUNKTE", "STIMMUNG", "HANDSCHRIFT", "ANTWORT"]
    ganzes = zerlege_felder(roh, namen)
    if not any(ganzes.values()):
        ganzes["bogen"] = roh

    strom = {"modell": MODELL.name, "clips": eintraege, "ganzes": ganzes,
             "sekunden_gesamt": round(time.time() - t0, 1), "profil_genutzt": bool(profil), "beispiele_genutzt": len(beispiele)}
    (ausgabe / "strom.json").write_text(json.dumps(strom, ensure_ascii=False, indent=1), encoding="utf-8")
    del pipe
    return strom


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    s = erlebe(sys.argv[1], sys.argv[2])
    print(json.dumps(s["ganzes"], ensure_ascii=False, indent=1))
