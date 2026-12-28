# Taken from Hoerbild (https://github.com/clean09/hoerbild, MIT license). Only the analysis core: no interface,
# no player, no lyrics download, no networking. Differs from the original: imported as a package, without the drawing/command-line part.
"""
vocals.py – vocals, lyrics and how they interact with the music

Three building blocks:

  1. READING LYRICS
     • LRC          [00:12.34]line of text   (also several timestamps per line,
                    [offset:+250], word timestamps <00:12.50>, [ar:]/[ti:] …)
     • SRT          00:00:12,340 --> 00:00:15,000
     • text with rough times   "0:12 line", "[1:05] line", "1:05 - line"
     • plain text   without times → lines are automatically spread over the
                    places where vocals were detected
     • section markers such as [Chorus], [Strophe 1], [Hook] are kept.

  2. ANALYSING THE VOCALS (no source separation, purely heuristic)
     • voice presence: harmonic energy in the voice band 250 Hz–4 kHz,
       voicedness (pYIN) and syllable rhythm (3–8 Hz modulation)
     • vocal range: fundamental frequency (pYIN) → bass … soprano
     • style and intensity: level in the voice band, formant tilt (pressure),
       roughness, tonality, vibrato → belting, shouting, whispering, rap …

  3. LYRICS-MUSIC SYNERGY
     • lyrics mood from a small German-English vocabulary
       (aggression, sadness, love, joy, strength, provocation …),
       syllable rate, exclamations, capitals, repetitions (hook)
     • if/else rules compare the effect of lyrics, vocals and music.

All thresholds are in readable tables (`_stufe`) or if/else chains.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import librosa

EPS = 1e-12


# --------------------------------------------------------------------------- #
# Helpers (deliberately independent of semantics.py to avoid circular imports)
# --------------------------------------------------------------------------- #
def _r(x, n: int = 2):
    if x is None:
        return None
    x = float(x)
    return round(x, n) if np.isfinite(x) else None


def _stufe(wert: float, tabelle: Sequence[tuple]) -> tuple:
    for zeile in tabelle:
        if wert < zeile[0]:
            return zeile[1:]
    return tabelle[-1][1:]


def _norm(x: float, lo: float, hi: float) -> float:
    return float(min(1.0, max(0.0, (x - lo) / (hi - lo))))


def _mmss(t: float) -> str:
    t = max(0.0, float(t))
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _db(x):
    return 10.0 * np.log10(np.maximum(x, EPS))


# =========================================================================== #
# 1. READING LYRICS
# =========================================================================== #
@dataclass
class LyricLine:
    start: Optional[float]           # seconds (None = not yet known)
    ende: Optional[float]
    text: str
    abschnitt: Optional[str] = None  # e.g. "Chorus" from [Chorus]
    zeit_geschaetzt: bool = False    # True = times distributed/estimated automatically
    woerter: list = field(default_factory=list)  # [(time, word)] from enhanced LRC


@dataclass
class Lyrics:
    zeilen: list[LyricLine]
    format: str                      # "lrc" | "srt" | "text_mit_zeiten" | "text_ohne_zeiten" | "leer"
    meta: dict = field(default_factory=dict)
    quelle: Optional[str] = None

    @property
    def leer(self) -> bool:
        return not any(z.text.strip() for z in self.zeilen)


_LRC_TAG = re.compile(r"\[(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)\]")
_LRC_META = re.compile(r"^\s*\[(ar|ti|al|au|by|offset|length|re|ve|#)\s*:(.*)\]\s*$", re.I)
_LRC_WORD = re.compile(r"<(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)>")
_SRT_TIME = re.compile(r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d+):(\d{2}):(\d{2})[,.](\d{1,3})")
_PLAIN_TIME = re.compile(r"^\s*[\[(]?(\d{1,2}):(\d{2})(?:[.,](\d{1,3}))?[\])]?\s*[-–—:|]?\s*(.*)$")
_SECTION = re.compile(r"^\s*[\[(]\s*([A-Za-zÄÖÜäöüß][^\]\)]{0,40})[\])]\s*$")


def _sek(mm: str, ss: str) -> float:
    ss = ss.replace(":", ".")
    return int(mm) * 60 + float(ss)


def _lies_datei(pfad: Path) -> str:
    roh = Path(pfad).read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            text = roh.decode(enc)
            if enc == "utf-16" and "\x00" in text:
                continue
            return text
        except UnicodeDecodeError:
            continue
    return roh.decode("utf-8", errors="replace")


def silben(text: str) -> int:
    """Rough syllable count: count vowel groups (German and English)."""
    w = re.findall(r"[a-zäöüßéèáàíóú]+", text.lower())
    n = 0
    for wort in w:
        g = re.findall(r"[aeiouyäöüéèáàíóú]+", wort)
        k = len(g)
        if wort.endswith("e") and k > 1 and re.search(r"[^aeiouy]e$", wort) and not wort.endswith("le"):
            k -= 0  # a German final "e" is usually a syllable → do not subtract
        n += max(1, k)
    return n


def parse_lyrics(text: str, quelle: Optional[str] = None) -> Lyrics:
    """Detects the format automatically and returns lines with (possibly empty) times."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    roh = [z for z in text.split("\n")]
    if not any(z.strip() for z in roh):
        return Lyrics([], "leer", quelle=quelle)

    # ---------- SRT
    if _SRT_TIME.search(text):
        zeilen, meta = [], {}
        bloecke = re.split(r"\n\s*\n", text.strip())
        for b in bloecke:
            m = _SRT_TIME.search(b)
            if not m:
                continue
            g = [int(x) for x in m.groups()]
            t0 = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 10 ** len(m.group(4))
            t1 = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 10 ** len(m.group(8))
            inhalt = " ".join(l.strip() for l in b[m.end():].split("\n") if l.strip())
            inhalt = re.sub(r"<[^>]+>", "", inhalt)
            if inhalt:
                zeilen.append(LyricLine(t0, t1, inhalt))
        return Lyrics(sorted(zeilen, key=lambda z: z.start), "srt", meta, quelle)

    # ---------- LRC
    if sum(1 for z in roh if _LRC_TAG.match(z.strip())) >= 1:
        meta, eintraege, abschnitt = {}, [], None
        offset = 0.0
        for z in roh:
            s = z.strip()
            mm = _LRC_META.match(s)
            if mm:
                k, v = mm.group(1).lower(), mm.group(2).strip()
                meta[k] = v
                if k == "offset":
                    try:
                        offset = float(v) / 1000.0  # ms; positive = text earlier
                    except ValueError:
                        pass
                continue
            sec = _SECTION.match(s)
            if sec and not _LRC_TAG.match(s):
                abschnitt = sec.group(1).strip()
                continue
            tags = list(_LRC_TAG.finditer(s))
            if not tags:
                # line without a timestamp between "anchor" lines → time gets interpolated
                if s:
                    eintraege.append((None, s, abschnitt, []))
                continue
            inhalt = s[tags[-1].end():].strip() if tags else s
            woerter = [(_sek(a, b), "") for a, b in _LRC_WORD.findall(inhalt)]
            if woerter:
                teile = _LRC_WORD.split(inhalt)
                woerter = []
                for i in range(1, len(teile) - 2, 3):
                    woerter.append((_sek(teile[i], teile[i + 1]), teile[i + 2].strip()))
                inhalt = _LRC_WORD.sub("", inhalt).strip()
            # section marker directly in the line, e.g. [00:12.00][Chorus]
            sec2 = _SECTION.match(inhalt)
            if sec2:
                abschnitt = sec2.group(1).strip()
                inhalt = ""
            for t in tags:
                t0 = max(0.0, _sek(t.group(1), t.group(2)) - offset)
                eintraege.append((t0, inhalt, abschnitt, woerter))
        geschaetzt = [e[0] is None for e in eintraege]
        if any(geschaetzt):
            # mixed: keep the order of the file, interpolate missing times
            zeiten = _interpoliere_anker([e[0] for e in eintraege], [e[1] for e in eintraege])
            eintraege = [(z, *e[1:]) for z, e in zip(zeiten, eintraege)]
        else:
            order = sorted(range(len(eintraege)), key=lambda i: eintraege[i][0])
            eintraege = [eintraege[i] for i in order]
            geschaetzt = [False] * len(eintraege)
        zeilen = []
        for i, (t0, inhalt, ab, woe) in enumerate(eintraege):
            if not inhalt:
                continue  # empty timestamp = instrumental break (only ends the previous line)
            nxt = next((eintraege[j][0] for j in range(i + 1, len(eintraege))
                        if eintraege[j][0] > t0), None)
            zeilen.append(LyricLine(t0, _schaetze_ende(t0, nxt, inhalt), inhalt, ab, geschaetzt[i], woe))
        return Lyrics(zeilen, "lrc", meta, quelle)

    # ---------- text with rough times
    zeitzeilen = [z for z in roh if z.strip() and _PLAIN_TIME.match(z) and _PLAIN_TIME.match(z).group(4)]
    if len(zeitzeilen) >= max(2, 0.3 * sum(1 for z in roh if z.strip())):
        eintraege, abschnitt = [], None
        for z in roh:
            s = z.strip()
            if not s:
                continue
            sec = _SECTION.match(s)
            if sec:
                abschnitt = sec.group(1).strip()
                continue
            m = _PLAIN_TIME.match(s)
            if m and m.group(4):
                t0 = int(m.group(1)) * 60 + int(m.group(2)) + (float("0." + m.group(3)) if m.group(3) else 0)
                eintraege.append([t0, m.group(4).strip(), abschnitt])
            elif eintraege:
                eintraege[-1][1] += " / " + s  # append a continuation line without a time
        eintraege.sort(key=lambda e: e[0])
        zeilen = []
        for i, (t0, inhalt, ab) in enumerate(eintraege):
            nxt = eintraege[i + 1][0] if i + 1 < len(eintraege) else None
            zeilen.append(LyricLine(t0, _schaetze_ende(t0, nxt, inhalt), inhalt, ab))
        return Lyrics(zeilen, "text_mit_zeiten", {}, quelle)

    # ---------- plain text without times
    zeilen, abschnitt = [], None
    for z in roh:
        s = z.strip()
        if not s:
            continue
        sec = _SECTION.match(s)
        if sec:
            abschnitt = sec.group(1).strip()
            continue
        zeilen.append(LyricLine(None, None, s, abschnitt, True))
    return Lyrics(zeilen, "text_ohne_zeiten", {}, quelle)


RAP_SILBEN_PRO_S = 4.0  # assumption before the first / after the last anchor


def _interpoliere_anker(zeiten: list, texte: list) -> list[float]:
    """Fills missing times (None) between set anchors in proportion to the
    syllable count. Before the first and after the last anchor the times are
    estimated with an average syllable rate."""
    n = len(zeiten)
    syl = [max(1, silben(t)) if t else 0 for t in texte]
    anker = [i for i, z in enumerate(zeiten) if z is not None]
    out = list(zeiten)
    # between two anchors: split the time from anchor a to b by syllables
    for a, b in zip(anker[:-1], anker[1:]):
        if b - a < 2:
            continue
        gesamt = sum(syl[a:b]) or 1
        kum = 0
        for i in range(a + 1, b):
            kum += syl[i - 1]
            out[i] = zeiten[a] + (zeiten[b] - zeiten[a]) * kum / gesamt
    # backwards before the first anchor
    if anker:
        t = zeiten[anker[0]]
        for i in range(anker[0] - 1, -1, -1):
            t -= syl[i] / RAP_SILBEN_PRO_S + 0.3
            out[i] = max(0.0, t)
        t = zeiten[anker[-1]]
        for i in range(anker[-1] + 1, n):
            t += syl[i - 1] / RAP_SILBEN_PRO_S + 0.3
            out[i] = t
    else:
        t = 0.0
        for i in range(n):
            out[i] = t
            t += syl[i] / RAP_SILBEN_PRO_S + 0.3
    return [float(x) for x in out]


def _schaetze_ende(t0: float, naechste: Optional[float], text: str) -> float:
    """Line end: the next line, but no later than singing it takes.
    This keeps long instrumental breaks from being counted to the previous line."""
    gesang = max(2.5, silben(text) / 2.2 + 1.0)  # generous: 2.2 syllables/s + 1 s
    if naechste is None:
        return t0 + gesang
    return min(naechste, t0 + gesang) if naechste > t0 else t0 + 0.5


def lade_lyrics(pfad: Path) -> Lyrics:
    pfad = Path(pfad)
    if not pfad.is_file():
        raise FileNotFoundError(f"Lyrics file not found: {pfad}")
    return parse_lyrics(_lies_datei(pfad), quelle=pfad.name)


def finde_passende_lyrics(audio: Path) -> Optional[Path]:
    """Looks next to the audio file for an .lrc/.srt/.txt of the same name."""
    audio = Path(audio)
    for ext in (".lrc", ".srt", ".txt"):
        p = audio.with_suffix(ext)
        if p.is_file():
            return p
    return None


def verteile_ohne_zeiten(ly: Lyrics, gesang_aktiv: np.ndarray, zeiten: np.ndarray,
                         dauer: float) -> None:
    """Spreads lines without timestamps, in proportion to the syllable count, over
    the stretches with detected vocals (without vocals: over the whole song)."""
    zeilen = [z for z in ly.zeilen if z.start is None]
    if not zeilen:
        return
    aktiv = gesang_aktiv.astype(float)
    if aktiv.sum() < 0.05 * len(aktiv):
        aktiv = np.ones_like(aktiv)
        rand = int(0.05 * len(aktiv))
        aktiv[:rand] = 0
        aktiv[len(aktiv) - rand:] = 0
    kum = np.cumsum(aktiv)
    gesamt = kum[-1]
    gewichte = np.array([max(1, silben(z.text)) for z in zeilen], dtype=float)
    grenzen = np.concatenate([[0], np.cumsum(gewichte) / gewichte.sum() * gesamt])

    def zeit_bei(k):
        i = int(np.searchsorted(kum, k, side="left"))
        return float(zeiten[min(i, len(zeiten) - 1)])

    for z, a, b in zip(zeilen, grenzen[:-1], grenzen[1:]):
        z.start = zeit_bei(a + 0.5)
        z.ende = max(z.start + 0.5, min(zeit_bei(b), z.start + max(3.0, silben(z.text) / 2.2 + 1.5)))
        z.zeit_geschaetzt = True
        z.ende = min(z.ende, dauer)


# =========================================================================== #
# 2. TEXT ANALYSIS (vocabulary heuristic)
# =========================================================================== #
# Entries ending in * are prefixes, otherwise exact words. German + English.
WORTSCHATZ = {
    "aggression": ["hass*", "wut*", "wütend*", "zorn*", "kampf*", "kämpf*", "krieg*", "blut*", "töte*",
                   "tot", "mord*", "waffe*", "knarre*", "schlag*", "fick*", "scheiß*", "scheis*", "fuck*",
                   "shit", "damn", "bitch*", "hate*", "fight*", "kill*", "war", "blood*", "gun*", "rage*",
                   "burn*", "brenn*", "zerstör*", "destroy*", "angst*", "feind*", "enemy", "attack*", "angriff*",
                   "gift*", "rache*", "revenge*", "schrei*", "scream*", "hölle", "hell"],
    "trauer": ["traurig*", "träne*", "wein*", "allein*", "einsam*", "schmerz*", "vermiss*", "verlor*",
               "verlier*", "kalt", "kälte", "leer", "leere", "sad*", "cry*", "tear*", "alone", "lonely",
               "pain*", "miss", "missing", "lost", "broken", "zerbroch*", "sterb*", "die", "dying", "grab*",
               "abschied*", "goodbye", "sorry", "regen", "rain*", "dunkel*", "dark*", "nie wieder", "never"],
    "liebe": ["lieb*", "herz*", "kuss", "küss*", "baby", "babe", "schatz*", "love*", "heart*", "kiss*",
              "darling", "honey", "zärtlich*", "umarm*", "hug*", "für immer", "forever", "together", "zusammen"],
    "freude": ["glück*", "froh*", "lach*", "tanz*", "party*", "feier*", "sonne*", "freu*", "happy", "dance*",
               "smile*", "sun", "sunshine", "shine*", "fun", "celebrat*", "spaß", "spass", "frei", "free*",
               "leben", "life", "alive", "lebendig*", "sommer*", "summer*", "jubel*", "yeah", "juhu"],
    "staerke": ["stark*", "king*", "queen*", "boss*", "geld*", "money", "cash*", "star*", "gewinn*", "win*",
                "rich*", "reich", "best*", "champion*", "macht*", "power*", "erfolg*", "success*",
                "poppstar*", "popstar*", "superstar*", "legend*", "ikone*", "icon*", "nummer eins", "number one"],
    "provokation": ["sex*", "geil*", "nackt*", "körper*", "bett*", "sexy", "naked", "body", "bed", "hure*",
                    "slut*", "titten*", "arsch*", "ass", "kink*", "pussy*", "schwanz*", "dick*", "porno*", "facesitting*"],
    "zweifel": ["warum", "wieso", "weshalb", "vielleicht", "why", "maybe", "frage*", "question*", "zweifel*",
                "doubt*", "weiß nicht", "don't know", "egal", "whatever", "irgendwie"],
}
THEMEN_NAMEN = {
    "aggression": "aggression/anger/conflict", "trauer": "sadness/loss/loneliness",
    "liebe": "love/affection", "freude": "joy/celebration/zest for life",
    "staerke": "strength/self-confidence/status", "provokation": "physicality/provocation",
    "zweifel": "doubt/questions/uncertainty",
}
_POSITIV = {"liebe": 1.0, "freude": 1.0, "staerke": 0.6}
_NEGATIV = {"aggression": 0.8, "trauer": 1.0, "zweifel": 0.4}
_ERREGEND = {"aggression": 1.0, "freude": 0.7, "staerke": 0.6, "provokation": 0.6}


def _normalisiere(s: str) -> str:
    return unicodedata.normalize("NFC", s.lower())


def _treffer(text: str) -> dict:
    t = _normalisiere(text)
    tokens = re.findall(r"[a-zäöüß']+", t)
    zaehl = {k: 0 for k in WORTSCHATZ}
    for kat, liste in WORTSCHATZ.items():
        for e in liste:
            if " " in e:  # multi-word expression
                zaehl[kat] += t.count(e)
            elif e.endswith("*"):
                p = e[:-1]
                zaehl[kat] += sum(1 for w in tokens if w.startswith(p))
            else:
                zaehl[kat] += sum(1 for w in tokens if w == e)
    return zaehl


def analysiere_text(zeilen: list[LyricLine], dauer_gesungen: float,
                    hooks: set[str]) -> dict:
    text = " ".join(z.text for z in zeilen)
    woerter = re.findall(r"[A-Za-zÄÖÜäöüß']+", text)
    n_w = len(woerter)
    n_s = silben(text)
    treffer = _treffer(text)
    ausrufe = text.count("!")
    fragen = text.count("?")
    gross = sum(1 for w in woerter if len(w) > 2 and w.isupper()) / max(n_w, 1)
    toks = [_normalisiere(w) for w in woerter]
    ich = sum(t in ("ich", "mich", "mir", "mein", "meine", "i", "me", "my", "i'm") for t in toks)
    du = sum(t in ("du", "dich", "dir", "dein", "deine", "you", "your", "you're") for t in toks)
    wir = sum(t in ("wir", "uns", "unser", "unsere", "we", "us", "our") for t in toks)
    silbenrate = n_s / dauer_gesungen if dauer_gesungen > 0.5 else None

    pos = sum(treffer[k] * g for k, g in _POSITIV.items())
    neg = sum(treffer[k] * g for k, g in _NEGATIV.items())
    erreg = sum(treffer[k] * g for k, g in _ERREGEND.items())
    valenz = 0.5 + 0.5 * (pos - neg) / max(pos + neg, 2.0)
    erregung = (0.3 + 0.5 * _norm(erreg / max(n_w, 1) * 20, 0, 1.5)
                + 0.15 * _norm(ausrufe, 0, 3) + 0.15 * _norm(gross, 0, 0.5)
                + (0.15 * _norm(silbenrate, 2.5, 6.5) if silbenrate else 0))
    erregung = float(min(1.0, erregung))

    themen = [THEMEN_NAMEN[k] for k, v in sorted(treffer.items(), key=lambda kv: -kv[1]) if v > 0][:3]
    hook_zeilen = [z.text for z in zeilen if _schluessel(z.text) in hooks]
    if du > ich and du > wir:
        perspektive = "addresses someone (du/you)"
    elif wir > ich:
        perspektive = "collective (we) – community, sing-along"
    elif ich > 0:
        perspektive = "first-person perspective – personal, confessional"
    else:
        perspektive = "narrative/impersonal"

    vortrag = None
    if silbenrate is not None:
        vortrag = _stufe(silbenrate, [
            (1.5, "very few syllables – long held notes, sustained"),
            (3.0, "text density typical of singing"),
            (4.5, "dense lyrics – sing-speak or fast singing"),
            (6.5, "very dense lyrics – typical of rap"),
            (np.inf, "extremely fast syllable stream – double-time rap"),
        ])[0]

    return {"woerter": n_w, "silben": n_s, "silben_pro_s": silbenrate, "treffer": treffer,
            "themen": themen, "valenz": float(valenz), "erregung": erregung,
            "ausrufe": ausrufe, "fragen": fragen, "grossschrift_anteil": gross,
            "perspektive": perspektive, "hook_zeilen": hook_zeilen, "vortragsdichte": vortrag}


def _schluessel(text: str) -> str:
    return re.sub(r"[^a-zäöüß0-9 ]", "", _normalisiere(text)).strip()


def finde_hooks(ly: Lyrics) -> dict[str, int]:
    zaehl = {}
    for z in ly.zeilen:
        k = _schluessel(z.text)
        if len(k) >= 4:
            zaehl[k] = zaehl.get(k, 0) + 1
    return {k: v for k, v in zaehl.items() if v >= 2}


def beschreibe_text_wirkung(t: dict) -> str:
    v, e = t["valenz"], t["erregung"]
    if not t["woerter"]:
        return "no lyrics"
    if e >= 0.6 and v < 0.45:
        return "charged-negative: angry, confrontational, provocative"
    if e >= 0.6 and v >= 0.55:
        return "charged-positive: celebratory, confident, euphoric"
    if e >= 0.6:
        return "energetic and provocative, emotionally ambivalent"
    if v < 0.4:
        return "reflective-negative: sad, vulnerable, resigned"
    if v > 0.6:
        return "calm-positive: tender, content, hopeful"
    return "neutral to narrative"


# =========================================================================== #
# 3. VOCAL ANALYSIS
# =========================================================================== #
STIMMLAGEN = [
    # upper limit in Hz, name, description
    (98,   "deep bass", "very low, sonorous, rumbling"),
    (131,  "bass/baritone", "low, dark, full"),
    (175,  "baritone/low tenor", "warm, low middle register (low male or very low female voice)"),
    (233,  "tenor/alto", "middle register – tenor or low female voice"),
    (311,  "high tenor/mezzo-soprano", "bright middle register"),
    (440,  "soprano", "high, bright register"),
    (np.inf, "very high soprano/head voice", "very high – head voice, falsetto or whistle register"),
]


@dataclass
class GesangsKurven:
    """Frame curves (same grid as the other features)."""
    f0: np.ndarray            # Hz, NaN if unvoiced
    stimmhaft: np.ndarray     # 0..1 (pYIN)
    stimmband_anteil: np.ndarray  # harmonic energy 250–4000 Hz / total harmonic
    silbenmodulation: np.ndarray  # 0..1: share of 3–8 Hz modulation in the voice band
    praesenz: np.ndarray      # 0..1 combined score
    aktiv: np.ndarray         # bool, smoothed
    stimmband_db: np.ndarray  # harmonic level in the voice band (dB, relative)
    neigung_db: np.ndarray    # energy 2–4 kHz minus 300–1000 Hz (pressure/presence)
    rauheit: np.ndarray       # percussive/(harm+perc) in the voice band: breathiness, roughness
    referenz: dict = field(default_factory=dict)


def gesangs_kurven(m) -> GesangsKurven:
    """m is a semantics._Messungen object (stft_h, S bands, rms …)."""
    sr, hop, T = m.sr, m.hop, m.T
    freqs = m.freqs

    # --- harmonic part in the voice band
    Hp = np.abs(m.stft_h[:, :T]) ** 2
    vb = (freqs >= 250) & (freqs <= 4000)
    h_vb = Hp[vb].sum(axis=0)
    h_all = Hp[freqs >= 150].sum(axis=0) + EPS  # without bass/808, which would otherwise mask everything
    stimmband_anteil = h_vb / h_all
    stimmband_db = _db(h_vb)

    # --- formant tilt (whole spectrum)
    neigung = _db(m.e_2k_4k) - _db(m.e_300_1k)

    # --- roughness/breathiness in the voice band
    rauheit = m.vb_p / (m.vb_p + m.vb_h + EPS)

    # --- syllable rhythm: modulation of the voice-band envelope at 3–8 Hz
    fr = sr / hop
    env = _db(m.vb_h + m.vb_p)
    env = env - np.median(env)
    win = int(round(2.0 * fr))
    step = max(1, int(round(0.25 * fr)))
    mod = np.zeros(T)
    if T > win:
        fft_f = np.fft.rfftfreq(win, d=1 / fr)
        band = (fft_f >= 3) & (fft_f <= 8)
        breit = (fft_f >= 0.5) & (fft_f <= min(20, fr / 2))
        han = np.hanning(win)
        mitten, werte = [], []
        for a in range(0, T - win, step):
            seg = env[a:a + win]
            seg = (seg - seg.mean()) * han
            p = np.abs(np.fft.rfft(seg)) ** 2
            werte.append(p[band].sum() / (p[breit].sum() + EPS))
            mitten.append(a + win // 2)
        if mitten:
            mod = np.interp(np.arange(T), mitten, werte)

    # --- fundamental frequency with pYIN on the harmonic signal (11 kHz is enough)
    # harmonic part without deep bass (< 150 Hz): otherwise pYIN only "hears" the bassline
    H_hp = m.stft_h.copy()
    H_hp[freqs < 150] = 0
    y_h = librosa.istft(H_hp, hop_length=hop, length=len(m.y))
    sr_v = 11025
    y_v = librosa.resample(y_h, orig_sr=sr, target_sr=sr_v)
    hop_v = max(64, int(round(hop * sr_v / sr)))
    f0, _, vprob = librosa.pyin(y_v, fmin=80, fmax=1000, sr=sr_v, frame_length=1024,
                                hop_length=hop_v, center=True,
                                resolution=getattr(m, "pyin_resolution", 0.1))
    t_v = librosa.times_like(vprob, sr=sr_v, hop_length=hop_v)
    idx = np.clip(np.searchsorted(t_v, m.times), 0, len(t_v) - 1)
    f0 = f0[idx]
    vprob = np.nan_to_num(vprob[idx])

    # --- presence score
    # Weighting calibrated on pop/rap productions: syllable rhythm is the most robust
    # voice feature in a full mix; voicedness and voice-band share support it.
    praesenz = (0.50 * np.clip((mod - 0.30) / 0.30, 0, 1)
                + 0.25 * np.clip((vprob - 0.05) / 0.35, 0, 1)
                + 0.25 * np.clip((stimmband_anteil - 0.40) / 0.40, 0, 1))
    # quiet passages cannot carry a voice
    praesenz *= np.clip((m.rms_db + 50) / 15, 0, 1)
    k = max(1, int(round(0.5 * fr)))
    praesenz = np.convolve(praesenz, np.ones(k) / k, mode="same")
    aktiv = praesenz >= 0.40
    # close short gaps / remove short islands (0.3 s)
    aktiv = _morph(aktiv, int(round(0.3 * fr)))

    f0 = np.where(aktiv & (vprob > 0.3), f0, np.nan)
    ref = {
        "stimmband_db_median": float(np.median(stimmband_db[aktiv])) if aktiv.any() else float(np.median(stimmband_db)),
        "neigung_median": float(np.median(neigung[aktiv])) if aktiv.any() else float(np.median(neigung)),
        "f0_median": float(np.nanmedian(f0)) if np.isfinite(f0).any() else None,
    }
    return GesangsKurven(f0, vprob, stimmband_anteil, mod, praesenz, aktiv,
                         stimmband_db, neigung, rauheit, ref)


def _morph(b: np.ndarray, k: int) -> np.ndarray:
    """Closes gaps < k frames and removes islands < k frames."""
    if k <= 1:
        return b
    b = b.copy()
    for wert in (False, True):  # first fill gaps (False), then delete islands (True)
        i = 0
        while i < len(b):
            if b[i] == wert:
                j = i
                while j < len(b) and b[j] == wert:
                    j += 1
                if j - i < k and i > 0 and j < len(b):
                    b[i:j] = not wert
                i = j
            else:
                i += 1
    return b


def _laeufe(maske: np.ndarray) -> list[tuple[int, int]]:
    out, i = [], 0
    while i < len(maske):
        if maske[i]:
            j = i
            while j < len(maske) and maske[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def messe_gesang(g: GesangsKurven, sl: slice, fr: float) -> dict:
    """Measurements for one section."""
    akt = g.aktiv[sl]
    anteil = float(akt.mean()) if akt.size else 0.0
    f0 = g.f0[sl]
    gueltig = np.isfinite(f0)
    res = {"praesenz_score": float(g.praesenz[sl].mean()), "gesangsanteil": anteil,
           "f0_median": None, "f0_p10": None, "f0_p90": None, "ambitus_st": None,
           "tonwechsel_cent": None, "legato_anteil": None, "vibrato_anteil": None,
           "pegel_rel_db": None, "neigung_db": None, "rauheit": None,
           "silbenmodulation": float(g.silbenmodulation[sl][akt].mean()) if akt.any() else None}
    if akt.any():
        res["pegel_rel_db"] = float(np.median(g.stimmband_db[sl][akt]) - g.referenz["stimmband_db_median"])
        res["neigung_db"] = float(np.median(g.neigung_db[sl][akt]))
        res["rauheit"] = float(np.median(g.rauheit[sl][akt]))
    if gueltig.sum() >= 10:
        f = f0[gueltig]
        res["f0_median"] = float(np.median(f))
        res["f0_p10"], res["f0_p90"] = float(np.percentile(f, 10)), float(np.percentile(f, 90))
        res["ambitus_st"] = float(12 * np.log2(res["f0_p90"] / res["f0_p10"]))
        cents = 1200 * np.log2(np.where(gueltig, f0, np.nan) / 440.0)
        d = np.abs(np.diff(cents))
        d = d[np.isfinite(d)]
        res["tonwechsel_cent"] = float(np.median(d)) if d.size else None
        laeufe = _laeufe(gueltig)
        lang = [(a, b) for a, b in laeufe if (b - a) / fr >= 0.35]
        res["legato_anteil"] = float(sum(b - a for a, b in lang) / max(gueltig.sum(), 1))
        # vibrato: 4–8 Hz pitch oscillation, 15–150 cents deep, in runs ≥ 0.5 s
        vib, gepr = 0, 0
        for a, b in laeufe:
            if (b - a) / fr < 0.5:
                continue
            c = cents[a:b]
            c = c - np.polyval(np.polyfit(np.arange(len(c)), c, 1), np.arange(len(c)))
            p = np.abs(np.fft.rfft(c * np.hanning(len(c)))) ** 2
            fq = np.fft.rfftfreq(len(c), d=1 / fr)
            band = (fq >= 4) & (fq <= 8)
            gepr += 1
            tiefe = 2 * np.std(c)
            if band.any() and p[band].max() > 0.5 * p[1:].max() and 15 <= tiefe <= 150:
                vib += 1
        res["vibrato_anteil"] = vib / gepr if gepr else None
    return res


def beschreibe_stimmlage(f0: float) -> tuple[str, str]:
    name, text = _stufe(f0, STIMMLAGEN)
    return name, text


def beschreibe_gesang(g: dict, f0_song: Optional[float], hat_text: bool) -> dict:
    """if/else rules: measurements → vocal range, style, intensity, overall sentence."""
    if g["gesangsanteil"] < 0.15 and not hat_text:
        return {"vorhanden": False, "gesangs_charakter": "No vocals detected – instrumental section.",
                "praesenz": "no voice detectable"}

    if g["gesangsanteil"] < 0.15:
        return {"vorhanden": True,
                "gesangs_charakter": "Vocals present according to the lyrics, but barely measurable in the audio "
                                     "(voice deep in the mix, very short, or inaccurate timestamps).",
                "praesenz": "voice only according to lyrics", "messwerte": {"gesangsanteil": _r(g["gesangsanteil"])}}

    praesenz = _stufe(g["gesangsanteil"], [
        (0.15, "voice barely there or only occasional (ad-libs, interjections)"),
        (0.40, "voice present at times"),
        (0.70, "voice present for long stretches"),
        (np.inf, "voice in the foreground throughout"),
    ])[0]

    # ---- vocal range
    if g["f0_median"]:
        lage, lage_text = beschreibe_stimmlage(g["f0_median"])
        note = librosa.hz_to_note(g["f0_median"], unicode=False)
        relativ = None
        if f0_song:
            st = 12 * np.log2(g["f0_median"] / f0_song)
            relativ = _stufe(st, [(-3, "lower than usual in this song"), (-1, "slightly lower than usual"),
                                  (1, "in the usual register"), (3, "slightly higher than usual"),
                                  (np.inf, "clearly higher than usual – heightened urgency")])[0]
    else:
        lage, lage_text, note, relativ = "undetermined", "pitch not reliably measurable", None, None

    # ---- speech-like or sung?
    sprech = False
    if g["tonwechsel_cent"] is not None and g["legato_anteil"] is not None:
        sprech = (g["legato_anteil"] < 0.30) or (g["tonwechsel_cent"] > 35)
    elif g["silbenmodulation"] is not None:
        sprech = g["silbenmodulation"] > 0.35
    if g["silbenmodulation"] is not None and g["silbenmodulation"] > 0.45:
        sprech = True

    pegel = g["pegel_rel_db"] if g["pegel_rel_db"] is not None else 0.0
    neigung = g["neigung_db"] if g["neigung_db"] is not None else -10.0
    rau = g["rauheit"] if g["rauheit"] is not None else 0.3
    hoch = g["f0_median"] is not None and f0_song is not None and g["f0_median"] > f0_song * 1.12
    laut = pegel > 2.5
    leise = pegel < -4
    druck = neigung > -6
    rauh = rau > 0.45

    # ---- style (plain if/else chain)
    if sprech:
        if laut and (druck or rauh):
            stil = "aggressive shouting style – forceful, combative rap"
        elif leise and rauh:
            stil = "intimate whispering/murmuring – breathy sing-speak"
        elif leise:
            stil = "soft, laid-back sing-speak"
        elif druck:
            stil = "confident, present rap with bite"
        else:
            stil = "rhythmic rap/sing-speak"
    else:
        if laut and hoch and druck:
            stil = "powerful, emotional belting"
        elif laut and rauh:
            stil = "rough, yelled vocals (shouting/screaming)"
        elif leise and rauh:
            stil = "intimate whisper – breathy, very close vocals"
        elif leise:
            stil = "soft, restrained vocals"
        elif g["vibrato_anteil"] and g["vibrato_anteil"] > 0.3:
            stil = "sustained, expressive vocals with vibrato"
        elif druck:
            stil = "clear, present vocals"
        else:
            stil = "smooth, melodic vocals"

    # ---- emotional intensity 0..1
    teile = [_norm(pegel, -8, 6), _norm(neigung, -16, 0), _norm(rau, 0.2, 0.6)]
    if g["f0_median"] and f0_song:
        teile.append(_norm(12 * np.log2(g["f0_median"] / f0_song), -3, 7))
    if g["ambitus_st"] is not None:
        teile.append(_norm(g["ambitus_st"], 3, 14))
    intens = float(np.mean(teile))
    intens_text = _stufe(intens, [
        (0.25, "restrained, calm"),
        (0.45, "heartfelt, controlled"),
        (0.60, "insistent, committed"),
        (0.75, "very intense, passionate"),
        (np.inf, "maximum emotional urgency"),
    ])[0]

    ambitus = None
    if g["ambitus_st"] is not None:
        ambitus = _stufe(g["ambitus_st"], [
            (4, "very narrow pitch range – monotone, close to speech"),
            (8, "narrow pitch range"),
            (12, "medium pitch range"),
            (19, "wide pitch range (over an octave)"),
            (np.inf, "very wide pitch range – virtuosic leaps"),
        ])[0]
    klang = []
    if rauh:
        klang.append("rough/breathy")
    if druck:
        klang.append("present and forward")
    elif neigung < -14:
        klang.append("soft, dark timbre")
    if g["vibrato_anteil"] and g["vibrato_anteil"] > 0.3:
        klang.append("with vibrato")

    lage_satz = lage[0].upper() + lage[1:] if lage != "undetermined" else "Voice"
    satz = f"{lage_satz}{f' (around {note})' if note else ''}, {stil} – {intens_text}"
    if relativ and relativ != "in the usual register":
        satz += f"; {relativ}"
    return {
        "vorhanden": True,
        "gesangs_charakter": satz + ".",
        "praesenz": praesenz,
        "stimmlage": {"name": lage, "beschreibung": lage_text, "mittlerer_ton": note,
                      "relativ_im_song": relativ},
        "vortragsart": "speech-like (rap/sing-speak)" if sprech else "sung (pitches held)",
        "stil": stil,
        "emotionale_intensitaet": {"wert_0_1": _r(intens), "beschreibung": intens_text},
        "tonumfang": ambitus,
        "klangfarbe": ", ".join(klang) if klang else "neutral",
        "messwerte": {
            "gesangsanteil": _r(g["gesangsanteil"]), "praesenz_score": _r(g["praesenz_score"]),
            "f0_median_hz": _r(g["f0_median"], 1), "f0_p10_hz": _r(g["f0_p10"], 1),
            "f0_p90_hz": _r(g["f0_p90"], 1), "ambitus_halbtoene": _r(g["ambitus_st"], 1),
            "tonhoehen_aenderung_cent_pro_frame": _r(g["tonwechsel_cent"], 1),
            "legato_anteil": _r(g["legato_anteil"]), "vibrato_anteil": _r(g["vibrato_anteil"]),
            "stimmband_pegel_rel_db": _r(g["pegel_rel_db"], 1),
            "formant_neigung_db": _r(g["neigung_db"], 1), "rauheit_0_1": _r(g["rauheit"]),
            "silbenmodulation_0_1": _r(g["silbenmodulation"]),
        },
        "hinweis": "Estimated without source separation – instruments in the voice range can affect the values.",
    }


# =========================================================================== #
# 4. LYRICS-MUSIC SYNERGY
# =========================================================================== #
def text_musik_synergie(musik_valenz: float, musik_erregung: float,
                        gesang: dict, text: Optional[dict], rolle: str,
                        tempo: float) -> dict:
    """Compares what music, voice and lyrics each express."""
    hat_gesang = gesang.get("vorhanden", False)
    hat_text = bool(text and text["woerter"])
    g_int = gesang.get("emotionale_intensitaet", {}).get("wert_0_1") or 0.0
    aspekte = []

    if not hat_gesang and not hat_text:
        return {"beschreibung": "Instrumental section – the music carries the emotion alone.",
                "einzelaspekte": [], "uebereinstimmung_0_1": None}

    m_hoch, m_ruhig = musik_erregung >= 0.6, musik_erregung < 0.42
    m_pos, m_neg = musik_valenz >= 0.55, musik_valenz < 0.45

    if hat_text:
        t_hoch, t_ruhig = text["erregung"] >= 0.6, text["erregung"] < 0.42
        t_pos, t_neg = text["valenz"] >= 0.58, text["valenz"] < 0.42
        agg = text["treffer"].get("aggression", 0) > 0

        # ---- main rule (if/else)
        if m_hoch and t_hoch and agg:
            haupt = "The music underlines the aggression of the lyrics – beat and words hit the same note."
        elif m_hoch and t_hoch and t_pos:
            haupt = "Music and lyrics celebrate together – euphoric unity, a party or anthem moment."
        elif m_hoch and t_hoch:
            haupt = "High-energy music and charged lyrics reinforce each other."
        elif m_hoch and t_neg:
            haupt = ("Contrast: energetic, danceable music carries sad or bitter lyrics – "
                     "bittersweet, defiant or ironic (\"sad banger\").")
        elif m_ruhig and g_int >= 0.6:
            haupt = "Strong emotional tension between a calm foundation and expressive vocals."
        elif m_ruhig and t_neg:
            haupt = "Music and lyrics deepen the melancholy together – calm, vulnerable, turned inward."
        elif m_ruhig and t_pos:
            haupt = "Calm music and tender lyrics – an intimate, warm mood."
        elif m_ruhig and t_hoch:
            haupt = "Contrast: restrained music lets the charged lyrics take the lead – the words are at the centre."
        elif m_neg and t_pos:
            haupt = "Contrast: dark music with hopeful lyrics – full of longing or double-edged."
        elif m_pos and t_neg:
            haupt = "Contrast: bright, friendly music with negative lyrics – ironic distance or gallows humour."
        else:
            haupt = "Music and lyrics are largely in tune, without any strong emphasis."

        # ---- further observations
        if text["hook_zeilen"] and ("Refrain" in rolle or "chorus" in rolle.lower()):
            aspekte.append("Hook: the repeated line coincides with the most energetic, "
                           "recurring part – a sing-along moment.")
        elif text["hook_zeilen"]:
            aspekte.append("Contains a recurring line (hook/chorus line).")
        if text["silben_pro_s"] and text["silben_pro_s"] > 4.5 and tempo >= 120:
            aspekte.append("Fast, dense lyrics fit the driving beat – maximum forward momentum.")
        elif text["silben_pro_s"] and text["silben_pro_s"] > 4.5:
            aspekte.append("Dense delivery over a calmer beat – the voice takes the rhythmic lead.")
        elif text["silben_pro_s"] and text["silben_pro_s"] < 1.8 and m_hoch:
            aspekte.append("Few, long-held words over energetic music – anthemic, expansive.")
        if text["treffer"].get("provokation", 0) > 0 and m_hoch:
            aspekte.append("Provocative, physical imagery meets forceful music – confident and challenging.")
        if text["treffer"].get("staerke", 0) > 0 and (m_hoch or g_int > 0.55):
            aspekte.append("Confident claims of status/strength are backed by the energy.")
        if text["fragen"] > 0 and m_ruhig:
            aspekte.append("Questions in the lyrics over calm music – searching, open, thoughtful.")
        if not hat_gesang:
            aspekte.append("Lyrics present, but the voice is barely measurable – possibly mixed low or inaccurate timestamps.")
        if hat_gesang and g_int >= 0.65 and t_hoch:
            aspekte.append("Intense vocals and charged lyrics – maximum expressiveness.")
        elif hat_gesang and g_int < 0.3 and t_hoch:
            aspekte.append("Charged lyrics delivered deliberately cool/casual – understatement.")
        ueber = 1 - (abs(musik_erregung - text["erregung"]) + abs(musik_valenz - text["valenz"])) / 2
    else:
        # vocals without lyrics
        if m_ruhig and g_int >= 0.6:
            haupt = "Strong emotional tension between a calm foundation and expressive vocals (lyrics unknown)."
        elif m_hoch and g_int >= 0.6:
            haupt = "Intense vocals and energetic music pull in the same direction (lyrics unknown)."
        elif m_hoch and g_int < 0.3:
            haupt = "Casual, understated delivery over energetic music – a cool contrast (lyrics unknown)."
        else:
            haupt = "Vocals and music are in tune (no lyrics assigned)."
        aspekte.append("Vocals detected, but no lyrics assigned – possibly ad-libs, vocalises, a choir or missing lyrics.")
        ueber = None

    return {"beschreibung": haupt, "einzelaspekte": aspekte,
            "uebereinstimmung_0_1": _r(ueber) if ueber is not None else None}


# =========================================================================== #
# 5. ASSIGNMENT TO SEGMENTS
# =========================================================================== #
def zeilen_im_segment(ly: Optional[Lyrics], t0: float, t1: float) -> list[tuple[LyricLine, float]]:
    """All lines overlapping the segment, with their share inside the segment."""
    if ly is None:
        return []
    out = []
    for z in ly.zeilen:
        if z.start is None:
            continue
        a, b = z.start, max(z.ende or z.start + 1, z.start + 0.1)
        ov = min(b, t1) - max(a, t0)
        if ov > 0.05:
            out.append((z, ov / (b - a)))
    return out


def lyrics_feld(ly: Optional[Lyrics], zeilen: list[tuple[LyricLine, float]],
                hooks: dict[str, int], gesang_vorhanden: bool) -> tuple[str, list]:
    """Builds the text for 'gesungene_lyrics' + the detail list."""
    if ly is None or ly.leer:
        if gesang_vorhanden:
            return "(no lyrics loaded – vocals detected)", []
        return "(no lyrics loaded – instrumental)", []
    if not zeilen:
        if gesang_vorhanden:
            return "(no lyrics assigned – possibly ad-libs, vocalises or a gap in the lyrics)", []
        return "(instrumental – no lyrics in this section)", []
    texte = []
    detail = []
    for z, anteil in zeilen:
        t = z.text if anteil >= 0.5 else f"{z.text} (partial)"
        texte.append(t)
        detail.append({"zeit": _mmss(z.start), "zeit_s": _r(z.start, 2), "ende_s": _r(z.ende, 2),
                       "text": z.text, "abschnitt_laut_lyrics": z.abschnitt,
                       "anteil_im_segment": _r(anteil),
                       "zeit_geschaetzt": z.zeit_geschaetzt,
                       "wiederholungen_im_song": hooks.get(_schluessel(z.text), 1)})
    return " / ".join(texte), detail
