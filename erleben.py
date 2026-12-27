"""Analyse a video file or URL and write the results to bericht.md.

  python erleben.py clip.mp4 --measure-only --out results

The report combines measurements with an optional video model description.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

from scripts.setup import ffmpeg_problem

PROJEKT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJEKT))


def kurzname(text):
    text = unicodedata.normalize("NFC", text)
    s = re.sub(r"[\W_]+", "-", text, flags=re.UNICODE).strip("-").lower()
    return s[:50] or "video"


def _leeren_ordner_entfernen(ordner):
    """Remove a download folder again when a failed download left it empty."""
    try:
        ordner.rmdir()
    except OSError:
        pass


def _hat_videospur(video):
    """True if ffprobe finds a video stream. Checking before OpenCV opens the
    file keeps ffmpeg's own complaints (e.g. "moov atom not found") off stderr
    on every platform, so an unreadable file ends with one clear error line.
    If ffprobe itself cannot run, return True and let the analysis try."""
    try:
        aus = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(video)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
    except OSError:
        return True
    return "video" in aus.stdout


def _lokaler_ordner(pfad, basis):
    """Reuse a report for the same file and separate colliding source paths."""
    quelle = os.path.normcase(os.path.realpath(pfad))
    name = kurzname(pfad.stem)
    digest = hashlib.sha1(quelle.encode("utf-8")).hexdigest()
    for kandidat in (basis / name, basis / f"{name}-{digest[:10]}", basis / f"{name}-{digest}"):
        bericht = kandidat / "anker.json"
        if not bericht.exists():
            return kandidat
        try:
            vorhanden = json.loads(bericht.read_text(encoding="utf-8"))["video"]["pfad"]
            if not isinstance(vorhanden, str) or not vorhanden:
                raise ValueError("missing source path")
        except (OSError, ValueError, KeyError, TypeError):
            sys.exit(f"Vorhandener Bericht hat keinen lesbaren Quellpfad: {bericht}")
        if os.path.normcase(os.path.realpath(vorhanden)) == quelle:
            return kandidat
    sys.exit(f"Kein freier Ausgabeordner fuer {pfad}")


def hole_video(quelle, ausgabe_basis, ausgabe_fest=False):
    """Gibt (videopfad, ausgabeordner) zurueck. URLs werden mit yt-dlp geladen."""
    if re.match(r"^https?://", quelle):
        ordner = ausgabe_basis / ("url-" + hashlib.sha1(quelle.encode()).hexdigest()[:10])
        ordner.mkdir(parents=True, exist_ok=True)
        ziel = ordner / "quelle.mp4"
        if not ziel.exists():
            if shutil.which("yt-dlp") is None:
                _leeren_ordner_entfernen(ordner)
                sys.exit("yt-dlp nicht gefunden (yt-dlp is not installed). Fuer Links bitte installieren "
                         "(pip install yt-dlp, oder https://github.com/yt-dlp/yt-dlp) oder eine Videodatei angeben.")
            print("Lade Video ...")
            try:
                # One call fetches the video, its metadata (read by hole_angaben) and any
                # platform subtitles; -i turns a failed subtitle into a warning only.
                subprocess.run(["yt-dlp", "-q", "-i", "--no-playlist", "-f", "bv*[height<=1080]+ba/b[height<=1080]/b",
                                "--merge-output-format", "mp4", "--write-info-json", *UNTERTITEL_OPTIONEN,
                                "-o", str(ordner / "quelle.%(ext)s"), quelle],
                               check=True, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
            except subprocess.CalledProcessError as e:
                _leeren_ordner_entfernen(ordner)
                # Keep yt-dlp's own reason (private video, wrong URL, ...) as
                # the last non-empty line, so the message stays one line.
                zeilen = [z.strip() for z in (e.stderr or e.output or "").splitlines() if z.strip()]
                grund = f" - {zeilen[-1][:300]}" if zeilen else ""
                sys.exit(f"Download fehlgeschlagen (download failed, yt-dlp exit code {e.returncode}): {quelle}{grund}")
            except OSError as e:
                _leeren_ordner_entfernen(ordner)
                sys.exit(f"Download fehlgeschlagen (download failed): {quelle} ({e})")
            if not ziel.exists():
                andere = [p for p in ordner.glob("quelle.*")
                          if p.suffix.lower() not in (".txt", ".json", ".vtt", ".srt")]
                if not andere:
                    _leeren_ordner_entfernen(ordner)
                    sys.exit("Download fehlgeschlagen (download failed): keine Videodatei erhalten.")
                ziel = andere[0]
        (ordner / "quelle.txt").write_text(quelle, encoding="utf-8")
        hole_angaben(quelle, ordner)
        return ziel, ordner
    pfad = Path(quelle).expanduser().resolve()
    if not pfad.is_file():
        sys.exit(f"Datei nicht gefunden: {pfad}")
    return pfad, (ausgabe_basis / kurzname(pfad.stem) if ausgabe_fest else _lokaler_ordner(pfad, ausgabe_basis))


ANGABEN = {}

# Platform subtitles fetched with the download: English, German and the original
# language of automatic captions (YouTube calls it "<lang>-orig").
UNTERTITEL_OPTIONEN = ["--write-subs", "--write-auto-subs", "--sub-langs", "en.*,de.*,.*-orig",
                       "--sub-format", "vtt"]


def untertitel_art(info):
    """{language: "uploaded" | "automatic"} for the subtitles yt-dlp chose, from its metadata."""
    gewaehlt = info.get("requested_subtitles") or {}
    eigene = info.get("subtitles") or {}
    art = {}
    for sprache, sub in gewaehlt.items():
        name = str((sub or {}).get("name") or "")
        automatisch = sprache not in eigene or "(ASR)" in name or "auto" in name.lower()
        art[sprache] = "automatic" if automatisch else "uploaded"
    return art


_VTT_ZEIT = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")


def _sekunden(text):
    m = _VTT_ZEIT.fullmatch(text.strip())
    if not m:
        raise ValueError(text)
    h, mi, s, ms = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def lies_untertitel(text):
    """Turn WebVTT (or SRT) text into [{"start", "ende", "text"}], times in seconds.

    Drops styling tags and inline word timings, and the lines that rolling automatic
    captions repeat from the cue before, so every spoken line appears once.
    """
    import html
    liste, letzte = [], None
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")):
        zeilen = [z for z in block.split("\n") if z.strip()]
        k = next((i for i, z in enumerate(zeilen) if "-->" in z), None)
        if k is None:
            continue                      # header, NOTE, STYLE, REGION
        von, _, bis = zeilen[k].partition("-->")
        try:
            start, ende = _sekunden(von), _sekunden(bis.split()[0] if bis.split() else "")
        except ValueError:
            continue
        for z in zeilen[k + 1:]:
            z = " ".join(html.unescape(re.sub(r"<[^>]*>", "", z)).split())
            if not z or z == letzte:
                continue
            liste.append({"start": round(start, 3), "ende": round(ende, 3), "text": z})
            letzte = z
    return liste


def untertitel_dateien(ordner):
    """[(language, path)] of the subtitle files next to a downloaded video."""
    dateien = []
    for p in sorted(Path(ordner).glob("quelle.*.*")):
        if p.suffix.lower() in (".vtt", ".srt"):
            dateien.append((p.name[len("quelle."):-len(p.suffix)], p))
    return dateien


def untertitel_zeilen(ordner, ton, zeilen_max=120):
    """Section 'Platform subtitles': the subtitles the platform supplied, with times."""
    dateien = untertitel_dateien(ordner)
    if not dateien:
        return []
    art = ANGABEN.get("untertitel") or {}

    def rang(eintrag):
        sprache = eintrag[0]
        return (art.get(sprache) != "uploaded", not sprache.endswith("-orig"), sprache)

    gewaehlt = None
    for sprache, pfad in sorted(dateien, key=rang):
        try:
            liste = lies_untertitel(pfad.read_text(encoding="utf-8", errors="replace"))
        except OSError as e:
            print(f"Note: subtitles {pfad.name} not readable: {e}", file=sys.stderr)
            continue
        if liste:
            gewaehlt = sprache, pfad, liste
            break
    if not gewaehlt:
        return []
    sprache, pfad, liste = gewaehlt
    quelle = {"uploaded": "uploaded by the creator", "automatic": "generated automatically by the platform"}
    whisper = bool((ton or {}).get("woerter"))
    z = ["", "## Platform subtitles", "",
         f"Language `{sprache}`, {quelle.get(art.get(sprache), 'source not stated')}, file `{pfad}`. "
         + ("Whisper's transcript with word times is above. Where the words differ, uploaded subtitles are "
            "usually right about the words and Whisper about the timing." if whisper else
            "No Whisper transcript in this run, so these lines are the only text of what is said."), ""]
    for e in liste[:zeilen_max]:
        z.append(f"- {zeit(e['start'])}  {e['text']}  ({e['start']:.2f}-{e['ende']:.2f} s)")
    if len(liste) > zeilen_max:
        z.append(f"- ... {len(liste) - zeilen_max} more lines in `{pfad.name}`")
    andere = [s for s, _ in dateien if s != sprache]
    if andere:
        z.append(f"- Also available: {', '.join(andere)} (files `quelle.<language>.vtt` in the same folder)")
    return z


def hole_angaben(quelle, ordner):
    """Liest, was die Plattform zum Video mitliefert (Song, Kuenstler, Ersteller, Beschreibung).

    Schreibt quelle.json in den Ordner und fuellt ANGABEN. Darf nie abbrechen.
    """
    datei = ordner / "quelle.json"
    try:
        if datei.exists():
            ANGABEN.update(json.loads(datei.read_text(encoding="utf-8")))
            return
        info = ordner / "quelle.info.json"
        if info.is_file():
            # Written by the download in hole_video, so no second yt-dlp call is needed.
            d = json.loads(info.read_text(encoding="utf-8"))
        else:
            if shutil.which("yt-dlp") is None:
                return
            aus = subprocess.run(["yt-dlp", "-q", "--no-playlist", "--skip-download", "-J", quelle],
                                 capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
            d = json.loads(aus.stdout)
        kuenstler = d.get("artist") or ", ".join(d.get("artists") or []) or None
        angaben = {
            "url": d.get("webpage_url") or quelle,
            "plattform": d.get("extractor_key"),
            "ersteller": d.get("uploader") or d.get("channel") or d.get("creator"),
            "beschreibung": (d.get("description") or d.get("title") or "").strip()[:500] or None,
            "song": d.get("track"),
            "kuenstler": kuenstler,
            "album": d.get("album"),
        }
        art = untertitel_art(d)
        if art:
            angaben["untertitel"] = art
        datei.write_text(json.dumps(angaben, ensure_ascii=False, indent=2), encoding="utf-8")
        ANGABEN.update(angaben)
        # The full metadata is large and may hold personal data; quelle.json keeps what is used.
        info.unlink(missing_ok=True)
    except Exception as e:
        print(f"Hinweis: Angaben zum Video (Song, Ersteller) nicht lesbar: {e}", file=sys.stderr)


def video_kennung(quelle, video):
    """Woran quelle.json sein Video erkennt: bei Links die URL, sonst der Dateiinhalt."""
    if re.match(r"^https?://", quelle):
        return quelle
    summe = hashlib.sha1()
    with open(video, "rb") as datei:
        for block in iter(lambda: datei.read(1 << 20), b""):
            summe.update(block)
    return summe.hexdigest()


def _gespeicherte_angaben(datei, kennung, ohne_kennung_gilt):
    """Inhalt von quelle.json, wenn er zu diesem Video gehoert, sonst {}."""
    try:
        alt = json.loads(datei.read_text(encoding="utf-8"))
        passt = alt["video"] == kennung if "video" in alt else ohne_kennung_gilt
        return dict(alt) if passt else {}
    except (OSError, ValueError, TypeError):
        return {}


def angaben_uebernehmen(ordner, kennung, song, ohne_kennung_gilt):
    """Ergaenzt ANGABEN aus quelle.json und --song und speichert sie mit der Kennung des Videos.

    Eine quelle.json eines anderen Videos bleibt ungenutzt, bis es eigene Angaben gibt. Darf nie abbrechen.
    """
    datei = ordner / "quelle.json"
    ANGABEN.update(_gespeicherte_angaben(datei, kennung, ohne_kennung_gilt))
    ANGABEN.update(song)
    try:
        if ANGABEN:
            ANGABEN["video"] = kennung
            datei.write_text(json.dumps(ANGABEN, ensure_ascii=False, indent=2), encoding="utf-8")
        elif datei.exists():
            print(f"Hinweis: {datei} gehoert nicht sicher zu diesem Video und wird nicht verwendet. "
                  "Song bei Bedarf mit --song angeben.")
    except OSError as e:
        print(f"Hinweis: quelle.json nicht gespeichert: {e}", file=sys.stderr)


def angaben_zeilen(ordner):
    """Zeilen fuer 'Gemessen': Song und Ersteller, wie von der Plattform angegeben."""
    a = dict(ANGABEN)
    if not a:
        try:
            a = json.loads((Path(ordner) / "quelle.json").read_text(encoding="utf-8"))
        except Exception:
            return []
    z = []
    song, kuenstler = a.get("song"), a.get("kuenstler")
    if song:
        eigen = "original" in song.lower() or "originalton" in song.lower()
        z.append(f"- Song (Angabe, nicht gemessen): **{song}**" + (f" von **{kuenstler}**" if kuenstler else "")
                 + (" - das ist der eigene Ton des Erstellers, kein benannter Song" if eigen else ""))
    else:
        z.append("- Song: von der Plattform nicht angegeben")
    if a.get("ersteller"):
        z.append(f"- Ersteller: {a['ersteller']}" + (f" ({a['plattform']})" if a.get("plattform") else ""))
    if a.get("beschreibung"):
        z.append(f"- Beschreibung des Erstellers: {' '.join(a['beschreibung'].split())[:300]}")
    return z


def zeit(t):
    """Format seconds as m:ss.s, rounding half-to-even to 0.1 s before carrying minutes."""
    zehntel = round(t * 10)
    if zehntel == 0:
        return "0:00.0"
    vorzeichen = "-" if zehntel < 0 else ""
    minuten, rest = divmod(abs(zehntel), 600)
    sekunden, z = divmod(rest, 10)
    return f"{vorzeichen}{minuten}:{sekunden:02d}.{z}"


def passung_zeilen(ton):
    """Zeilen fuer 'Gemessen': Passung von Bild und Ton, Klang. None-sicher."""
    z = []
    bt = (ton or {}).get("bild_ton")
    if bt:
        e = bt.get("einschaetzung")
        if bt.get("treffer_anteil") is None or e == "zu wenig Ereignisse":
            z.append(f"- Bild und Ton: zu wenig Ereignisse fuer eine Aussage ({bt.get('bild_ereignisse', 0)} im Bild, "
                     f"{bt.get('ton_ereignisse', 0)} im Ton; ab 6 Bild-Ereignissen wird gerechnet)")
        else:
            zuf = bt.get("zufall_anteil")
            z.append(f"- Bild und Ton: **{e}** - {round(100 * bt['treffer_anteil'])} % der {bt['bild_ereignisse']} Bild-Ereignisse "
                     f"sitzen auf einem Ton-Ereignis (+-70 ms), Zufall waeren {round(100 * zuf) if zuf is not None else '?'} % "
                     f"(z = {bt.get('z')}, Versatz {bt.get('versatz_ms'):+d} ms, Ton spaeter bei +). "
                     f"Schwellen: {tonbild_schwellen()}")
    elif ton is not None:
        z.append("- Bild und Ton: keine Passung messbar (Tonspur praktisch stumm)")
    kl = (ton or {}).get("klang")
    if kl:
        m = kl.get("messwerte") or {}
        teile = [f"{m.get('helligkeit', '?')} ({m.get('helligkeit_hz', '?')} Hz)",
                 f"Bass {round(100 * (m.get('bass_anteil') or 0))} %",
                 f"perkussiv {round(100 * (m.get('perkussiv_anteil') or 0))} %",
                 f"{m.get('ereignisse_pro_s', '?')} Ereignisse/s",
                 f"Dynamik {m.get('dynamik', '?')} ({m.get('dynamik_db', '?')} dB)"]
        sw = kl.get("stichworte") or {}
        for g, titel in (("gattung", "Gattung"), ("stimme", "Stimme"), ("charakter", "Charakter"), ("art", "Art")):
            if sw.get(g):
                teile.append(f"{titel}: " + ", ".join(f"{x['wort']} {round(100 * x['wert'])} %" for x in sw[g]))
        z.append("- Klang (gemessen): " + "; ".join(teile))
        if kl.get("gehoert"):
            z.append(f"- Gehoert (geschaetzt, Modell {kl.get('modell')}; nur die grobe Einordnung ist verlaesslich, "
                     f"Instrumente und Zitate koennen erfunden sein): {kl['gehoert']}")
        else:
            z.append("- Gehoert: nichts (Hoer-Modell aus oder nicht erreichbar)")
    return z


def musik_zeilen(ton):
    """Abschnitt 'Musik' im Bericht (musik.py). Fehlt der Ton oder ist die Analyse aus, steht nur der Hinweis."""
    if not ton or "musik_hinweis" not in ton:
        return []
    try:
        import musik
        return musik.bericht_zeilen(ton.get("musik"), ton.get("musik_hinweis"))
    except Exception as e:
        return [f"- Musik: Darstellung fehlgeschlagen ({e})"]


def tonbild_schwellen():
    try:
        import tonbild
        return tonbild.schwellen_text()
    except Exception:
        return "?"


def text_mit_zeiten(ton, zeilen_max=120):
    """Abschnitt 'Text mit Zeiten': Woerter in Zeilen von ca. 1 s, mit Startzeit."""
    w = (ton or {}).get("woerter") or []
    if not w:
        return []
    z = ["", "## Text mit Zeiten", "",
         "Gesagt/gesungen mit Wortzeiten (Zeit = Beginn des ersten Wortes in der Zeile). Zum Pruefen, ob die Schrift im Bild "
         "die Zeile zur selben Zeit zeigt.", ""]
    zeilen, akt = [], []
    for x in w:
        if akt and (x["start"] - akt[0]["start"] > 1.0 or x["start"] - akt[-1]["ende"] > 0.5):
            zeilen.append(akt)
            akt = []
        akt.append(x)
    if akt:
        zeilen.append(akt)
    for l in zeilen[:zeilen_max]:
        z.append(f"- {zeit(l[0]['start'])}  " + " ".join(f"{x['wort']}" for x in l)
                 + f"  ({l[0]['start']:.2f}-{l[-1]['ende']:.2f} s)")
    if len(zeilen) > zeilen_max:
        z.append(f"- ... {len(zeilen) - zeilen_max} weitere Zeilen in anker.json (ton.woerter)")
    return z


def rauschbereich(video, von, bis):
    """Findet ein koerniges Rechteck im Bild (Rauschfeld in einer Aufnahme mit Rahmen drumherum), nur aus der Koernigkeit:
    Anteil der Bildpunkte mit starkem Feinkontrast je Block (erst dicht, dann fuer spaerliche Punkte lockerer). Gibt [x, y, b, h] oder None (kein Rechteck / ganzes Bild)."""
    import cv2
    import numpy as np
    from scripts.videodatei import oeffne_video, zum_bild
    cap, fps, _ = oeffne_video(video, bis)
    zum_bild(cap, int((von + bis) / 2 * fps))
    ok, bild = cap.read()
    cap.release()
    if not ok:
        return None
    h, b = bild.shape[:2]
    g = cv2.cvtColor(bild, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fein = np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.5)) > 8
    blk = 16
    gh, gb = h // blk, b // blk
    anteil = fein[:gh * blk, :gb * blk].reshape(gh, blk, gb, blk).mean((1, 3))
    for grenze in (0.6, 0.05):          # dichtes Rauschen, dann spaerliche Punkte
        roh = cv2.morphologyEx((anteil > grenze).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))   # Textzeilen weg
        n, lab, st, _ = cv2.connectedComponentsWithStats(roh, connectivity=4)
        if n < 2:
            continue
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        x, y, bw, bh, fl = st[i]
        if fl < 0.8 * bw * bh or bw * bh * blk * blk < 0.08 * h * b or bw * bh * blk * blk > 0.9 * h * b:
            continue
        return [int(x * blk), int(y * blk), int(bw * blk), int(bh * blk)]
    return None


def pruef_abschnitte(anker, min_dauer=1.5, laenge=3.0, max_abschnitte=16):
    """Teilt die Szenen in Abschnitte von hoechstens ~3 s (eine Form steckt oft nur in einem Teil einer langen Szene,
    z. B. ein Rauschfeld zwischen Erklaerfolien). Gibt Liste (szene_nr, von, bis); bei zu vielen gleichmaessig ausgewaehlt."""
    import math
    abs_ = []
    for sz in sorted(anker.get("szenen", []), key=lambda x: x["nr"]):
        if sz["dauer"] < min_dauer:
            continue
        von, bis = sz["start"] + 0.1, sz["ende"] - 0.1
        n = max(1, math.ceil((bis - von) / laenge))
        for i in range(n):
            abs_.append((sz["nr"], von + (bis - von) * i / n, von + (bis - von) * (i + 1) / n))
    if len(abs_) > max_abschnitte:
        idx = [int(round(i * (len(abs_) - 1) / (max_abschnitte - 1))) for i in range(max_abschnitte)]
        abs_ = [abs_[i] for i in sorted(set(idx))]
    return abs_


def verborgene_bewegung(video, ordner, anker, max_abschnitte=16, max_voll=3):
    """Sucht Formen, die nur in der Bewegung oder im Flimmern stecken (bewegungsbild.versteckt).

    Erst eine schnelle Vorpruefung je Abschnitt (verkleinert, wenige Bildpaare); die vollen Karten nur, wo sie anschlaegt.
    Gibt Zeilen fuer den Bericht zurueck und merkt sie sich in VERBORGEN. Darf nie abbrechen.
    """
    import shutil
    VERBORGEN.clear()
    VERBORGEN_TREFFER.clear()
    try:
        from bewegungsbild import versteckt
        ziel = Path(ordner) / "bewegungsbilder"
        geprueft, voll, weitere = 0, 0, []
        for nr, von, bis in pruef_abschnitte(anker, max_abschnitte=max_abschnitte):
            try:
                ausschnitt = rauschbereich(video, von, bis)
                vor = ziel / "_vor"
                v = versteckt(str(video), str(vor), von, bis, ausschnitt, schnell=True)
                shutil.rmtree(vor, ignore_errors=True)
                if v is None:
                    continue
                geprueft += 1
                if not v["versteckt"]:
                    continue
                if voll >= max_voll:
                    weitere.append(f"{von:.1f}-{bis:.1f}")
                    continue
                voll += 1
                unter = ziel / f"szene_{nr:02d}_{von:.1f}s"
                v = versteckt(str(video), str(unter), von, bis, ausschnitt, max_paare=90)
                if not v or not v["versteckt"]:
                    continue
                VERBORGEN_TREFFER.append(nr)
                ort = f", Ausschnitt x,y,b,h = {ausschnitt}" if ausschnitt else ""
                VERBORGEN.append(
                    f"- Szene {nr} ({von:.1f}-{bis:.1f} s{ort}): **versteckte Form wahrscheinlich**. Beste Karte "
                    f"{v['karte']} (Zuverlaessigkeit {v['zuverlaessigkeit']:.2f}, Flaeche {100 * v['flaeche']:.0f} % des "
                    f"Bildes), im Einzelbild nicht sichtbar. Ansehen: `{v['karte_datei']}`; ausserdem in `{unter}`: "
                    f"`bewegungsbild.png`, `stetigkeit.png`, `wechselrate.png`, `wechseltakt.png`, `wechselzwei.png`")
            except Exception as e:
                print(f"Hinweis: Pruefung {von:.1f}-{bis:.1f} s fehlgeschlagen: {e}", file=sys.stderr)
        if weitere and VERBORGEN_TREFFER:
            VERBORGEN.append("- Weitere Abschnitte mit Treffer in der Vorpruefung (nicht voll gerechnet), Sekunden: " + ", ".join(weitere))
        if not geprueft:
            VERBORGEN.append("- Keine Abschnitte auf versteckte Formen geprueft.")
        elif not VERBORGEN_TREFFER:
            VERBORGEN[:] = [f"- Keine versteckte Form gefunden, geprueft: {geprueft} Abschnitte (Szenen oder Teile langer Szenen)."]
    except Exception as e:
        print(f"Hinweis: Suche nach versteckter Form fehlgeschlagen: {e}", file=sys.stderr)
    return VERBORGEN


VERBORGEN_TREFFER = []
VERBORGEN = []


CACHE_DATEI = "cache.json"
CACHE_SCHEMA = 1


def inhalt_kennung(quelle, video):
    """What the result cache recognises a video by: the URL, or the SHA-256 of the file."""
    if re.match(r"^https?://", quelle):
        return quelle
    summe = hashlib.sha256()
    with open(video, "rb") as datei:
        for block in iter(lambda: datei.read(1 << 20), b""):
            summe.update(block)
    return "sha256:" + summe.hexdigest()


def code_version():
    """SHA-256 over the code that measures: every module next to erleben.py, scripts/ and
    hoerbild/, plus the hidden-shape search in this file. A report-only change in
    erleben.py keeps the cache; any change to a measurement starts afresh."""
    import inspect
    summe = hashlib.sha256()
    dateien = [f for f in PROJEKT.glob("*.py") if f.name != "erleben.py"]
    dateien += list((PROJEKT / "scripts").glob("*.py")) + list((PROJEKT / "hoerbild").rglob("*.py"))
    for f in sorted(dateien):
        summe.update(f.relative_to(PROJEKT).as_posix().encode("utf-8") + b"\0" + f.read_bytes() + b"\0")
    for funktion in (rauschbereich, pruef_abschnitte, verborgene_bewegung):
        summe.update(inspect.getsource(funktion).encode("utf-8"))
    return summe.hexdigest()[:16]


def cache_optionen(a):
    """The switches that change what is measured (not the question or the video model)."""
    return {"speech": not a.ohne_sprache, "listening": not a.ohne_klang, "music": not a.ohne_musik,
            "motion": not a.ohne_motion, "hidden": not a.ohne_verborgen}


def lies_cache(ordner, kennung, optionen, version):
    """The stored fingerprint if the folder holds a complete result for exactly this
    video, these options and this code, else None."""
    try:
        c = json.loads((Path(ordner) / CACHE_DATEI).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(c, dict) or (c.get("schema"), c.get("video"), c.get("options"), c.get("code")) != \
            (CACHE_SCHEMA, kennung, optionen, version):
        return None
    noetig = ["anker.json", "zeitachse.png"] + (["motion.json"] if optionen["motion"] else [])
    if not all((Path(ordner) / f).is_file() for f in noetig):
        return None
    return c


def schreibe_cache(ordner, kennung, optionen, version):
    daten = {"schema": CACHE_SCHEMA, "video": kennung, "options": optionen, "code": version,
             "hidden": list(VERBORGEN), "hidden_hits": list(VERBORGEN_TREFFER)}
    try:
        (Path(ordner) / CACHE_DATEI).write_text(json.dumps(daten, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError as e:
        print(f"Note: result cache not saved: {e}", file=sys.stderr)


def _zeitliste(zeiten, max_zahl=5):
    """'1.20 s, 3.45 s (+2 more)' for a list of times in seconds."""
    teile = [f"{t:.2f} s" for t in zeiten[:max_zahl]]
    rest = len(zeiten) - max_zahl
    return ", ".join(teile) + (f" (+{rest} more)" if rest > 0 else "")


def motion_zeilen(motion, ordner):
    """The key lines of motion.json for the report (about ten); motion.md has everything."""
    if not motion:
        return []
    z = ["", "## Motion timing", "",
         f"Measured by motion.py on every frame. Full tables (each cut, peak and stop with its offset): "
         f"`{ordner / 'motion.md'}`", ""]
    t, c, v = motion.get("timing"), motion["cadence"], motion["video"]
    if t:
        z.append(f"- Beat: {t['beats']} beats from {t['beat_source']}, about {t['tempo_bpm']} BPM, "
                 f"\"on the grid\" = within {t['tolerance_ms']} ms. The beat tracker can be wrong (half/double tempo).")
        for key, label in (("cuts", "Cuts"), ("motion_peaks", "Motion peaks"), ("motion_stops", "Motion stops")):
            m = t["summary"].get(key) or {}
            if not m.get("count"):
                continue
            z.append(f"- {label}: {m['count']}, {round(100 * m['on_quarter_share'])} % on the beat "
                     f"(chance {round(100 * m['chance_quarter_share'])} %, p={m['p_quarter']:.3f}), "
                     f"{round(100 * m['on_eighth_grid_share'])} % on the 1/8 grid "
                     f"(chance {round(100 * m['chance_eighth_share'])} %), median offset {m['median_offset_ms']:+d} ms, "
                     f"{m['tendency']}")
    else:
        z.append("- Beat timing: not measured (no audio or no usable beat).")
    zeile = (f"- Held frames (no visible change): {c['held_frames']} of {v['frames']} "
             f"({round(100 * c['held_share'])} %)")
    if c.get("stepped"):
        zeile += "; new picture only every k-th frame: " + ", ".join(
            f"on {x['on']}s {x['start_s']:.2f}-{x['end_s']:.2f} s" for x in c["stepped"][:3])
        if len(c["stepped"]) > 3:
            zeile += f" (+{len(c['stepped']) - 3} more)"
    z.append(zeile)
    if c.get("stills"):
        z.append(f"- Still stretches (from 0.5 s, freeze or static picture): {len(c['stills'])} at "
                 + _zeitliste([x["start_s"] for x in c["stills"]]))
    if c.get("flashes"):
        z.append(f"- Flash frames (1-2 frames): {len(c['flashes'])} at " + _zeitliste([x["time_s"] for x in c["flashes"]]))
    if c.get("speed_changes"):
        z.append(f"- Jumps in motion energy within a shot (speed ramp or something entering, check the frames): "
                 f"{len(c['speed_changes'])} at " + _zeitliste([x["time_s"] for x in c["speed_changes"]]))
    z += [f"- Note: {n}" for n in motion.get("notes", [])[:2]]
    return z + [""]


def schreibe_bericht(video, ordner, anker, strom, frage, motion=None):
    v, rh, ton = anker["video"], anker.get("schnittrhythmus", {}), anker.get("ton")
    z = [f"# Video erlebt: {Path(video).name}", "",
         "**So lesen:** *Gemessen* ist verlaesslich. *Wahrgenommen* stammt von einem kleinen lokalen Videomodell "
         "und kann falsch sein. *Gefuehl / Erinnert* ist frei assoziiert. Bei Zweifel die Bilder ansehen.", "",
         "## Gemessen", "",
         f"- Laenge {v['dauer']:.1f} s, {v['breite']}x{v['hoehe']}, {v['fps']:.0f} Bilder/s, {'mit' if v.get('hat_ton') else 'ohne'} Ton",
         f"- Schnitte: {len(anker.get('schnitte', []))}, Rhythmus **{rh.get('einschaetzung', '?')}**"
         f" (Szene im Mittel {rh.get('median_dauer', '?')} s, kuerzeste {rh.get('kuerzeste', '?')} s, laengste {rh.get('laengste', '?')} s)"]
    # ANGABEN ist schon geprueft; eine quelle.json im Ordner kann zu einem anderen Video gehoeren.
    z[6:6] = angaben_zeilen(None)
    if ton:
        if ton.get("tempo_bpm"):
            zeile = f"- Musik: etwa {ton['tempo_bpm']} BPM"
            anteil = (ton.get("schnitte_auf_beat") or {}).get("anteil")
            if anteil is not None:
                zeile += f", {round(100 * anteil)} % der Schnitte sitzen auf dem Beat"
        else:
            zeile = "- Ton: Tonspur vorhanden, aber stumm oder ohne erkennbaren Beat"
        z.append(zeile + (f". {ton['energie_verlauf']}" if ton.get("energie_verlauf") else ""))
        z += passung_zeilen(ton)
        z += musik_zeilen(ton)
        if ton.get("sprache_aktiv", True):
            gesagt = " ".join(s["text"].strip() for s in ton.get("sprache", []))
            if ton.get("sprache_fehler"):
                z.append(f"- Sprache: Erkennung nicht moeglich ({ton['sprache_fehler']})")
            else:
                z.append(f"- Sprache ({ton.get('sprache_sprache') or '?'}): {gesagt}" if gesagt else "- Sprache: keine erkannt")
    else:
        z.append("- Ton: keiner")
    z += text_mit_zeiten(ton)
    z += untertitel_zeilen(ordner, ton)
    z += ["", "Szenen:", "", "| Szene | Zeit | Bewegung | Verlauf | Kamera | Farben |", "|---|---|---|---|---|---|"]
    for s, ps in zip(anker["szenen"], anker.get("pro_szene", [])):
        kam = ps.get("kamera")
        kam = kam if isinstance(kam, str) else (kam or {}).get("art", "")
        z.append(f"| {s['nr']} | {zeit(s['start'])}-{zeit(s['ende'])} | {ps.get('bewegung_mittel', '')} | {ps.get('verlauf', '')} "
                 f"| {kam} | {' '.join(ps.get('palette', [])[:4])} |")
    z += motion_zeilen(motion, ordner)

    if strom:
        g = strom["ganzes"]
        z += ["", "## Das Ganze (wahrgenommen)", ""]
        for k, titel in [("antwort", "Antwort auf die Frage"), ("bogen", "Bogen"), ("wendepunkte", "Wendepunkte"),
                         ("stimmung", "Stimmung"), ("handschrift", "Handschrift")]:
            if g.get(k):
                z.append(f"- **{titel}:** {g[k]}")
        z += ["", "## Erlebnisstrom", ""]
        for e in strom["clips"]:
            m = e["gemessen"]
            mess = ", ".join(x for x in [
                f"Bewegung {m['bewegung']}" if m.get("bewegung") else "",
                f"Verlauf {'/'.join(x for x in m.get('verlauf', []) if x)}" if m.get("verlauf") else "",
                f"{len(m.get('schnitte', []))} Schnitte" if m.get("schnitte") else "kein Schnitt",
                f"Ton {m['lautstaerke']}" if m.get("lautstaerke") else ""] if x)
            z += [f"### {zeit(e['start'])}-{zeit(e['ende'])}", "",
                  f"- *Gemessen:* {mess}",
                  f"- *Wahrgenommen:* {e['passiert']}",
                  f"- *Bewegung:* {e['bewegung']}",
                  f"- *Gefuehl:* {e['gefuehl']}",
                  f"- *Erinnert an:* {e['erinnert']}",
                  f"- *Idee:* {e['idee']}"]
            z += [f"- **Achtung, Widerspruch:** {w}" for w in e["widerspruch"]]
            z.append("")

    z += ["## Bilder zum Ansehen", ""]
    for datei, text in [
        ("zeitachse.png", "Zuerst die Uebersicht"),
        ("gesamtbild.png", "Das ganze Video auf einen Blick (Bilder in festem Abstand, roter Rand = neue Szene)"),
        ("zeitscheibe.png", "Zeitscheibe (mittlere Spalte jedes Bildes nebeneinander; harte Kanten = Schnitte, schraege Streifen = Bewegung)"),
    ]:
        if (ordner / datei).is_file():
            z.append(f"- {text}: `{ordner / datei}`")
    for unter, text in [("streifen", "Zeitstreifen pro Szene (Ablauf als Bildfolge)"),
                        ("uebergaenge", "Uebergaenge (Bilder direkt um jeden Schnitt)"),
                        ("spuren", "Bewegungsspuren (was sich wohin bewegt hat)")]:
        dateien = sorted((ordner / unter).glob("*.jpg")) if (ordner / unter).is_dir() else []
        if dateien:
            z.append(f"- {text}: {len(dateien)} Bilder in `{ordner / unter}`")
    if VERBORGEN:
        z += ["", "## Versteckte Formen (nur in Bewegung oder Flimmern)", ""]
        if VERBORGEN_TREFFER:
            z += ["Karten: `versteckt_karte.png` ist die verlaesslichste Karte (hell/dunkel = Form gegen Umfeld). Im selben "
                  "Ordner `bewegungsbild.png` (Farbe = Bewegungsrichtung), `stetigkeit.png`, `wechselrate.png`, "
                  "`wechseltakt.png`, `wechselzwei.png` (Flimmern). Karte ansehen und deuten; das Urteil ist eine "
                  "Wahrscheinlichkeit, keine Lesung.", ""]
        z += VERBORGEN
    if frage:
        z += ["", f"**Frage des Nutzers:** {frage}"]
    (ordner / "bericht.md").write_text("\n".join(z) + "\n", encoding="utf-8")
    return ordner / "bericht.md"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("quelle", metavar="VIDEO", help="video file or URL")
    p.add_argument("--frage", "--question", metavar="TEXT", help="question for the video model")
    p.add_argument("--ausgabe", "--out", metavar="DIR", help="output folder (default: ausgabe/<name>)")
    p.add_argument("--ohne-sprache", "--no-speech", action="store_true", help="skip transcription")
    p.add_argument("--ohne-klang", "--no-listening", action="store_true",
                   help="measure sound without the listening model (LFM3-Omni in Ollama)")
    p.add_argument("--ohne-musik", "--no-music", dest="ohne_musik", action="store_true",
                   help="skip music analysis and comparison with the video (saves about 5-20 seconds)")
    p.add_argument("--ohne-verborgen", "--no-hidden", action="store_true",
                   help="skip the search for shapes hidden in motion or flicker")
    p.add_argument("--ohne-motion", "--no-motion", dest="ohne_motion", action="store_true",
                   help="skip beat timing and frame cadence (motion.py)")
    p.add_argument("--nur-anker", "--measure-only", action="store_true", help="measure without the video model")
    p.add_argument("--erlaube-lang", "--allow-long", action="store_true",
                   help="analyse videos longer than 15 minutes anyway (needs a lot of memory)")
    p.add_argument("--song", help='supply "Title - Artist" when the platform omits the song')
    p.add_argument("--neu", "--fresh", dest="fresh", action="store_true",
                   help="measure again even if the output folder already holds a result for this video")
    return p.parse_args(argv)


def _gesamtbild(video, ordner, anker):
    try:
        from gesamtbild import gesamtbild
        gesamtbild(str(video), str(ordner), anker.get("schnitte", []), dauer=anker["video"]["dauer"])
    except Exception as e:
        print(f"Hinweis: Gesamtbild fehlgeschlagen: {e}", file=sys.stderr)


def _messen(a, video, ordner, t0):
    """Measure everything; returns (anker, motion, complete)."""
    from anker import analysiere, VideoZuLang
    print("Messe Schnitte, Bewegung, Farbe und Ton ...")
    try:
        anker = analysiere(str(video), str(ordner), sprache=not a.ohne_sprache, klang=not a.ohne_klang,
                           musik=not a.ohne_musik, erlaube_lang=a.erlaube_lang)
    except VideoZuLang as e:
        sys.exit(str(e))
    except RuntimeError:
        sys.exit(f"Fehler: Video konnte nicht gelesen werden (could not read video file): {video}")
    if anker is None:
        anker = json.loads((ordner / "anker.json").read_text(encoding="utf-8"))
    print(f"Anker fertig nach {time.time() - t0:.0f} s")
    _gesamtbild(video, ordner, anker)
    motion, vollstaendig = None, True
    if not a.ohne_motion:
        t1 = time.time()
        try:
            from motion import analyse
            motion = analyse(str(video), str(ordner))
            print(f"Motion timing: {time.time() - t1:.0f} s")
        except Exception as e:
            print(f"Note: motion timing failed: {e}", file=sys.stderr)
            vollstaendig = False
    if not a.ohne_verborgen:
        t1 = time.time()
        verborgene_bewegung(video, ordner, anker)
        print(f"Suche nach versteckten Formen: {time.time() - t1:.0f} s")
    else:
        VERBORGEN.clear()
    return anker, motion, vollstaendig


def main():
    a = parse_args()
    problem = ffmpeg_problem()
    if problem:
        sys.exit(problem)

    t0 = time.time()
    video, ordner = hole_video(a.quelle, Path(os.environ.get("VIDEO_SENSE_OUT") or PROJEKT / "ausgabe"),
                               ausgabe_fest=bool(a.ausgabe))
    if a.ausgabe:
        ordner = Path(a.ausgabe).resolve()
    ordner.mkdir(parents=True, exist_ok=True)
    if not _hat_videospur(video):
        sys.exit(f"Fehler: Video konnte nicht gelesen werden (could not read video file): {video}")

    song = {}
    if a.song:
        titel, _, kuenstler = a.song.partition(" - ")
        song = {"song": titel.strip(), "kuenstler": kuenstler.strip() or None}
    # Eine alte quelle.json ohne Kennung gilt nur im eigenen Standardordner des Videos.
    eigener_ordner = not a.ausgabe and (bool(re.match(r"^https?://", a.quelle)) or (ordner / "anker.json").exists())
    angaben_uebernehmen(ordner, video_kennung(a.quelle, video), song, eigener_ordner)

    kennung, optionen, version = inhalt_kennung(a.quelle, video), cache_optionen(a), code_version()
    cache = None if a.fresh else lies_cache(ordner, kennung, optionen, version)
    if cache:
        print(f"cache: reused {ordner}")
        anker = json.loads((ordner / "anker.json").read_text(encoding="utf-8"))
        motion = json.loads((ordner / "motion.json").read_text(encoding="utf-8")) if optionen["motion"] else None
        VERBORGEN[:] = cache.get("hidden") or []
        VERBORGEN_TREFFER[:] = cache.get("hidden_hits") or []
        if not (ordner / "gesamtbild.png").is_file():
            _gesamtbild(video, ordner, anker)
    else:
        # A run that stops half way must not leave a fingerprint for files it overwrote.
        (ordner / CACHE_DATEI).unlink(missing_ok=True)
        anker, motion, vollstaendig = _messen(a, video, ordner, t0)
        if vollstaendig:
            schreibe_cache(ordner, kennung, optionen, version)

    strom = None
    if not a.nur_anker:
        from strom import erlebe
        print("Videomodell schaut das Video ...")
        strom = erlebe(str(video), str(ordner), frage=a.frage)

    bericht = schreibe_bericht(video, ordner, anker, strom, a.frage, motion)
    print(f"Fertig nach {time.time() - t0:.0f} s")
    print(f"BERICHT: {bericht}")
    print(f"UEBERSICHT: {ordner / 'zeitachse.png'}")
    try:
        from aufraeumen import groesse, loesche, mb
        print(f"AUSGABE: {ordner} ({mb(groesse(ordner))}). Nicht mehr gebraucht? "
              f"python aufraeumen.py \"{ordner}\" loescht sie, --nur-bilder behaelt den Bericht.")
        if sys.stdin.isatty() and sys.stdout.isatty() and not os.environ.get("VIDEO_SENSE_NICHT_FRAGEN"):
            antwort = input("Ausgabe behalten? [J = behalten / n = loeschen / b = nur Bericht behalten] ").strip().lower()
            if antwort in ("n", "nein", "no"):
                loesche(ordner)
            elif antwort in ("b", "bericht"):
                loesche(ordner, nur_bilder=True)
    except (EOFError, KeyboardInterrupt):
        pass


if __name__ == "__main__":
    main()
