# -*- coding: utf-8 -*-
"""Measures the picture of a video section by section, for anker.analysiere().

The video is cut into sections of a few minutes (stuecke.py). Each one is decoded with bildstrom and
measured on its own, in parallel processes if there are several, so no step ever holds the frames of
the whole video. A video of one section (a short clip) is read with OpenCV in this process, as before.

  messen()   cut candidates, motion and camera samples, colours and the picture curve per section, put
             together over the whole video. A finished section is stored in <output>/stuecke/ until the
             run succeeds, so an interrupted run goes on where it stopped.
  wackeln(), farben()   the few things that depend on the joined result and need frames once more.
  zeichne()  second pass with larger frames: strips, transitions, motion trails, thumbnails, and the
             columns and tiles gesamtbild.py shows.

Frame numbers count from the first frame of the video, and times are number / fps, as for one pass over
all frames. A section reads RAND_S more on both sides, so what happens on a boundary is measured with
its surroundings and belongs to exactly one section.
"""
import hashlib
import math
import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import anker
import bildstrom
import gesamtbild
import stuecke
import tonbild

LAENGE_S = 150.0        # section length aimed at: bounds the small frames one worker holds (30 fps: 125 MB)
LAENGE_MAX_S = 180.0
DECODER_THREADS = 3     # per section when several run side by side
MAX_ARBEITER = 6
THUMBS_GROSS = 300      # more thumbnails than this are kept at the size the timeline draws them
THUMB_HOEHE = 160
THREAD_VARIABLEN = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
REIHEN = ("energie", "tx", "ty", "zoom", "rot", "vertrauen", "sicher", "ohne_fit", "gueltig")


def arbeiter_zahl(auftraege):
    return max(1, min(auftraege, MAX_ARBEITER, (os.cpu_count() or 2) // 2))


def abschnitte(dauer):
    """Number of sections: a multiple of the worker count where the length allows it, so that the last
    round does not leave workers idle."""
    if not dauer or dauer <= LAENGE_MAX_S:
        return 1
    arbeiter = arbeiter_zahl(MAX_ARBEITER)
    return max(int(math.ceil(dauer / LAENGE_MAX_S)), int(round(dauer / LAENGE_S / arbeiter)) * arbeiter)


def _arbeiter_start():
    stuecke.beende_mit_eltern()
    cv2.setNumThreads(1)        # one section per process: more threads would only compete


def _code_version():
    summe = hashlib.sha256()
    for modul in (anker, bildstrom, tonbild):
        summe.update(Path(modul.__file__).read_bytes())
    summe.update(Path(__file__).read_bytes())
    return summe.hexdigest()[:16]


# ----------------------------------------------------------------------------
# First pass: one section
# ----------------------------------------------------------------------------
def _lies(video, von_s, bis_s, fps, threads=None):
    """(frames, times) of one read range, in one array without a second copy."""
    platz = int(math.ceil((bis_s - von_s) * fps)) + 16 if bis_s is not None else bildstrom.BLOCK
    bilder, zeiten, n = None, [], 0
    for block in bildstrom.bloecke(video, von_s, bis_s, threads=threads):
        k = len(block.t)
        if bilder is None or n + k > len(bilder):
            neu = np.empty((max(platz, n + k, 2 * n),) + block.bgr.shape[1:], np.uint8)
            if n:
                neu[:n] = bilder[:n]
            bilder = neu
        bilder[n:n + k] = block.bgr
        zeiten.extend(block.t.tolist())
        n += k
    return (bilder[:n] if n else None), np.array(zeiten)


def miss_stueck(video, stueck, versatz, fps, threads=None, klein=None):
    """Measures one section. `versatz` is the video frame number of the first frame of its core.
    klein: all frames of a video that is one section, as anker.lies_klein() gives them."""
    if klein is None:
        klein, t = _lies(video, *stueck.lese(), fps, threads)
    else:
        t = np.arange(len(klein)) / fps
    kern = stueck.kern(t)
    anzahl = int(kern.sum())
    leer = {"versatz": versatz, "anzahl": 0, "t": [], "d": [], "kand": [], "blitze": [], "bins": [],
            "farben": [], "kurve": [[], [], 0.0]}
    if not anzahl:
        return leer
    davor = int(np.argmax(kern))
    start = versatz - davor                              # video frame number of klein[0]
    ende = versatz + anzahl                              # first frame number after the core
    kand, blitze, d = anker.schnitt_kandidaten(klein, fps)
    schnitte = anker.waehle_schnitte(kand, d[kand] if kand else [], blitze, fps)
    grenzen = [start] + [c + start for c in schnitte] + [start + len(klein)]
    szenen = list(zip(grenzen, grenzen[1:]))

    # motion: the samples whose frame lies in the core
    n = ende if stueck.letzt else 1 << 60
    ks = []
    k = max(0, int(versatz / fps * anker.HZ) - 2)
    letzter = max(1, int(math.ceil(n / fps * anker.HZ - 1e-6))) if stueck.letzt else None
    while letzter is None or k < letzter:
        fc = min(n - 1, int((k + 0.5) / anker.HZ * fps))
        if fc >= ende:
            break
        if fc >= versatz:
            ks.append(k)
        k += 1
    bew = anker.bewegung_werte(klein, fps, szenen, ks, n, start)

    # colours of the scenes that begin in the core and whose both ends are known here
    echt = {c + start for c in schnitte}
    if start == 0:
        echt.add(0)
    if stueck.letzt:
        echt.add(ende)
    farben = [[a, b, anker.farben_szene(klein, a - start, b - start)] for a, b in szenen
              if versatz <= a < ende and a in echt and b in echt]

    try:
        nummern, kurve, hz = tonbild.bild_kurve(klein[:davor + anzahl], fps, start, davor)
        kurve = [nummern.tolist(), kurve.tolist(), hz]
    except Exception:
        kurve = None
    return {"versatz": versatz, "anzahl": anzahl, "t": t[kern].tolist(), "d": d[davor:davor + anzahl].tolist(),
            "kand": [[i + start, float(d[i])] for i in kand if davor <= i < davor + anzahl],
            "blitze": [[a + start, b + start] for a, b in blitze if davor <= a < davor + anzahl],
            "bins": [[k] + [bew[name][j].item() for name in REIHEN] for j, k in enumerate(ks)],
            "farben": farben, "kurve": kurve}


def _miss_und_speichere(video, stueck, versatz, fps, ordner, name):
    daten = miss_stueck(video, stueck, versatz, fps, DECODER_THREADS if name else None)
    if name:
        stuecke.speichere(ordner, name, daten)
    return daten


def _wackeln(video, von_s, anzahl, fps):
    klein = []
    for block in bildstrom.bloecke(video, von_s, None, block=64):
        klein.extend(block.bgr)
        if len(klein) >= anzahl:
            break
    klein = klein[:anzahl]
    return anker.wackel_werte(klein, fps, 0, len(klein))


# ----------------------------------------------------------------------------
# Second pass: one section
# ----------------------------------------------------------------------------
def _thumb(bild, hoehe):
    if hoehe and bild.shape[0] > hoehe:
        return cv2.resize(bild, (max(1, int(round(bild.shape[1] * hoehe / bild.shape[0]))), hoehe),
                          interpolation=cv2.INTER_AREA)
    return bild


def _ganzes_video(stueck):
    return stueck.nr == 0 and stueck.letzt


def _grosse_bilder(video, stueck):
    """(frames of MITTEL size, the same frames large enough for gesamtbild.py, width and height of the video)
    in blocks over the section's core. A video that is one section (a short clip) is read with OpenCV, so
    that its pictures and numbers are exactly those of a plain pass over all frames."""
    if not _ganzes_video(stueck):
        von, bis = (stueck.a if stueck.nr else 0.0), (None if stueck.letzt else stueck.b)
        info = bildstrom.info(video)
        breite, hoehe = info["breite"], info["hoehe"]
        mass = bildstrom.masse(breite, hoehe, anker.MITTEL)
        for block in bildstrom.bloecke(video, von, bis, seite=gesamtbild.lange_seite(breite, hoehe), block=16,
                                       genau=False, threads=DECODER_THREADS):
            gross = block.bgr
            if (gross.shape[2], gross.shape[1]) == mass:
                yield gross, gross, breite, hoehe
            else:
                yield np.stack([cv2.resize(x, mass, interpolation=cv2.INTER_AREA) for x in gross]), gross, breite, hoehe
        return
    cap = cv2.VideoCapture(video)
    try:
        while True:
            ok, bild = cap.read()
            if not ok:
                return
            hoehe, breite = bild.shape[:2]
            mittel = cv2.resize(bild, bildstrom.masse(breite, hoehe, anker.MITTEL), interpolation=cv2.INTER_AREA)
            yield mittel[None], [bild], breite, hoehe
    finally:
        cap.release()


def zeichne_stueck(video, ordner, stueck, versatz, anzahl, fps, auftraege, einzeln, kacheln, thumb_hoehe,
                   spalten_datei):
    """Draws the jobs that lie completely in this section and collects frames for the others.

    auftraege: (kind, nr, frame numbers, meta) with all numbers inside the section; einzeln: frame numbers
    to hand back (jobs that cross a boundary); kacheln: frame numbers that are a tile of gesamtbild.py.
    Returns (thumbnails {nr: [frames]}, {number: frame}, {number: tile})."""
    nutzer, faellig = {}, {}
    for j, (_, _, idx, _) in enumerate(auftraege):
        for q in set(idx):
            nutzer[q] = nutzer.get(q, 0) + 1
        faellig.setdefault(max(idx), []).append(j)
    einzeln, kacheln = set(einzeln), set(kacheln)
    gehalten, zurueck, fertige_kacheln, thumbs, spalten = {}, {}, {}, {}, []

    def fertig(j):
        art, nr, idx, meta = auftraege[j]
        bilder = [gehalten[q] if q in gehalten else gehalten[max(k for k in gehalten if k <= q)] for q in idx]
        if art == "thumb":
            thumbs[nr] = [_thumb(b, thumb_hoehe).copy() for b in bilder]
        else:
            anker.zeichne_auftrag(ordner, art, nr, idx, meta, bilder, fps)
        for q in set(idx):
            nutzer[q] -= 1
            if not nutzer[q]:
                gehalten.pop(q, None)

    g, letztes, letztes_gross = versatz, None, None
    for block, gross_block, breite, hoehe in _grosse_bilder(video, stueck):
        for bild, gross in zip(block, gross_block):
            letztes, letztes_gross = bild, gross
            spalten.append(gesamtbild.spalte(gross))
            if g in kacheln:
                fertige_kacheln[g] = gesamtbild.kachel(gross, breite, hoehe)
            if g in nutzer and nutzer[g]:
                gehalten[g] = bild.copy()
            if g in einzeln:
                zurueck[g] = bild.copy()
            for j in faellig.pop(g, ()):
                fertig(j)
            g += 1
    # Frames the second decode did not give any more: the last one stands in.
    if faellig and letztes is not None:
        for q in list(nutzer):
            if q >= g and nutzer[q]:
                gehalten[q] = letztes
        for q in sorted(faellig):
            for j in faellig[q]:
                fertig(j)
    for q in einzeln:
        if q >= g and letztes is not None:
            zurueck[q] = letztes.copy()
    for q in kacheln:
        if q >= g and letztes is not None:
            fertige_kacheln[q] = gesamtbild.kachel(letztes_gross, breite, hoehe)
    if spalten_datei and spalten:
        np.save(spalten_datei, np.stack(spalten[:anzahl]))
    return thumbs, zurueck, fertige_kacheln


# ----------------------------------------------------------------------------
# The whole video
# ----------------------------------------------------------------------------
class Analyse:
    """One run over one video. Leaving the with-block without an error removes the section cache."""

    def __init__(self, video, ordner, info=None, laenge_s=None):
        self.video, self.ordner = video, str(ordner)
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            raise RuntimeError("Video konnte nicht geoeffnet werden: " + video)
        fps = cap.get(cv2.CAP_PROP_FPS)
        ok, bild = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError("Video enthaelt keine lesbaren Bilder: " + video)
        if not fps or fps != fps or fps < 1 or fps > 240:
            fps = (info or {}).get("fps") or 25.0
        self.fps = float(fps)
        self.hoehe, self.breite = (int(x) for x in bild.shape[:2])
        dauer = (info or {}).get("dauer") or bildstrom.info(video)["dauer"]
        if not laenge_s:
            laenge_s = dauer / abschnitte(dauer) + 1e-6 if dauer else LAENGE_S
        self.plan = stuecke.plan(dauer, self.fps, laenge_s=laenge_s)
        self.cache = Path(self.ordner) / "stuecke"
        self.namen = []

    def __enter__(self):
        return self

    def __exit__(self, fehler, *_):
        if fehler is None:
            for name in self.namen:
                (self.cache / (name + ".json")).unlink(missing_ok=True)
            for datei in self.cache.glob("spalten_*.npy"):
                datei.unlink()
            try:
                self.cache.rmdir()      # stays if it still holds the overview data for gesamtbild.py
            except OSError:
                pass

    def _verteile(self, funktion, auftraege):
        """funktion(*args) for every job, in worker processes if there is more than one section."""
        arbeiter = arbeiter_zahl(len(auftraege))
        if len(self.plan) == 1 or arbeiter < 2:
            return [funktion(*a) for a in auftraege]
        vorher = {name: os.environ.get(name) for name in THREAD_VARIABLEN}
        os.environ.update({name: "1" for name in THREAD_VARIABLEN})
        try:
            with ProcessPoolExecutor(arbeiter, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_arbeiter_start) as pool:
                laufend = [pool.submit(funktion, *a) for a in auftraege]
                try:
                    return [f.result() for f in laufend]
                except BaseException:
                    for f in laufend:
                        f.cancel()
                    raise
        finally:
            for name, wert in vorher.items():
                if wert is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = wert

    def _messe_stuecke(self, versaetze, nummern):
        """Results of the sections `nummern`, from the cache where possible."""
        kennung, version = self.kennung, _code_version()
        ergebnisse, offen = {}, []
        for k in nummern:
            name = None
            if len(self.plan) > 1:
                name = stuecke.schluessel(kennung, self.plan[k], version, {"versatz": versaetze[k], "fps": self.fps})
                self.namen.append(name)
                ergebnisse[k] = stuecke.lade(self.ordner, name)
            if ergebnisse.get(k) is None:
                offen.append((k, (self.video, self.plan[k], versaetze[k], self.fps, self.ordner, name)))
        for (k, _), daten in zip(offen, self._verteile(_miss_und_speichere, [a for _, a in offen])):
            ergebnisse[k] = daten
        return ergebnisse

    def messen(self):
        fps = self.fps
        self.kennung = stuecke.datei_kennung(self.video) if len(self.plan) > 1 else None
        self._klein = anker.lies_klein(self.video, fps)[0] if len(self.plan) == 1 else None
        erstes = 0.0
        if len(self.plan) > 1:
            block = next(bildstrom.bloecke(self.video, 0.0, None, block=1), None)
            erstes = float(block.t[0]) if block else 0.0
        # Frame numbers before each section, expected from a constant frame rate ...
        versaetze = [max(0, int(math.ceil((s.a - erstes) * fps - 1e-3))) if s.nr else 0 for s in self.plan]
        if self._klein is None:
            teile = self._messe_stuecke(versaetze, range(len(self.plan)))
        else:
            teile = {0: miss_stueck(self.video, self.plan[0], 0, fps, klein=self._klein)}
        # ... and measured again where the count says otherwise (variable frame rate, timestamp offsets).
        wahr = [0] + list(np.cumsum([teile[k]["anzahl"] for k in range(len(self.plan))]).tolist())
        falsch = [k for k in range(len(self.plan)) if teile[k]["anzahl"] and versaetze[k] != wahr[k]]
        if falsch:
            teile.update(self._messe_stuecke(wahr, falsch))
        teile = [teile[k] for k in range(len(self.plan))]
        self.versaetze, self.anzahlen = wahr[:-1], [t["anzahl"] for t in teile]
        n = wahr[-1]
        if not n:
            raise RuntimeError("Video enthaelt keine lesbaren Bilder: " + self.video)
        self.n = n
        self.t = np.concatenate([np.asarray(t["t"], float) for t in teile])

        blitze = [tuple(b) for t in teile for b in t["blitze"]]
        kand = [c for t in teile for c in t["kand"]]
        schnitte = anker.waehle_schnitte([int(i) for i, _ in kand], [np.float32(s) for _, s in kand], blitze, fps)
        d = np.concatenate([np.asarray(t["d"], np.float32) for t in teile])

        nb = max(1, int(math.ceil(n / fps * anker.HZ - 1e-6)))
        bew = {name: np.zeros(nb) for name in ("energie", "tx", "ty", "zoom", "rot", "vertrauen")}
        bew.update(sicher=np.ones(nb, dtype=bool), ohne_fit=np.full(nb, 3), gueltig=np.zeros(nb, dtype=bool), nb=nb)
        for t in teile:
            for k, *werte in t["bins"]:
                if k < nb:
                    for name, wert in zip(REIHEN, werte):
                        bew[name][k] = wert
        mitten = np.minimum(n - 1, ((np.arange(nb) + 0.5) / anker.HZ * fps).astype(int))
        bew["szene_von_bin"] = np.searchsorted([0] + schnitte, mitten, side="right") - 1

        self._farben = {(a, b): tuple(f) for t in teile for a, b, f in t["farben"]}
        # Scenes longer than a section fetch their frames again, while the next steps run.
        grenzen = [0] + schnitte + [n]
        self._nachladen = threading.Thread(target=self._farben_nachladen, args=(list(zip(grenzen, grenzen[1:])),))
        self._fehler = None
        self._nachladen.start()
        bildkurve = None
        if all(t["kurve"] is not None for t in teile):
            bildkurve = (np.concatenate([np.asarray(t["kurve"][1], np.float32) for t in teile]),
                         max(t["kurve"][2] for t in teile))
        else:
            anker.AUSFAELLE.append("picture events")
        return {"fps": fps, "breite": self.breite, "hoehe": self.hoehe, "n": n, "schnitte": schnitte, "d": d,
                "bewegung": bew, "bildkurve": bildkurve}

    def farben(self, szenen_fr):
        """farben_szene() for every scene of the video."""
        self._nachladen.join()
        if self._fehler:
            raise self._fehler
        return [self._farben[(a, b)] for a, b in szenen_fr]

    def _farben_nachladen(self, szenen_fr):
        try:
            self._hole_farben(szenen_fr)
        except Exception as e:
            self._fehler = e

    def _hole_farben(self, szenen_fr):
        fehlen = {}
        for a, b in szenen_fr:
            if (a, b) not in self._farben:
                idx = np.unique(np.linspace(a, b - 1, min(8, max(1, b - a))).round().astype(int))
                fehlen[(a, b)] = [int(i) for i in idx]
        nummern = sorted({i for idx in fehlen.values() for i in idx})
        if nummern:
            bilder = bildstrom.bilder_bei(self.video, self.t[nummern], seite=anker.KLEIN)
            da = {}
            for i, bild in zip(nummern, bilder):
                da[i] = bild if bild is not None or not da else da[max(da)]
            for (a, b), idx in fehlen.items():
                self._farben[(a, b)] = anker.farben_szene(da, a, b)

    def wackeln(self, bereiche):
        """(frequency, strength) of the frames a..b of each range, see anker.wackel_werte().

        Returns a function that gives the list: the work runs in threads while zeichne() is busy (it is
        mostly ffmpeg and OpenCV, which do not hold the interpreter)."""
        if self._klein is not None:
            werte = [anker.wackel_werte(self._klein, self.fps, a, b) for a, b in bereiche]
            return lambda: werte
        pool = ThreadPoolExecutor(max_workers=2)
        laufend = [pool.submit(_wackeln, self.video, float(self.t[a]), b - a, self.fps) for a, b in bereiche]
        pool.shutdown(wait=False)
        return lambda: [f.result() for f in laufend]

    def zeichne(self, auftraege):
        """Draws all jobs (kind, nr, frame numbers, meta) and returns the thumbnails {nr: [frames]}."""
        grenzen = self.versaetze[1:]
        teil_von = lambda q: int(np.searchsorted(grenzen, q, side="right"))
        thumbs_gesamt = sum(len(a[2]) for a in auftraege if a[0] == "thumb")
        thumb_hoehe = THUMB_HOEHE if thumbs_gesamt > THUMBS_GROSS else None
        dauer = self.n / self.fps
        kacheln = gesamtbild.kachel_nummern(dauer, self.fps, self.n)
        kacheln_je = [[] for _ in self.plan]
        for q in kacheln:
            kacheln_je[teil_von(q)].append(q)

        eigene = [[] for _ in self.plan]
        einzeln = [set() for _ in self.plan]
        quer = []
        for auftrag in auftraege:
            erster, letzter = teil_von(min(auftrag[2])), teil_von(max(auftrag[2]))
            if erster == letzter:
                eigene[erster].append(auftrag)
            else:
                quer.append(auftrag)
                for q in auftrag[2]:
                    einzeln[teil_von(q)].add(q)

        self.cache.mkdir(parents=True, exist_ok=True)
        belegt = [k for k in range(len(self.plan)) if self.anzahlen[k]]
        spalten = [str(self.cache / ("spalten_%03d.npy" % k)) for k in range(len(self.plan))]
        ergebnisse = self._verteile(zeichne_stueck, [
            (self.video, self.ordner, self.plan[k], self.versaetze[k], self.anzahlen[k], self.fps, eigene[k],
             sorted(einzeln[k]), kacheln_je[k], thumb_hoehe, spalten[k]) for k in belegt])

        thumbs, bilder, gross = {}, {}, {}
        for eigene_thumbs, zurueck, fertige_kacheln in ergebnisse:
            thumbs.update(eigene_thumbs)
            bilder.update(zurueck)
            gross.update(fertige_kacheln)
        for art, nr, idx, meta in quer:
            fr = [bilder[q] for q in idx]
            if art == "thumb":
                thumbs[nr] = [_thumb(b, thumb_hoehe) for b in fr]
            else:
                anker.zeichne_auftrag(self.ordner, art, nr, idx, meta, fr, self.fps)
        try:
            gesamtbild.speichere_uebersicht(self.video, self.ordner, self.fps,
                                            np.concatenate([np.load(spalten[k]) for k in belegt]),
                                            {q: gross[q] for q in kacheln if q in gross})
        except (OSError, ValueError) as e:
            print("Hinweis: Uebersichtsdaten nicht gespeichert: %s" % e)     # gesamtbild.py decodes again
        return thumbs
