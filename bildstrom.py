"""Decodes a video with ffmpeg and hands the frames on in blocks, so no module has to hold them all.

bloecke(video, von_s, bis_s) yields every frame with von_s <= t < bis_s exactly once, as BGR blocks
with their timestamps. Times are seconds on the file's own timeline (format start_time = 0), the same
for every section, so neighbouring sections fit together without a gap or a double frame.
"""
import json
import math
import os
import queue
import re
import subprocess
import threading
from collections import deque, namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

SEITE = 128          # long side of the analysis frames (anker.KLEIN)
SEITE_GROSS = 320    # long side of pictures that are looked at (anker.MITTEL)
BLOCK = 256
VORLAUF_S = 5.0      # seek this far ahead of the wanted start; see _lauf

Block = namedtuple("Block", "nr0 t bgr")     # nr0: number of the first frame, counted from von_s

_STEMPEL = re.compile(r" n: *\d+ +pts: *(-?\d+|NOPTS)")
_ZEITBASIS = re.compile(r"config in time_base: (\d+)/(\d+)")


def info(video):
    """Stream index, displayed width and height, fps and start of the file's timeline."""
    p = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", video],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    j = json.loads(p.stdout or "{}")
    bilder = [s for s in j.get("streams", []) if s.get("codec_type") == "video"
              and not s.get("disposition", {}).get("attached_pic")]
    if not bilder:
        raise RuntimeError("No video stream found: " + video)
    s = bilder[0]

    def zahl(wert, sonst):
        try:
            a, _, b = str(wert).partition("/")
            x = float(a) / float(b or 1)
            return x if math.isfinite(x) else sonst
        except (ValueError, ZeroDivisionError):
            return sonst

    fps = zahl(s.get("avg_frame_rate"), 0.0)
    if not 1 <= fps <= 480:
        fps = zahl(s.get("r_frame_rate"), 0.0)
        if not 1 <= fps <= 480:
            fps = 25.0
    breite, hoehe = int(s["width"]), int(s["height"])
    # ffmpeg turns rotated recordings upright while decoding.
    drehung = [d.get("rotation") for d in s.get("side_data_list", []) if d.get("rotation") is not None]
    if drehung and int(round(zahl(drehung[0], 0))) % 180:
        breite, hoehe = hoehe, breite
    format_ = j.get("format", {})
    return {"index": s.get("index", 0), "breite": breite, "hoehe": hoehe, "fps": fps,
            "start": zahl(format_.get("start_time"), 0.0), "dauer": zahl(format_.get("duration"), None)}


def masse(breite, hoehe, seite):
    """(width, height) with the long side at `seite`, computed like anker.lies_klein."""
    f = seite / float(max(breite, hoehe))
    return max(8, int(round(breite * f))), max(8, int(round(hoehe * f)))


def klein(bgr, lange_seite=SEITE):
    """A frame or a block of frames, scaled so that the long side is `lange_seite`."""
    if bgr.ndim == 4:
        return np.stack([klein(b, lange_seite) for b in bgr])
    return cv2.resize(bgr, masse(bgr.shape[1], bgr.shape[0], lange_seite), interpolation=cv2.INTER_AREA)


def grau(bgr):
    """A frame or a block of frames as gray."""
    if bgr.ndim == 4:
        return np.stack([grau(b) for b in bgr])
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _skala(breite, hoehe, genau=True):
    """Filter from decoded frame to analysis pixels. Turning into RGB before scaling gives the same pixels as
    OpenCV (decode, then INTER_AREA), which the measurement thresholds were set with: mean difference 0.02 of
    255 instead of 1.1 when the YUV planes are scaled directly. BGRA is the quick conversion path, but still
    half the decoding time again; genau=False scales first, for pictures that are only looked at."""
    davor = "format=bgra," if genau else ""
    return davor + "scale=%d:%d:flags=area,format=bgr24" % (breite, hoehe)


def _protokoll(rohr, zeiten, rest):
    """Drains ffmpeg's log in a thread (a full pipe would stall it) and queues one timestamp per frame."""
    basis = None
    try:
        for zeile in rohr:
            text = zeile.decode("utf-8", "replace")
            if "Parsed_showinfo" not in text:
                rest.append(text.rstrip())
                continue
            m = _STEMPEL.search(text)
            if m:
                zeiten.put(None if m.group(1) == "NOPTS" or basis is None else int(m.group(1)) * basis)
                continue
            m = _ZEITBASIS.search(text)
            if m:
                basis = int(m.group(1)) / int(m.group(2))
    finally:
        zeiten.put(StopIteration)


def _lauf(video, kenn, suche, ende, breite, hoehe, neben, genau=True, threads=None):
    """One ffmpeg run from `suche` (seconds) on. Yields (raw timestamp or None, frame bytes as array)."""
    groesse = breite * hoehe * 3
    skala = _skala(breite, hoehe, genau)
    for durchreichen in ("-fps_mode", "-vsync"):     # -fps_mode needs ffmpeg 5.1
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-v", "info", "-nostdin", "-y", "-copyts"]
        if suche > 0:
            cmd += ["-ss", "%.6f" % suche]
        if threads:
            cmd += ["-threads", str(threads)]
        if ende is not None:
            cmd += ["-t", "%.6f" % (ende - suche + VORLAUF_S)]
        cmd += ["-i", video]
        if neben is None:
            cmd += ["-map", "0:%d" % kenn, "-vf", "showinfo=checksum=0," + skala,
                    durchreichen, "passthrough", "-f", "rawvideo", "-"]
        else:
            ordner, seite_b, seite_h, fps = neben
            # First frame of every 1/fps second; _bei_auswahl() repeats this rule for the times.
            wahl = "select='isnan(prev_selected_t)+gt(floor(t*%r),floor(prev_selected_t*%r))'" % (fps, fps)
            graph = "[0:%d]showinfo=checksum=0,split=2[a][b];[a]%s[haupt];[b]%s,scale=%d:%d:flags=area[neben]" % (
                kenn, skala, wahl, seite_b, seite_h)
            cmd += ["-filter_complex", graph, "-map", "[haupt]", durchreichen, "passthrough", "-f", "rawvideo", "-",
                    "-map", "[neben]", durchreichen, "passthrough", "-c:v", "mjpeg", "-q:v", "3", "-f", "image2",
                    # image2 reads the whole path as a pattern: a "%" in the folder name has to be doubled.
                    os.path.join(str(Path(ordner)).replace("%", "%%"), "%07d.jpg")]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        zeiten, rest = queue.Queue(), deque(maxlen=20)
        leser = threading.Thread(target=_protokoll, args=(proc.stderr, zeiten, rest), daemon=True)
        leser.start()
        anzahl = 0
        try:
            while True:
                puffer = np.empty(groesse, dtype=np.uint8)
                sicht, voll = memoryview(puffer), 0
                while voll < groesse:
                    n = proc.stdout.readinto(sicht[voll:])
                    if not n:
                        break
                    voll += n
                if voll < groesse:
                    break
                t = zeiten.get(timeout=120)
                if t is StopIteration:
                    raise RuntimeError("ffmpeg gave frames without timestamps: " + video)
                anzahl += 1
                yield t, puffer
            proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            leser.join()
            proc.stdout.close()
            proc.stderr.close()
        if proc.returncode == 0:
            return
        if anzahl == 0 and durchreichen == "-fps_mode" and any("fps_mode" in z for z in rest):
            continue
        raise RuntimeError("ffmpeg could not decode %s: %s" % (video, " | ".join(list(rest)[-5:])))


def bloecke(video, von_s=0.0, bis_s=None, seite=SEITE, block=BLOCK, neben=None, genau=True, threads=None):
    """Blocks of up to `block` frames with von_s <= t < bis_s (bis_s None: to the end).

    von_s <= 0 includes everything from the first frame on. neben = dict(ordner=..., seite=320,
    fps=1.0, liste=[]) additionally writes one larger JPEG per 1/fps second from the same ffmpeg
    process into the empty folder `ordner` and appends (t, path) to `liste` once all blocks are read.
    genau=False gives slightly different pixels than OpenCV but decodes faster, see _skala().
    threads limits ffmpeg's decoder threads (less memory when several run side by side).
    """
    i = info(video)
    breite, hoehe = masse(i["breite"], i["hoehe"], seite)
    zweit = None
    if neben is not None:
        Path(neben["ordner"]).mkdir(parents=True, exist_ok=True)
        fps = float(neben.get("fps", 1.0))
        zweit = (neben["ordner"], *masse(i["breite"], i["hoehe"], neben.get("seite", SEITE_GROSS)), fps)
    von = max(0.0, float(von_s))
    bis = math.inf if bis_s is None else float(bis_s)
    vorlauf = VORLAUF_S
    while True:
        suche = max(0.0, math.floor(von - vorlauf))     # whole seconds: exact in every time base
        lauf = _lauf(video, i["index"], suche, bis_s, breite, hoehe, zweit, genau, threads)
        sammlung, zeiten, gewaehlt = [], [], []
        nr, erstes, letzte_wahl, zaehler, neu_suchen = 0, True, None, 0, False
        for roh, puffer in lauf:
            t = (zaehler / i["fps"] + suche) if roh is None else roh - i["start"]
            zaehler += 1
            if erstes and suche > 0 and t >= von:
                # The seek landed behind the wanted start (MPEG-TS does that, or a long gap
                # between two frames): only an earlier frame proves that nothing was skipped.
                neu_suchen = True
                break
            erstes = False
            if zweit is not None:
                wert = t + i["start"] if roh is None else roh
                stufe = math.floor(wert * zweit[3])
                if letzte_wahl is None or stufe > letzte_wahl:
                    letzte_wahl = stufe
                    gewaehlt.append(t)
            if von_s > 0 and t < von or t >= bis:
                continue
            sammlung.append(puffer)
            zeiten.append(t)
            if len(sammlung) == block:
                yield Block(nr, np.array(zeiten), np.stack(sammlung).reshape(block, hoehe, breite, 3))
                nr += block
                sammlung, zeiten = [], []
        if neu_suchen or (suche > 0 and erstes):
            lauf.close()
            vorlauf *= 4
            continue
        if sammlung:
            yield Block(nr, np.array(zeiten), np.stack(sammlung).reshape(len(sammlung), hoehe, breite, 3))
        if zweit is not None:
            for k, t in enumerate(gewaehlt, 1):
                pfad = Path(zweit[0]) / ("%07d.jpg" % k)
                if (von_s <= 0 or t >= von) and t < bis and pfad.is_file():
                    neben.setdefault("liste", []).append((t, str(pfad)))
        return


def bilder_bei(video, zeiten, seite=SEITE_GROSS, jobs=4):
    """One BGR picture per time (the first frame at or after it), None where there is none.

    Each picture costs one seek and decodes VORLAUF_S seconds before it (a seek alone can show a
    broken picture in AVI), so this is for chosen frames, not for every second of a long film.
    """
    i = info(video)
    breite, hoehe = masse(i["breite"], i["hoehe"], seite)

    def eines(t):
        # 1 ms earlier, so a time taken from bloecke() hits that very frame despite rounding.
        ab, vorlauf = max(0.0, t - 0.001), VORLAUF_S
        while True:
            suche = max(0.0, ab - vorlauf)
            cmd = ["ffmpeg", "-hide_banner", "-nostats", "-v", "info", "-nostdin", "-threads", "1", "-copyts"]
            if suche > 0:       # "-ss 0" is still a seek and can skip the first frames (AVI with B-frames)
                cmd += ["-ss", "%.6f" % suche]
            cmd += ["-i", video, "-map", "0:%d" % i["index"], "-frames:v", "1", "-vf",
                   "showinfo=checksum=0,select='gte(t,%.6f)',%s"
                   % (ab + i["start"] if t > 0 else -1e9, _skala(breite, hoehe)),
                   "-f", "rawvideo", "-"]
            p = subprocess.run(cmd, capture_output=True, timeout=600)
            log = p.stderr.decode("utf-8", "replace")
            basis, stempel = _ZEITBASIS.search(log), _STEMPEL.search(log)
            erster = None
            if basis and stempel and stempel.group(1) != "NOPTS":
                erster = int(stempel.group(1)) * int(basis.group(1)) / int(basis.group(2)) - i["start"]
            # A seek can land behind the wanted time (MPEG-TS): an earlier frame must come first.
            if suche == 0 or (erster is not None and erster < ab):
                break
            vorlauf *= 4
        if len(p.stdout) < breite * hoehe * 3:
            return None
        return np.frombuffer(p.stdout[:breite * hoehe * 3], dtype=np.uint8).reshape(hoehe, breite, 3).copy()

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        return list(pool.map(eines, [float(t) for t in zeiten]))
