# -*- coding: utf-8 -*-
"""anker.py - gemessene Fakten (Anker) und Bilder zu einem Video.

Aufruf:  python anker.py <video> <ausgabeordner> [--ohne-sprache|--no-speech] [--ohne-klang|--no-listening] [--ohne-musik|--no-music] [--erlaube-lang|--allow-long]
Import:  from anker import analysiere; d = analysiere(video, ausgabeordner, sprache=True, klang=True, musik=True, erlaube_lang=False)

Schreibt anker.json, zeitachse.png, streifen/, uebergaenge/, spuren/ in den Ausgabeordner.
"""
import os
import sys
import bisect
import json
import math
import time
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import cv2

from scripts.bilddatei import schreibe_bild
from scripts.setup import ffmpeg_problem

HZ = 10                  # Abtastrate der Kurven
KLEIN = 128              # lange Seite der Analysebilder
MITTEL = 320             # lange Seite der Bilder fuer die Ausgabe
MIN_SCHNITT_ABSTAND = 0.15
FLASH_MAX_BROKEN = 0.22     # up to this share of changed 8x8 blocks, only the light changed
FLASH_MAX_S = 0.25          # a full flash returns to the previous picture within this time
CAMERA_MIN_MATCH = 0.92     # correlation at which a shift or zoom explains a change during motion
JUMP_MIN_CELLS = 6          # of 4x4 image cells that must change for a jump cut
AUSGABE_MAX = 2000       # lange Seite der Streifen-/Uebergangsbilder
# Camera model (rates per second; lengths as fraction of the long side)
SCHWENK_SCHWELLE = 0.06
ZOOM_SCHWELLE = 0.12
DREH_SCHWELLE = 0.12     # rad/s, about 7 degrees/s
RASTER_PX = 4            # spacing of the point grid on the small frames
MIN_PUNKTE = 12          # fewer textured points: nothing to fit
MIN_INLIER = 0.5         # share of textured points that must follow one common motion
MIN_ZELLEN = 6           # of 4x4 image cells that must hold inliers before a camera motion is believed
HALT_DIFF = 0.4          # mean grey difference below which two frames show the same held picture
MAX_HALT_S = 0.15        # longest hold that is skipped (on 3s at 24 fps is 0.125 s)
# Why a camera section has no confidence value (0 = a transform was fitted)
OHNE_FIT = {1: "no texture", 2: "solid background", 3: "not measured"}
MAX_DAUER_S = 6 * 3600   # Speicher-Notbremse: Abbruch vor dem Einlesen; --erlaube-lang uebergeht das


class VideoZuLang(Exception):
    """Video ueber MAX_DAUER_S; wird vor dem Einlesen der Bilder ausgeloest."""


# ----------------------------------------------------------------------------
# Hilfen
# ----------------------------------------------------------------------------
def r(x, n=3):
    if x is None:
        return None
    return round(float(x), n)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(str(type(o)))


def sonde(video):
    """ffprobe: fps, Dauer, Tonspur."""
    info = {"fps": None, "dauer": None, "hat_ton": False}
    try:
        p = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", video],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        j = json.loads(p.stdout or "{}")
        for s in j.get("streams", []):
            if s.get("codec_type") == "video" and info["fps"] is None:
                a = s.get("avg_frame_rate", "0/1")
                try:
                    zaehler, nenner = a.split("/")
                    if float(nenner) != 0 and float(zaehler) > 0:
                        info["fps"] = float(zaehler) / float(nenner)
                except Exception:
                    pass
            if s.get("codec_type") == "audio":
                info["hat_ton"] = True
        try:
            info["dauer"] = float(j.get("format", {}).get("duration"))
        except Exception:
            pass
    except Exception:
        pass
    return info


def lies_klein(video, fps_vorgabe):
    """Erster Durchlauf: alle Bilder verkleinert (BGR)."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError("Video konnte nicht geoeffnet werden: " + video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1 or fps > 240:
        fps = fps_vorgabe or 25.0
    klein = []
    b = h = None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if b is None:
            h, b = fr.shape[:2]
            f = KLEIN / float(max(h, b))
            kw, kh = max(8, int(round(b * f))), max(8, int(round(h * f)))
        klein.append(cv2.resize(fr, (kw, kh), interpolation=cv2.INTER_AREA))
    cap.release()
    if not klein:
        raise RuntimeError("Video enthaelt keine lesbaren Bilder: " + video)
    return np.stack(klein), float(fps), int(b), int(h)


# ----------------------------------------------------------------------------
# Schnitte
# ----------------------------------------------------------------------------
def _foreground_replaced(before, after):
    """Evidence for a cut on a dominant shared background, not an added overlay."""
    a = before.astype(np.int16)
    b = after.astype(np.int16)
    bg = np.median(a.reshape(-1, 3), axis=0).astype(np.int16)
    old_fg = np.max(np.abs(a - bg), axis=2) > 24
    new_fg = np.max(np.abs(b - bg), axis=2) > 24
    # Restrict the relaxed detector to an actual shared, dominant background.
    if old_fg.mean() > 0.5 or new_fg.mean() > 0.5 or old_fg.mean() < 0.005:
        return False

    # A little translation or codec ringing should not count as replacement.
    # Match old foreground colours within one pixel in the new small frame.
    h, w = old_fg.shape
    padded = np.pad(b, ((1, 1), (1, 1), (0, 0)), mode="edge")
    match = np.zeros_like(old_fg)
    for dy in range(3):
        for dx in range(3):
            diff = np.max(np.abs(a - padded[dy:dy + h, dx:dx + w]), axis=2)
            match |= diff <= 24

    # Most of the previous foreground must disappear or change its colour.
    return np.count_nonzero(old_fg & ~match) > 0.6 * np.count_nonzero(old_fg)


def _structure_change(a, b):
    """Compare gray frames block by block, ignoring brightness and contrast.

    Returns (share of textured 8x8 blocks that no longer match, share of blocks with texture).
    """
    h, w = a.shape[0] // 8 * 8, a.shape[1] // 8 * 8
    x, y = (f[:h, :w].reshape(h // 8, 8, w // 8, 8).swapaxes(1, 2).reshape(-1, 64).astype(np.float32)
            for f in (a, b))
    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)
    sx, sy = np.sqrt((x * x).mean(axis=1)), np.sqrt((y * y).mean(axis=1))
    textured = np.maximum(sx, sy) > 6.0
    if not textured.any():
        return 0.0, 0.0
    corr = (x * y).mean(axis=1)[textured] / (sx[textured] * sy[textured] + 9.0)
    return float((corr < 0.5).mean()), float(textured.mean())


def _same_picture(a, b):
    """The layout survives from a to b; only light changed. False if too flat to tell."""
    broken, textured = _structure_change(a, b)
    return textured >= 0.15 and broken < FLASH_MAX_BROKEN


def _camera_match(a, b):
    """Best correlation of the middle of one gray frame inside the other, over shifts and zoom steps."""
    h, w = a.shape
    ch, cw = int(h * 0.35), int(w * 0.35)
    best = 0.0
    for x, y in ((a, b), (b, a)):
        middle = y[(h - ch) // 2:(h - ch) // 2 + ch, (w - cw) // 2:(w - cw) // 2 + cw]
        for scale in (0.8, 0.87, 0.93, 1.0, 1.07, 1.15, 1.25):
            t = cv2.resize(middle, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if t.std() >= 4.0:
                best = max(best, float(cv2.matchTemplate(x, t, cv2.TM_CCOEFF_NORMED).max()))
    return best


def _changes_spread(before, after):
    """True if the change is spread over the picture, not one graphic popping up."""
    changed = cv2.absdiff(before, after).max(axis=2) > 24
    h, w = changed.shape
    cells = sum(changed[y * h // 4:(y + 1) * h // 4, x * w // 4:(x + 1) * w // 4].mean() > 0.1
                for y in range(4) for x in range(4))
    return cells >= JUMP_MIN_CELLS


def erkenne_schnitte(klein, fps):
    """Gibt (Schnitt-Bildindizes, d) zurueck; Index = erstes Bild der neuen Szene."""
    kand, blitze, d = schnitt_kandidaten(klein, fps)
    return waehle_schnitte(kand, d[kand] if kand else [], blitze, fps), d


def schnitt_kandidaten(klein, fps):
    """(candidate frames, flashes as (first, back), d): everything that only needs the frames nearby."""
    n = len(klein)
    d = np.zeros(n, dtype=np.float32)
    hd = np.zeros(n, dtype=np.float32)
    if n < 2:
        return [], [], d
    hist_alt = None
    for i in range(n):
        hs = []
        for c in range(3):
            hh = cv2.calcHist([klein[i]], [c], None, [16], [0, 256]).ravel()
            hs.append(hh / hh.sum())
        hist = np.concatenate(hs)
        if i > 0:
            d[i] = np.abs(klein[i].astype(np.int16) - klein[i - 1].astype(np.int16)).mean()
            hd[i] = 0.5 * np.abs(hist - hist_alt).sum() / 3.0
        hist_alt = hist
    def grau(i):
        return cv2.cvtColor(klein[i], cv2.COLOR_BGR2GRAY)

    blitz_len = max(1, int(round(FLASH_MAX_S * fps)))
    blitze = []
    kand = []
    for i in range(1, n):
        lo, hi = max(1, i - 8), min(n, i + 9)
        fenster = np.concatenate([d[lo:i], d[i + 1:hi]])
        ref = float(np.median(fenster)) if len(fenster) else 0.0
        normal = d[i] >= max(10.0, 3.0 * ref + 4.0) and (hd[i] >= 0.10 or d[i] >= 30.0)
        # A shared background dilutes both whole-frame scores. Allow a
        # smaller jump only when the histogram changes AND it stands out
        # more strongly from the surrounding motion.
        foreground = hd[i] >= 0.06 and d[i] >= max(6.0, 3.5 * ref + 2.0)
        # Jump cut: same background, the person is suddenly elsewhere. Only a
        # single spike in an otherwise calm shot counts.
        nachbarn = float(np.concatenate([d[max(1, i - 3):i], d[i + 1:i + 4]]).max(initial=0.0))
        jump = d[i] >= max(12.0, 3.0 * ref + 4.0, 3.5 * nachbarn)
        if not (normal or (foreground and _foreground_replaced(klein[i - 1], klein[i]))
                or (jump and _changes_spread(klein[i - 1], klein[i]))):
            continue
        a, b = grau(i - 1), grau(i)
        # Light flicker: the same picture, only brighter or darker.
        if _same_picture(a, b):
            continue
        # A full flash hides the picture; within a few frames it is back.
        if abs(float(b.mean()) - float(a.mean())) > 40.0:
            zurueck = next((k for k in range(i + 1, min(n, i + 1 + blitz_len)) if _same_picture(a, grau(k))), None)
            if zurueck is not None:
                blitze.append((i, zurueck))
                continue
        # Whip pan or fast zoom: motion goes on around it and explains the change.
        if nachbarn >= 0.7 * d[i] and _camera_match(a, b) >= CAMERA_MIN_MATCH:
            continue
        kand.append(i)
    return kand, blitze, d


def waehle_schnitte(kand, staerke, blitze, fps):
    """Cuts among the candidates of the whole video: none inside a flash, the strongest first, not closer
    together than MIN_SCHNITT_ABSTAND."""
    nach_start = sorted(blitze)
    starts = [a for a, _ in nach_start]
    bis = list(np.maximum.accumulate([b for _, b in nach_start])) if nach_start else []

    def im_blitz(i):
        k = bisect.bisect_left(starts, i)        # flashes that began before frame i
        return k > 0 and i <= bis[k - 1]

    abstand = int(math.ceil(MIN_SCHNITT_ABSTAND * fps))
    gewaehlt = []
    for _, i in sorted((-s, i) for i, s in zip(kand, staerke)):
        if im_blitz(i):
            continue
        k = bisect.bisect_left(gewaehlt, i)
        if (k == 0 or i - gewaehlt[k - 1] >= abstand) and (k == len(gewaehlt) or gewaehlt[k] - i >= abstand):
            gewaehlt.insert(k, i)
    return gewaehlt


# ----------------------------------------------------------------------------
# Bewegung
# ----------------------------------------------------------------------------
def _kamera_punkte(h, b):
    yy, xx = np.mgrid[RASTER_PX // 2:h:RASTER_PX, RASTER_PX // 2:b:RASTER_PX]
    return np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float32)


def _fluss():
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    dis.setFinestScale(1)  # the default is too coarse for frames of this size
    return dis


def ist_einfarbige_flaeche(a, b):
    """True if one solid colour that does not change fills most of both gray frames (flat graphic).

    A letterboxed video is not one: there the other pixels form a large, densely filled window.
    """
    farbe = float(np.median(a))
    anders = (np.abs(a - farbe) > 3) | (np.abs(b - farbe) > 3)
    if anders.mean() > 0.4:
        return False
    if not anders.any():
        return True
    x, y, w, h = cv2.boundingRect(anders.astype(np.uint8))
    return not (w * h >= 0.25 * a.size and anders.sum() >= 0.8 * w * h)


def schaetze_kamera(a, b, punkte, dis):
    """Fit one similarity transform to the DIS flow of textured grid points (gray frames a -> b).

    Returns (tx, ty, scale, angle, inlier_share, cells): tx/ty is the movement of the image centre in
    pixels, angle in radians (positive = clockwise on screen). inlier_share is None when the frame has
    too little texture to tell anything.
    """
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1)
    textur = cv2.blur(np.abs(gx) + np.abs(gy), (5, 5))
    x, y = punkte[:, 0].astype(int), punkte[:, 1].astype(int)
    p = punkte[textur[y, x] > 40.0]
    if len(p) < MIN_PUNKTE:
        return 0.0, 0.0, 1.0, 0.0, None, 0
    fl = dis.calc(a, b, None)
    q = p + fl[p[:, 1].astype(int), p[:, 0].astype(int)]
    cv2.setRNGSeed(0)
    m, inl = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=0.5)
    if m is None:
        return 0.0, 0.0, 1.0, 0.0, 0.0, 0
    inl = inl.ravel().astype(bool)
    h, w = a.shape
    mitte = np.array([w / 2.0, h / 2.0])
    t = m[:, :2] @ mitte + m[:, 2] - mitte
    zellen = {(int(px * 4 // w), int(py * 4 // h)) for px, py in p[inl]}
    return (float(t[0]), float(t[1]), float(math.hypot(m[0, 0], m[1, 0])), float(math.atan2(m[1, 0], m[0, 0])),
            float(inl.mean()), len(zellen))


def ohne_halt(g, fi, fj, ss, se, max_halt):
    """Animation on 2s/3s repeats pictures; a pair of repeats looks like a still camera.

    Returns the frame pair moved to the starts of the held pictures (inside scene ss..se), or the
    given pair if nothing is held there or the picture does not change within max_halt frames.
    """
    def gleich(i, j):
        return cv2.absdiff(g(i), g(j)).mean() < HALT_DIFF

    if not (gleich(fi, fj) or (fi > ss and gleich(fi - 1, fi))):
        return fi, fj
    a, b = fi, fj
    while a > max(ss, fi - max_halt) and gleich(a - 1, fi):
        a -= 1
    if gleich(fi, fj):
        while b < min(se - 1, fj + max_halt) and gleich(fi, b):
            b += 1
    else:
        while b - 1 > fi and gleich(b - 1, b):
            b -= 1
    return (fi, fj) if gleich(a, b) else (a, b)


def berechne_bewegung(klein, fps, szenen_fr):
    """Optischer Fluss 10x pro Sekunde. Gibt Dict mit Reihen pro Abtastwert zurueck.

    Farneback flow gives the motion energy; the camera (tx, ty, zoom, rot) comes from a robust fit to DIS flow.
    """
    n = len(klein)
    nb = max(1, int(math.ceil(n / fps * HZ - 1e-6)))
    return bewegung_werte(klein, fps, szenen_fr, range(nb), n)


def bewegung_werte(klein, fps, szenen_fr, ks, n, versatz=0):
    """The values of berechne_bewegung() for the samples `ks`, one entry each. klein may be a section of
    the video: its first frame is number `versatz`, n counts the frames of the video, and szenen_fr and the
    sample numbers refer to the whole video."""
    nb = len(ks)
    s = max(1, int(round(fps / 20.0)))
    max_halt = max(1, int(round(MAX_HALT_S * fps)))
    lang = float(max(klein.shape[1], klein.shape[2]))
    energie = np.zeros(nb)
    tx = np.zeros(nb)
    ty = np.zeros(nb)
    zoom = np.zeros(nb)
    rot = np.zeros(nb)
    vertrauen = np.zeros(nb)
    sicher = np.ones(nb, dtype=bool)
    ohne_fit = np.full(nb, 3)
    gueltig = np.zeros(nb, dtype=bool)
    szene_von_bin = np.zeros(nb, dtype=int)
    starts = [a for a, _ in szenen_fr]
    h, b = klein.shape[1:3]
    punkte = _kamera_punkte(h, b)
    dis = _fluss()
    cache = {}

    def g(i):
        if i not in cache:
            cache[i] = cv2.cvtColor(klein[i - versatz], cv2.COLOR_BGR2GRAY)
            if len(cache) > 12:
                cache.pop(next(iter(cache)))
        return cache[i]

    for j, k in enumerate(ks):
        tc = (k + 0.5) / HZ
        fc = min(n - 1, int(tc * fps))
        m = bisect.bisect_right(starts, fc) - 1
        szene_von_bin[j] = m
        ss, se = szenen_fr[m]
        fi = int(round(tc * fps - s / 2.0))
        fi = max(fi, ss)
        fj = fi + s
        if fj > se - 1:
            fj = se - 1
            fi = fj - s
        if fi < ss:
            continue
        fi, fj = ohne_halt(g, fi, fj, ss, se, max_halt)
        dt = (fj - fi) / fps
        fl = cv2.calcOpticalFlowFarneback(g(fi), g(fj), None, 0.5, 3, 15, 3, 5, 1.2, 0)
        u = fl[..., 0]
        v = fl[..., 1]
        mag = np.sqrt(u * u + v * v)
        flach = mag.ravel()
        ab95 = int(len(flach) * 0.95)
        top = np.partition(flach, ab95)[ab95:]
        roh = 0.5 * (float(mag.mean()) + float(top.mean() if len(top) else 0.0))
        speed = roh / lang / dt
        energie[j] = 1.0 - math.exp(-speed / 0.35)
        dx, dy, skala, winkel, anteil, zellen = schaetze_kamera(g(fi), g(fj), punkte, dis)
        # On an unchanged solid canvas only objects move, not the camera.
        flaeche = ist_einfarbige_flaeche(g(fi).astype(np.int16), g(fj).astype(np.int16))
        ohne_fit[j] = 1 if anteil is None else (2 if flaeche else 0)
        if not ohne_fit[j]:
            tx[j] = dx / lang / dt
            ty[j] = dy / lang / dt
            zoom[j] = (skala - 1.0) / dt
            rot[j] = winkel / dt
            vertrauen[j] = anteil
            bewegt = (math.hypot(tx[j], ty[j]) > SCHWENK_SCHWELLE or abs(zoom[j]) > ZOOM_SCHWELLE
                      or abs(rot[j]) > DREH_SCHWELLE)
            # No common motion at all, or motion that only one small textured area supports.
            sicher[j] = anteil >= MIN_INLIER and (zellen >= MIN_ZELLEN or not bewegt)
        gueltig[j] = True
    return {"energie": energie, "tx": tx, "ty": ty, "zoom": zoom, "rot": rot, "vertrauen": vertrauen,
            "sicher": sicher, "ohne_fit": ohne_fit, "gueltig": gueltig, "szene_von_bin": szene_von_bin, "nb": nb}


def fuelle_ungueltige(bew):
    """Ungueltige Abtastwerte (z. B. sehr kurze Szenen) mit Nachbarwert derselben Szene fuellen, sonst 0."""
    nb = bew["nb"]
    for k in range(nb):
        if bew["gueltig"][k]:
            continue
        m = bew["szene_von_bin"][k]
        for dist in range(1, nb):
            # Scene numbers only grow: once both sides have left the scene there is nothing to find.
            if ((k - dist < 0 or bew["szene_von_bin"][k - dist] != m)
                    and (k + dist >= nb or bew["szene_von_bin"][k + dist] != m)):
                break
            for kk in (k - dist, k + dist):
                if 0 <= kk < nb and bew["gueltig"][kk] and bew["szene_von_bin"][kk] == m:
                    for key in ("energie", "tx", "ty", "zoom", "rot", "vertrauen", "sicher", "ohne_fit"):
                        bew[key][k] = bew[key][kk]
                    break
            else:
                continue
            break


def bestimme_kamera(bew):
    """Pro Abtastwert Kamerabewegung benennen, dann zu Abschnitten zusammenfassen."""
    nb = bew["nb"]
    tx, ty, zoom, rot, sicher = bew["tx"], bew["ty"], bew["zoom"], bew["rot"], bew["sicher"]
    tsp = np.sqrt(tx ** 2 + ty ** 2)
    art = []
    for k in range(nb):
        # Compare by the displacement near the image edge; the strongest component above its threshold wins.
        kand = [(wert, name) for wert, name, schwelle, roh in (
            (0.5 * abs(zoom[k]), "zoom", ZOOM_SCHWELLE, abs(zoom[k])),
            (tsp[k], "schwenk", SCHWENK_SCHWELLE, tsp[k]),
            (0.5 * abs(rot[k]), "drehung", DREH_SCHWELLE, abs(rot[k]))) if roh > schwelle]
        if not sicher[k]:
            art.append("uncertain")
        else:
            art.append(max(kand)[1] if kand else "stand")
    # Wackeln: viel Weg, aber kaum Netto-Verschiebung im 0,5-s-Fenster
    for k in range(nb):
        lo, hi = max(0, k - 2), min(nb, k + 3)
        ok = [i for i in range(lo, hi) if sicher[i]]
        if len(ok) < 4:
            continue
        sa = float(tsp[ok].sum())
        netto = float(np.hypot(tx[ok].sum(), ty[ok].sum()))
        if sa / len(ok) > 0.04 and netto < 0.4 * sa and art[k] in ("stand", "schwenk", "wackeln"):
            art[k] = "wackeln"
    # Mehrheitsfilter ueber 3 (ohne Szenengrenzen zu beachten ist unkritisch)
    glatt = list(art)
    for k in range(1, nb - 1):
        if art[k - 1] == art[k + 1] and art[k] != art[k - 1]:
            glatt[k] = art[k - 1]
    art = glatt
    return art, tsp


def richtung_text(art, tx, ty, zoom, rot=0.0):
    if art == "zoom":
        return "ein" if zoom > 0 else "aus"
    if art == "drehung":
        # content turning clockwise on screen means the camera rolls counter-clockwise
        return "ccw" if rot > 0 else "cw"
    if art == "schwenk":
        # Inhalt bewegt sich nach rechts -> Kamera schwenkt nach links
        teile = []
        ax, ay = abs(tx), abs(ty)
        if ax >= 0.5 * ay:
            teile.append("links" if tx > 0 else "rechts")
        if ay >= 0.5 * ax:
            teile.append("oben" if ty > 0 else "unten")
        return "_".join(teile)
    return None


def kamera_abschnitte(bew, art, tsp, szenen_zeit):
    """Abschnitte (start, ende, art, richtung, staerke); an Szenengrenzen getrennt."""
    nb = bew["nb"]
    abschn = []
    k = 0
    dauer = szenen_zeit[-1][1]
    while k < nb:
        m = bew["szene_von_bin"][k]
        j = k
        while j + 1 < nb and art[j + 1] == art[k] and bew["szene_von_bin"][j + 1] == m:
            j += 1
        a = art[k]
        sl = slice(k, j + 1)
        sx, sy, sz = float(bew["tx"][sl].mean()), float(bew["ty"][sl].mean()), float(bew["zoom"][sl].mean())
        sr = float(bew["rot"][sl].mean())
        if a in ("stand", "uncertain"):
            st = 0.0
        else:
            staerken = np.maximum(tsp[sl], 0.5 * np.abs(bew["zoom"][sl]))
            if a == "drehung":
                staerken = np.maximum(staerken, 0.5 * np.abs(bew["rot"][sl]))
            st = float(np.mean(staerken)) / 0.5
        start = max(k / HZ, szenen_zeit[m][0])
        ende = min((j + 1) / HZ, szenen_zeit[m][1], dauer)
        if ende > start:
            gefittet = bew["ohne_fit"][sl] == 0
            # schwenk_x/y, zoom_rate and drehung_grad_s describe the camera: right, down, in and clockwise
            # are positive. vertrauen is the share of textured points that follow the fitted motion;
            # it is null, with the reason in grund, where there was nothing to fit (that is not low confidence).
            abschn.append({"start": r(start), "ende": r(ende), "art": a,
                           "richtung": richtung_text(a, sx, sy, sz, sr), "staerke": r(min(1.0, st)),
                           "vertrauen": r(bew["vertrauen"][sl][gefittet].mean(), 2) if gefittet.any() else None,
                           "schwenk_x": r(-sx),
                           "schwenk_y": r(-sy), "zoom_rate": r(sz), "drehung_grad_s": r(-math.degrees(sr), 1)})
            if not gefittet.any():
                abschn[-1]["grund"] = OHNE_FIT[int(np.bincount(bew["ohne_fit"][sl]).argmax())]
            if a == "uncertain":  # the fit is not trustworthy, so do not report its numbers
                abschn[-1].update(schwenk_x=None, schwenk_y=None, zoom_rate=None, drehung_grad_s=None)
        k = j + 1
    return abschn


def wackel_werte(klein, fps, a, b):
    """Shake of frames a..b: (frequency in Hz, strength = RMS offset as fraction of the long side).

    Fits every consecutive pair, so frequencies up to fps/2 are visible. None, None if too short.
    """
    if b - a < max(4, int(round(0.4 * fps))):
        return None, None
    grau = [cv2.cvtColor(klein[i], cv2.COLOR_BGR2GRAY) for i in range(a, b)]
    punkte = _kamera_punkte(*grau[0].shape)
    dis = _fluss()
    weg = np.cumsum([(0.0, 0.0)] + [schaetze_kamera(x, y, punkte, dis)[:2] for x, y in zip(grau, grau[1:])], axis=0)
    fenster = min(len(weg) - 1, max(3, int(round(0.5 * fps)))) | 1
    rand = np.pad(weg, ((fenster // 2, fenster // 2), (0, 0)), mode="reflect", reflect_type="odd")
    kern = np.ones(fenster) / fenster
    hoch = weg - np.stack([np.convolve(rand[:, c], kern, mode="valid") for c in range(2)], axis=1)
    staerke = float(np.sqrt((hoch ** 2).sum(axis=1).mean())) / max(grau[0].shape)
    achse = hoch[:, int(np.argmax(hoch.var(axis=0)))]
    wechsel = int(np.count_nonzero(np.diff(np.signbit(achse))))
    return wechsel / 2.0 / ((len(weg) - 1) / fps), staerke


def klassifiziere_verlauf(s):
    s = np.asarray(s, dtype=float)
    n = len(s)
    if n == 0:
        return "ruhig"
    m = float(s.mean())
    mx = float(s.max())
    # Nur wirklich stille Szenen sind "ruhig": die Energie ist auf das ganze Video normiert,
    # schwache, aber deutliche Bewegung (z. B. wachsende Linien) liegt oft unter 0.1.
    if mx < 0.03:
        return "ruhig"
    if n < 4:
        return "gleichmaessig" if m > 0.04 else "ruhig"
    aktiv = np.where(s >= 0.35 * mx)[0]
    erst, letzt = int(aktiv[0]), int(aktiv[-1])
    rest = max(1, int(round(n * 0.35)))
    schwanz = float(s[-rest:].mean())
    peak_pos = int(np.argmax(s))
    if schwanz < 0.15 * mx and peak_pos / n <= 0.45 and (letzt + 1) / n <= 0.65:
        # Abfall bestimmen: von letztem Wert >= 0.6*max bis erstem Wert < 0.2*max danach
        hoch = np.where(s >= 0.6 * mx)[0]
        l_hoch = int(hoch[hoch >= peak_pos].max()) if len(hoch) else peak_pos
        nach = np.where(s[l_hoch:] < 0.2 * mx)[0]
        abfall = int(nach[0]) if len(nach) else n
        if abfall <= 3:
            return "stoss_dann_ruhe"
        # laengere Bewegung, die dann ganz zum Stillstand kommt
        return "bewegung_dann_stillstand" if schwanz < 0.05 * mx else "abklingend"
    cv = float(s.std()) / (m + 1e-9)
    x = np.arange(n) - (n - 1) / 2.0
    steigung = float((x * (s - m)).sum() / (x * x).sum()) * n / (m + 1e-9)
    if steigung > 0.8:
        return "anschwellend"
    if steigung < -0.8:
        return "abklingend"
    if cv < 0.45:
        return "gleichmaessig"
    return "unruhig"


# ----------------------------------------------------------------------------
# Farben
# ----------------------------------------------------------------------------
def farben_szene(klein, a, b):
    idx = np.unique(np.linspace(a, b - 1, min(8, max(1, b - a))).round().astype(int))
    pix = np.concatenate([klein[i].reshape(-1, 3) for i in idx])
    hsv = np.concatenate([cv2.cvtColor(klein[i], cv2.COLOR_BGR2HSV).reshape(-1, 3) for i in idx]).astype(np.float32)
    helligkeit = float(hsv[:, 2].mean()) / 255.0
    saett = float(hsv[:, 1].mean()) / 255.0
    if len(pix) > 6000:
        pix = pix[np.linspace(0, len(pix) - 1, 6000).astype(int)]
    daten = pix.astype(np.float32)
    k = 5
    if len(np.unique(daten, axis=0)) < k:
        zentren = np.unique(daten, axis=0)
        zaehl = np.ones(len(zentren))
    else:
        cv2.setRNGSeed(0)
        _, lab, zentren = cv2.kmeans(daten, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                                     1, cv2.KMEANS_PP_CENTERS)
        zaehl = np.bincount(lab.ravel(), minlength=len(zentren))
    ordnung = np.argsort(-zaehl)
    pal = []
    for i in ordnung:
        bb, gg, rr = [int(round(v)) for v in zentren[i]]
        pal.append("#%02x%02x%02x" % (rr, gg, bb))
    while len(pal) < 5:
        pal.append(pal[-1])
    return pal[:5], helligkeit, saett


# ----------------------------------------------------------------------------
# Ton
# ----------------------------------------------------------------------------
# Parts of the last analysiere() run that failed; erleben.py does not cache such a result.
AUSFAELLE = []


def analysiere_ton(video, schnitte, dauer, sprache, zeitgeber, bild=None, klang=True, bewegung=None, musik=True):
    import librosa
    tmp = tempfile.mkdtemp(prefix="anker_")
    wav = os.path.join(tmp, "ton.wav")
    try:
        p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vn", "-ac", "1", "-ar", "22050",
                            "-c:a", "pcm_s16le", wav], capture_output=True, text=True, timeout=300)
        if p.returncode != 0 or not os.path.exists(wav) or os.path.getsize(wav) < 100:
            return None
        sr = 22050
        y, _ = librosa.load(wav, sr=sr, mono=True)
        if len(y) < sr // 5:
            return None
        env = librosa.onset.onset_strength(y=y, sr=sr)
        tempo, beat_fr = librosa.beat.beat_track(onset_envelope=env, sr=sr)
        beats = librosa.frames_to_time(beat_fr, sr=sr)
        tempo = float(np.atleast_1d(tempo)[0])
        if not np.isfinite(tempo) or tempo <= 0 or len(beats) < 2:
            tempo, beats = None, np.array([])
        hop = sr // HZ
        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
        mx = float(rms.max()) if len(rms) else 0.0
        wert = rms / mx if mx > 1e-6 else np.zeros_like(rms)
        tol = 0.08
        if len(schnitte) and len(beats):
            tr = sum(1 for t in schnitte if float(np.min(np.abs(beats - t))) <= tol)
            anteil = tr / len(schnitte)
        else:
            anteil = None
        sprache_liste, sprache_sprache, woerter, sprache_fehler = [], None, [], None
        if sprache:
            sprache_liste, sprache_sprache, woerter, sprache_fehler = erkenne_sprache_woerter(wav, mit_fehler=True)
        # Passung von Bild und Ton (tonbild.py) und Klang (klang.py); beides darf die Analyse nie abbrechen
        bild_ton, klang_feld = None, None
        ton_ev = None
        try:
            import tonbild
            ton_ev = tonbild.ton_ereignisse(y, sr)
            if bild is not None:
                bild_ton = tonbild.passung(bild, ton_ev, dauer)
        except Exception as e:
            print("Warnung: Passung von Bild und Ton fehlgeschlagen: %s" % e, file=sys.stderr)
            AUSFAELLE.append("picture/sound match")
        try:
            import klang as klang_modul
            nz = len(ton_ev["zeiten"]) if ton_ev else None
            klang_feld = klang_modul.beschreibe(y, sr, nz, dauer, mit_modell=klang)
        except Exception as e:
            print("Warnung: Klangbeschreibung fehlgeschlagen: %s" % e, file=sys.stderr)
            AUSFAELLE.append("sound description")
        # Musik (musik.py, Analyse-Kern aus hoerbild/) und Vergleich mit Schnitten und Bewegung; bricht nie ab
        musik_feld, musik_hinweis = None, "aus (--ohne-musik)"
        if musik:
            try:
                import musik as musik_modul
                musik_feld, musik_hinweis = musik_modul.analysiere(
                    wav, schnitte, bewegung, HZ, dauer, [s for s in sprache_liste if not s.get("gesungen")] if sprache else None)
            except Exception as e:
                print("Warnung: Musikanalyse fehlgeschlagen: %s" % e, file=sys.stderr)
                musik_feld, musik_hinweis = None, "Musikanalyse fehlgeschlagen"
            # musik.analysiere never raises: a failure only shows in the note or a missing comparison
            if (musik_feld is None and str(musik_hinweis).startswith(("Musikanalyse fehlgeschlagen", "music analysis failed"))) or (
                    musik_feld and musik_feld.get("zuverlaessig") and musik_feld.get("vergleich") is None):
                AUSFAELLE.append("music analysis")
        return {
            "tempo_bpm": r(tempo, 1) if tempo else None,
            "beats": [r(t, 2) for t in beats],
            "lautstaerke": {"hz": HZ, "wert": [r(v, 3) for v in wert]},
            "schnitte_auf_beat": {"anteil": r(anteil, 3) if anteil is not None else None, "toleranz_s": tol},
            "energie_verlauf": verlauf_satz(wert),
            "sprache": sprache_liste,
            "sprache_sprache": sprache_sprache,
            "sprache_aktiv": sprache,
            "sprache_fehler": sprache_fehler,
            "woerter": woerter,
            "bild_ton": bild_ton,
            "klang": klang_feld,
            "musik": musik_feld,
            "musik_hinweis": musik_hinweis,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def verlauf_satz(w):
    w = np.asarray(w, dtype=float)
    if len(w) < 3 or float(w.max()) < 0.02:
        return "Praktisch kein Ton."
    d = np.array_split(w, 3)
    a, b, c = [float(x.mean()) for x in d]
    if max(a, b, c) < 0.08:
        return "Sehr leise durchgehend."
    if c > 1.3 * a and c >= b:
        return "Wird zum Ende hin lauter."
    if a > 1.3 * c and a >= b:
        return "Beginnt laut und wird zum Ende hin leiser."
    if b > 1.3 * a and b > 1.3 * c:
        return "Hoehepunkt in der Mitte."
    if min(a, b, c) > 0 and max(a, b, c) / min(a, b, c) < 1.3:
        return "Gleichbleibende Lautstaerke."
    return "Schwankende Lautstaerke."


_WHISPER = {}


# Second pass without voice filter: VAD drops sung voices, but without it Whisper invents text on music
# and noise. Limits measured on 45 test tracks: phantom sentences had avg_logprob -0.8 to -2.6,
# real lyrics -0.3 to -0.75.
SUNG_BELOW_WORDS = 3      # first pass found fewer words than this: try again
SUNG_MIN_WORDS = 4        # fewer surviving words: report nothing
SUNG_MIN_LOGPROB = -0.8
SUNG_MIN_WORD_PROB = 0.5
SUNG_MAX_COMPRESSION = 2.2
SUNG_MAX_NO_SPEECH = 0.85
SUNG_TEMPERATURES = 0.0   # no retries: retried windows only produced invented text and cost up to a minute
PHANTOMS = ("thank you for watching", "thanks for watching", "please subscribe", "like and subscribe",
            "subscribe to my channel", "see you in the next video", "see you next time", "subtitles by",
            "amara.org", "untertitel", "vielen dank f\u00fcrs zuschauen", "\uad6c\ub3c5", "\u3054\u8996\u8074", "\u8bf7\u8ba2\u9605")


def plausible_lyrics(segments):
    """Keep the segments of the unfiltered pass that are unlikely to be hallucinated; [] if too little is left."""
    keep = []
    for sg in segments:
        text = sg.text.strip()
        words = [w for w in (sg.words or []) if (w.word or "").strip()]
        if not words or any(p in text.lower() for p in PHANTOMS):
            continue
        if (sg.avg_logprob < SUNG_MIN_LOGPROB or sg.compression_ratio > SUNG_MAX_COMPRESSION
                or sg.no_speech_prob > SUNG_MAX_NO_SPEECH
                or sum(w.probability for w in words) / len(words) < SUNG_MIN_WORD_PROB):
            continue
        keep.append(sg)
    tokens = [t for sg in keep for t in (w.word.strip(" .,!?").lower() for w in sg.words) if t]
    # one or two words over and over is a decoding loop, not a chorus
    if len(tokens) < SUNG_MIN_WORDS or len(set(tokens)) < max(3, 0.2 * len(tokens)):
        return []
    return keep


def _segment_lists(segments, sung=False):
    liste, woerter = [], []
    for sg in segments:
        t = sg.text.strip()
        if t:
            liste.append({"start": r(sg.start, 2), "ende": r(sg.end, 2), "text": t})
            if sung:
                liste[-1]["gesungen"] = True
            for w in (sg.words or []):
                wt = (w.word or "").strip()
                if wt:
                    woerter.append({"start": r(w.start, 2), "ende": r(w.end, 2), "wort": wt})
    return liste, woerter


def lade_whisper():
    if "m" not in _WHISPER:
        from faster_whisper import WhisperModel
        try:
            _WHISPER["m"] = WhisperModel("small", device="cpu", compute_type="int8", local_files_only=True)
        except Exception:
            _WHISPER["m"] = WhisperModel("small", device="cpu", compute_type="int8")
    return _WHISPER["m"]


def erkenne_sprache_woerter(wav, mit_fehler=False):
    """Gibt Segmente, Sprache und Wortzeiten zurück, optional mit Fehlergrund."""
    try:
        modell = lade_whisper()
        segs, info = modell.transcribe(wav, vad_filter=True, beam_size=1, word_timestamps=True)
        liste, woerter = _segment_lists(segs)
        if len(woerter) < SUNG_BELOW_WORDS:
            segs2, info2 = modell.transcribe(wav, vad_filter=False, beam_size=5, word_timestamps=True,
                                                temperature=SUNG_TEMPERATURES)
            sung = plausible_lyrics(segs2)
            if sung:
                (liste, woerter), info = _segment_lists(sung, sung=True), info2
        ergebnis = (liste, (info.language if liste else None), woerter)
        return (*ergebnis, None) if mit_fehler else ergebnis
    except Exception as e:
        print("Warnung: Spracherkennung nicht moeglich: %s" % e, file=sys.stderr)
        grund = " ".join(str(e).split())[:160] or type(e).__name__
        return ([], None, [], grund) if mit_fehler else ([], None, [])


def erkenne_sprache(wav):
    liste, sprache, _woerter = erkenne_sprache_woerter(wav)
    return liste, sprache


# ----------------------------------------------------------------------------
# Bilder
# ----------------------------------------------------------------------------
def text_auf(img, txt, org, skala, farbe=(255, 255, 255), dicke=1):
    (tw, th), bl = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, skala, dicke)
    x, y = org
    cv2.rectangle(img, (x - 2, y - th - 3), (x + tw + 2, y + bl), (0, 0, 0), -1)
    cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, skala, farbe, dicke, cv2.LINE_AA)


def raster(kacheln, labels, kopf, spalten=None, markiert=(), maxlang=AUSGABE_MAX):
    """Kacheln (BGR) als Raster mit Zeitstempel je Bild und Kopfzeile."""
    n = len(kacheln)
    th, tw = kacheln[0].shape[:2]
    if spalten is None:
        spalten = max(1, int(round(math.sqrt(n * th / float(tw)))))
    spalten = min(spalten, n)
    zeilen = int(math.ceil(n / float(spalten)))
    kopf_h = 30
    W, H = spalten * tw, zeilen * th + kopf_h
    f = min(1.0, maxlang / float(max(W, H)))
    ntw, nth = max(8, int(tw * f)), max(8, int(th * f))
    kh = int(kopf_h)
    bild = np.zeros((zeilen * nth + kh, spalten * ntw, 3), np.uint8)
    skala = min(0.8, max(0.4, ntw / 420.0))
    for i, k in enumerate(kacheln):
        k2 = cv2.resize(k, (ntw, nth), interpolation=cv2.INTER_AREA)
        if i in markiert:
            cv2.rectangle(k2, (0, 0), (ntw - 1, nth - 1), (0, 0, 255), 3)
        text_auf(k2, labels[i], (4, nth - 6), skala, (0, 0, 255) if i in markiert else (255, 255, 255))
        z, s = divmod(i, spalten)
        bild[kh + z * nth: kh + (z + 1) * nth, s * ntw:(s + 1) * ntw] = k2
    cv2.putText(bild, kopf, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return bild


def speichere_jpg(pfad, bild):
    schreibe_bild(pfad, bild, [cv2.IMWRITE_JPEG_QUALITY, 88])


def spur_bild(frames, zeiten, nr, start, ende):
    """Bewegungsspur: zeitlich eingefaerbte Differenzbilder ueber abgedunkeltem Standbild."""
    n = len(frames)
    grau = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.int16) for f in frames]
    leinwand = (frames[n // 2].astype(np.float32)) * 0.35
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(256, 3)
    for k in range(1, n):
        dd = np.abs(grau[k] - grau[k - 1]).astype(np.float32)
        a = np.clip((dd - 12.0) / 40.0, 0, 1)
        a = cv2.GaussianBlur(a, (5, 5), 0)[..., None] * 0.9
        farbe = lut[int(255 * k / max(1, n - 1))].astype(np.float32)
        leinwand = leinwand * (1 - a) + farbe * a
    img = np.clip(leinwand, 0, 255).astype(np.uint8)
    f = 2.0
    img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_LINEAR)
    h, w = img.shape[:2]
    leg_h, kopf_h = 34, 30
    out = np.zeros((h + leg_h + kopf_h, max(w, 360), 3), np.uint8)
    out[kopf_h:kopf_h + h, :w] = img
    cv2.putText(out, "Szene %02d  Bewegungsspur  %.2f-%.2fs" % (nr, start, ende), (6, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    lw = out.shape[1] - 12
    verlauf = lut[np.linspace(0, 255, lw).astype(int)].reshape(1, lw, 3)
    out[kopf_h + h + 3: kopf_h + h + 15, 6:6 + lw] = np.repeat(verlauf, 12, axis=0)
    cv2.putText(out, "%.2fs (frueh)" % start, (6, kopf_h + h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)
    t2 = "%.2fs (spaet)" % ende
    (tw, _), _ = cv2.getTextSize(t2, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(out, t2, (out.shape[1] - tw - 6, kopf_h + h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _plot_text(text, font):
    """Replace characters unavailable in the font used for the title."""
    from matplotlib import font_manager, ft2font

    zeichen = ft2font.FT2Font(font_manager.findfont(font)).get_charmap()
    return "".join(c if ord(c) in zeichen else "?" for c in text)


def zeichne_zeitachse(pfad, d, mitte_thumbs, kamera_art):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dauer = d["video"]["dauer"]
    BW, BH, DPI = 18.0, 7.6, 100
    fig = plt.figure(figsize=(BW, BH), dpi=DPI, facecolor="#101114")
    L, Bw = 0.05, 0.935
    ax0 = fig.add_axes([L, 0.60, Bw, 0.28], facecolor="#181a20")
    ax1 = fig.add_axes([L, 0.33, Bw, 0.22], facecolor="#181a20", sharex=ax0)
    ax2 = fig.add_axes([L, 0.08, Bw, 0.20], facecolor="#181a20", sharex=ax0)
    achsen = (ax0, ax1, ax2)
    for ax in achsen:
        ax.tick_params(colors="#c8ccd4", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#3a3e48")
    ax0.set_xlim(0, dauer)
    px_pro_s = BW * DPI * Bw / max(dauer, 1e-6)
    th_px = BH * DPI * 0.28 * 0.74
    ax0.set_ylim(0, 1)
    ax0.set_yticks([])
    ax0.tick_params(labelbottom=False)
    asp = d["video"]["breite"] / float(d["video"]["hoehe"])
    for sz in d["szenen"]:
        a, b = sz["start"], sz["ende"]
        farbe = "#2b6cb0" if sz["nr"] % 2 else "#2f855a"
        ax0.add_patch(plt.Rectangle((a, 0.0), b - a, 0.2, color=farbe, zorder=1))
        px_breite = (b - a) * px_pro_s
        voll = "S%d  %.1f-%.1fs" % (sz["nr"], a, b)
        kurz = "S%d" % sz["nr"]
        if px_breite >= len(voll) * 6.2 + 6:
            ax0.text((a + b) / 2, 0.1, voll, color="white", fontsize=8, ha="center", va="center", zorder=3,
                     clip_on=True)
        elif px_breite >= len(kurz) * 6.2 + 4:
            ax0.text((a + b) / 2, 0.1, kurz, color="white", fontsize=7, ha="center", va="center", zorder=3,
                     clip_on=True)
        tw_s = th_px * asp / px_pro_s
        thumbs = mitte_thumbs.get(sz["nr"], [])
        k = len(thumbs)
        if k == 0:
            continue
        slot = (b - a) / k
        for j, img in enumerate(thumbs):
            x0 = a + j * slot
            breite = min(tw_s, slot)
            if tw_s > slot:
                keep = slot / tw_s
                wpx = img.shape[1]
                cut = int(wpx * (1 - keep) / 2)
                img = img[:, cut:wpx - cut] if wpx - 2 * cut > 1 else img
            cx = x0 + slot / 2
            ax0.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), extent=(cx - breite / 2, cx + breite / 2, 0.22, 1.0),
                       aspect="auto", zorder=2)
    ax0.set_xlim(0, dauer)
    ax0.set_ylim(0, 1)
    for t in d["schnitte"]:
        for ax in achsen:
            ax.axvline(t, color="#ff4d4d", lw=1.0, ls="--", zorder=5)
        ax0.text(t, 1.02, "%.2f" % t, color="#ff8080", fontsize=7, rotation=90, ha="center", va="bottom",
                 clip_on=False)
    # Bewegung
    en = d["bewegung"]["energie"]
    tt = (np.arange(len(en)) + 0.5) / HZ
    ax1.fill_between(tt, 0, en, color="#f6ad55", alpha=0.35)
    ax1.plot(tt, en, color="#f6ad55", lw=1.6)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Bewegung", color="#c8ccd4")
    ax1.text(0.995, 0.82, "Camera bar on top: blue pan, purple zoom, red shake, teal rotation", transform=ax1.transAxes,
             color="#aaa", fontsize=8, ha="right", va="top")
    ax1.tick_params(labelbottom=False)
    ax1.grid(color="#2a2d36", lw=0.6)
    farben_kam = {"schwenk": "#63b3ed", "zoom": "#b794f4", "wackeln": "#fc8181", "drehung": "#4fd1c5"}
    for kz in d["bewegung"]["kamera"]:
        if kz["art"] in farben_kam:
            ax1.axvspan(kz["start"], kz["ende"], ymin=0.93, ymax=1.0, color=farben_kam[kz["art"]], zorder=4)
            if kz["ende"] - kz["start"] >= 0.5:
                ax1.text((kz["start"] + kz["ende"]) / 2, 0.84, kz["art"], color=farben_kam[kz["art"]], fontsize=7,
                         ha="center", va="center")
    # Ton
    ton = d["ton"]
    if ton:
        w = ton["lautstaerke"]["wert"]
        t2 = (np.arange(len(w)) + 0.5) / HZ
        ax2.fill_between(t2, 0, w, color="#68d391", alpha=0.35)
        ax2.plot(t2, w, color="#68d391", lw=1.6)
        for bt in ton["beats"]:
            ax2.plot([bt, bt], [0, 0.14], color="#faf089", lw=1.6, zorder=6)
        for sp in ton["sprache"]:
            ax2.axvspan(sp["start"], sp["ende"], ymin=0.8, ymax=0.97, color="#9f7aea", alpha=0.9)
            ax2.text(sp["start"], 0.74, sp["text"][:40], color="#d6bcfa", fontsize=7, va="top")
        ax2.text(0.995, 0.93, "gelb: Beats  |  violett: Sprache", transform=ax2.transAxes, color="#aaa",
                 fontsize=8, ha="right", va="top")
        bt_ = ton.get("bild_ton")
        if bt_ and bt_.get("ereignisse"):
            from matplotlib.lines import Line2D
            ev = bt_["ereignisse"]
            ht = [e["t"] for e in ev if e["treffer"]]
            nt = [e["t"] for e in ev if not e["treffer"]]
            ax2.plot(ht, [0.24] * len(ht), "v", color="#4fd1c5", ms=7, zorder=7, ls="none")
            ax2.plot(nt, [0.24] * len(nt), "v", color="#f56565", ms=7, zorder=7, ls="none")
            ax2.legend(handles=[
                Line2D([], [], marker="v", color="#4fd1c5", ls="none", label="Bild-Ereignis mit Ton-Treffer"),
                Line2D([], [], marker="v", color="#f56565", ls="none", label="Bild-Ereignis ohne Ton-Treffer")],
                loc="upper left", fontsize=7, facecolor="#181a20", edgecolor="#3a3e48", labelcolor="#c8ccd4",
                framealpha=0.9)
    else:
        ax2.text(0.5, 0.5, "kein Ton", transform=ax2.transAxes, color="#888", ha="center", va="center",
                 fontsize=12)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Lautstaerke", color="#c8ccd4")
    ax2.set_xlabel("Zeit (s)", color="#c8ccd4")
    ax2.grid(color="#2a2d36", lw=0.6)
    tempo = ton["tempo_bpm"] if ton else None
    titel = "%s   %.1fs   %dx%d @ %.1f fps   %d Schnitte (rot)   Tempo: %s" % (
        os.path.basename(d["video"]["pfad"]), dauer, d["video"]["breite"], d["video"]["hoehe"], d["video"]["fps"],
        len(d["schnitte"]), ("%.0f BPM" % tempo) if tempo else "-")
    from matplotlib.font_manager import FontProperties

    font = FontProperties(weight="bold")
    fig.text(L, 0.955, _plot_text(titel, font), color="white", fontsize=13,
             fontproperties=font, parse_math=False)
    ax0.set_title("Szenen (Miniatur je Abschnitt)", color="#c8ccd4", fontsize=9, loc="left", pad=22)
    fig.savefig(pfad, dpi=DPI, facecolor=fig.get_facecolor())
    plt.close(fig)


def zeichne_auftrag(ordner, art, nr, idx, meta, bilder, fps):
    """One strip, transition or motion trail; meta: see the job list in _messe()."""
    if art == "streifen":
        a, b = meta
        kopf = "Szene %02d  %.2f-%.2fs  (%d Bilder)" % (nr, a, b, len(idx))
        speichere_jpg(os.path.join(ordner, "streifen", "szene_%02d.jpg" % nr),
                      raster(bilder, ["%.2fs" % (q / fps) for q in idx], kopf))
    elif art == "uebergang":
        mark = [k for k, q in enumerate(idx) if q == meta]
        kopf = "Schnitt %02d bei %.2fs  (Bild mit rotem Rand = erstes Bild der neuen Szene)" % (nr, meta / fps)
        speichere_jpg(os.path.join(ordner, "uebergaenge", "schnitt_%02d.jpg" % nr),
                      raster(bilder, ["%.3fs" % (q / fps) for q in idx], kopf, spalten=len(idx), markiert=mark))
    else:
        a, b = meta
        speichere_jpg(os.path.join(ordner, "spuren", "szene_%02d.jpg" % nr),
                      spur_bild(bilder, [q / fps for q in idx], nr, a, b))


# ----------------------------------------------------------------------------
# Hauptfunktion
# ----------------------------------------------------------------------------
def _ton_stand(video, sprache, klang, musik):
    """Name of the stored sound result of a long video: everything it depends on. An interrupted run takes
    the sound from there instead of transcribing hours of speech again."""
    import hashlib
    import stuecke
    import tonanalyse
    ordner = Path(__file__).resolve().parent
    summe = hashlib.sha256()
    for f in [ordner / n for n in ("anker.py", "bildanalyse.py", "bildstrom.py", "tonanalyse.py", "tonbild.py",
                                   "musik.py", "klang.py", "geraeusche.py")] + sorted((ordner / "hoerbild").rglob("*.py")):
        summe.update(f.read_bytes())
    inhalt = json.dumps([stuecke.datei_kennung(video), summe.hexdigest(), sprache, klang, musik,
                         tonanalyse.klassen_modell_da()])
    return "ton_" + hashlib.sha256(inhalt.encode("utf-8")).hexdigest()[:24]


def _ton(video, ausgabeordner, schnitte, dauer, sprache, bild, klang, bewegung, musik):
    """tonanalyse over the whole track; the result of a long video is kept until anker.json is written."""
    import stuecke
    import tonanalyse
    name = _ton_stand(video, sprache, klang, musik) if dauer > tonanalyse.musik_modul.FENSTER_MAX_S else None
    ton = stuecke.lade(ausgabeordner, name) if name else None
    if ton is None:
        vorher = len(AUSFAELLE)
        ton = tonanalyse.analysiere_ton(video, schnitte, dauer, sprache, bild=bild, klang=klang,
                                        bewegung=bewegung, musik=musik, geraeusche=klang)
        if name and ton and len(AUSFAELLE) == vorher and not ton.get("sprache_fehler"):
            stuecke.speichere(ausgabeordner, name, ton)
    return ton


def analysiere(video, ausgabeordner, sprache=True, klang=True, musik=True, erlaube_lang=False):
    t0 = time.time()
    if not video or not os.path.isfile(video):
        raise FileNotFoundError("Videodatei nicht gefunden: %s" % video)
    info = sonde(video)
    if not erlaube_lang and info["dauer"] is not None and info["dauer"] > MAX_DAUER_S:
        raise VideoZuLang(
            "Video ist zu lang: %.1f min (Grenze %d min). Bitte einen Teil ausschneiden, z. B.:\n"
            "  ffmpeg -ss <start> -t <laenge> -i \"%s\" -c copy teil.mp4\n"
            "Oder mit --erlaube-lang trotzdem analysieren." % (info["dauer"] / 60.0, MAX_DAUER_S // 60, video))
    os.makedirs(ausgabeordner, exist_ok=True)
    AUSFAELLE.clear()
    for sub in ("streifen", "uebergaenge", "spuren"):
        p = os.path.join(ausgabeordner, sub)
        if os.path.isdir(p):
            for f in os.listdir(p):
                if f.lower().endswith(".jpg"):
                    os.remove(os.path.join(p, f))
        os.makedirs(p, exist_ok=True)

    import bildanalyse

    with bildanalyse.Analyse(video, ausgabeordner, info) as bild_analyse:
        ergebnis = _messe(video, ausgabeordner, info, bild_analyse, sprache, klang, musik)
    ergebnis["_laufzeit_s"] = round(time.time() - t0, 1)
    return ergebnis


def _messe(video, ausgabeordner, info, bild_analyse, sprache, klang, musik):
    m = bild_analyse.messen()
    fps, breite, hoehe, n = m["fps"], m["breite"], m["hoehe"], m["n"]
    dauer = n / fps
    cuts, dscore, bew = m["schnitte"], m["d"], m["bewegung"]

    grenzen = [0] + cuts + [n]
    szenen_fr = [(grenzen[i], grenzen[i + 1]) for i in range(len(grenzen) - 1)]
    szenen_zeit = [(a / fps, b / fps) for a, b in szenen_fr]
    szenen = [{"nr": i + 1, "start": r(a), "ende": r(b), "dauer": r(b - a)} for i, (a, b) in enumerate(szenen_zeit)]
    schnitte = [r(c / fps) for c in cuts]
    durs = np.array([b - a for a, b in szenen_zeit])
    pro10 = len(szenen) / dauer * 10.0
    if not schnitte or pro10 < 2.0:
        einsch = "ruhig"
    elif pro10 < 5.0:
        einsch = "mittel"
    elif pro10 < 10.0:
        einsch = "schnell"
    else:
        einsch = "sehr schnell"
    rhythmus = {"anzahl": len(schnitte), "szenen_anzahl": len(szenen), "szenen_pro_10s": r(pro10, 2), "median_dauer": r(np.median(durs)),
                "kuerzeste": r(durs.min()), "laengste": r(durs.max()), "einschaetzung": einsch}

    # --- Bewegung
    fuelle_ungueltige(bew)
    art, tsp = bestimme_kamera(bew)
    kam_abschn = kamera_abschnitte(bew, art, tsp, szenen_zeit)
    wackeln = [kz for kz in kam_abschn if kz["art"] == "wackeln"]
    wackel_ergebnis = bild_analyse.wackeln([(int(round(kz["start"] * fps)), min(n, int(round(kz["ende"] * fps))))
                                            for kz in wackeln])
    energie = bew["energie"]
    pro_szene = []
    farben = bild_analyse.farben(szenen_fr)
    # Samples and camera sections are in time order: each scene takes its own range instead of searching all.
    bis_bin = np.searchsorted(bew["szene_von_bin"], np.arange(len(szenen_fr) + 1))
    mitten = [(kz["start"] + kz["ende"]) / 2 for kz in kam_abschn]
    for i, ((a, b), (ta, tb)) in enumerate(zip(szenen_fr, szenen_zeit)):
        k0, k1 = int(bis_bin[i]), int(bis_bin[i + 1])
        s = energie[k0:k1]
        if len(s):
            kp = k0 + int(np.argmax(s))
            spitze, spitze_zeit = float(s.max()), (kp + 0.5) / HZ
            spitze_zeit = min(max(spitze_zeit, ta), tb)
        else:
            spitze, spitze_zeit = 0.0, ta
        # Kamera der Szene: nach Dauer ueberwiegende Art, "stand" wenn < 30 % bewegt
        dauern = {}
        # By the middle: start and end are rounded, so the last section can end just after tb
        # (the whole scene was then reported as still).
        for kz in kam_abschn[bisect.bisect_left(mitten, ta):bisect.bisect_left(mitten, tb)]:
            dauern[kz["art"]] = dauern.get(kz["art"], 0.0) + kz["ende"] - kz["start"]
        bewegt = {k: v for k, v in dauern.items() if k not in ("stand", "uncertain")}
        if bewegt and sum(bewegt.values()) >= 0.3 * (tb - ta):
            kam = max(bewegt, key=bewegt.get)
        elif dauern.get("uncertain", 0.0) >= 0.5 * (tb - ta):
            kam = "uncertain"
        else:
            kam = "stand"
        pal, hell, sat = farben[i]
        pro_szene.append({"nr": i + 1, "bewegung_mittel": r(s.mean() if len(s) else 0.0),
                          "bewegung_spitze": r(spitze), "bewegung_spitze_zeit": r(spitze_zeit),
                          "verlauf": klassifiziere_verlauf(s), "kamera": kam,
                          "palette": pal, "helligkeit": r(hell), "saettigung": r(sat)})

    # --- Ton
    ton = None
    if info["hat_ton"]:
        try:
            bild = None
            try:
                import tonbild
                bild = tonbild.bild_spitzen(*m["bildkurve"])
            except Exception as e:
                print("Warnung: Bild-Ereignisse nicht berechenbar: %s" % e, file=sys.stderr)
                AUSFAELLE.append("picture events")
            ton = _ton(video, ausgabeordner, [c / fps for c in cuts], dauer, sprache, bild, klang, energie, musik)
        except Exception as e:
            print("Warnung: Tonanalyse fehlgeschlagen: %s" % e, file=sys.stderr)
            AUSFAELLE.append("sound analysis")
            ton = None

    ergebnis = {
        "video": {"pfad": os.path.abspath(video), "dauer": r(dauer, 2), "breite": breite, "hoehe": hoehe,
                  "fps": r(fps, 2), "hat_ton": bool(info["hat_ton"])},
        "schnitte": schnitte,
        "szenen": szenen,
        "schnittrhythmus": rhythmus,
        "bewegung": {"hz": HZ, "energie": [r(v, 3) for v in energie], "kamera": kam_abschn},
        "pro_szene": pro_szene,
        "ton": ton,
    }
    if ton and "geraeusche" in ton:
        ergebnis["geraeusche"] = ton.pop("geraeusche")

    # --- Bilder: benoetigte Bildindizes bestimmen
    asp = breite / float(hoehe)
    px_pro_s = 18.0 * 100 * 0.935 / dauer
    th_px = 7.6 * 100 * 0.28 * 0.74
    tw_s = th_px * asp / px_pro_s
    thumb_plan = {}
    strip_plan = {}
    spur_plan = {}
    for i, (a, b) in enumerate(szenen_fr):
        nr = i + 1
        dur_s = (b - a) / fps
        k = int(max(1, min(12, dur_s / tw_s)))
        idx = [min(b - 1, max(a, int(a + (j + 0.5) * (b - a) / k))) for j in range(k)]
        thumb_plan[nr] = idx
        ns = int(min(24, max(4, round(dur_s * 5))))
        idx = sorted(set(int(round(v)) for v in np.linspace(a, b - 1, ns)))
        strip_plan[nr] = idx
        if dur_s >= 0.5:
            nsp = int(min(40, max(5, round(dur_s * 10))))
            idx = sorted(set(int(round(v)) for v in np.linspace(a, b - 1, nsp)))
            spur_plan[nr] = idx
    # Uebergaenge: staerkste 30
    cand = list(range(len(cuts)))
    if len(cand) > 30:
        cand = sorted(sorted(cand, key=lambda j: -dscore[cuts[j]])[:30])
    ueb_plan = {}
    for j in cand:
        c = cuts[j]
        st = min(max(0, c - 4), max(0, n - 8))
        idx = list(range(st, min(n, st + 8)))
        ueb_plan[j + 1] = (c, idx)

    # --- zweiter Durchlauf: grosse Bilder holen und je Szene zeichnen, sobald ihre Bilder da sind
    auftraege = [("thumb", nr, idx, None) for nr, idx in thumb_plan.items()]
    for i, (a, b) in enumerate(szenen_fr):
        auftraege.append(("streifen", i + 1, strip_plan[i + 1], (a / fps, b / fps)))
    auftraege += [("uebergang", nr, idx, c) for nr, (c, idx) in ueb_plan.items()]
    auftraege += [("spur", nr, idx, szenen_zeit[nr - 1]) for nr, idx in spur_plan.items()]
    thumbs = bild_analyse.zeichne(auftraege)
    for kz, (hz, staerke) in zip(wackeln, wackel_ergebnis()):
        kz["wackeln_hz"], kz["wackeln_staerke"] = r(hz, 1), r(staerke, 4)

    # Zeitachse
    zeichne_zeitachse(os.path.join(ausgabeordner, "zeitachse.png"), ergebnis, thumbs, art)

    with open(os.path.join(ausgabeordner, "anker.json"), "w", encoding="utf-8") as fh:
        json.dump(ergebnis, fh, ensure_ascii=False, indent=1, default=_json_default)
    for datei in Path(ausgabeordner).glob("stuecke/ton_*.json"):
        datei.unlink()
    try:
        os.rmdir(os.path.join(ausgabeordner, "stuecke"))
    except OSError:
        pass
    return ergebnis


SCHALTER = {
    "--ohne-sprache": ("sprache", False),
    "--no-speech": ("sprache", False),
    "--ohne-klang": ("klang", False),
    "--no-listening": ("klang", False),
    "--ohne-musik": ("musik", False),
    "--no-music": ("musik", False),
    "--erlaube-lang": ("erlaube_lang", True),
    "--allow-long": ("erlaube_lang", True),
}


def main(argv):
    optionen = {"sprache": True, "klang": True, "musik": True, "erlaube_lang": False}
    args = []
    for a in argv[1:]:
        if a.startswith("--"):
            if a not in SCHALTER:
                print("Unbekannter Schalter: %s" % a, file=sys.stderr)
                return 2
            name, wert = SCHALTER[a]
            optionen[name] = wert
        else:
            args.append(a)
    if len(args) != 2:
        print("Aufruf: python anker.py <video> <ausgabeordner> [--ohne-sprache|--no-speech] [--ohne-klang|--no-listening] [--ohne-musik|--no-music] [--erlaube-lang|--allow-long]", file=sys.stderr)
        return 2
    problem = ffmpeg_problem()
    if problem:
        print(problem, file=sys.stderr)
        return 1
    try:
        d = analysiere(args[0], args[1], sprache=optionen["sprache"], klang=optionen["klang"],
                      musik=optionen["musik"], erlaube_lang=optionen["erlaube_lang"])
    except FileNotFoundError as e:
        print("Fehler: %s" % e, file=sys.stderr)
        return 1
    except VideoZuLang as e:
        print(e, file=sys.stderr)
        return 1
    except Exception as e:
        print("Fehler bei der Analyse: %s" % e, file=sys.stderr)
        return 1
    print("Fertig in %s s: %d Szenen, %d Schnitte -> %s" % (d.get("_laufzeit_s"), len(d["szenen"]), len(d["schnitte"]),
                                                          os.path.join(args[1], "anker.json")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
