# -*- coding: utf-8 -*-
"""Prueft, ob die Passung von Bild und Ton (tonbild.py) mit den A-oder-B-Entscheidungen des Nutzers zusammenhaengt.

Aufruf:  python ab/passung_pruefen.py [--neu]
Liest:   ab/clips.json, ab/quellen/fremd/*, ab/entscheidungen.jsonl (nur lesen)
Schreibt: ab/passung.json   (Zwischenergebnisse je Video werden dort wiederverwendet, --neu rechnet alles neu)

Festgelegt VOR der Auswertung (nicht nachtraeglich geaendert):
  - Clip-Treffer-Anteil zaehlt nur mit mindestens 3 Bild-Ereignissen im Clip-Fenster (MIN_EREIGNISSE_CLIP).
  - "Hat Passung" = Video hat eine Tonspur mit Ton und einen z-Wert (mind. 6 Bild-Ereignisse im ganzen Video).
  - Paare mit gleichem Wert (Gleichstand) und Paare aus demselben Quellvideo zaehlen bei (i)/(ii) nicht.
  - Konfidenzintervalle: Wilson, 95 %. Paare sind nicht unabhaengig (mehrere Clips pro Video): die Intervalle
    sind eher zu schmal.
"""
import json
import math
import os
import sys
import time

AB = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(AB)
sys.path.insert(0, PROJ)
sys.path.insert(0, AB)

FREMD = os.path.join(AB, "quellen", "fremd")
CLIPS = os.path.join(AB, "clips.json")
ENTSCH = os.path.join(AB, "entscheidungen.jsonl")
AUSGABE = os.path.join(AB, "passung.json")
MIN_EREIGNISSE_CLIP = 3


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(m - h, 3), round(m + h, 3)]


def anteil(k, n):
    return {"n": n, "siege": k, "anteil": round(k / n, 3) if n else None, "wilson95": wilson(k, n)}


def video_ergebnis(name):
    import tonbild
    t0 = time.time()
    o = tonbild.bild_ton_fuer_video(os.path.join(FREMD, name))
    bt = o["bild_ton"]
    bild_ev = None
    if bt:
        bild_ev = [[e["t"], e["treffer"]] for e in bt["ereignisse"]]
    else:   # kein Ton: die Bild-Ereignisse trotzdem festhalten
        bild_ev = [[round(float(t), 3), None] for t in o["bild"]["zeiten"]]
    r = {"dauer": round(o["dauer"], 2), "hat_ton": bool(o["hat_ton"] and bt is not None),
         "tonspur_vorhanden": bool(o["hat_ton"]),
         "bild_ereignisse": len(bild_ev), "ereignisse": bild_ev, "sek": round(time.time() - t0, 1)}
    for k in ("ton_ereignisse", "treffer_anteil", "zufall_anteil", "z", "versatz_ms", "korrelation", "einschaetzung"):
        r[k] = bt.get(k) if bt else None
    return r


def clip_fenster(video, start, ende):
    """Treffer im Fenster [start, ende): (n, anteil)"""
    if not video or not video["hat_ton"]:
        return 0, None
    ev = [e for e in video["ereignisse"] if start <= e[0] < ende]
    if not ev:
        return 0, None
    return len(ev), round(sum(1 for e in ev if e[1]) / len(ev), 3)


def main():
    neu = "--neu" in sys.argv
    import geschmack
    from scipy.stats import spearmanr

    clips = {c["id"]: c for c in json.load(open(CLIPS, encoding="utf-8"))}
    paare, egal = geschmack.entscheidungen_lesen(ENTSCH, "clip")
    print("Clip-Entscheidungen (ohne egal, Zurueck beachtet): %d, egal: %d" % (len(paare), len(egal)), flush=True)

    alt = {}
    if os.path.isfile(AUSGABE) and not neu:
        try:
            alt = json.load(open(AUSGABE, encoding="utf-8")).get("videos", {})
        except Exception:
            alt = {}
    videos = {}
    namen = sorted(f for f in os.listdir(FREMD) if f.lower().endswith((".mp4", ".mov", ".mkv", ".webm")))
    for i, n in enumerate(namen):
        if n in alt:
            videos[n] = alt[n]
            continue
        try:
            videos[n] = video_ergebnis(n)
        except Exception as e:
            videos[n] = {"fehler": str(e), "hat_ton": False, "ereignisse": [], "z": None, "einschaetzung": None}
        v = videos[n]
        print("[%d/%d] %s  ton=%s  ereignisse=%s  anteil=%s zufall=%s z=%s %s (%.0f s)" % (
            i + 1, len(namen), n, v.get("hat_ton"), v.get("bild_ereignisse"), v.get("treffer_anteil"),
            v.get("zufall_anteil"), v.get("z"), v.get("einschaetzung"), v.get("sek", 0)), flush=True)

    # --- Clips
    clip_erg = {}
    for cid, c in clips.items():
        v = videos.get(c["quelle"])
        if v is None:       # stumme eigene Reels (Quelle nicht im Ordner)
            clip_erg[cid] = {"quelle": c["quelle"], "hat_ton": False, "bild_ereignisse": None, "treffer_anteil": None,
                             "z": None, "einschaetzung": None, "stumm_eigen": True}
            continue
        n, a = clip_fenster(v, c["start"], c["ende"])
        clip_erg[cid] = {"quelle": c["quelle"], "hat_ton": bool(v.get("hat_ton")), "bild_ereignisse": n,
                         "treffer_anteil": a, "z": v.get("z"), "einschaetzung": v.get("einschaetzung")}

    def hat_passung(cid):
        e = clip_erg.get(cid)
        return bool(e and e["hat_ton"] and e["z"] is not None)

    fehlend = sorted({x for p in paare for x in p if x not in clip_erg})
    paare_ok = [(w, l) for w, l in paare if w in clip_erg and l in clip_erg]

    # (i) z-Wert des Videos
    k = n = gleich = selbe = 0
    for w, l in paare_ok:
        if not (hat_passung(w) and hat_passung(l)):
            continue
        if clip_erg[w]["quelle"] == clip_erg[l]["quelle"]:
            selbe += 1
            continue
        zw, zl = clip_erg[w]["z"], clip_erg[l]["z"]
        if zw == zl:
            gleich += 1
            continue
        n += 1
        k += 1 if zw > zl else 0
    erg_i = anteil(k, n)
    erg_i.update({"gleichstand": gleich, "selbes_video": selbe})

    # (ii) Treffer-Anteil im Clip-Fenster
    k = n = gleich = selbe = 0
    for w, l in paare_ok:
        ew, el = clip_erg[w], clip_erg[l]
        if not (hat_passung(w) and hat_passung(l)):
            continue
        if (ew["bild_ereignisse"] or 0) < MIN_EREIGNISSE_CLIP or (el["bild_ereignisse"] or 0) < MIN_EREIGNISSE_CLIP:
            continue
        if ew["quelle"] == el["quelle"]:
            selbe += 1
            continue
        if ew["treffer_anteil"] == el["treffer_anteil"]:
            gleich += 1
            continue
        n += 1
        k += 1 if ew["treffer_anteil"] > el["treffer_anteil"] else 0
    erg_ii = anteil(k, n)
    erg_ii.update({"gleichstand": gleich, "selbes_video": selbe, "min_ereignisse_im_clip": MIN_EREIGNISSE_CLIP})

    # (iii) Ton gegen stumm (stumm = eigenes stummes Reel oder Video ohne hoerbaren Ton)
    k = n = 0
    for w, l in paare_ok:
        tw, tl = clip_erg[w]["hat_ton"], clip_erg[l]["hat_ton"]
        if tw != tl:
            n += 1
            k += 1 if tw else 0
    erg_iii = anteil(k, n)

    # (iv) Rangkorrelation Sieg-Quote je Video mit z
    siege, spiele = {}, {}
    for w, l in paare_ok:
        for cid, s in ((w, 1), (l, 0)):
            q = clip_erg[cid]["quelle"]
            siege[q] = siege.get(q, 0) + s
            spiele[q] = spiele.get(q, 0) + 1
    zeilen = [(q, siege[q] / spiele[q], spiele[q], videos[q]["z"]) for q in spiele
              if spiele[q] >= 3 and q in videos and videos[q].get("z") is not None and videos[q].get("hat_ton")]
    if len(zeilen) >= 4:
        rho, p = spearmanr([x[3] for x in zeilen], [x[1] for x in zeilen])
        erg_iv = {"n_videos": len(zeilen), "rho": round(float(rho), 3), "p": round(float(p), 3),
                  "mindestens_vergleiche": 3}
    else:
        erg_iv = {"n_videos": len(zeilen), "rho": None, "p": None, "mindestens_vergleiche": 3}
    # Zusatz: dieselbe Rangkorrelation mit Treffer-Anteil (nur zur Einordnung, nicht vorab festgelegt)
    zeilen2 = [(q, siege[q] / spiele[q], videos[q]["treffer_anteil"]) for q in spiele
               if spiele[q] >= 3 and q in videos and videos[q].get("treffer_anteil") is not None and videos[q].get("hat_ton")]
    if len(zeilen2) >= 4:
        rho2, p2 = spearmanr([x[2] for x in zeilen2], [x[1] for x in zeilen2])
        erg_iv["zusatz_treffer_anteil"] = {"n_videos": len(zeilen2), "rho": round(float(rho2), 3), "p": round(float(p2), 3)}

    # z-Rangliste
    mit_z = sorted([(n, v["z"], v.get("treffer_anteil"), v.get("zufall_anteil"), v.get("einschaetzung"),
                     v.get("bild_ereignisse")) for n, v in videos.items() if v.get("z") is not None], key=lambda x: -x[1])
    verteil = {}
    for v in videos.values():
        key = ("ohne Ton" if not v.get("hat_ton") else (v.get("einschaetzung") or "?"))
        verteil[key] = verteil.get(key, 0) + 1

    ausw = {
        "entscheidungen_clip_ohne_egal": len(paare), "entscheidungen_egal": len(egal),
        "paare_mit_unbekanntem_clip": len(paare) - len(paare_ok), "unbekannte_clip_ids": fehlend[:10],
        "i_z_des_videos": erg_i, "ii_treffer_anteil_im_clip": erg_ii, "iii_ton_gegen_stumm": erg_iii,
        "iv_rang_siegquote_gegen_z": erg_iv,
        "verteilung_einschaetzung": verteil,
        "hoechste_z": [list(x) for x in mit_z[:5]], "niedrigste_z": [list(x) for x in mit_z[-5:]],
        "hinweis": "Mehrere Clips teilen ein Video; die Paare sind nicht unabhaengig, Intervalle eher zu schmal.",
    }
    with open(AUSGABE, "w", encoding="utf-8") as fh:
        json.dump({"videos": videos, "clips": clip_erg, "auswertung": ausw}, fh, ensure_ascii=False, indent=1)
    print(json.dumps(ausw, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
