"""Berechnet pro Clip einen Vektor (Bewegung + Stil) mit V-JEPA 2 und speichert ab/vektoren.npz.

Aufruf:
    python ab/einbetten.py [--bilder 64] [--neu] [--modell facebook/vjepa2-vitl-fpc64-256]

Es werden nur Clips berechnet, die noch nicht in vektoren.npz stehen.
Modell (MIT-Lizenz) liegt in ab/modelle/hf.
Vektor = [Mittel ueber alle Tokens | Streuung der Zeitscheiben | mittlere Aenderung von Scheibe zu Scheibe]
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

AB = Path(__file__).resolve().parent
CLIPS = AB / "clips"
NPZ = AB / "vektoren.npz"
CACHE = AB / "modelle" / "hf"
STANDARD_MODELL = "facebook/vjepa2-vitl-fpc64-256"
MITTEL = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def frames_lesen(pfad, anzahl, kante=256, kurz=292):
    """Gleichmaessig verteilte Bilder, verkleinert (kurze Seite 292) und mittig auf 256x256 beschnitten."""
    cap = cv2.VideoCapture(str(pfad))
    alle = []
    while True:
        ok, bild = cap.read()
        if not ok:
            break
        alle.append(bild)
    cap.release()
    if not alle:
        raise RuntimeError(f"Keine Bilder in {pfad}")
    idx = np.linspace(0, len(alle) - 1, anzahl).round().astype(int)
    aus = []
    for i in idx:
        b = cv2.cvtColor(alle[i], cv2.COLOR_BGR2RGB)
        h, w = b.shape[:2]
        f = kurz / min(h, w)
        b = cv2.resize(b, (max(kante, round(w * f)), max(kante, round(h * f))), interpolation=cv2.INTER_CUBIC)
        h, w = b.shape[:2]
        y, x = (h - kante) // 2, (w - kante) // 2
        b = b[y:y + kante, x:x + kante].astype(np.float32) / 255.0
        aus.append((b - MITTEL) / STD)
    return np.stack(aus)  # T, H, W, 3


def vektor_aus_tokens(tokens, zeitscheiben, raum):
    """tokens: [N, D] mit N = zeitscheiben * raum. Gibt Bewegung + Stil als einen Vektor."""
    t = tokens.reshape(zeitscheiben, raum, -1)
    scheiben = t.mean(axis=1)                      # [Z, D] Inhalt je Zeitscheibe
    mittel = scheiben.mean(axis=0)                 # Stil / Inhalt insgesamt
    streuung = scheiben.std(axis=0)                # wie stark sich der Inhalt ueber die Zeit aendert
    aenderung = np.abs(np.diff(scheiben, axis=0)).mean(axis=0) if zeitscheiben > 1 else np.zeros_like(mittel)
    return np.concatenate([mittel, streuung, aenderung]).astype(np.float32)


def einzelvektor(pfad, bilder=64, modell_name=STANDARD_MODELL):
    """Vektor fuer eine einzelne Videodatei (laedt das Modell bei jedem Aufruf neu)."""
    import torch
    from transformers import AutoModel
    modell = AutoModel.from_pretrained(modell_name, cache_dir=str(CACHE)).eval()
    raum = (256 // modell.config.patch_size) ** 2
    x = torch.from_numpy(frames_lesen(pfad, bilder)).permute(0, 3, 1, 2).unsqueeze(0)
    with torch.inference_mode():
        tok = modell.encoder(pixel_values_videos=x).last_hidden_state[0].numpy()
    return vektor_aus_tokens(tok, bilder // modell.config.tubelet_size, raum)


def main():
    import torch
    from transformers import AutoModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--bilder", type=int, default=64, help="Bilder je Clip (muss gerade sein)")
    ap.add_argument("--modell", default=STANDARD_MODELL)
    ap.add_argument("--neu", action="store_true", help="alles neu berechnen")
    a = ap.parse_args()

    clips = json.loads((AB / "clips.json").read_text(encoding="utf-8"))
    ids, mat = [], []
    if NPZ.exists() and not a.neu:
        alt = np.load(NPZ, allow_pickle=False)
        ids, mat = list(alt["ids"]), list(alt["matrix"])
    offen = [c["id"] for c in clips if c["id"] not in set(ids) and (CLIPS / f"{c['id']}.mp4").exists()]
    if not offen:
        print(f"Nichts zu tun, {len(ids)} Vektoren vorhanden.")
        return

    print(f"Lade Modell {a.modell} ...")
    t0 = time.time()
    modell = AutoModel.from_pretrained(a.modell, cache_dir=str(CACHE)).eval()
    print(f"Modell geladen in {time.time() - t0:.1f} s, {len(offen)} Clips offen.")
    tubelet = modell.config.tubelet_size
    zeitscheiben = a.bilder // tubelet
    raum = (256 // modell.config.patch_size) ** 2
    zeiten = []
    for n, cid in enumerate(offen, 1):
        t1 = time.time()
        v = frames_lesen(CLIPS / f"{cid}.mp4", a.bilder)
        x = torch.from_numpy(v).permute(0, 3, 1, 2).unsqueeze(0)  # 1, T, C, H, W
        with torch.inference_mode():
            tok = modell.encoder(pixel_values_videos=x).last_hidden_state[0].numpy()
        vec = vektor_aus_tokens(tok, zeitscheiben, raum)
        ids.append(cid)
        mat.append(vec)
        zeiten.append(time.time() - t1)
        print(f"[{n}/{len(offen)}] {cid}: {zeiten[-1]:.1f} s")
        np.savez(NPZ, ids=np.array(ids), matrix=np.stack(mat))  # nach jedem Clip sichern
    print(f"Fertig. Mittel {np.mean(zeiten):.1f} s pro Clip, {len(ids)} Vektoren in {NPZ.name}.")


if __name__ == "__main__":
    main()
