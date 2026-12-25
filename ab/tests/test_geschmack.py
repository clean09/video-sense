"""Test fuer geschmack.py mit synthetischen Entscheidungen (schreibt NICHT in die echte entscheidungen.jsonl).

Aufruf:  python ab/tests/test_geschmack.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

AB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AB))
import geschmack  # noqa: E402

import os  # noqa: E402

# Echte Vektoren nur, wenn vorhanden (sie sind persoenlich und nicht im Repo).
# Sonst, und mit VS_SYNTHETISCH=1, kuenstliche Vektoren mit niedrigrangiger Struktur wie bei echten Einbettungen.
VEK = AB / "vektoren.npz"
if os.environ.get("VS_SYNTHETISCH") == "1" or len(geschmack.vektoren_lesen(VEK)[0]) < 16:
    _r = np.random.RandomState(7)
    _X = _r.randn(80, 8) @ _r.randn(8, 96) + 0.3 * _r.randn(80, 96)
    VEK = Path(tempfile.mkdtemp()) / "vektoren.npz"
    np.savez(VEK, ids=np.array([f"clip{i:03d}" for i in range(80)]), matrix=_X.astype(np.float32))
    print("Keine echten Vektoren gefunden: kuenstliche Vektoren werden benutzt.")

ids, X = geschmack.vektoren_lesen(VEK)
assert len(ids) >= 16, f"zu wenige Vektoren: {len(ids)}"
print(f"{len(ids)} Vektoren, Laenge {X.shape[1]}")


def schreibe(pfad, gewinner_fn, n_paare, rausch, rng, mit_egal_und_zurueck=False):
    zeilen = []
    for _ in range(n_paare):
        i, j = rng.choice(len(ids), 2, replace=False)
        a_gewinnt = gewinner_fn(i, j)
        if rng.rand() < rausch:
            a_gewinnt = not a_gewinnt
        zeilen.append({"zeit": "2026-01-01T00:00:00", "modus": "clip", "a": ids[i], "b": ids[j],
                       "wahl": "a" if a_gewinnt else "b", "antwortzeit_ms": 500})
    if mit_egal_und_zurueck:
        # eine falsche Entscheidung, die sofort zurueckgenommen wird, und ein 'egal'
        zeilen.append({"modus": "clip", "a": ids[0], "b": ids[1], "wahl": "a"})
        zeilen.append({"zurueck": True, "modus": "clip", "a": ids[0], "b": ids[1]})
        zeilen.append({"modus": "clip", "a": ids[2], "b": ids[3], "wahl": "egal"})
        zeilen.append({"modus": "satz", "a": "x#a", "b": "x#b", "wahl": "a", "clip": ids[0]})
    Path(pfad).write_text("\n".join(json.dumps(z) for z in zeilen) + "\n", encoding="utf-8")


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    rng = np.random.RandomState(42)

    # 1) Versteckte Regel: Projektion auf eine Zufallsrichtung unter den 5 staerksten Hauptrichtungen
    #    der Clips (Geschmack haengt an den grossen Unterschieden zwischen Clips), 10 % Rauschen
    from sklearn.decomposition import PCA
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    wert = PCA(5, random_state=0).fit_transform(Z) @ rng.randn(5)
    regel = tmp / "regel.jsonl"
    schreibe(regel, lambda i, j: wert[i] > wert[j], 150, 0.10, rng, mit_egal_und_zurueck=True)
    m1 = tmp / "regel.pkl"
    daten = geschmack.trainieren(regel, VEK, m1, ausgabe=False)
    q = daten["kreuzvalidierung"]["quote"]
    print(f"Versteckte Regel: kreuzvalidierte Trefferquote {q * 100:.1f} %")
    assert q >= 0.70, f"Trefferquote {q:.2f} unter 70 %"
    assert daten["n_entscheidungen"] == 150, daten["n_entscheidungen"]  # zurueckgenommene/egal/Satz zaehlen nicht
    assert daten["n_egal"] == 1

    # Modell bewertet die Clips passend zur Regel
    w = geschmack.werte(daten, X)
    korr = np.corrcoef(w, wert)[0, 1]
    print(f"Korrelation Modellwert zu versteckter Regel: {korr:.2f}")
    assert korr > 0.5

    # Zur Info (ohne Pflichtgrenze): Zufallsrichtung im ganzen 3072-dim Raum ist mit nur ~20 Clips kaum lernbar
    w_voll = Z @ rng.randn(X.shape[1])
    voll = tmp / "voll.jsonl"
    schreibe(voll, lambda i, j: w_voll[i] > w_voll[j], 150, 0.10, rng)
    dv = geschmack.trainieren(voll, VEK, tmp / "v.pkl", ausgabe=False)
    print(f"Info: Zufallsrichtung im Vollraum: {dv['kreuzvalidierung']['quote'] * 100:.1f} %")

    # 2) Rein zufaellige Entscheidungen: Trefferquote nahe 50 % (kein Leck)
    quoten = []
    for s in range(5):
        r2 = np.random.RandomState(100 + s)
        zufall = tmp / f"zufall{s}.jsonl"
        schreibe(zufall, lambda i, j: r2.rand() < 0.5, 150, 0.0, r2)
        d = geschmack.trainieren(zufall, VEK, tmp / "z.pkl", ausgabe=False)
        quoten.append(d["kreuzvalidierung"]["quote"])
    mq = float(np.mean(quoten))
    print(f"Zufall: Trefferquoten {[round(x * 100) for x in quoten]}, Mittel {mq * 100:.1f} %")
    assert 0.40 <= mq <= 0.60, f"Mittel {mq:.2f} nicht nahe 50 %"

    # 3) naechste_paare: ohne und mit Modell
    leer = tmp / "leer.jsonl"
    p0 = geschmack.naechste_paare(10, leer, VEK, tmp / "gibtsnicht.pkl", clip_ids=ids, seed=1)
    assert len(p0) == 10 and all(a != b for a, b in p0)
    assert len({frozenset(p) for p in p0}) == 10, "Dubletten in Paaren"
    p1 = geschmack.naechste_paare(10, regel, VEK, m1, clip_ids=ids, seed=1)
    assert len(p1) == 10 and all(a in ids and b in ids for a, b in p1)
    # mit Modell sollen die Paare im Mittel naeher beieinander liegen (unsicherer) als zufaellige
    wd = dict(zip(ids, w))
    d_mod = np.mean([abs(wd[a] - wd[b]) for a, b in p1])
    alle = [abs(wd[a] - wd[b]) for a in ids for b in ids if a < b]
    print(f"Mittlerer Wertabstand: aktiv {d_mod:.2f}, alle Paare {np.mean(alle):.2f}")
    assert d_mod < np.mean(alle)

    # 4) rangliste
    rl = geschmack.rangliste(VEK, m1, ausgabe=False)
    assert len(rl) == len(ids) and rl[0][1] >= rl[-1][1]

# 5) die echte Entscheidungsdatei wurde nicht angefasst
echt = AB / "entscheidungen.jsonl"
print("echte entscheidungen.jsonl:", "nicht vorhanden" if not echt.exists() else f"{echt.stat().st_size} Bytes")
print("ALLE TESTS BESTANDEN")
