"""Lokaler Webserver fuer die A-oder-B-Oberflaeche (nur 127.0.0.1:8765, nur Standardbibliothek).

Start:  python ab/server.py     (oeffnet den Browser nicht selbst)
"""
import argparse
import json
import mimetypes
import random
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

AB = Path(__file__).resolve().parent
sys.path.insert(0, str(AB))
import geschmack  # noqa: E402

HOST, PORT = "127.0.0.1", 8765
WEB = AB / "web"
CLIPS = AB / "clips"
CLIPS_TON = AB / "clips_ton"
ENTSCHEIDUNGEN = AB / "entscheidungen.jsonl"
SAETZE = AB / "saetze.json"
SPERRE = threading.Lock()


def hat_ton(clip_id):
    return (CLIPS_TON / f"{clip_id}.mp4").is_file()


def clip_datei(name):
    """Clip mit Ton (clips_ton), sonst der stumme aus clips."""
    ton = CLIPS_TON / name
    return ton if ton.is_file() else CLIPS / name


def clips_liste():
    datei = AB / "clips.json"
    if not datei.exists():
        return []
    return [dict(c, ton=hat_ton(c["id"])) for c in json.loads(datei.read_text(encoding="utf-8"))
            if (CLIPS / f"{c['id']}.mp4").exists()]


def ton_karte(ids):
    return {i: hat_ton(i) for i in ids}


def satz_kennung(s):
    return (s["clip"], frozenset((f"{s['clip']}#{s.get('quelle_a') or 'a'}", f"{s['clip']}#{s.get('quelle_b') or 'b'}")))


def satz_entschieden():
    """Menge der Satz-Paare, die der Nutzer schon entschieden hat (zurueck-Zeilen eingerechnet)."""
    gueltig = []
    if ENTSCHEIDUNGEN.exists():
        for zeile in ENTSCHEIDUNGEN.read_text(encoding="utf-8").splitlines():
            try:
                z = json.loads(zeile)
            except json.JSONDecodeError:
                continue
            if z.get("modus") != "satz":
                continue
            if z.get("zurueck"):
                if gueltig:
                    gueltig.pop()
                continue
            gueltig.append(z)
    return {(z.get("clip", ""), frozenset((z.get("a"), z.get("b")))) for z in gueltig}


def gemischte_runde(n):
    """Mischt Satz- und Clip-Runden zufaellig (etwa halb und halb, nie mehr als 3 gleiche in Folge).
    Satz-Paare: nur unentschiedene. Clip-Paare: nur noch nie gezeigte. Leer, wenn nichts Neues mehr da ist."""
    erledigt = satz_entschieden()
    offen = [s for s in saetze_lesen() if satz_kennung(s) not in erledigt]
    random.shuffle(offen)
    ids = [c["id"] for c in clips_liste()]
    paare_alt, egal_alt = geschmack.entscheidungen_lesen(ENTSCHEIDUNGEN, "clip")
    gesehen = {frozenset(p) for p in paare_alt} | {frozenset(p) for p in egal_alt}
    neue = [p for p in geschmack.naechste_paare(n + 10, ENTSCHEIDUNGEN, clip_ids=ids) if frozenset(p) not in gesehen]
    folge, letzte, serie = [], None, 0
    while len(folge) < n and (offen or neue):
        moegl = [m for m, liste in (("satz", offen), ("clip", neue)) if liste]
        if len(moegl) == 2 and serie >= 3:
            moegl.remove(letzte)
        m = random.choice(moegl)
        serie = serie + 1 if m == letzte else 1
        letzte = m
        if m == "satz":
            folge.append({"modus": "satz", "satz": offen.pop()})
        else:
            folge.append({"modus": "clip", "paar": neue.pop(0)})
    benutzt = [x["satz"]["clip"] for x in folge if x["modus"] == "satz"] +         [i for x in folge if x["modus"] == "clip" for i in x["paar"]]
    return {"modus": "gemischt", "runden": folge, "ton": ton_karte(set(benutzt)),
            "offen_satz": len(offen), "offen_clip": len(neue)}


def saetze_lesen():
    """Liefert die Satz-Paare, deren Clip es gibt. Fehlt die Datei oder ist sie leer: leere Liste."""
    if not SAETZE.exists():
        return []
    try:
        daten = json.loads(SAETZE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(daten, list):
        return []
    return [d for d in daten
            if isinstance(d, dict) and d.get("clip") and d.get("a") and d.get("b") and (CLIPS / f"{d['clip']}.mp4").exists()]


def anhaengen(zeile):
    """Haengt eine Zeile an entscheidungen.jsonl an (sofort, mit flush)."""
    with SPERRE:
        with open(ENTSCHEIDUNGEN, "a", encoding="utf-8") as f:
            f.write(json.dumps(zeile, ensure_ascii=False) + "\n")
            f.flush()


def ganze_zahl(wert, standard=0):
    try:
        return int(wert or standard)
    except (ValueError, TypeError, OverflowError):
        return None


def status():
    paare, egal = geschmack.entscheidungen_lesen(ENTSCHEIDUNGEN, "clip")
    sp, se = geschmack.entscheidungen_lesen(ENTSCHEIDUNGEN, "satz")
    return {"clip": len(paare) + len(egal), "satz": len(sp) + len(se),
            "modell": (AB / "geschmack.pkl").exists(), "clips": len(clips_liste())}


class Handler(BaseHTTPRequestHandler):
    server_version = "AB/1.0"

    def log_message(self, fmt, *args):  # ruhig bleiben
        pass

    # ---------- Hilfen
    def json_senden(self, obj, code=200):
        roh = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(roh)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(roh)

    def datei_senden(self, pfad, cache="no-cache"):
        if not pfad.is_file():
            self.json_senden({"fehler": "nicht gefunden"}, 404)
            return
        groesse = pfad.stat().st_size
        typ = mimetypes.guess_type(str(pfad))[0] or "application/octet-stream"
        if typ.startswith("text/") or typ in ("application/javascript", "application/json"):
            typ += "; charset=utf-8"
        start, ende, code = 0, groesse - 1, 200
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):  # Teilabrufe, damit Videos in Schleife und Suche laufen
            try:
                a, _, b = rng[6:].partition("-")
                if a == "":
                    start = max(0, groesse - int(b))
                else:
                    start = int(a)
                    ende = int(b) if b else groesse - 1
                ende = min(ende, groesse - 1)
                if start > ende:
                    raise ValueError
                code = 206
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{groesse}")
                self.end_headers()
                return
        laenge = ende - start + 1
        self.send_response(code)
        self.send_header("Content-Type", typ)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(laenge))
        self.send_header("Cache-Control", cache)
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{ende}/{groesse}")
        self.end_headers()
        try:
            with open(pfad, "rb") as f:
                f.seek(start)
                rest = laenge
                while rest > 0:
                    block = f.read(min(65536, rest))
                    if not block:
                        break
                    self.wfile.write(block)
                    rest -= len(block)
        except (ConnectionError, OSError):
            pass  # Browser hat abgebrochen (normal bei Videos)

    # ---------- GET
    def do_GET(self):
        u = urlparse(self.path)
        p = unquote(u.path)
        q = parse_qs(u.query)
        if p in ("/", "/index.html"):
            return self.datei_senden(WEB / "index.html")
        if p.startswith("/clips/"):
            name = Path(p).name
            return self.datei_senden(clip_datei(name), cache="public, max-age=3600")
        if p == "/api/status":
            return self.json_senden(status())
        if p == "/api/runde":
            n = ganze_zahl(q.get("n", ["30"])[0], standard=30)
            if n is None:
                return self.json_senden({"fehler": "n muss eine Zahl sein"}, 400)
            n = max(1, min(200, n))
            modus = q.get("modus", ["clip"])[0]
            if modus == "gemischt":
                return self.json_senden(gemischte_runde(n))
            if modus == "satz":
                s = saetze_lesen()
                random.shuffle(s)
                return self.json_senden({"modus": "satz", "paare": s[:n], "vorhanden": len(s),
                                         "ton": ton_karte({d["clip"] for d in s[:n]})})
            clips = clips_liste()
            paare = geschmack.naechste_paare(n, ENTSCHEIDUNGEN, clip_ids=[c["id"] for c in clips])
            return self.json_senden({"modus": "clip", "paare": paare, "vorhanden": len(clips),
                                     "ton": ton_karte({i for p in paare for i in p}),
                                     "mit_modell": (AB / "geschmack.pkl").exists()})
        if p.startswith("/web/"):
            ziel = (WEB / p[5:]).resolve()
            if WEB.resolve() in ziel.parents:
                return self.datei_senden(ziel)
        self.json_senden({"fehler": "nicht gefunden"}, 404)

    # ---------- POST
    def do_POST(self):
        p = urlparse(self.path).path
        try:
            laenge = int(self.headers.get("Content-Length", "0"))
            daten = json.loads(self.rfile.read(laenge) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self.json_senden({"fehler": "ungueltige Daten"}, 400)
        if not isinstance(daten, dict):
            return self.json_senden({"fehler": "ungueltige Daten"}, 400)
        jetzt = datetime.now().astimezone().isoformat(timespec="milliseconds")
        modus = daten.get("modus")
        if modus not in ("clip", "satz"):
            return self.json_senden({"fehler": "modus muss clip oder satz sein"}, 400)
        if p == "/api/entscheidung":
            wahl = daten.get("wahl")
            if wahl not in ("a", "b", "egal") or not daten.get("a") or not daten.get("b"):
                return self.json_senden({"fehler": "wahl, a und b noetig"}, 400)
            antwortzeit_ms = ganze_zahl(daten.get("antwortzeit_ms"))
            if antwortzeit_ms is None:
                return self.json_senden(
                    {"fehler": "antwortzeit_ms muss eine Zahl sein"}, 400
                )
            zeile = {"zeit": jetzt, "modus": modus, "a": str(daten["a"]), "b": str(daten["b"]), "wahl": wahl,
                     "antwortzeit_ms": antwortzeit_ms}
            if daten.get("lauf") == "gemischt":
                zeile["lauf"] = "gemischt"
            if modus == "satz":
                zeile["clip"] = str(daten.get("clip", ""))
                zeile["text_a"] = str(daten.get("text_a", ""))
                zeile["text_b"] = str(daten.get("text_b", ""))
            anhaengen(zeile)
            return self.json_senden({"ok": True, "status": status()})
        if p == "/api/zurueck":
            zeile = {"zeit": jetzt, "zurueck": True, "modus": modus, "a": str(daten.get("a", "")),
                     "b": str(daten.get("b", "")), "wahl": daten.get("wahl")}
            anhaengen(zeile)
            return self.json_senden({"ok": True, "status": status()})
        self.json_senden({"fehler": "nicht gefunden"}, 404)


def main():
    global ENTSCHEIDUNGEN
    ap = argparse.ArgumentParser(description="A-oder-B-Server (nur lokal)")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--entscheidungen", default=str(ENTSCHEIDUNGEN))
    a = ap.parse_args()
    ENTSCHEIDUNGEN = Path(a.entscheidungen).resolve()
    srv = ThreadingHTTPServer((HOST, a.port), Handler)
    print(f"Server laeuft: http://{HOST}:{a.port}/   (beenden mit Strg+C)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nBeendet.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
