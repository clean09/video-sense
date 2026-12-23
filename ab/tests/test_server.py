"""Test fuer server.py ueber echte HTTP-Anfragen (benutzt nur temporaere Dateien).

Aufruf:  python ab\\tests\\test_server.py
"""
import json
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

AB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AB))
import server  # noqa: E402


def anfrage(pfad, daten=None, kopf=None):
    """Schickt GET (oder POST, wenn daten gesetzt ist) und gibt (Code, Kopfzeilen, Inhalt) zurueck."""
    roh = None if daten is None else json.dumps(daten).encode("utf-8")
    req = urllib.request.Request(BASIS + pfad, data=roh, headers=kopf or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as antwort:
            return antwort.status, antwort.headers, antwort.read()
    except urllib.error.HTTPError as fehler:
        with fehler:
            return fehler.code, fehler.headers, fehler.read()


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    server.ENTSCHEIDUNGEN = tmp / "entscheidungen.jsonl"
    server.WEB = tmp / "web"
    server.WEB.mkdir()
    (server.WEB / "klein.txt").write_bytes(b"0123456789")
    (tmp / "README.md").write_text("liegt neben dem Webordner", encoding="utf-8")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    BASIS = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        # 1) Status
        code, _, inhalt = anfrage("/api/status")
        assert code == 200, code
        assert json.loads(inhalt)["clip"] == 0

        # 2) Runde: n muss eine Zahl sein
        for n in ("abc", "1.5"):
            code, _, inhalt = anfrage(f"/api/runde?n={n}")
            assert code == 400, (n, code)
            assert json.loads(inhalt) == {"fehler": "n muss eine Zahl sein"}
        for pfad in ("/api/runde", "/api/runde?n=5", "/api/runde?n=-1"):
            code, _, inhalt = anfrage(pfad)
            assert code == 200, (pfad, code)
            assert json.loads(inhalt)["modus"] == "clip"

        # 3) Entscheidung: ohne wahl oder mit falscher antwortzeit_ms abgelehnt, sonst genau eine Zeile in der temporaeren Datei
        code, _, _ = anfrage("/api/entscheidung", {"modus": "clip", "a": "c1", "b": "c2"})
        assert code == 400, code
        gueltig = {"modus": "clip", "a": "c1", "b": "c2", "wahl": "a", "antwortzeit_ms": 700}
        for zeit in ("abc", [1], float("inf")):
            code, _, inhalt = anfrage("/api/entscheidung", {**gueltig, "antwortzeit_ms": zeit})
            assert code == 400, (zeit, code)
            assert json.loads(inhalt) == {"fehler": "antwortzeit_ms muss eine Zahl sein"}
        assert not server.ENTSCHEIDUNGEN.exists()
        code, _, inhalt = anfrage("/api/entscheidung", gueltig)
        assert code == 200, code
        assert json.loads(inhalt)["status"]["clip"] == 1
        zeilen = server.ENTSCHEIDUNGEN.read_text(encoding="utf-8").splitlines()
        assert len(zeilen) == 1, zeilen
        zeile = json.loads(zeilen[0])
        assert (zeile["a"], zeile["b"], zeile["wahl"], zeile["antwortzeit_ms"]) == ("c1", "c2", "a", 700)

        # 4) Dateien ausserhalb des Webordners werden nicht ausgeliefert
        code, _, _ = anfrage("/web/../README.md")
        assert code == 404, code

        # 5) Teilabruf
        code, kopf, inhalt = anfrage("/web/klein.txt", kopf={"Range": "bytes=2-5"})
        assert code == 206, code
        assert inhalt == b"2345", inhalt
        assert kopf["Content-Range"] == "bytes 2-5/10"
    finally:
        srv.shutdown()
        srv.server_close()

print("ALLE TESTS BESTANDEN")
