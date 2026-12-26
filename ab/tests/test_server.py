#!/usr/bin/env python3
"""End-to-end checks for ab/server.py against a real HTTP server."""

import http.client
import json
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import server


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        server.AB = root
        server.WEB = root / "web"
        server.CLIPS = root / "clips"
        server.CLIPS_TON = root / "clips_ton"
        server.ENTSCHEIDUNGEN = root / "entscheidungen.jsonl"
        server.SAETZE = root / "saetze.json"
        for folder in (server.WEB, server.CLIPS, server.CLIPS_TON):
            folder.mkdir(parents=True)
        (server.WEB / "probe.txt").write_text("abcdefghij", encoding="utf-8")
        server.SAETZE.write_text("[]", encoding="utf-8")

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

        def request(method, path, payload=None, headers=None):
            body = None
            all_headers = dict(headers or {})
            if payload is not None:
                body = json.dumps(payload).encode("utf-8")
                all_headers["Content-Type"] = "application/json"
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.request(method, path, body=body, headers=all_headers)
                response = conn.getresponse()
                return response.status, dict(response.getheaders()), response.read()
            finally:
                conn.close()

        def as_json(raw):
            return json.loads(raw.decode("utf-8"))

        def appended():
            if not server.ENTSCHEIDUNGEN.exists():
                return []
            return server.ENTSCHEIDUNGEN.read_text(encoding="utf-8").splitlines()

        try:
            status, _, raw = request("GET", "/api/status")
            assert status == 200, (status, raw)
            data = as_json(raw)
            assert data["clips"] == 0, data
            assert data["modell"] is False, data

            status, _, raw = request("GET", "/api/runde?n=abc")
            assert status == 400, (status, raw)
            assert as_json(raw) == {"fehler": "n muss eine Zahl sein"}, raw

            status, _, raw = request("GET", "/api/runde?n=5")
            assert status == 200, (status, raw)
            assert as_json(raw)["modus"] == "clip", raw

            base = {"modus": "clip", "a": "x", "b": "y"}
            status, _, raw = request("POST", "/api/entscheidung", base)
            assert status == 400, (status, raw)
            assert appended() == [], appended()

            for value in ("abc", [1], float("inf")):
                payload = dict(base, wahl="a", antwortzeit_ms=value)
                status, _, raw = request("POST", "/api/entscheidung", payload)
                assert status == 400, (value, status, raw)
                assert as_json(raw) == {
                    "fehler": "antwortzeit_ms muss eine Zahl sein"
                }, raw
                assert appended() == [], appended()

            payload = dict(base, wahl="a", antwortzeit_ms=123)
            status, _, raw = request("POST", "/api/entscheidung", payload)
            assert status == 200, (status, raw)
            lines = appended()
            assert len(lines) == 1, lines
            assert json.loads(lines[0])["antwortzeit_ms"] == 123, lines

            status, _, raw = request("GET", "/web/../README.md")
            assert status == 404, (status, raw)

            status, headers, raw = request(
                "GET", "/web/probe.txt", headers={"Range": "bytes=2-5"}
            )
            assert status == 206, (status, raw)
            assert raw == b"cdef", raw
            assert headers.get("Content-Range") == "bytes 2-5/10", headers
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=10)

    print("test_server.py: alle Pruefungen bestanden")


if __name__ == "__main__":
    main()
