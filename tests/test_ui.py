"""ui/server.py: start page, host and origin checks, path escape, link check, upload and one fast run.

Aufruf: python tests/test_ui.py   (needs ffmpeg; the run takes about half a minute)
"""
import http.client
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ui import server as ui


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def request(port, method, path, body=None, headers=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    h = {"Host": host or f"127.0.0.1:{port}"}
    h.update(headers or {})
    if isinstance(body, dict):
        body = json.dumps(body).encode()
        h.setdefault("Content-Type", "application/json")
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def raw(port, data):
    """Send raw bytes and return everything the server answers until it closes the connection."""
    out = b""
    with socket.create_connection(("127.0.0.1", port), timeout=3) as s:
        s.sendall(data)
        try:
            while chunk := s.recv(65536):
                out += chunk
        except (ConnectionError, TimeoutError):
            pass
    return out


def post(port, path, body, extra=""):
    return (f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{extra}"
            f"Content-Length: {len(body)}\r\n\r\n").encode() + body


# Markdown: everything is escaped, the few marks still work.
html = ui.markdown_to_html("# Video: <script>alert(1)</script>\n\n- **fast** and *calm* `C:\\a<b>`\n  - nested\n\n"
                           "| a | b |\n|---|---|\n| <img src=x onerror=1> | 2 |\n\nText with \"quotes\" & more")
assert "<script>" not in html and "<img" not in html, html
assert "&lt;script&gt;" in html and "<strong>fast</strong>" in html and "<em>calm</em>" in html, html
assert "<code>C:\\a&lt;b&gt;</code>" in html and html.count("<ul>") == 2 and "<table>" in html, html
assert ui.valid_url("https://www.tiktok.com/@a/video/1") and ui.valid_url("http://youtu.be/x")
for bad in ("file:///C:/Windows/win.ini", "javascript:alert(1)", "ftp://x/y", "https://", "https://a b", "--help",
            "C:/video.mp4", "https://x\n--ausgabe"):
    assert not ui.valid_url(bad), bad

with tempfile.TemporaryDirectory() as t:
    root = Path(t) / "out"
    root.mkdir()
    (Path(t) / "secret.md").write_text("secret", encoding="utf-8")
    port = free_port()
    srv = ui.Server(port, root=root)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        status, page = request(port, "GET", "/")
        assert status == 200 and b"video-sense" in page and b"Copy for Claude" in page, status
        for asset in ("/static/style.css", "/static/app.js"):
            assert request(port, "GET", asset)[0] == 200, asset

        # DNS rebinding: a foreign Host header is refused.
        assert request(port, "GET", "/", host="evil.example")[0] == 421
        assert request(port, "GET", "/api/runs", host=f"evil.example:{port}")[0] == 421
        # A page on another site cannot start runs.
        status, _ = request(port, "POST", "/api/run", {"url": "https://example.com/v"},
                            headers={"Origin": "https://evil.example"})
        assert status == 403, status

        # A request hidden in the body of another one is never executed.
        started = []
        real_start = srv.runner.start
        srv.runner.start = lambda source, *a, **k: started.append(source)
        hidden = post(port, "/api/run", b'{"url": "https://attacker.example/x"}', "Content-Type: application/json\r\n")
        evil = "Origin: https://evil.example\r\nContent-Type: text/plain\r\n"
        own = f"Origin: http://127.0.0.1:{port}\r\n"
        for path, extra, want in (("/api/run", evil, b"403"), ("/nothing", own, b"404"),
                                  ("/api/upload?name=x.exe", own, b"400"),
                                  ("/api/cancel", own + "Content-Type: application/json\r\n", b"200"),
                                  ("/api/run", own + "Content-Type: text/plain\r\n", b"415")):
            answer = raw(port, post(port, path, hidden, extra))
            assert answer.count(b"HTTP/1.1 ") <= 1 and not started, (path, answer, started)
            assert not answer or answer.startswith(b"HTTP/1.1 " + want), (path, answer)
        srv.runner.start = real_start
        for p in ("/api/run", "/api/delete", "/api/cancel"):
            assert request(port, "POST", p, b"{}", headers={"Content-Type": "text/plain"})[0] == 415, p

        # Network and drive paths are refused before anything touches them.
        t0 = time.time()
        for bad in (r"\\192.0.2.1\s\x.png", "//192.0.2.1/s/x.png", r"\x.png", "C:x.png", "a.png:stream"):
            assert ui.inside(root, bad) is None, bad
        assert request(port, "GET", "/files/%5C%5C192.0.2.1%5Cs%5Cx.png")[0] == 404
        assert time.time() - t0 < 5, "a network path was resolved"
        # Another site cannot even read, e.g. through <img src=...>.
        for site in ("cross-site", "same-site"):
            for p in ("/files/a/x.png", "/api/runs"):
                assert request(port, "GET", p, headers={"Sec-Fetch-Site": site})[0] == 403, (site, p)
        for site in ("same-origin", "none"):
            assert request(port, "GET", "/api/runs", headers={"Sec-Fetch-Site": site})[0] == 200, site

        # A taken port is an error, also on Windows.
        try:
            ui.Server(port, root=root).server_close()
        except OSError:
            pass
        else:
            raise AssertionError("second server bound the same port")

        # Path escape out of the output folder.
        for p in ("/files/../secret.md", "/files/%2e%2e/secret.md", "/files/..%2fsecret.md",
                  "/files/" + str(Path(t) / "secret.md").replace("\\", "/"), "/static/../server.py",
                  "/api/runs/..", "/api/runs/%2e%2e"):
            status, data = request(port, "GET", p)
            assert status == 404 and b"secret" not in data, (p, status)
        status, _ = request(port, "POST", "/api/delete", {"run": ".."})
        assert status == 404, status

        # Only http/https links.
        for link in ("file:///C:/Windows/win.ini", "javascript:alert(1)", "--help"):
            status, data = request(port, "POST", "/api/run", {"url": link})
            assert status == 400 and b"http" in data, (link, status)
        assert request(port, "POST", "/api/upload?name=x.exe", b"MZ")[0] == 400

        # Upload a 3 s clip with sound and run it with "Fast".
        clip = Path(t) / "clip ü.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25:duration=3",
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-shortest",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(clip)], check=True)
        status, data = request(port, "POST", "/api/upload?name=" + "clip%20%C3%BC.mp4", clip.read_bytes(),
                               headers={"Content-Type": "application/octet-stream",
                                        "Origin": f"http://127.0.0.1:{port}"})
        assert status == 200, data
        token = json.loads(data)["upload"]
        assert (root / ui.INBOX / token).is_file()

        t0 = time.time()
        status, data = request(port, "POST", "/api/run", {"upload": token, "mode": "fast", "speech": False,
                                                          "music": True})
        assert status == 200, data
        run = json.loads(data)["run"]
        q = quote(run)
        # Only one run at a time.
        assert request(port, "POST", "/api/run", {"upload": token})[0] == 409
        since, lines = 0, []
        while True:
            s = json.loads(request(port, "GET", f"/api/status?since={since}")[1])
            lines += s["lines"]
            since = s["next"]
            if not s["active"] and s["ended"]:
                break
            assert time.time() - t0 < 600, "run took too long"
            time.sleep(0.5)
        assert s["code"] == 0, "\n".join(lines[-20:])
        assert "bericht.md" in s["files"] and "zeitachse.png" in s["files"], s["files"]
        print(f"fast run: {time.time() - t0:.1f} s, {len(lines)} lines")

        status, report = request(port, "GET", f"/files/{q}/bericht.md")
        assert status == 200 and report.startswith(b"#"), status
        status, data = request(port, "GET", f"/files/{q}/zeitachse.png")
        assert status == 200 and data[:4] == b"\x89PNG"
        # The key figures of the page come from anker.json.
        status, data = request(port, "GET", f"/files/{q}/anker.json", headers={"Sec-Fetch-Site": "same-origin"})
        assert status == 200, status
        anchor = json.loads(data)
        assert anchor["video"]["dauer"] > 0 and isinstance(anchor["schnitte"], list), anchor["video"]
        assert anchor["schnittrhythmus"]["einschaetzung"] and anchor["bewegung"]["kamera"], anchor.keys()
        assert "tempo_bpm" in anchor["ton"] and "anteil" in anchor["ton"]["schnitte_auf_beat"], anchor["ton"].keys()
        assert request(port, "GET", f"/files/{q}/anker.json", headers={"Sec-Fetch-Site": "cross-site"})[0] == 403
        detail = json.loads(request(port, "GET", f"/api/runs/{q}")[1])
        assert detail["report_path"].endswith("bericht.md") and "<h1>" in detail["html"], detail.keys()
        assert detail["strips"], "no frame strips"
        runs = json.loads(request(port, "GET", "/api/runs")[1])["runs"]
        assert [r["run"] for r in runs] == [run], runs
        # Uploads are not served.
        assert request(port, "GET", f"/files/{ui.INBOX}/{quote(token)}")[0] == 404

        status, data = request(port, "POST", "/api/delete", {"run": run})
        assert status == 200 and json.loads(data)["gone"], data
        assert not (root / run).exists() and not (root / ui.INBOX / token).exists()
    finally:
        srv.shutdown()
        srv.runner.cancel()
        srv.server_close()
        time.sleep(0.5)
    shutil.rmtree(root, ignore_errors=True)

print("ui: alles in Ordnung")
