"""Local web interface for video-sense.

Start:  python ui/server.py [--port 8765] [--no-browser]

Paste a link (TikTok, Instagram, YouTube) or drop a video file, run the measurements, look at the result.
Only the Python standard library. The server binds to 127.0.0.1, accepts only local Host headers,
checks Origin on POST, refuses requests from other sites and serves files only from the output folder
($VIDEO_SENSE_OUT or <repo>/ausgabe). Every POST closes its connection.
"""
import argparse
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import threading
import time
import unicodedata
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

UI = Path(__file__).resolve().parent
REPO = UI.parent
STATIC = UI / "static"
ERLEBEN = REPO / "erleben.py"
AUFRAEUMEN = REPO / "aufraeumen.py"
INBOX = "_eingang"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi", ".mpg", ".mpeg", ".wmv", ".flv", ".3gp", ".ts"}
MAX_UPLOAD = 4 * 1024 ** 3
MAX_LINES = 4000
SERVED_EXT = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".md": "text/markdown; charset=utf-8",
              ".json": "application/json; charset=utf-8", ".txt": "text/plain; charset=utf-8"}
STATIC_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml"}
CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
       "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
       "form-action 'self'")


def output_root():
    return Path(os.environ.get("VIDEO_SENSE_OUT") or REPO / "ausgabe").resolve()


def short_name(text):
    """Same rule as erleben.kurzname: Unicode letters stay, everything else becomes '-'."""
    text = unicodedata.normalize("NFC", text)
    s = re.sub(r"[\W_]+", "-", text, flags=re.UNICODE).strip("-").lower()
    return s[:50] or "video"


def valid_url(text):
    """Only http/https links with a host, no spaces or control characters."""
    if not isinstance(text, str) or not 0 < len(text) <= 2048:
        return False
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in text):
        return False
    try:
        parts = urlsplit(text)
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.hostname) and text.lower().startswith(parts.scheme + "://")


def inside(root, candidate):
    """Resolved candidate if it lies inside root, else None (blocks ../, absolute paths and links leading out).

    Only relative paths with forward slashes get as far as resolve(): on Windows, resolving a path like
    \\\\host\\share already opens a network connection to that host.
    """
    if candidate.startswith("/") or "\\" in candidate or ":" in candidate:
        return None
    try:
        path = (root / candidate).resolve()
    except (OSError, ValueError):
        return None
    if path == root or root not in path.parents:
        return None
    return path


def is_run(p):
    return p.is_dir() and not p.name.startswith(INBOX) and ((p / "anker.json").exists() or (p / "bericht.md").exists())


# ---------------------------------------------------------------- Markdown

_INLINE_CODE = re.compile(r"`([^`]+)`")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ITALIC = re.compile(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])")


def _inline(text):
    """Escape first, then add the few inline marks the report uses. Code spans are protected."""
    codes = []

    def keep(m):
        codes.append(m.group(1))
        return f"\x00{len(codes) - 1}\x00"

    text = _INLINE_CODE.sub(keep, text)
    text = html.escape(text, quote=True)
    text = _BOLD.sub(r"<strong>\1</strong>", text)
    text = _ITALIC.sub(r"<em>\1</em>", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: f"<code>{html.escape(codes[int(m.group(1))], quote=True)}</code>", text)


def _cells(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def markdown_to_html(md):
    """Small Markdown converter for bericht.md: headings, paragraphs, nested lists, tables, bold, italic, code.

    Every piece of text is HTML-escaped before markup is added, so titles and descriptions from other
    platforms cannot inject HTML. No links or raw HTML are passed through.
    """
    out = []
    lines = md.replace("\r\n", "\n").split("\n")
    i = 0
    para = []
    stack = []  # open list indents

    def close_para():
        if para:
            out.append("<p>" + "<br>".join(_inline(x) for x in para) + "</p>")
            para.clear()

    def close_lists(level=-1):
        while stack and stack[-1] > level:
            stack.pop()
            out.append("</li></ul>")

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        m_head = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        m_item = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        if not stripped:
            close_para()
            close_lists()
        elif m_head:
            close_para()
            close_lists()
            n = len(m_head.group(1))
            out.append(f"<h{n}>{_inline(m_head.group(2))}</h{n}>")
        elif stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-{3,}", lines[i + 1]):
            close_para()
            close_lists()
            head = _cells(stripped)
            rows = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_cells(lines[i]))
                i += 1
            out.append('<div class="table"><table><thead><tr>' + "".join(f"<th>{_inline(c)}</th>" for c in head)
                       + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in rows)
                       + "</tbody></table></div>")
            continue
        elif m_item:
            close_para()
            indent = len(m_item.group(1).replace("\t", "  "))
            if not stack or indent > stack[-1]:
                stack.append(indent)
                out.append("<ul><li>")
            else:
                close_lists(indent)
                if not stack:
                    stack.append(indent)
                    out.append("<ul><li>")
                else:
                    out.append("</li><li>")
            out.append(_inline(m_item.group(2)))
        elif re.match(r"^-{3,}$", stripped):
            close_para()
            close_lists()
            out.append("<hr>")
        else:
            if stack and line.startswith(" "):
                out.append(" " + _inline(stripped))
            else:
                close_lists()
                para.append(stripped)
        i += 1
    close_para()
    close_lists()
    return "\n".join(out)


# ---------------------------------------------------------------- Runs

class Runner:
    """At most one erleben.py process at a time; its output is kept line by line."""

    def __init__(self, root):
        self.root = root
        self.lock = threading.Lock()
        self.proc = None
        self.state = None

    def busy(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, source, folder_name, fast=True, speech=True, music=True, label=""):
        with self.lock:
            if self.busy():
                return None
            folder = self.root / folder_name
            cmd = [sys.executable, "-u", str(ERLEBEN), source, "--ausgabe", str(folder), "--nur-anker", "--verbose"]
            if fast:
                cmd.append("--ohne-verborgen")
            if not speech:
                cmd.append("--ohne-sprache")
            if not music:
                cmd.append("--ohne-musik")
            env = dict(os.environ, VIDEO_SENSE_NICHT_FRAGEN="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                       VIDEO_SENSE_OUT=str(self.root))
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self.proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdin=subprocess.DEVNULL,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                         encoding="utf-8", errors="replace", bufsize=1, creationflags=flags)
            self.state = {"run": folder_name, "label": label, "started": time.time(), "ended": None,
                          "code": None, "lines": [], "dropped": 0, "cancelled": False,
                          "mode": "fast" if fast else "thorough"}
            threading.Thread(target=self._read, args=(self.proc, self.state), daemon=True).start()
            return self.state

    def _read(self, proc, state):
        for line in proc.stdout:
            line = line.rstrip("\n")
            with self.lock:
                state["lines"].append(line)
                if len(state["lines"]) > MAX_LINES:
                    del state["lines"][0]
                    state["dropped"] += 1
        proc.wait()
        with self.lock:
            state["code"] = proc.returncode
            state["ended"] = time.time()

    def cancel(self):
        with self.lock:
            if not self.busy():
                return False
            self.state["cancelled"] = True
            proc = self.proc
        if os.name == "nt":  # also stop ffmpeg and other children
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        else:
            proc.terminate()
        return True

    def snapshot(self, since=0):
        with self.lock:
            s = self.state
            if s is None:
                return {"active": False}
            start = max(0, since - s["dropped"])
            return {"active": self.busy(), "run": s["run"], "label": s["label"], "mode": s["mode"],
                    "started": s["started"], "ended": s["ended"], "code": s["code"], "cancelled": s["cancelled"],
                    "elapsed": round((s["ended"] or time.time()) - s["started"], 1),
                    "lines": s["lines"][start:], "next": s["dropped"] + len(s["lines"])}


def run_files(folder, since=0.0):
    """Images and report of a run folder; only files written at or after `since` count."""
    def fresh(p):
        try:
            return p.is_file() and p.stat().st_mtime >= since - 1
        except OSError:
            return False

    files = {}
    for name in ("zeitachse.png", "gesamtbild.png", "zeitscheibe.png", "bericht.md"):
        p = folder / name
        if fresh(p):
            files[name] = int(p.stat().st_mtime)
    strips = sorted(p.name for p in (folder / "streifen").glob("*.jpg") if fresh(p)) if (folder / "streifen").is_dir() else []
    return files, strips


def run_title(folder):
    try:
        q = json.loads((folder / "quelle.json").read_text(encoding="utf-8"))
        t = (q.get("beschreibung") or "").strip()
        if t:
            return " ".join(t.split())[:120]
    except (OSError, ValueError, AttributeError):
        pass
    try:
        with open(folder / "bericht.md", encoding="utf-8") as f:
            first = f.readline().strip()
        m = re.match(r"^#\s+(?:Video erlebt:|Video experienced:)?\s*(.*)$", first)
        if m and m.group(1):
            return m.group(1)[:120]
    except OSError:
        pass
    return folder.name


def size_of(folder):
    total = 0
    for p in folder.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            pass
    return total


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    server_version = "video-sense-ui"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if self.server.verbose:
            super().log_message(fmt, *args)

    # -- helpers
    def _allowed_hosts(self):
        port = self.server.server_address[1]
        return {f"127.0.0.1:{port}", f"localhost:{port}", "127.0.0.1", "localhost"}

    def _host_ok(self):
        return (self.headers.get("Host") or "").lower() in self._allowed_hosts()

    def _origin_ok(self):
        origin = self.headers.get("Origin")
        if self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site"):
            return False
        if origin is None:
            return True  # not from a browser page (curl, tests); browsers always send Origin on POST
        port = self.server.server_address[1]
        return origin.lower() in (f"http://127.0.0.1:{port}", f"http://localhost:{port}")

    def _send(self, status, body=b"", ctype="text/plain; charset=utf-8", extra=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, data, status=200):
        self._send(status, json.dumps(data, ensure_ascii=False), "application/json; charset=utf-8")

    def _error(self, status, message):
        self._json({"error": message}, status)

    def _body_json(self, limit=64 * 1024):
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if not 0 <= n <= limit:
            return None
        self._unread -= n
        try:
            data = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _file(self, path, ctype):
        try:
            data = path.read_bytes()
        except OSError:
            return self._error(404, "Not found")
        self._send(200, data, ctype)

    # -- routing
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._host_ok():
            return self._error(421, "Wrong host")
        if self.headers.get("Content-Length", "0") != "0" or self.headers.get("Transfer-Encoding"):
            self.close_connection = True  # the body is never read; do not parse it as the next request
        parts = urlsplit(self.path)
        path = unquote(parts.path)
        # <img>, <script> or links on other sites must not reach the data.
        if (path.startswith(("/api/", "/files/"))
                and self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site")):
            return self._error(403, "Wrong origin")
        query = parse_qs(parts.query)
        root = self.server.root
        if path in ("/", "/index.html"):
            return self._file(STATIC / "index.html", STATIC_TYPES[".html"])
        if path.startswith("/static/"):
            name = path[len("/static/"):]
            target = inside(STATIC, name)
            if target is None or target.suffix not in STATIC_TYPES or not target.is_file():
                return self._error(404, "Not found")
            return self._file(target, STATIC_TYPES[target.suffix])
        if path == "/api/status":
            try:
                since = int(query.get("since", ["0"])[0])
            except ValueError:
                since = 0
            snap = self.server.runner.snapshot(since)
            if snap.get("run"):
                files, strips = run_files(root / snap["run"], snap["started"])
                snap.update(files=files, strips=strips)
            return self._json(snap)
        if path == "/api/runs":
            return self._json({"root": str(root), "runs": self._runs()})
        m = re.match(r"^/api/runs/([^/]+)$", path)
        if m:
            folder = inside(root, m.group(1))
            if folder is None or folder.parent != root or not is_run(folder):
                return self._error(404, "Unknown run")
            files, strips = run_files(folder)
            report = folder / "bericht.md"
            html_report = ""
            if report.is_file():
                html_report = markdown_to_html(report.read_text(encoding="utf-8", errors="replace"))
            return self._json({"run": folder.name, "title": run_title(folder), "files": files, "strips": strips,
                               "report_path": str(report) if report.is_file() else None, "html": html_report})
        if path.startswith("/files/"):
            rel = path[len("/files/"):]
            if not rel or "\x00" in rel:
                return self._error(404, "Not found")
            target = inside(root, rel)
            if target is None or target.suffix.lower() not in SERVED_EXT or not target.is_file():
                return self._error(404, "Not found")
            if target.relative_to(root).parts[0] == INBOX:
                return self._error(404, "Not found")
            return self._file(target, SERVED_EXT[target.suffix.lower()])
        return self._error(404, "Not found")

    def do_POST(self):
        # Never reuse the connection: a body that was not read must not be parsed as the next request.
        self.close_connection = True
        try:
            self._unread = max(0, int(self.headers.get("Content-Length") or 0))
        except ValueError:
            self._unread = 0
        try:
            self._post()
        finally:
            self._discard_body()

    def _discard_body(self):
        """Read and drop what is left, so that closing does not reset the connection before the answer arrives."""
        left = min(self._unread, MAX_UPLOAD)
        try:
            self.connection.settimeout(2)
            while left > 0:
                chunk = self.rfile.read1(min(left, 1 << 16))
                if not chunk:
                    break
                left -= len(chunk)
        except OSError:
            pass

    def _post(self):
        if not self._host_ok():
            return self._error(421, "Wrong host")
        if not self._origin_ok():
            return self._error(403, "Wrong origin")
        parts = urlsplit(self.path)
        if parts.path == "/api/upload":
            return self._upload(parse_qs(parts.query))
        if parts.path in ("/api/run", "/api/cancel", "/api/delete"):
            # A page on another site cannot send this type without a preflight, which is never answered.
            if self.headers.get_content_type() != "application/json":
                return self._error(415, "Content-Type must be application/json")
        if parts.path == "/api/run":
            return self._start()
        if parts.path == "/api/cancel":
            return self._json({"cancelled": self.server.runner.cancel()})
        if parts.path == "/api/delete":
            return self._delete()
        return self._error(404, "Not found")

    # -- actions
    def _runs(self):
        root = self.server.root
        if not root.is_dir():
            return []
        active = self.server.runner.snapshot()
        busy = active.get("active") and active.get("run")
        out = []
        for p in root.iterdir():
            if not is_run(p):
                continue
            try:
                mtime = max(f.stat().st_mtime for f in p.iterdir()) if any(p.iterdir()) else p.stat().st_mtime
            except (OSError, ValueError):
                mtime = 0
            out.append({"run": p.name, "title": run_title(p), "modified": int(mtime),
                        "size": size_of(p), "report": (p / "bericht.md").is_file(), "running": p.name == busy})
        out.sort(key=lambda r: -r["modified"])
        return out

    def _upload(self, query):
        name = (query.get("name") or [""])[0]
        ext = Path(name).suffix.lower()
        if ext not in VIDEO_EXT:
            return self._error(400, "Please choose a video file (mp4, mov, webm, mkv ...)")
        try:
            n = int(self.headers.get("Content-Length") or "")
        except ValueError:
            return self._error(411, "Length required")
        if n <= 0 or n > MAX_UPLOAD:
            return self._error(413, "File is empty or larger than 4 GB")
        inbox = self.server.root / INBOX
        inbox.mkdir(parents=True, exist_ok=True)
        stem = f"{short_name(Path(name).stem)[:40]}-{time.strftime('%Y%m%d-%H%M%S')}"
        target = inbox / (stem + ext)
        k = 2
        while target.exists():
            target = inbox / f"{stem}-{k}{ext}"
            k += 1
        left = n
        self._unread = 0  # read here; an interrupted upload has nothing left worth draining
        try:
            with open(target, "wb") as f:
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        raise ConnectionError("upload interrupted")
                    f.write(chunk)
                    left -= len(chunk)
        except (OSError, ConnectionError):
            try:
                target.unlink()
            except OSError:
                pass
            self.close_connection = True
            return self._error(400, "Upload interrupted")
        return self._json({"upload": target.name, "size": n})

    def _start(self):
        data = self._body_json()
        if data is None:
            return self._error(400, "Bad request")
        root = self.server.root
        url = data.get("url")
        upload = data.get("upload")
        if url:
            url = str(url).strip()
            if not valid_url(url):
                return self._error(400, "Only http:// or https:// links are accepted")
            source = url
            folder = "url-" + hashlib.sha1(url.encode()).hexdigest()[:10]
            label = url
        elif upload:
            path = inside(root / INBOX, str(upload))
            if path is None or path.parent != root / INBOX or not path.is_file():
                return self._error(400, "Unknown upload")
            source = str(path)
            folder = path.stem
            label = str(upload)
        else:
            return self._error(400, "Give a link or a video file")
        root.mkdir(parents=True, exist_ok=True)
        state = self.server.runner.start(source, folder, fast=data.get("mode", "fast") != "thorough",
                                         speech=bool(data.get("speech", True)), music=bool(data.get("music", True)),
                                         label=label)
        if state is None:
            return self._error(409, "Another analysis is still running")
        return self._json({"run": folder, "started": state["started"]})

    def _delete(self):
        data = self._body_json()
        root = self.server.root
        name = str((data or {}).get("run") or "")
        folder = inside(root, name)
        if folder is None or folder.parent != root or not is_run(folder):
            return self._error(404, "Unknown run")
        snap = self.server.runner.snapshot()
        if snap.get("active") and snap.get("run") == folder.name:
            return self._error(409, "This run is still in progress")
        env = dict(os.environ, VIDEO_SENSE_OUT=str(root), PYTHONIOENCODING="utf-8")
        r = subprocess.run([sys.executable, str(AUFRAEUMEN), str(folder)], cwd=str(REPO), env=env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for f in (root / INBOX).glob(folder.name + ".*") if (root / INBOX).is_dir() else []:
            if f.is_file() and f.stem == folder.name and f.suffix.lower() in VIDEO_EXT:
                f.unlink()
        return self._json({"ok": r.returncode == 0, "output": (r.stdout + r.stderr).strip(),
                           "gone": not folder.exists()})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows SO_REUSEADDR lets a second server bind a port that is already in use.
    allow_reuse_address = os.name != "nt"

    def __init__(self, port=8765, root=None, verbose=False):
        super().__init__(("127.0.0.1", port), Handler)
        self.root = Path(root).resolve() if root else output_root()
        self.runner = Runner(self.root)
        self.verbose = verbose


def main(argv=None):
    p = argparse.ArgumentParser(description="Local web interface for video-sense")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")
    p.add_argument("--verbose", action="store_true", help="log every request")
    a = p.parse_args(argv)
    try:
        srv = Server(a.port, verbose=a.verbose)
    except OSError as e:
        sys.exit(f"Port {a.port} is not free ({e}). Try --port 8766.")
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    print(f"video-sense web interface: {url}  (output: {srv.root})  Ctrl+C stops it.", flush=True)
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.runner.cancel()
        srv.server_close()


if __name__ == "__main__":
    main()
