"""Local helper behind the Maze Sketchpad page (standard library only).

    python -m examples.recursive.sketchpad [--port 8765] [--no-browser]

Serves the page on 127.0.0.1 and lets its "Save as example" button write `sketches/<name>.json` and
`generated/<name>.py`. Safety: it listens on the loopback interface only, answers only requests whose Host header is
that address, requires a random per-run token (embedded in the page it serves) on every API call, writes only into the
two folders, and only under names that match a strict slug (no paths).
"""
from __future__ import annotations

import argparse
import hmac
import json
import secrets
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

from .generate import GENERATED_DIR, SKETCHES_DIR, write_example
from .validate import EXAMPLES_DIR, SLUG, validate

PAGE = Path(__file__).with_name("index.html")
MAX_BODY = 1_000_000


class SketchpadServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, handler, token: str, sketches_dir: Path, generated_dir: Path, examples_dir: Path,
                 templates_dir: Path):
        super().__init__(addr, handler)
        self.token, self.sketches_dir, self.generated_dir, self.examples_dir = token, sketches_dir, generated_dir, examples_dir
        self.templates_dir = templates_dir

    @property
    def port(self) -> int:
        return self.server_address[1]


class Handler(BaseHTTPRequestHandler):
    server: SketchpadServer
    server_version = "MazeSketchpad"

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    # ---------------------------------------------------------------- helpers
    def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj) -> None:
        self._send(status, json.dumps(obj).encode("utf-8"))

    def _host_ok(self) -> bool:
        host = self.headers.get("Host", "")
        return host in (f"127.0.0.1:{self.server.port}", f"localhost:{self.server.port}")

    def _api_ok(self) -> bool:
        token = self.headers.get("X-Sketchpad-Token", "")
        if not hmac.compare_digest(token.encode(), self.server.token.encode()):
            self._json(HTTPStatus.FORBIDDEN, dict(error="missing or wrong token"))
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{self.headers.get('Host')}":
            self._json(HTTPStatus.FORBIDDEN, dict(error="foreign origin"))
            return False
        return True

    def _body(self) -> Optional[dict]:
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = -1
        if not 0 < n <= MAX_BODY:
            self._json(HTTPStatus.BAD_REQUEST, dict(error="bad request body size"))
            return None
        try:
            obj = json.loads(self.rfile.read(n).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._json(HTTPStatus.BAD_REQUEST, dict(error="body is not valid JSON"))
            return None
        if not isinstance(obj, dict):
            self._json(HTTPStatus.BAD_REQUEST, dict(error="body must be a JSON object"))
            return None
        return obj

    def _listing(self, folder: Path):
        out = []
        for p in sorted(folder.glob("*.json")) if folder.is_dir() else []:
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                out.append(dict(name=p.stem, scenario=d.get("scenario", p.stem)))
            except (ValueError, OSError):
                continue
        return out

    # ---------------------------------------------------------------- routes
    def do_GET(self):  # noqa: N802
        if not self._host_ok():
            return self._json(HTTPStatus.FORBIDDEN, dict(error="bad host"))
        url = urlparse(self.path)
        if url.path == "/":
            html = PAGE.read_text(encoding="utf-8").replace("__TOKEN__", self.server.token)
            return self._send(HTTPStatus.OK, html.encode("utf-8"), "text/html; charset=utf-8")
        if not url.path.startswith("/api/") or not self._api_ok():
            if not url.path.startswith("/api/"):
                self._json(HTTPStatus.NOT_FOUND, dict(error="not found"))
            return
        if url.path == "/api/ping":
            return self._json(HTTPStatus.OK, dict(ok=True))
        if url.path == "/api/list":
            return self._json(HTTPStatus.OK, dict(sketches=self._listing(self.server.sketches_dir),
                                                  templates=self._listing(self.server.templates_dir)))
        if url.path == "/api/sketch":
            q = parse_qs(url.query)
            name, kind = (q.get("name") or [""])[0], (q.get("kind") or ["sketches"])[0]
            if not SLUG.match(name) or kind not in ("sketches", "templates"):
                return self._json(HTTPStatus.BAD_REQUEST, dict(error="bad name"))
            folder = self.server.sketches_dir if kind == "sketches" else self.server.templates_dir
            path = folder / f"{name}.json"
            if not path.is_file():
                return self._json(HTTPStatus.NOT_FOUND, dict(error="no such sketch"))
            return self._send(HTTPStatus.OK, path.read_bytes())
        self._json(HTTPStatus.NOT_FOUND, dict(error="not found"))

    def do_POST(self):  # noqa: N802
        if not self._host_ok():
            return self._json(HTTPStatus.FORBIDDEN, dict(error="bad host"))
        url = urlparse(self.path)
        if url.path not in ("/api/validate", "/api/save"):
            return self._json(HTTPStatus.NOT_FOUND, dict(error="not found"))
        if not self._api_ok():
            return
        body = self._body()
        if body is None:
            return
        sketch = body.get("sketch")
        report = validate(sketch, self.server.examples_dir)
        if url.path == "/api/validate":
            return self._json(HTTPStatus.OK, report.as_dict())
        if not report.ok:
            return self._json(HTTPStatus.BAD_REQUEST, report.as_dict())
        jpath = self.server.sketches_dir / f"{sketch['name']}.json"
        if jpath.exists() and not body.get("overwrite"):
            return self._json(HTTPStatus.CONFLICT, dict(exists=True, name=sketch["name"]))
        jp, pp = write_example(sketch, self.server.sketches_dir, self.server.generated_dir, self.server.examples_dir)
        rel = lambda p: str(p.relative_to(self.server.examples_dir.parent.parent)) if self.server.examples_dir.parent.parent in p.parents else str(p)  # noqa: E731
        self._json(HTTPStatus.OK, dict(
            ok=True, json=rel(jp), module=rel(pp), report=report.as_dict(),
            run=f"sbatch cluster/run_recursive.sh {sketch['name']}",
            local=f"python -m examples.recursive.run_recursive --example {sketch['name']} --reach",
        ))


def make_server(port: int = 8765, sketches_dir: Optional[Path] = None, generated_dir: Optional[Path] = None,
                examples_dir: Optional[Path] = None, token: Optional[str] = None,
                templates_dir: Optional[Path] = None) -> SketchpadServer:
    return SketchpadServer(("127.0.0.1", port), Handler, token or secrets.token_urlsafe(24),
                           Path(sketches_dir or SKETCHES_DIR), Path(generated_dir or GENERATED_DIR),
                           Path(examples_dir or EXAMPLES_DIR), Path(templates_dir or SKETCHES_DIR / "templates"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Local server for the Maze Sketchpad")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    server = make_server(args.port)
    url = f"http://127.0.0.1:{server.port}/"
    print(f"Maze Sketchpad at {url}   (Ctrl+C to stop)\nsaves to {server.sketches_dir} and {server.generated_dir}")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0
