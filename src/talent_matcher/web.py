"""Minimal web app (standard library only).

  GET  /                 the single-page UI
  POST /api/match        {"job": "<posting text>", "top_k": 10}
  GET  /api/evaluation   offline metrics and fairness audit
  GET  /api/health       liveness check
"""
from __future__ import annotations

import json
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path

from .api import evaluation_payload, match_payload
from .embedder import get_embedder
from .retrieval import Candidate, HybridIndex

MAX_BODY = 64 * 1024


def load_candidates(path: Path) -> list[Candidate]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [Candidate.from_text(r["id"], r["name"], r["text"], r.get("group")) for r in rows]


def _index_html() -> bytes:
    return resources.files("talent_matcher").joinpath("static/index.html").read_bytes()


class Handler(BaseHTTPRequestHandler):
    index: HybridIndex  # set by make_server

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

    def do_GET(self):  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, _index_html(), "text/html; charset=utf-8")
        elif self.path == "/api/health":
            self._json(200, {"status": "ok", "candidates": len(self.index.candidates)})
        elif self.path == "/api/evaluation":
            self._json(200, evaluation_payload())
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path != "/api/match":
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0 or length > MAX_BODY:
            self._json(400, {"error": "body missing or too large"})
            return
        try:
            body = json.loads(self.rfile.read(length))
            top_k = max(1, min(int(body.get("top_k", 10)), 50))
            payload = match_payload(self.index, str(body.get("job", "")), top_k=top_k)
        except (ValueError, TypeError) as exc:
            self._json(400, {"error": str(exc)})
            return
        self._json(200, payload)

    def log_message(self, fmt, *args):  # keep the console quiet
        pass


def make_server(candidates_path: Path, host: str = "127.0.0.1", port: int = 8000,
                embedder_spec: str = "lsa", seed: int = 0) -> ThreadingHTTPServer:
    candidates = load_candidates(candidates_path)
    index = HybridIndex(candidates, get_embedder(embedder_spec, seed))
    handler = type("BoundHandler", (Handler,), {"index": index})
    return ThreadingHTTPServer((host, port), handler)
