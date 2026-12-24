"""Local dark-mode studio served by the Python standard library."""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from PIL import Image

from sonify.pipeline import render_still
from sonify.sims import resolve_sim_name

STUDIO_MODES = ("fourier", "pendulum", "nbody", "wave", "boids", "sort")


def studio_html() -> str:
    path = Path(__file__).with_name("studio_app.html")
    return path.read_text(encoding="utf-8")


def preview_png(payload: dict[str, Any]) -> bytes:
    mode = str(payload.get("mode", "fourier"))
    if mode not in STUDIO_MODES:
        raise ValueError(f"unknown studio mode {mode!r}")
    sim_name = resolve_sim_name(mode)
    aspect = str(payload.get("aspect", "16:9"))
    if aspect not in {"16:9", "9:16"}:
        raise ValueError("aspect must be 16:9 or 9:16")
    if aspect == "16:9":
        width, height = 960, 540
    else:
        width, height = 540, 960
    params: dict[str, Any] = {}
    preset = None
    algo = None
    if sim_name == "fourier":
        params["harmonics"] = int(payload.get("harmonics", 72))
        preset = "star"
    elif sim_name == "orbital":
        params["bodies"] = int(payload.get("bodies", 3))
        preset = "figure8" if int(payload.get("bodies", 3)) == 3 else "solar"
    elif sim_name == "sorting":
        algo = str(payload.get("algo", "quicksort"))
    elif sim_name == "waves":
        preset = "ripple"
    elif sim_name == "pendulum":
        preset = "double"
    hook = str(payload.get("hook_title") or "").strip() or None
    frame = render_still(
        sim_name,
        aspect=aspect,
        theme="obsidian",
        hud=True,
        preset=preset,
        algo=algo,
        width=width,
        height=height,
        params=params or None,
        hook_title=hook,
        scale=str(payload.get("scale", "pentatonic")),
        root=str(payload.get("root", "A3")),
        synth=str(payload.get("synth", "sine")),
    )
    buf = BytesIO()
    Image.fromarray(frame, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


class StudioHandler(BaseHTTPRequestHandler):
    server_version = "sonify-studio/2.1"

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            body = studio_html().encode("utf-8")
            self._send(200, body, "text/html; charset=utf-8")
            return
        if path == "/api/health":
            self._send(200, b'{"ok":true}', "application/json")
            return
        if path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return
        self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/api/preview":
            self._send(404, b"not found", "text/plain; charset=utf-8")
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(payload, dict):
                raise ValueError("preview payload must be a JSON object")
            png = preview_png(payload)
        except (ValueError, json.JSONDecodeError, OSError) as exc:
            self._send(400, str(exc).encode("utf-8"), "text/plain; charset=utf-8")
            return
        self._send(200, png, "image/png")

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def make_server(host: str = "127.0.0.1", port: int = 8768) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def run_studio(
    host: str = "127.0.0.1",
    port: int = 8768,
    open_browser: bool = True,
) -> None:
    server = make_server(host, port)
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/"
    print(f"sonify studio  {url}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()


def start_studio_background(
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    server = make_server(host, port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread
