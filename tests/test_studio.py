from __future__ import annotations

import json
from io import BytesIO
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from sonify.cli import build_parser
from sonify.studio import start_studio_background


def test_studio_cli_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(["studio", "--host", "127.0.0.1", "--port", "8768", "--no-open"])
    assert args.command == "studio"
    assert args.host == "127.0.0.1"
    assert args.port == 8768
    assert args.no_open is True


def test_studio_serves_html_and_preview_png() -> None:
    server, thread = start_studio_background(host="127.0.0.1", port=0)
    host, port = server.server_address[:2]
    base = f"http://{host}:{port}"
    try:
        with urlopen(f"{base}/", timeout=10) as response:
            html = response.read().decode("utf-8")
            assert response.status == 200
            assert "text/html" in response.headers.get("Content-Type", "")
            assert "SONIFY STUDIO" in html
            assert "Copy CLI Command" in html
            assert "/api/preview" in html

        payload = json.dumps(
            {
                "mode": "fourier",
                "scale": "pentatonic",
                "root": "A3",
                "synth": "sine",
                "aspect": "16:9",
                "harmonics": 24,
                "bodies": 3,
                "algo": "quicksort",
                "hook_title": "STUDIO",
            }
        ).encode("utf-8")
        request = Request(
            f"{base}/api/preview",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=30) as response:
            png = response.read()
            assert response.status == 200
            assert response.headers.get("Content-Type") == "image/png"
        image = Image.open(BytesIO(png))
        image.load()
        assert image.format == "PNG"
        assert image.size[0] > 16 and image.size[1] > 16
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_studio_rejects_unknown_mode() -> None:
    server, thread = start_studio_background(host="127.0.0.1", port=0)
    host, port = server.server_address[:2]
    try:
        request = Request(
            f"http://{host}:{port}/api/preview",
            data=b'{"mode":"plasma"}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urlopen(request, timeout=10)
            raise AssertionError("unknown mode should fail")
        except HTTPError as exc:
            assert exc.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
