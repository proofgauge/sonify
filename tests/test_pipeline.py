from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from sonify.cli import main
from sonify.gallery import render_gallery
from sonify.pipeline import render_still, render_video, resolve_size
from sonify.svgpath import parse_path_d, parse_points


def test_aspect_ratio_sizes() -> None:
    assert resolve_size("16:9") == (1920, 1080)
    assert resolve_size("9:16") == (1080, 1920)
    w, h = resolve_size("16:9")
    assert abs((w / h) - (16 / 9)) < 1e-6
    w, h = resolve_size("9:16")
    assert abs((w / h) - (9 / 16)) < 1e-6


def test_stills_honor_aspect_and_hud() -> None:
    wide = render_still("waves", aspect="16:9", theme="blueprint", hud=True, width=320, height=180)
    tall = render_still("boids", aspect="9:16", theme="solar", hud=True, width=180, height=320)
    assert wide.shape == (180, 320, 3)
    assert tall.shape == (320, 180, 3)
    assert wide.dtype == np.uint8
    assert tall.max() > 0


def test_mp4_mux_contains_audio_and_video(tmp_path: Path) -> None:
    out = tmp_path / "clip.mp4"
    render_video(
        "fourier",
        out,
        aspect="16:9",
        fps=12,
        duration=0.5,
        theme="obsidian",
        hud=True,
        preset="star",
        width=320,
        height=180,
        progress=False,
    )
    assert out.is_file() and out.stat().st_size > 1000
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,sample_rate,channels",
            "-of",
            "json",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = probe.stdout
    assert "h264" in payload
    assert "aac" in payload
    assert "audio" in payload
    assert "video" in payload


def test_portrait_mp4(tmp_path: Path) -> None:
    out = tmp_path / "short.mp4"
    render_video(
        "sorting",
        out,
        aspect="9:16",
        fps=10,
        duration=0.4,
        theme="emerald",
        hud=True,
        algo="heapsort",
        width=180,
        height=320,
        progress=False,
    )
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    width, height = [int(x) for x in probe.stdout.strip().split(",")]
    assert (width, height) == (180, 320)


def test_gallery_sheet(tmp_path: Path) -> None:
    out = tmp_path / "sheet.png"
    render_gallery(out, width=960, height=540)
    image = Image.open(out)
    assert image.size == (960, 540)
    arr = np.asarray(image)
    assert arr.max() > 20


def test_cli_gallery(tmp_path: Path) -> None:
    out = tmp_path / "cli-sheet.png"
    code = main(["gallery", "--out", str(out), "--width", "800", "--height", "450"])
    assert code == 0
    assert out.is_file()


def test_svg_and_point_paths(tmp_path: Path) -> None:
    svg = tmp_path / "curve.svg"
    svg.write_text(
        '<svg><path d="M 0 0 C 10 20 30 20 40 0 Q 50 -10 60 0 L 60 30 Z"/></svg>',
        encoding="utf-8",
    )
    from sonify.svgpath import load_path

    pts = load_path(svg)
    assert len(pts) >= 8
    points = tmp_path / "curve.txt"
    points.write_text("\n".join(f"{i} {i * 0.5}" for i in range(12)), encoding="utf-8")
    parsed = parse_points(points.read_text(encoding="utf-8"))
    assert parsed.shape[1] == 2
    dpts = parse_path_d("M0 0 L10 0 L10 10 L0 10 Z")
    assert len(dpts) >= 4


def test_custom_fourier_path(tmp_path: Path) -> None:
    path = tmp_path / "pts.txt"
    heart = []
    for i in range(64):
        t = 2 * np.pi * i / 64
        x = 16 * np.sin(t) ** 3
        y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
        heart.append(f"{x} {y}")
    path.write_text("\n".join(heart), encoding="utf-8")
    frame = render_still("fourier", path=str(path), width=240, height=136, hud=False)
    assert frame.shape == (136, 240, 3)
