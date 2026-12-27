"""High-resolution showcase sheet of all simulations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sonify._output import check_outputs, staged_output
from sonify.fonts import load_font
from sonify.pipeline import render_still
from sonify.themes import get_theme

PANELS = [
    ("fourier", "treble", None, "obsidian", "Fourier  ·  treble"),
    ("pendulum", "double", None, "solar", "Pendulum  ·  double"),
    ("orbital", "figure8", None, "solar", "Orbital  ·  figure-8"),
    ("waves", "doubleslit", None, "blueprint", "Waves  ·  double-slit"),
    ("boids", "flock", None, "emerald", "Boids  ·  flock"),
    ("sorting", "quicksort", "quicksort", "obsidian", "Sorting  ·  quicksort"),
]


def render_gallery(out_path: str | Path, width: int = 3200, height: int = 1800) -> Path:
    theme = get_theme("obsidian")
    sheet = Image.new("RGB", (width, height), (8, 9, 14))
    draw = ImageDraw.Draw(sheet)
    title_font = load_font("sans", 54)
    sub_font = load_font("sans-reg", 24)
    label_font = load_font("mono", 22)
    draw.text((64, 40), "SONIFY", font=title_font, fill=theme.hud_accent)
    draw.text(
        (64, 108),
        "Physics & mathematics  ·  procedural sonification",
        font=sub_font,
        fill=theme.hud_muted,
    )

    top = 170
    gap = 28
    margin = 48
    usable_w = width - 2 * margin
    usable_h = height - top - margin
    # Two rows of three panels.
    row_h = (usable_h - gap) // 2
    col_w = (usable_w - 2 * gap) // 3

    frames: list[tuple[np.ndarray, str, tuple[int, int, int, int]]] = []
    for i, (sim, preset, algo, panel_theme, label) in enumerate(PANELS):
        col = i % 3
        row = i // 3
        x = margin + col * (col_w + gap)
        y = top + row * (row_h + gap)
        pw, ph = col_w, row_h
        frame = render_still(
            sim,
            theme=panel_theme,
            hud=True,
            preset=preset,
            algo=algo,
            width=pw,
            height=ph,
        )
        frames.append((frame, label, (x, y, pw, ph)))

    for frame, label, (x, y, pw, ph) in frames:
        tile = Image.fromarray(frame, mode="RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x, y))
        draw.rectangle((x, y, x + pw - 1, y + ph - 1), outline=(40, 48, 62))
        bbox = draw.textbbox((0, 0), label, font=label_font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        lx = x + pw - tw - 28
        ly = y + 16
        draw.rectangle((lx - 10, ly - 6, lx + tw + 10, ly + th + 8), fill=(6, 8, 12))
        draw.text((lx, ly), label, font=label_font, fill=(220, 228, 238))

    target = Path(out_path)
    with staged_output(target) as staged:
        sheet.save(staged, format="PNG")
    return target


def render_v2_proof_sheet(out_path: str | Path, logo_path: str | Path) -> Path:
    """Showcase v2 Fourier image contours, music telemetry, Shorts hook, and physics knobs."""
    target = Path(out_path)
    inputs = (Path(logo_path),)
    check_outputs((target,), inputs)
    theme = get_theme("obsidian")
    width, height = 3200, 1800
    sheet = Image.new("RGB", (width, height), (8, 9, 14))
    draw = ImageDraw.Draw(sheet)
    title_font = load_font("sans", 52)
    sub_font = load_font("sans-reg", 24)
    label_font = load_font("mono", 20)
    draw.text((56, 36), "SONIFY  v2.1  STUDIO", font=title_font, fill=theme.hud_accent)
    draw.text(
        (56, 102),
        "Studio UI  ·  pendulum  ·  MIDI  ·  PNG Fourier contours  ·  Shorts hooks",
        font=sub_font,
        fill=theme.hud_muted,
    )

    panels = [
        (
            render_still(
                "fourier",
                theme="obsidian",
                hud=True,
                width=980,
                height=720,
                params={"image": str(logo_path), "harmonics": 96},
                scale="dorian",
                root="D3",
                synth="bell",
            ),
            "PNG contour  ·  D dorian  ·  bell",
            (56, 160, 980, 720),
        ),
        (
            render_still(
                "fourier",
                aspect="9:16",
                theme="solar",
                hud=True,
                width=405,
                height=720,
                preset="treble",
                hook_title="WHAT IF MATH COULD SING?",
                hook_time=0.45,
                scale="lydian",
                root="C3",
                synth="pad",
            ),
            "9:16 hook title",
            (1064, 160, 405, 720),
        ),
        (
            render_still(
                "orbital",
                theme="solar",
                hud=True,
                width=780,
                height=720,
                preset="solar",
                params={"gravity": 1.15, "trail_length": 180, "bodies": 7},
                scale="minor",
                root="A3",
                synth="pad",
            ),
            "orbital  ·  G=1.15  ·  7 bodies",
            (1497, 160, 780, 720),
        ),
        (
            render_still(
                "waves",
                theme="blueprint",
                hud=True,
                width=1040,
                height=760,
                preset="ripple",
                params={"wave_speed": 0.38, "damping": 0.996, "sources": 5},
            ),
            "waves  ·  5 sources  ·  c=0.38",
            (56, 920, 1040, 760),
        ),
        (
            render_still(
                "boids",
                theme="emerald",
                hud=True,
                width=980,
                height=760,
                params={
                    "count": 90,
                    "separation": 1800.0,
                    "alignment": 4.2,
                    "cohesion": 2.6,
                },
            ),
            "boids  ·  n=90  ·  tuned weights",
            (1124, 920, 980, 760),
        ),
        (
            render_still(
                "sorting",
                theme="obsidian",
                hud=True,
                width=980,
                height=760,
                algo="heapsort",
                params={"n_items": 48},
                scale="major",
                root="C3",
                synth="marimba",
            ),
            "heapsort  ·  n=48  ·  C major marimba",
            (2132, 920, 980, 760),
        ),
    ]

    for frame, label, (x, y, pw, ph) in panels:
        tile = Image.fromarray(frame, mode="RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x, y))
        draw.rectangle((x, y, x + pw - 1, y + ph - 1), outline=(40, 48, 62))
        bbox = draw.textbbox((0, 0), label, font=label_font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        lx = x + 16
        ly = y + ph - th - 18
        draw.rectangle((lx - 8, ly - 6, lx + tw + 10, ly + th + 8), fill=(6, 8, 12))
        draw.text((lx, ly), label, font=label_font, fill=(220, 228, 238))

    with staged_output(target, inputs=inputs) as staged:
        sheet.save(staged, format="PNG")
    return target
