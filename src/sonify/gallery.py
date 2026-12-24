"""High-resolution showcase sheet of all five simulations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sonify.fonts import load_font
from sonify.pipeline import render_still
from sonify.themes import get_theme

PANELS = [
    ("fourier", "treble", None, "obsidian", "Fourier  ·  treble"),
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
    # Top row: 3 panels. Bottom row: 2 wider panels.
    row_h = (usable_h - gap) // 2
    top_w = (usable_w - 2 * gap) // 3
    bot_w = (usable_w - gap) // 2

    frames: list[tuple[np.ndarray, str, tuple[int, int, int, int]]] = []
    for i, (sim, preset, algo, panel_theme, label) in enumerate(PANELS):
        if i < 3:
            x = margin + i * (top_w + gap)
            y = top
            pw, ph = top_w, row_h
        else:
            x = margin + (i - 3) * (bot_w + gap)
            y = top + row_h + gap
            pw, ph = bot_w, row_h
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
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target, format="PNG")
    return target
