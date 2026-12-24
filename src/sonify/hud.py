"""Minimalist documentary HUD."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from sonify.fonts import load_font
from sonify.themes import Theme


def draw_hud(
    frame: np.ndarray,
    theme: Theme,
    title: str,
    telemetry: dict[str, str],
    formula: str | None = None,
    brand: str = "SONIFY",
) -> np.ndarray:
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("HUD expects an HxWx3 uint8 frame")
    image = Image.fromarray(frame, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = image.size
    short = min(w, h)
    pad = max(16, short // 36)
    title_font = load_font("sans", max(16, short // 28))
    brand_font = load_font("mono", max(11, short // 52))
    meta_font = load_font("mono", max(11, short // 54))
    formula_font = load_font("sans-reg", max(12, short // 48))

    top_h = pad * 2 + max(22, short // 22)
    draw.rectangle((0, 0, w, top_h), fill=theme.hud_bg)
    draw.text((pad, pad // 2 + 2), brand, font=brand_font, fill=theme.hud_accent)
    draw.text((pad, pad // 2 + max(14, short // 48)), title, font=title_font, fill=theme.hud_fg)

    items = list(telemetry.items())
    line = "   ".join(f"{key.upper()}  {value}" for key, value in items)
    bottom_h = pad * 2 + max(18, short // 32)
    if formula:
        bottom_h += max(16, short // 40)
    draw.rectangle((0, h - bottom_h, w, h), fill=theme.hud_bg)
    y = h - bottom_h + pad // 2
    if formula:
        draw.text((pad, y), formula, font=formula_font, fill=theme.hud_muted)
        y += max(16, short // 40)
    draw.text((pad, y), line, font=meta_font, fill=theme.hud_fg)

    composed = Image.alpha_composite(image, overlay).convert("RGB")
    return np.asarray(composed, dtype=np.uint8)
