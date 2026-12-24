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

    items = [f"{key.upper()}  {value}" for key, value in telemetry.items()]
    max_text_w = max(32, w - 2 * pad)
    meta_lines = _wrap_hud_items(draw, items, meta_font, max_text_w)
    line_h = max(14, short // 36)
    bottom_h = pad * 2 + line_h * max(1, len(meta_lines))
    if formula:
        bottom_h += max(16, short // 40)
    draw.rectangle((0, h - bottom_h, w, h), fill=theme.hud_bg)
    y = h - bottom_h + pad // 2
    if formula:
        draw.text((pad, y), formula, font=formula_font, fill=theme.hud_muted)
        y += max(16, short // 40)
    for line in meta_lines:
        draw.text((pad, y), line, font=meta_font, fill=theme.hud_fg)
        y += line_h

    composed = Image.alpha_composite(image, overlay).convert("RGB")
    return np.asarray(composed, dtype=np.uint8)


def _wrap_hud_items(
    draw: ImageDraw.ImageDraw,
    items: list[str],
    font,
    max_width: int,
) -> list[str]:
    if not items:
        return [""]
    lines: list[str] = []
    current = ""
    for item in items:
        candidate = item if not current else f"{current}   {item}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = item
    if current:
        lines.append(current)
    return lines


def draw_hook_title(
    frame: np.ndarray,
    theme: Theme,
    title: str,
    time: float,
    hold: float = 1.8,
) -> np.ndarray:
    if not title:
        return frame
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("hook title expects an HxWx3 uint8 frame")
    # Ease in quickly, hold, then fade so the Shorts open stays readable.
    if time < 0.0 or time > hold:
        alpha = 0.0
    elif time < 0.25:
        alpha = time / 0.25
    elif time > hold - 0.45:
        alpha = max(0.0, (hold - time) / 0.45)
    else:
        alpha = 1.0
    if alpha <= 0.0:
        return frame
    image = Image.fromarray(frame, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = image.size
    short = min(w, h)
    font = load_font("sans", max(28, short // 12))
    bbox = draw.textbbox((0, 0), title, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    # Keep long titles inside the frame.
    while tw > w * 0.86 and font.size > 18:
        font = load_font("sans", font.size - 2)
        bbox = draw.textbbox((0, 0), title, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (w - tw) * 0.5
    y = h * (0.18 if h > w else 0.42)
    pad_x, pad_y = max(18, short // 28), max(12, short // 40)
    plate = (
        int(x - pad_x),
        int(y - pad_y),
        int(x + tw + pad_x),
        int(y + th + pad_y),
    )
    fill = (*theme.hud_bg[:3], int(theme.hud_bg[3] * alpha))
    draw.rounded_rectangle(plate, radius=max(10, short // 50), fill=fill)
    text_fill = (*theme.hud_fg, int(255 * alpha))
    accent = (*theme.hud_accent, int(255 * alpha))
    draw.text((x, y), title, font=font, fill=text_fill)
    bar_y = int(y + th + pad_y * 0.45)
    draw.rectangle((x, bar_y, x + tw * alpha, bar_y + 3), fill=accent)
    composed = Image.alpha_composite(image, overlay).convert("RGB")
    return np.asarray(composed, dtype=np.uint8)
