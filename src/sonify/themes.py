"""Color themes for simulation frames and HUD chrome."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Theme:
    name: str
    bg_inner: tuple[float, float, float]
    bg_outer: tuple[float, float, float]
    grid: tuple[float, float, float]
    ink: tuple[float, float, float]
    accent: tuple[float, float, float]
    accent2: tuple[float, float, float]
    trail: tuple[float, float, float]
    hud_bg: tuple[int, int, int, int]
    hud_fg: tuple[int, int, int]
    hud_muted: tuple[int, int, int]
    hud_accent: tuple[int, int, int]
    star: tuple[float, float, float]


THEMES: dict[str, Theme] = {
    "obsidian": Theme(
        name="obsidian",
        bg_inner=(0.035, 0.038, 0.055),
        bg_outer=(0.008, 0.009, 0.014),
        grid=(0.10, 0.12, 0.16),
        ink=(0.86, 0.90, 0.96),
        accent=(0.45, 0.82, 1.00),
        accent2=(0.98, 0.72, 0.38),
        trail=(0.55, 0.88, 1.00),
        hud_bg=(6, 8, 14, 168),
        hud_fg=(232, 238, 246),
        hud_muted=(148, 160, 178),
        hud_accent=(120, 206, 255),
        star=(0.75, 0.82, 0.95),
    ),
    "blueprint": Theme(
        name="blueprint",
        bg_inner=(0.04, 0.12, 0.28),
        bg_outer=(0.015, 0.05, 0.14),
        grid=(0.18, 0.38, 0.62),
        ink=(0.90, 0.95, 1.00),
        accent=(0.55, 0.85, 1.00),
        accent2=(1.00, 0.92, 0.55),
        trail=(0.75, 0.92, 1.00),
        hud_bg=(8, 24, 52, 176),
        hud_fg=(230, 240, 255),
        hud_muted=(150, 180, 214),
        hud_accent=(160, 214, 255),
        star=(0.70, 0.84, 1.00),
    ),
    "solar": Theme(
        name="solar",
        bg_inner=(0.10, 0.05, 0.03),
        bg_outer=(0.03, 0.015, 0.01),
        grid=(0.28, 0.16, 0.08),
        ink=(1.00, 0.93, 0.82),
        accent=(1.00, 0.72, 0.28),
        accent2=(1.00, 0.42, 0.22),
        trail=(1.00, 0.82, 0.45),
        hud_bg=(22, 10, 6, 176),
        hud_fg=(255, 236, 214),
        hud_muted=(196, 154, 112),
        hud_accent=(255, 186, 84),
        star=(1.00, 0.86, 0.62),
    ),
    "emerald": Theme(
        name="emerald",
        bg_inner=(0.02, 0.07, 0.05),
        bg_outer=(0.006, 0.02, 0.016),
        grid=(0.08, 0.22, 0.16),
        ink=(0.86, 0.98, 0.92),
        accent=(0.35, 0.95, 0.70),
        accent2=(0.85, 0.95, 0.40),
        trail=(0.45, 1.00, 0.78),
        hud_bg=(4, 16, 12, 176),
        hud_fg=(226, 246, 236),
        hud_muted=(132, 176, 156),
        hud_accent=(96, 230, 176),
        star=(0.70, 0.95, 0.84),
    ),
}


def get_theme(name: str) -> Theme:
    try:
        return THEMES[name]
    except KeyError as exc:
        known = ", ".join(THEMES)
        raise ValueError(f"unknown theme {name!r}; choose one of: {known}") from exc


def rgb(color: tuple[float, float, float]) -> np.ndarray:
    return np.asarray(color, dtype=np.float32)
