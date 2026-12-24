"""Luminous scientific colormaps."""

from __future__ import annotations

import numpy as np

OCEAN = np.array(
    [
        [0.01, 0.03, 0.07],
        [0.02, 0.10, 0.24],
        [0.03, 0.28, 0.48],
        [0.10, 0.55, 0.68],
        [0.45, 0.86, 0.90],
        [0.92, 0.98, 1.00],
    ],
    dtype=np.float32,
)

CAUSTIC = np.array(
    [
        [0.02, 0.04, 0.05],
        [0.03, 0.16, 0.18],
        [0.05, 0.38, 0.36],
        [0.35, 0.72, 0.42],
        [0.95, 0.86, 0.40],
        [1.00, 0.98, 0.88],
    ],
    dtype=np.float32,
)

SOLAR_WAVE = np.array(
    [
        [0.05, 0.02, 0.02],
        [0.22, 0.06, 0.04],
        [0.55, 0.18, 0.06],
        [0.90, 0.48, 0.12],
        [1.00, 0.78, 0.32],
        [1.00, 0.96, 0.82],
    ],
    dtype=np.float32,
)

EMERALD_WAVE = np.array(
    [
        [0.01, 0.04, 0.03],
        [0.02, 0.14, 0.10],
        [0.04, 0.34, 0.24],
        [0.18, 0.62, 0.42],
        [0.55, 0.90, 0.62],
        [0.90, 1.00, 0.92],
    ],
    dtype=np.float32,
)

BLUEPRINT_WAVE = np.array(
    [
        [0.02, 0.06, 0.16],
        [0.04, 0.14, 0.34],
        [0.08, 0.30, 0.58],
        [0.28, 0.55, 0.82],
        [0.62, 0.82, 0.98],
        [0.94, 0.98, 1.00],
    ],
    dtype=np.float32,
)

THEME_WAVE = {
    "obsidian": OCEAN,
    "blueprint": BLUEPRINT_WAVE,
    "solar": SOLAR_WAVE,
    "emerald": EMERALD_WAVE,
}


def apply_colormap(values: np.ndarray, stops: np.ndarray) -> np.ndarray:
    t = np.clip(values, 0.0, 1.0).astype(np.float32)
    n = len(stops) - 1
    scaled = t * n
    i0 = np.floor(scaled).astype(np.int32)
    i0 = np.clip(i0, 0, n - 1)
    frac = (scaled - i0)[..., None]
    c0 = stops[i0]
    c1 = stops[np.clip(i0 + 1, 0, n)]
    return c0 * (1.0 - frac) + c1 * frac


def wave_rgb(amplitude: np.ndarray, theme_name: str, gain: float = 1.8) -> np.ndarray:
    signed = np.tanh(amplitude * gain)
    t = 0.5 + 0.5 * signed
    stops = THEME_WAVE.get(theme_name, OCEAN)
    rgb = apply_colormap(t, stops)
    crest = np.clip(signed, 0.0, 1.0) ** 2
    rgb = rgb + crest[..., None] * np.array([0.35, 0.42, 0.48], dtype=np.float32)
    return np.clip(rgb, 0.0, 1.6)
