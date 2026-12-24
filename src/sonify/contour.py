"""Extract a closed outer contour from a PNG (or other Pillow-readable) image."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

# Clockwise Moore neighborhood, starting at east.
_NEIGHBORS = (
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
)


def extract_contour(path: str | Path, max_points: int = 512) -> np.ndarray:
    image = Image.open(path)
    image.thumbnail((256, 256), Image.Resampling.LANCZOS)
    mask = _foreground_mask(image)
    contour = trace_outer_contour(mask)
    if len(contour) < 8:
        raise ValueError(f"could not extract a usable contour from {path}")
    if len(contour) > max_points:
        idx = np.linspace(0, len(contour) - 1, max_points, endpoint=False).astype(int)
        contour = contour[idx]
    # Image y grows downward; flip so the traced logo stays upright in Fourier space.
    contour = contour.astype(np.float64)
    contour[:, 1] *= -1.0
    return contour


def _foreground_mask(image: Image.Image) -> np.ndarray:
    rgba = image.convert("RGBA")
    arr = np.asarray(rgba, dtype=np.uint8)
    alpha = arr[:, :, 3]
    rgb = arr[:, :, :3].astype(np.float32)
    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    if float(alpha.min()) < 250:
        mask = alpha >= 24
    else:
        # Prefer the minority class so both dark logos on light paper and the reverse work.
        thresh = _otsu(luma)
        dark = luma < thresh
        mask = dark if dark.mean() <= 0.5 else ~dark
    if mask.mean() < 0.002 or mask.mean() > 0.98:
        mask = luma < float(np.median(luma))
    # Keep the largest connected component.
    return _largest_component(mask)


def _otsu(luma: np.ndarray) -> float:
    hist, _ = np.histogram(luma, bins=64, range=(0, 255))
    total = luma.size
    sum_total = np.dot(np.arange(64), hist)
    sum_b = 0.0
    w_b = 0.0
    best = 0.0
    threshold = 32
    for i in range(64):
        w_b += hist[i]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += i * hist[i]
        mean_b = sum_b / w_b
        mean_f = (sum_total - sum_b) / w_f
        between = w_b * w_f * (mean_b - mean_f) ** 2
        if between > best:
            best = between
            threshold = i
    return (threshold + 0.5) * (255.0 / 64.0)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    best = None
    best_count = 0
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or seen[y, x]:
                continue
            stack = [(x, y)]
            seen[y, x] = True
            cells = []
            while stack:
                cx, cy = stack.pop()
                cells.append((cx, cy))
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < w and 0 <= ny < h and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((nx, ny))
            if len(cells) > best_count:
                best_count = len(cells)
                best = cells
    out = np.zeros_like(mask, dtype=bool)
    if best is None:
        return out
    for x, y in best:
        out[y, x] = True
    return out


def trace_outer_contour(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    start = None
    for y in range(h):
        xs = np.flatnonzero(mask[y])
        if xs.size:
            start = (int(xs[0]), y)
            break
    if start is None:
        return np.zeros((0, 2), dtype=np.float64)

    contour: list[tuple[int, int]] = [start]
    x, y = start
    # Direction from the current pixel back to the pixel we arrived from.
    # Raster start is entered from the west, which is background.
    backtrack = 4
    first_step: tuple[int, int] | None = None
    for _ in range(h * w * 2):
        start_dir = (backtrack + 1) % 8
        found = False
        for k in range(8):
            direction = (start_dir + k) % 8
            dx, dy = _NEIGHBORS[direction]
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and mask[ny, nx]:
                if first_step is None:
                    first_step = (nx, ny)
                elif (x, y) == start and (nx, ny) == first_step and len(contour) > 8:
                    return np.asarray(contour, dtype=np.float64)
                x, y = nx, ny
                backtrack = (direction + 4) % 8
                contour.append((x, y))
                found = True
                break
        if not found:
            break
    return np.asarray(contour, dtype=np.float64)
