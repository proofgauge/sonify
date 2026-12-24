"""HDR framebuffer with anti-aliased primitives, bloom, and filmic tonemap."""

from __future__ import annotations

import numpy as np
from PIL import Image

from sonify.themes import Theme, rgb


def _clip_box(
    width: int, height: int, x0: float, y0: float, x1: float, y1: float, pad: float
) -> tuple[int, int, int, int] | None:
    xmin = max(0, int(np.floor(min(x0, x1) - pad)))
    ymin = max(0, int(np.floor(min(y0, y1) - pad)))
    xmax = min(width, int(np.ceil(max(x0, x1) + pad)) + 1)
    ymax = min(height, int(np.ceil(max(y0, y1) + pad)) + 1)
    if xmin >= xmax or ymin >= ymax:
        return None
    return xmin, ymin, xmax, ymax


def box_blur(image: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return image
    radius = int(radius)
    kernel = 2 * radius + 1
    padded = np.pad(image, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    csum = np.cumsum(padded, axis=0)
    vert = csum[kernel - 1 :, :, :] - np.concatenate(
        [np.zeros_like(csum[:1]), csum[:-kernel]], axis=0
    )
    vert = vert / kernel
    padded = np.pad(vert, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    csum = np.cumsum(padded, axis=1)
    horiz = csum[:, kernel - 1 :, :] - np.concatenate(
        [np.zeros_like(csum[:, :1]), csum[:, :-kernel]], axis=1
    )
    return (horiz / kernel).astype(np.float32)


def blur_approx(image: np.ndarray, radius: int) -> np.ndarray:
    out = image
    for _ in range(3):
        out = box_blur(out, max(1, radius // 2))
    return out


class Canvas:
    def __init__(self, width: int, height: int, theme: Theme) -> None:
        if width < 16 or height < 16:
            raise ValueError("canvas dimensions must be at least 16x16")
        self.width = int(width)
        self.height = int(height)
        self.theme = theme
        self.hdr = np.zeros((self.height, self.width, 3), dtype=np.float32)
        self._yy: np.ndarray | None = None
        self._xx: np.ndarray | None = None

    def coords(self) -> tuple[np.ndarray, np.ndarray]:
        if self._yy is None or self._xx is None:
            yy, xx = np.mgrid[0 : self.height, 0 : self.width]
            self._yy = yy.astype(np.float32) + 0.5
            self._xx = xx.astype(np.float32) + 0.5
        return self._yy, self._xx

    def fill_background(self, stars: bool = True, grid: bool = False) -> None:
        yy, xx = self.coords()
        cy = (self.height - 1) * 0.5
        cx = (self.width - 1) * 0.5
        nx = (xx - cx) / max(self.width, 1)
        ny = (yy - cy) / max(self.height, 1)
        radius = np.sqrt(nx * nx + ny * ny)
        t = np.clip(radius / 0.78, 0.0, 1.0)[..., None]
        inner = rgb(self.theme.bg_inner)
        outer = rgb(self.theme.bg_outer)
        self.hdr[:] = inner * (1.0 - t) + outer * t
        if grid:
            spacing = max(24, min(self.width, self.height) // 18)
            gx = np.minimum(np.mod(xx, spacing), spacing - np.mod(xx, spacing))
            gy = np.minimum(np.mod(yy, spacing), spacing - np.mod(yy, spacing))
            line = np.clip(1.15 - np.minimum(gx, gy), 0.0, 1.0) * 0.10
            self.hdr += line[..., None] * rgb(self.theme.grid)
        if stars:
            rng = np.random.default_rng(7)
            count = max(40, (self.width * self.height) // 18000)
            sx = rng.integers(0, self.width, size=count)
            sy = rng.integers(0, self.height, size=count)
            bright = rng.uniform(0.15, 0.85, size=count).astype(np.float32)
            star = rgb(self.theme.star)
            for x, y, b in zip(sx, sy, bright, strict=True):
                self.hdr[y, x] += star * float(b) * 0.55

    def add_field(self, field: np.ndarray) -> None:
        if field.shape != self.hdr.shape:
            raise ValueError("field shape must match canvas")
        self.hdr += field.astype(np.float32)

    def add_rgb_image(self, image: np.ndarray, gain: float = 1.0) -> None:
        if image.shape != self.hdr.shape:
            raise ValueError("image shape must match canvas")
        self.hdr += image.astype(np.float32) * gain

    def stamp_disk(
        self,
        x: float,
        y: float,
        radius: float,
        color: tuple[float, float, float] | np.ndarray,
        intensity: float = 1.0,
        glow: float = 0.0,
    ) -> None:
        reach = radius + max(glow, 1.0) + 1.5
        box = _clip_box(self.width, self.height, x, y, x, y, reach)
        if box is None:
            return
        xmin, ymin, xmax, ymax = box
        yy, xx = np.mgrid[ymin:ymax, xmin:xmax]
        dist = np.hypot(xx + 0.5 - x, yy + 0.5 - y)
        core = np.clip(radius + 0.65 - dist, 0.0, 1.0)
        alpha = core
        if glow > 0:
            halo = np.clip(1.0 - dist / (radius + glow), 0.0, 1.0) ** 2
            alpha = np.maximum(alpha, halo * 0.55)
        self.hdr[ymin:ymax, xmin:xmax] += alpha[..., None] * rgb_like(color) * intensity

    def stamp_ring(
        self,
        x: float,
        y: float,
        radius: float,
        color: tuple[float, float, float] | np.ndarray,
        thickness: float = 1.2,
        intensity: float = 1.0,
        glow: float = 0.0,
    ) -> None:
        if radius < 0.4:
            self.stamp_disk(x, y, max(radius, 0.8), color, intensity, glow)
            return
        reach = radius + thickness + max(glow, 1.0) + 1.5
        box = _clip_box(self.width, self.height, x, y, x, y, reach)
        if box is None:
            return
        xmin, ymin, xmax, ymax = box
        yy, xx = np.mgrid[ymin:ymax, xmin:xmax]
        dist = np.abs(np.hypot(xx + 0.5 - x, yy + 0.5 - y) - radius)
        core = np.clip(thickness + 0.6 - dist, 0.0, 1.0)
        alpha = core
        if glow > 0:
            halo = np.clip(1.0 - dist / (thickness + glow), 0.0, 1.0) ** 2
            alpha = np.maximum(alpha, halo * 0.45)
        self.hdr[ymin:ymax, xmin:xmax] += alpha[..., None] * rgb_like(color) * intensity

    def stamp_segment(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: tuple[float, float, float] | np.ndarray,
        thickness: float = 1.3,
        intensity: float = 1.0,
        glow: float = 0.0,
    ) -> None:
        reach = thickness + max(glow, 1.0) + 1.5
        box = _clip_box(self.width, self.height, x0, y0, x1, y1, reach)
        if box is None:
            return
        xmin, ymin, xmax, ymax = box
        yy, xx = np.mgrid[ymin:ymax, xmin:xmax]
        px = xx.astype(np.float32) + 0.5
        py = yy.astype(np.float32) + 0.5
        vx = x1 - x0
        vy = y1 - y0
        length2 = vx * vx + vy * vy
        if length2 < 1e-10:
            dist = np.hypot(px - x0, py - y0)
        else:
            t = np.clip(((px - x0) * vx + (py - y0) * vy) / length2, 0.0, 1.0)
            dist = np.hypot(px - (x0 + t * vx), py - (y0 + t * vy))
        core = np.clip(thickness + 0.6 - dist, 0.0, 1.0)
        alpha = core
        if glow > 0:
            halo = np.clip(1.0 - dist / (thickness + glow), 0.0, 1.0) ** 2
            alpha = np.maximum(alpha, halo * 0.5)
        self.hdr[ymin:ymax, xmin:xmax] += alpha[..., None] * rgb_like(color) * intensity

    def stamp_polyline(
        self,
        points: np.ndarray,
        color: tuple[float, float, float] | np.ndarray,
        thickness: float = 1.3,
        intensity: float = 1.0,
        glow: float = 0.0,
        closed: bool = False,
    ) -> None:
        if len(points) < 2:
            return
        pts = np.asarray(points, dtype=np.float32)
        last = len(pts) if closed else len(pts) - 1
        for i in range(last):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % len(pts)]
            self.stamp_segment(x0, y0, x1, y1, color, thickness, intensity, glow)

    def bloom(self, threshold: float = 0.42, radius: int = 7, intensity: float = 0.72) -> None:
        bright = np.maximum(self.hdr - threshold, 0.0)
        self.hdr += blur_approx(bright, radius) * intensity

    def vignette(self, strength: float = 0.42) -> None:
        yy, xx = self.coords()
        nx = (xx / self.width) * 2.0 - 1.0
        ny = (yy / self.height) * 2.0 - 1.0
        r = np.clip(nx * nx * 0.72 + ny * ny, 0.0, 1.6)
        factor = 1.0 - strength * np.clip(r, 0.0, 1.0) ** 1.35
        self.hdr *= factor[..., None]

    def tonemap_u8(self) -> np.ndarray:
        mapped = 1.0 - np.exp(-np.maximum(self.hdr, 0.0) * 1.15)
        mapped = np.clip(mapped, 0.0, 1.0)
        return (mapped * 255.0 + 0.5).astype(np.uint8)

    def to_image(self) -> Image.Image:
        return Image.fromarray(self.tonemap_u8(), mode="RGB")


def rgb_like(color: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    return np.asarray(color, dtype=np.float32)


def upsample_rgb(image: np.ndarray, width: int, height: int) -> np.ndarray:
    pil = Image.fromarray(np.clip(image * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    resized = pil.resize((width, height), Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.float32) / 255.0


def upsample_scalar(field: np.ndarray, width: int, height: int) -> np.ndarray:
    lo = float(np.min(field))
    hi = float(np.max(field))
    span = max(hi - lo, 1e-6)
    norm = (field - lo) / span
    pil = Image.fromarray((np.clip(norm, 0, 1) * 255.0).astype(np.uint8), mode="L")
    resized = pil.resize((width, height), Image.Resampling.BICUBIC)
    up = np.asarray(resized, dtype=np.float32) / 255.0
    return up * span + lo
