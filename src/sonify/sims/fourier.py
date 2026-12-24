"""Fourier epicycle tracer with glowing orbits and harmonic chords."""

from __future__ import annotations

import numpy as np

from sonify.audio import Soundtrack, midi_to_hz
from sonify.contour import extract_contour
from sonify.sims.base import Simulation
from sonify.svgpath import load_path


class FourierSim(Simulation):
    title = "Fourier Epicycles"
    formula = "z(t) = sum_k  c_k exp(i k omega t)"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        preset = (self.preset or "treble").lower()
        image = self.param("image", None)
        if image:
            raw = extract_contour(image)
            self.preset = "image"
        elif self.path:
            raw = load_path(self.path)
            self.preset = "custom"
        else:
            raw = preset_points(preset)
            self.preset = preset
        samples = resample_closed(raw, 384)
        keep = int(self.param("harmonics", 72))
        if keep < 2:
            raise ValueError("harmonics must be at least 2")
        self.coeffs = dft_coeffs(samples, keep=keep)
        self.duration_hint = 8.0
        self.t = 0.0
        self.trail: list[tuple[float, float]] = []
        self.pen = np.zeros(2, dtype=np.float64)
        self.dominant_hz = 220.0
        self.ghost = samples
        self._layout()

    def _layout(self) -> None:
        margin = 0.16 * min(self.width, self.height)
        self.cx = self.width * 0.5
        self.cy = self.height * 0.52
        usable = min(self.width, self.height) - 2 * margin
        # Coefficients live in a unit-ish complex plane after path normalization.
        self.scale = usable * 0.46

    def step(self, dt: float) -> None:
        self.time += dt
        self.step_index += 1
        # One full trace every 6 seconds.
        self.t = (self.time / 6.0) % 1.0
        point, _ = self._evaluate(self.t)
        self.pen = point
        self.trail.append((float(point[0]), float(point[1])))
        max_trail = 420
        if len(self.trail) > max_trail:
            self.trail = self.trail[-max_trail:]
        if self.t < dt / 6.0 and self.time > 0.2:
            self.trail = self.trail[-4:]
        amps = np.array([c[1] for c in self.coeffs[1:8]], dtype=np.float64)
        freqs = np.array([abs(c[0]) for c in self.coeffs[1:8]], dtype=np.float64)
        if amps.size:
            k = float(freqs[np.argmax(amps)])
            self.dominant_hz = 110.0 * max(k, 1.0)

    def _evaluate(self, t: float) -> tuple[np.ndarray, list[tuple[np.ndarray, float]]]:
        omega = 2.0 * np.pi * t
        pos = np.zeros(2, dtype=np.float64)
        joints: list[tuple[np.ndarray, float]] = []
        for freq, amp, phase in self.coeffs:
            joints.append((pos.copy(), amp))
            angle = freq * omega + phase
            pos = pos + amp * np.array([np.cos(angle), np.sin(angle)])
        return pos, joints

    def _to_screen(self, p: np.ndarray) -> tuple[float, float]:
        return float(self.cx + p[0] * self.scale), float(self.cy - p[1] * self.scale)

    def render(self) -> np.ndarray:
        canvas = self._canvas(stars=True, grid=self.theme_name == "blueprint")
        ghost = np.array([self._to_screen(p) for p in self.ghost], dtype=np.float32)
        canvas.stamp_polyline(
            ghost,
            self.theme.ink,
            thickness=1.0,
            intensity=0.16,
            glow=2.0,
            closed=True,
        )
        _, joints = self._evaluate(self.t)
        ink = self.theme.ink
        accent = self.theme.accent
        for i, (origin, amp) in enumerate(joints):
            if amp * self.scale < 1.2:
                continue
            x, y = self._to_screen(origin)
            fade = 0.22 + 0.55 * (1.0 - i / max(len(joints), 1))
            canvas.stamp_ring(
                x,
                y,
                amp * self.scale,
                accent,
                thickness=1.05,
                intensity=0.28 * fade,
                glow=3.5,
            )
        pos = np.zeros(2, dtype=np.float64)
        omega = 2.0 * np.pi * self.t
        for freq, amp, phase in self.coeffs:
            x0, y0 = self._to_screen(pos)
            angle = freq * omega + phase
            pos = pos + amp * np.array([np.cos(angle), np.sin(angle)])
            x1, y1 = self._to_screen(pos)
            canvas.stamp_segment(x0, y0, x1, y1, ink, thickness=1.15, intensity=0.85, glow=2.4)
            canvas.stamp_disk(x0, y0, 1.6, accent, intensity=0.7, glow=3.0)
        if len(self.trail) >= 2:
            trail = np.array([self._to_screen(np.array(p)) for p in self.trail], dtype=np.float32)
            canvas.stamp_polyline(
                trail,
                self.theme.trail,
                thickness=2.15,
                intensity=1.15,
                glow=6.5,
            )
            # Brighten the leading segment so the pen reads as a live stroke.
            canvas.stamp_segment(
                trail[-2, 0],
                trail[-2, 1],
                trail[-1, 0],
                trail[-1, 1],
                self.theme.accent2,
                thickness=2.4,
                intensity=1.2,
                glow=7.0,
            )
        px, py = self._to_screen(self.pen)
        canvas.stamp_disk(px, py, 3.2, self.theme.accent2, intensity=1.35, glow=10.0)
        return self._finish(canvas)

    def telemetry(self) -> dict[str, str]:
        return {
            "step": f"{self.step_index:05d}",
            "preset": self.preset,
            "harmonics": str(len(self.coeffs)),
            "freq": f"{self.dominant_hz:6.1f} Hz",
            "phase": f"{self.t:0.3f}",
        }

    def emit_audio(self, soundtrack: Soundtrack, frame: int, fps: int) -> None:
        ranked = sorted(self.coeffs[1:], key=lambda c: c[1], reverse=True)[:5]
        peak = max((c[1] for c in ranked), default=1.0)
        for i, (freq, amp, _phase) in enumerate(ranked):
            hz = soundtrack.q_hz(midi_to_hz(57 + (abs(int(freq)) % 12) + 12 * (i % 2)))
            pan = float(np.clip(np.sin(0.7 * freq + self.t * 2 * np.pi), -1, 1)) * 0.55
            soundtrack.drone(
                f"harm{i}",
                hz,
                amp=0.035 + 0.07 * float(amp / max(peak, 1e-6)),
                pan=pan,
            )
        soundtrack.drone(
            "pen",
            self.dominant_hz,
            amp=0.03,
            pan=float(np.clip(self.pen[0], -1, 1)),
        )

    def showcase(self) -> None:
        for _ in range(90):
            self.step(1.0 / 30.0)


def preset_points(name: str) -> np.ndarray:
    if name == "star":
        return star_points()
    if name == "heart":
        return heart_points()
    if name == "spiral":
        return spiral_points()
    if name == "treble":
        return treble_points()
    known = "treble, star, heart, spiral"
    raise ValueError(f"unknown fourier preset {name!r}; choose one of: {known}")


def star_points(n: int = 10) -> np.ndarray:
    pts = []
    for i in range(n):
        ang = -np.pi / 2 + i * np.pi / 5
        r = 1.0 if i % 2 == 0 else 0.42
        pts.append((r * np.cos(ang), r * np.sin(ang)))
    return np.asarray(pts, dtype=np.float64)


def heart_points(n: int = 256) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    x = 16.0 * np.sin(t) ** 3
    y = 13.0 * np.cos(t) - 5.0 * np.cos(2 * t) - 2.0 * np.cos(3 * t) - np.cos(4 * t)
    return np.stack([x, y], axis=1)


def spiral_points(n: int = 320) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n // 2, endpoint=False)
    theta = 5.5 * np.pi * t
    r = 0.12 + 0.88 * t
    out = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
    back_theta = theta[::-1] + 0.18
    back_r = r[::-1] * 0.82
    back = np.stack([back_r * np.cos(back_theta), back_r * np.sin(back_theta)], axis=1)
    return np.concatenate([out, back], axis=0)


def treble_points() -> np.ndarray:
    """Single-stroke G-clef assembled from lines and elliptical arcs."""
    pts: list[tuple[float, float]] = []

    def add_line(x0: float, y0: float, x1: float, y1: float, n: int) -> None:
        for i in range(n):
            t = i / max(n - 1, 1)
            pts.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))

    def add_arc(cx: float, cy: float, rx: float, ry: float, a0: float, a1: float, n: int) -> None:
        for i in range(n):
            t = i / max(n - 1, 1)
            a = a0 + (a1 - a0) * t
            pts.append((cx + rx * np.cos(a), cy + ry * np.sin(a)))

    def add_cubic(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        x3: float,
        y3: float,
        n: int,
    ) -> None:
        for i in range(n):
            t = i / max(n - 1, 1)
            u = 1.0 - t
            x = u**3 * x0 + 3 * u**2 * t * x1 + 3 * u * t**2 * x2 + t**3 * x3
            y = u**3 * y0 + 3 * u**2 * t * y1 + 3 * u * t**2 * y2 + t**3 * y3
            pts.append((x, y))

    # Stem, bottom to top.
    add_line(0.00, -1.18, 0.00, 0.78, 48)
    # Upper hook curling right then down.
    add_cubic(0.00, 0.78, 0.02, 1.12, 0.34, 1.18, 0.40, 0.92, 28)
    add_cubic(0.40, 0.92, 0.46, 0.68, 0.28, 0.52, 0.10, 0.58, 28)
    # Outer body sweep.
    add_cubic(0.10, 0.58, -0.08, 0.66, -0.46, 0.42, -0.50, 0.08, 36)
    add_cubic(-0.50, 0.08, -0.54, -0.28, -0.22, -0.52, 0.10, -0.42, 40)
    # Inner spiral.
    add_cubic(0.10, -0.42, 0.34, -0.34, 0.38, -0.08, 0.18, 0.06, 32)
    add_cubic(0.18, 0.06, 0.02, 0.16, -0.12, 0.04, -0.04, -0.10, 28)
    add_cubic(-0.04, -0.10, 0.04, -0.22, 0.16, -0.16, 0.10, -0.04, 22)
    # Leave the spiral, drop into the lower bowl.
    add_cubic(0.10, -0.04, 0.08, -0.28, 0.22, -0.58, 0.18, -0.78, 28)
    add_cubic(0.18, -0.78, 0.12, -1.02, -0.28, -1.08, -0.40, -0.82, 36)
    add_cubic(-0.40, -0.82, -0.50, -0.58, -0.28, -0.42, -0.06, -0.52, 32)
    # Tail flick and return to the stem base.
    add_cubic(-0.06, -0.52, 0.10, -0.60, 0.28, -0.78, 0.22, -0.98, 24)
    add_cubic(0.22, -0.98, 0.16, -1.16, 0.04, -1.20, 0.00, -1.18, 16)
    return np.asarray(pts, dtype=np.float64)


def resample_closed(points: np.ndarray, n: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if np.linalg.norm(pts[0] - pts[-1]) > 1e-6:
        pts = np.vstack([pts, pts[0]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    dist = np.concatenate([[0.0], np.cumsum(seg)])
    total = dist[-1]
    if total < 1e-9:
        raise ValueError("degenerate path")
    samples = np.linspace(0.0, total, n, endpoint=False)
    x = np.interp(samples, dist, pts[:, 0])
    y = np.interp(samples, dist, pts[:, 1])
    curve = np.stack([x, y], axis=1)
    curve -= curve.mean(axis=0)
    scale = np.max(np.linalg.norm(curve, axis=1))
    curve /= max(scale, 1e-9)
    return curve


def dft_coeffs(points: np.ndarray, keep: int = 72) -> list[tuple[int, float, float]]:
    z = points[:, 0] + 1j * points[:, 1]
    spectrum = np.fft.fft(z) / len(z)
    n = len(z)
    items: list[tuple[int, float, float]] = []
    for k in range(n):
        freq = k if k <= n // 2 else k - n
        amp = float(np.abs(spectrum[k]))
        phase = float(np.angle(spectrum[k]))
        items.append((freq, amp, phase))
    items.sort(key=lambda item: item[1], reverse=True)
    kept = items[:keep]
    # Draw large orbits first for a stable kinematic chain.
    kept.sort(key=lambda item: item[1], reverse=True)
    return kept
