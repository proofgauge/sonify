"""2D finite-difference wave interference with luminous ocean/caustic shading."""

from __future__ import annotations

import numpy as np

from sonify.audio import Soundtrack
from sonify.canvas import upsample_rgb
from sonify.colormap import wave_rgb
from sonify.sims.base import Simulation


class WavesSim(Simulation):
    title = "Wave Interference"
    formula = "d2u/dt2 = c^2 laplacian(u)"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        preset = (self.preset or "doubleslit").lower()
        self.preset = preset
        if self.width >= self.height:
            self.gw, self.gh = 240, 136
        else:
            self.gw, self.gh = 136, 240
        self.c = float(self.param("wave_speed", 0.45))
        if not 0.05 <= self.c <= 0.70:
            raise ValueError("wave-speed must be between 0.05 and 0.70 for CFL stability")
        self.damping = self.param("damping", None)
        if self.damping is not None:
            self.damping = float(self.damping)
            if not 0.90 <= self.damping <= 1.0:
                raise ValueError("damping must be between 0.90 and 1.0")
        self.u = np.zeros((self.gh, self.gw), dtype=np.float64)
        self.u_prev = np.zeros_like(self.u)
        self.mask = np.ones_like(self.u)
        self.sources: list[tuple[int, int, float, float]] = []
        self.line_source: int | None = None
        self.energy = 0.0
        self.peak = 0.0
        self._setup_preset(preset)

    def _setup_preset(self, preset: str) -> None:
        if preset == "doubleslit":
            wall = self.gw // 3
            self.mask[:, wall] = 0.0
            gap = max(3, self.gh // 26)
            mid = self.gh // 2
            sep = max(10, self.gh // 8)
            self.mask[mid - sep - gap : mid - sep + gap, wall] = 1.0
            self.mask[mid + sep - gap : mid + sep + gap, wall] = 1.0
            self.line_source = 5
            self.sources.append((self.gw // 10, self.gh // 2, 0.22, 0.38))
        elif preset == "ripple":
            count = int(self.param("sources", 3))
            if count < 1:
                raise ValueError("sources must be at least 1")
            for i in range(count):
                ang = 2 * np.pi * i / count - 0.4
                x = int(self.gw * (0.5 + 0.28 * np.cos(ang)))
                y = int(self.gh * (0.5 + 0.28 * np.sin(ang)))
                x = int(np.clip(x, 3, self.gw - 4))
                y = int(np.clip(y, 3, self.gh - 4))
                self.sources.append((x, y, 0.9, 0.33 + 0.03 * i))
        elif preset == "cavity":
            yy, xx = np.mgrid[0 : self.gh, 0 : self.gw]
            self.u = 0.95 * np.sin(5 * np.pi * xx / self.gw) * np.sin(3 * np.pi * yy / self.gh)
            self.u += 0.55 * np.sin(8 * np.pi * xx / self.gw) * np.sin(5 * np.pi * yy / self.gh)
            self.u += 0.32 * np.sin(3 * np.pi * xx / self.gw) * np.sin(7 * np.pi * yy / self.gh)
            self.u_prev = self.u.copy()
            self.mask[0, :] = 0.0
            self.mask[-1, :] = 0.0
            self.mask[:, 0] = 0.0
            self.mask[:, -1] = 0.0
        else:
            raise ValueError(
                f"unknown waves preset {preset!r}; choose one of: doubleslit, ripple, cavity"
            )

    def step(self, dt: float) -> None:
        sub = 3
        for s in range(sub):
            self._fdtd(self.time + s * dt / sub)
        self.time += dt
        self.step_index += 1
        self.energy = float(np.mean(self.u * self.u))
        self.peak = float(np.max(np.abs(self.u)))

    def _fdtd(self, t: float) -> None:
        u = self.u
        lap = np.zeros_like(u)
        lap[1:-1, 1:-1] = (
            u[1:-1, 2:]
            + u[1:-1, :-2]
            + u[2:, 1:-1]
            + u[:-2, 1:-1]
            - 4.0 * u[1:-1, 1:-1]
        )
        u_next = 2.0 * u - self.u_prev + (self.c * self.c) * lap
        # Absorbing sponge at the borders; cavity keeps more energy.
        if self.damping is None:
            damp = 0.9994 if self.preset == "cavity" else 0.9975
        else:
            damp = self.damping
        if self.preset == "cavity":
            u_next[0, :] = 0.0
            u_next[-1, :] = 0.0
            u_next[:, 0] = 0.0
            u_next[:, -1] = 0.0
        else:
            sponge = 0.90
            u_next[0, :] *= sponge
            u_next[-1, :] *= sponge
            u_next[:, 0] *= sponge
            u_next[:, -1] *= sponge
        u_next *= damp
        u_next *= self.mask
        drive = 0.0
        if self.sources:
            drive = np.sin(2.0 * np.pi * self.sources[0][3] * t * 18.0)
        if self.line_source is not None:
            u_next[2:-2, self.line_source] += 0.16 * drive
        for x, y, amp, freq in self.sources:
            phase = np.sin(2.0 * np.pi * freq * t * 18.0)
            u_next[y, x] += amp * phase
            if 0 < x < self.gw - 1 and 0 < y < self.gh - 1:
                u_next[y, x - 1] += 0.35 * amp * phase
                u_next[y, x + 1] += 0.35 * amp * phase
                u_next[y - 1, x] += 0.35 * amp * phase
                u_next[y + 1, x] += 0.35 * amp * phase
        self.u_prev = u
        self.u = u_next

    def render(self) -> np.ndarray:
        canvas = self._canvas(stars=False, grid=False)
        scale = float(np.percentile(np.abs(self.u), 98.5))
        gain = 1.55 / max(scale, 0.04)
        rgb = wave_rgb(self.u, self.theme_name, gain=gain)
        up = upsample_rgb(rgb, self.width, self.height)
        canvas.hdr[:] = canvas.hdr * 0.18 + up * 0.95
        # Barrier glow for double-slit.
        if self.preset == "doubleslit":
            wall_x = int(self.width * (self.gw // 3) / self.gw)
            canvas.stamp_segment(
                wall_x,
                0,
                wall_x,
                self.height,
                self.theme.ink,
                thickness=1.4,
                intensity=0.35,
                glow=4.0,
            )
        return self._finish(canvas)

    def telemetry(self) -> dict[str, str]:
        return {
            "step": f"{self.step_index:05d}",
            "preset": self.preset,
            "energy": f"{self.energy:0.5f}",
            "peak": f"{self.peak:0.3f}",
            "grid": f"{self.gw}×{self.gh}",
        }

    def emit_audio(self, soundtrack: Soundtrack, frame: int, fps: int) -> None:
        t = frame / float(fps)
        drone = soundtrack.value_hz(self.energy, 0.0, 0.08, 40, 55)
        soundtrack.drone("wave", drone, amp=0.07, pan=-0.15)
        soundtrack.drone("wave5", drone * 1.5, amp=0.04, pan=0.2)
        if self.sources and frame % max(1, fps // 4) == 0:
            soundtrack.add_note(
                t,
                520.0 + 80.0 * (frame % 5),
                duration=0.28,
                amp=0.07,
                pan=float(np.sin(t * 1.7)) * 0.6,
                voice="droplet",
            )
        if self.peak > 0.85 and frame % 3 == 0:
            soundtrack.add_note(t, 740.0, duration=0.22, amp=0.05, pan=0.35, voice="chime")

    def showcase(self) -> None:
        for _ in range(110):
            self.step(1.0 / 30.0)
