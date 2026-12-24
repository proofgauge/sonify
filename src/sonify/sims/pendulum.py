"""Double pendulum with luminous trails and angle-mapped tones."""

from __future__ import annotations

import numpy as np

from sonify.audio import Soundtrack
from sonify.sims.base import Simulation


class PendulumSim(Simulation):
    title = "Double Pendulum"
    formula = "theta'' = f(theta, omega, g, L, m)"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.preset = self.preset or "double"
        self.g = float(self.param("gravity", 9.81))
        self.l1 = 1.0
        self.l2 = 1.0
        self.m1 = 1.0
        self.m2 = 1.0
        self.damping = float(self.param("damping", 0.0))
        # Classic chaotic release, slightly opened by seed so previews stay lively.
        jitter = ((self.seed % 17) - 8) * 0.01
        self.state = np.array([2.2 + jitter, 2.4 - jitter, 0.0, 0.0], dtype=np.float64)
        self.trail: list[tuple[float, float]] = []
        self.energy = 0.0
        self.speed = 0.0
        self._update_derived()

    def step(self, dt: float) -> None:
        sub = 6
        h = dt / sub
        for _ in range(sub):
            self.state = _rk4(self.state, h, self.g, self.l1, self.l2, self.m1, self.m2)
            if self.damping:
                self.state[2:] *= max(0.0, 1.0 - self.damping * h)
        self.time += dt
        self.step_index += 1
        self._update_derived()
        self.trail.append(self._bob2())
        limit = int(self.param("trail_length", 280))
        if len(self.trail) > limit:
            self.trail = self.trail[-limit:]

    def _update_derived(self) -> None:
        th1, th2, w1, w2 = self.state
        self.speed = float(abs(w1) + abs(w2))
        kinetic = 0.5 * self.m1 * (self.l1 * w1) ** 2 + 0.5 * self.m2 * (
            (self.l1 * w1) ** 2
            + (self.l2 * w2) ** 2
            + 2 * self.l1 * self.l2 * w1 * w2 * np.cos(th1 - th2)
        )
        potential = -(self.m1 + self.m2) * self.g * self.l1 * np.cos(th1)
        potential -= self.m2 * self.g * self.l2 * np.cos(th2)
        self.energy = float(kinetic + potential)

    def _origin(self) -> tuple[float, float]:
        return self.width * 0.5, self.height * 0.28

    def _scale(self) -> float:
        return 0.28 * min(self.width, self.height)

    def _bob1(self) -> tuple[float, float]:
        ox, oy = self._origin()
        th1 = self.state[0]
        s = self._scale()
        return ox + s * self.l1 * np.sin(th1), oy + s * self.l1 * np.cos(th1)

    def _bob2(self) -> tuple[float, float]:
        x1, y1 = self._bob1()
        th2 = self.state[1]
        s = self._scale()
        return x1 + s * self.l2 * np.sin(th2), y1 + s * self.l2 * np.cos(th2)

    def render(self) -> np.ndarray:
        canvas = self._canvas(stars=True, grid=self.theme_name == "blueprint")
        if len(self.trail) >= 2:
            pts = np.asarray(self.trail, dtype=np.float32)
            canvas.stamp_polyline(
                pts,
                self.theme.trail,
                thickness=1.8,
                intensity=1.05,
                glow=5.5,
            )
        ox, oy = self._origin()
        x1, y1 = self._bob1()
        x2, y2 = self._bob2()
        canvas.stamp_disk(ox, oy, 4.0, self.theme.ink, intensity=0.9, glow=6.0)
        canvas.stamp_segment(
            ox, oy, x1, y1, self.theme.ink, thickness=1.6, intensity=0.9, glow=2.5
        )
        canvas.stamp_segment(
            x1, y1, x2, y2, self.theme.accent, thickness=1.6, intensity=0.95, glow=2.5
        )
        canvas.stamp_disk(x1, y1, 7.0, self.theme.accent2, intensity=1.15, glow=10.0)
        canvas.stamp_disk(x2, y2, 8.0, self.theme.accent, intensity=1.25, glow=12.0)
        return self._finish(canvas)

    def telemetry(self) -> dict[str, str]:
        return {
            "step": f"{self.step_index:05d}",
            "theta1": f"{self.state[0]: .2f}",
            "theta2": f"{self.state[1]: .2f}",
            "energy": f"{self.energy: .3f}",
            "speed": f"{self.speed:0.3f}",
        }

    def emit_audio(self, soundtrack: Soundtrack, frame: int, fps: int) -> None:
        t = frame / float(fps)
        hz = soundtrack.value_hz(self.speed, 0.0, 12.0, 48, 84)
        pan = float(np.clip(np.sin(self.state[1]), -1.0, 1.0))
        soundtrack.drone("pendulum", hz, amp=0.06, pan=pan)
        if abs(self.state[2]) < 0.08 or abs(self.state[3]) < 0.08:
            soundtrack.add_note(t, hz * 2.0, duration=0.18, amp=0.07, pan=pan, voice="chime")

    def showcase(self) -> None:
        for _ in range(80):
            self.step(1.0 / 30.0)


def _deriv(state: np.ndarray, g: float, l1: float, l2: float, m1: float, m2: float) -> np.ndarray:
    th1, th2, w1, w2 = state
    delta = th1 - th2
    den = 2 * m1 + m2 - m2 * np.cos(2 * th1 - 2 * th2)
    a1 = (
        -g * (2 * m1 + m2) * np.sin(th1)
        - m2 * g * np.sin(th1 - 2 * th2)
        - 2 * np.sin(delta) * m2 * (w2 * w2 * l2 + w1 * w1 * l1 * np.cos(delta))
    ) / (l1 * den)
    a2 = (
        2
        * np.sin(delta)
        * (
            w1 * w1 * l1 * (m1 + m2)
            + g * (m1 + m2) * np.cos(th1)
            + w2 * w2 * l2 * m2 * np.cos(delta)
        )
    ) / (l2 * den)
    return np.array([w1, w2, a1, a2], dtype=np.float64)


def _rk4(
    state: np.ndarray, dt: float, g: float, l1: float, l2: float, m1: float, m2: float
) -> np.ndarray:
    k1 = _deriv(state, g, l1, l2, m1, m2)
    k2 = _deriv(state + 0.5 * dt * k1, g, l1, l2, m1, m2)
    k3 = _deriv(state + 0.5 * dt * k2, g, l1, l2, m1, m2)
    k4 = _deriv(state + dt * k3, g, l1, l2, m1, m2)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
