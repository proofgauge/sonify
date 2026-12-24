"""N-body gravitational choreography with glowing trails and potential contours."""

from __future__ import annotations

import numpy as np

from sonify.audio import Soundtrack
from sonify.canvas import upsample_scalar
from sonify.sims.base import Simulation

FIGURE8_PERIOD = 6.32591398


class OrbitalSim(Simulation):
    title = "Orbital Choreography"
    formula = "F_i = sum_j G m_i m_j (r_j - r_i) / |r_j - r_i|^3"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        preset = (self.preset or "figure8").lower()
        self.preset = preset
        self.g = float(self.param("gravity", 1.0))
        if self.g <= 0:
            raise ValueError("gravity must be positive")
        self.soft = 0.04
        self.trail_length = int(self.param("trail_length", 360 if preset == "figure8" else 260))
        if self.trail_length < 2:
            raise ValueError("trail-length must be at least 2")
        self.pos, self.vel, self.mass, self.names = _preset_bodies(preset)
        bodies = self.param("bodies", None)
        if bodies is not None:
            self.pos, self.vel, self.mass, self.names = _resize_bodies(
                self.pos, self.vel, self.mass, self.names, int(bodies), self.seed
            )
        self.n = len(self.mass)
        self.trails: list[list[tuple[float, float]]] = [[] for _ in range(self.n)]
        self.energy = 0.0
        self.min_sep = 1.0
        self.prev_min_sep = 1.0
        self.periapsis = False
        self.speed_ref = 1.0
        self._compute_energy()

    def step(self, dt: float) -> None:
        sub = 8
        h = dt / sub
        for _ in range(sub):
            self._verlet(h)
        self.time += dt
        self.step_index += 1
        self._compute_energy()
        speeds = np.linalg.norm(self.vel, axis=1)
        self.speed_ref = float(max(np.max(speeds), 1e-6))
        self.prev_min_sep = self.min_sep
        self.min_sep = _min_separation(self.pos)
        approaching = self.min_sep < self.prev_min_sep
        self.periapsis = (not approaching) and self.min_sep < 0.55 and self.prev_min_sep < 0.55
        for i in range(self.n):
            x, y = self._to_screen(self.pos[i])
            self.trails[i].append((x, y))
            if len(self.trails[i]) > self.trail_length:
                self.trails[i] = self.trails[i][-self.trail_length :]

    def _acc(self, pos: np.ndarray) -> np.ndarray:
        acc = np.zeros_like(pos)
        for i in range(self.n):
            delta = pos - pos[i]
            dist2 = np.sum(delta * delta, axis=1) + self.soft * self.soft
            dist2[i] = 1.0
            inv3 = 1.0 / (dist2 * np.sqrt(dist2))
            inv3[i] = 0.0
            acc[i] = self.g * np.sum(delta * (self.mass * inv3)[:, None], axis=0)
        return acc

    def _verlet(self, dt: float) -> None:
        acc = self._acc(self.pos)
        self.pos = self.pos + self.vel * dt + 0.5 * acc * dt * dt
        acc2 = self._acc(self.pos)
        self.vel = self.vel + 0.5 * (acc + acc2) * dt

    def _compute_energy(self) -> None:
        kinetic = 0.5 * np.sum(self.mass * np.sum(self.vel * self.vel, axis=1))
        potential = 0.0
        for i in range(self.n):
            for j in range(i + 1, self.n):
                r = np.linalg.norm(self.pos[i] - self.pos[j]) + self.soft
                potential -= self.g * self.mass[i] * self.mass[j] / r
        self.energy = float(kinetic + potential)

    def _extent(self) -> float:
        if self.preset == "solar":
            return 3.4
        if self.preset == "binary":
            return 2.4
        return 1.45

    def _to_screen(self, p: np.ndarray) -> tuple[float, float]:
        extent = self._extent()
        scale = 0.42 * min(self.width, self.height) / extent
        return (
            float(self.width * 0.5 + p[0] * scale),
            float(self.height * 0.52 - p[1] * scale),
        )

    def render(self) -> np.ndarray:
        canvas = self._canvas(stars=True, grid=self.theme_name == "blueprint")
        self._draw_potential(canvas)
        speeds = np.linalg.norm(self.vel, axis=1)
        smax = max(float(np.max(speeds)), 1e-6)
        for i in range(self.n):
            trail = self.trails[i]
            if len(trail) >= 2:
                for k in range(1, len(trail)):
                    fade = (k / len(trail)) ** 1.2
                    speed_t = float(speeds[i] / smax)
                    color = _mix(self.theme.accent, self.theme.accent2, speed_t)
                    canvas.stamp_segment(
                        trail[k - 1][0],
                        trail[k - 1][1],
                        trail[k][0],
                        trail[k][1],
                        color,
                        thickness=1.6,
                        intensity=0.25 + 0.9 * fade,
                        glow=5.5,
                    )
            x, y = self._to_screen(self.pos[i])
            radius = 3.4 + 5.5 * (self.mass[i] ** 0.35)
            speed_t = float(speeds[i] / smax)
            color = _mix(self.theme.ink, self.theme.accent2, speed_t)
            canvas.stamp_disk(x, y, radius, color, intensity=1.25, glow=12.0 + 8.0 * self.mass[i])
        return self._finish(canvas)

    def _draw_potential(self, canvas) -> None:
        gw, gh = 72, max(40, int(72 * self.height / self.width))
        xs = np.linspace(-self._extent(), self._extent(), gw)
        y_extent = self._extent() * self.height / self.width
        ys = np.linspace(y_extent, -y_extent, gh)
        grid_x, grid_y = np.meshgrid(xs, ys)
        pot = np.zeros((gh, gw), dtype=np.float64)
        for i in range(self.n):
            dx = grid_x - self.pos[i, 0]
            dy = grid_y - self.pos[i, 1]
            pot -= self.g * self.mass[i] / np.sqrt(dx * dx + dy * dy + self.soft * self.soft)
        # Thin isolines from quantized potential, plus a faint well glow.
        norm = (pot - pot.min()) / max(pot.max() - pot.min(), 1e-9)
        levels = 11.0
        scaled = norm * levels
        frac = np.abs(scaled - np.round(scaled))
        isoline = np.clip(1.0 - frac * 9.0, 0.0, 1.0)
        well = np.clip(1.0 - norm, 0.0, 1.0) ** 1.6
        field = upsample_scalar(0.85 * isoline + 0.25 * well, self.width, self.height)
        tint = np.zeros((self.height, self.width, 3), dtype=np.float32)
        color = np.asarray(self.theme.accent, dtype=np.float32)
        tint[:] = (0.16 * field)[..., None] * color
        canvas.add_field(tint)

    def telemetry(self) -> dict[str, str]:
        return {
            "step": f"{self.step_index:05d}",
            "preset": self.preset,
            "energy": f"{self.energy: .4f}",
            "sep": f"{self.min_sep:0.3f}",
            "speed": f"{self.speed_ref:0.3f}",
        }

    def emit_audio(self, soundtrack: Soundtrack, frame: int, fps: int) -> None:
        t = frame / float(fps)
        speeds = np.linalg.norm(self.vel, axis=1)
        for i in range(self.n):
            pan = float(np.clip(self.pos[i, 0] / self._extent(), -1.0, 1.0))
            hz = soundtrack.value_hz(float(speeds[i]), 0.0, max(self.speed_ref, 0.2), 48, 76)
            amp = 0.025 + 0.05 * float(speeds[i] / max(self.speed_ref, 1e-6))
            soundtrack.drone(f"body{i}", hz, amp=amp, pan=pan)
        if self.periapsis:
            soundtrack.add_note(t, 660.0, duration=0.55, amp=0.16, pan=0.0, voice="chime")
            soundtrack.add_note(t + 0.03, 990.0, duration=0.42, amp=0.10, pan=0.2, voice="chime")

    def showcase(self) -> None:
        steps = 110 if self.preset == "figure8" else 80
        for _ in range(steps):
            self.step(1.0 / 30.0)


def _preset_bodies(preset: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if preset == "figure8":
        pos = np.array(
            [
                [-0.97000436, 0.24308753],
                [0.97000436, -0.24308753],
                [0.0, 0.0],
            ],
            dtype=np.float64,
        )
        v3 = np.array([-0.93240737, -0.86473146], dtype=np.float64)
        vel = np.array([-0.5 * v3, -0.5 * v3, v3], dtype=np.float64)
        mass = np.ones(3, dtype=np.float64)
        return pos, vel, mass, ["A", "B", "C"]
    if preset == "solar":
        # Sun plus planets near 2:1 and 3:2 resonances.
        radii = np.array([0.0, 0.7, 1.12, 1.68, 2.55], dtype=np.float64)
        mass = np.array([18.0, 0.08, 0.12, 0.10, 0.16], dtype=np.float64)
        pos = np.zeros((5, 2), dtype=np.float64)
        vel = np.zeros((5, 2), dtype=np.float64)
        phases = np.array([0.0, 0.2, 1.7, 3.4, 5.1])
        for i in range(1, 5):
            pos[i] = radii[i] * np.array([np.cos(phases[i]), np.sin(phases[i])])
            speed = np.sqrt(mass[0] / radii[i])
            vel[i] = speed * np.array([-np.sin(phases[i]), np.cos(phases[i])])
        # Barycentric correction
        com_v = np.sum(mass[:, None] * vel, axis=0) / np.sum(mass)
        vel -= com_v
        return pos, vel, mass, ["Sol", "I", "II", "III", "IV"]
    if preset == "binary":
        mass = np.array([1.2, 0.9, 0.04], dtype=np.float64)
        pos = np.array([[-0.45, 0.0], [0.60, 0.0], [0.05, 1.55]], dtype=np.float64)
        # Circular binary + circumbinary planet.
        sep = 1.05
        omega = np.sqrt((mass[0] + mass[1]) / sep**3)
        vel = np.zeros((3, 2), dtype=np.float64)
        vel[0] = np.array([0.0, -omega * 0.45])
        vel[1] = np.array([0.0, omega * 0.60])
        planet_r = 1.55
        planet_v = np.sqrt((mass[0] + mass[1]) / planet_r)
        vel[2] = np.array([-planet_v, 0.0])
        com_v = np.sum(mass[:, None] * vel, axis=0) / np.sum(mass)
        vel -= com_v
        return pos, vel, mass, ["α", "β", "p"]
    raise ValueError(f"unknown orbital preset {preset!r}; choose one of: figure8, solar, binary")


def _resize_bodies(
    pos: np.ndarray,
    vel: np.ndarray,
    mass: np.ndarray,
    names: list[str],
    bodies: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if bodies < 2:
        raise ValueError("bodies must be at least 2")
    if bodies == len(mass):
        return pos, vel, mass, names
    if bodies < len(mass):
        return pos[:bodies], vel[:bodies], mass[:bodies], names[:bodies]
    rng = np.random.default_rng(seed)
    extra = bodies - len(mass)
    host = float(np.max(np.linalg.norm(pos, axis=1)) + 0.55)
    add_pos = []
    add_vel = []
    add_mass = []
    add_names = []
    for i in range(extra):
        radius = host + 0.35 * i
        phase = float(rng.uniform(0, 2 * np.pi))
        add_pos.append(radius * np.array([np.cos(phase), np.sin(phase)]))
        speed = np.sqrt(max(mass[0], 1.0) / radius)
        add_vel.append(speed * np.array([-np.sin(phase), np.cos(phase)]))
        add_mass.append(0.05)
        add_names.append(f"x{i + 1}")
    pos = np.vstack([pos, np.asarray(add_pos)])
    vel = np.vstack([vel, np.asarray(add_vel)])
    mass = np.concatenate([mass, np.asarray(add_mass)])
    names = names + add_names
    com_v = np.sum(mass[:, None] * vel, axis=0) / np.sum(mass)
    vel = vel - com_v
    return pos, vel, mass, names


def _min_separation(pos: np.ndarray) -> float:
    n = len(pos)
    best = 1e9
    for i in range(n):
        for j in range(i + 1, n):
            best = min(best, float(np.linalg.norm(pos[i] - pos[j])))
    return best


def _mix(
    a: tuple[float, float, float], b: tuple[float, float, float], t: float
) -> tuple[float, float, float]:
    t = float(np.clip(t, 0.0, 1.0))
    return tuple(float((1 - t) * x + t * y) for x, y in zip(a, b, strict=True))
