"""Reynolds flocking with luminous trails and pentatonic swarm tones."""

from __future__ import annotations

import numpy as np

from sonify.audio import Soundtrack
from sonify.sims.base import Simulation


class BoidsSim(Simulation):
    title = "Boids Flocking"
    formula = "v ← v + ws sep + wa ali + wc coh"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.preset = self.preset or "flock"
        rng = np.random.default_rng(self.seed)
        default_n = 140 if min(self.width, self.height) < 800 else 200
        self.n = int(self.param("count", default_n))
        if self.n < 2:
            raise ValueError("count must be at least 2")
        self.w_sep = float(self.param("separation", 1400.0))
        self.w_ali = float(self.param("alignment", 3.6))
        self.w_coh = float(self.param("cohesion", 3.4))
        self.pos = rng.uniform([0, 0], [self.width, self.height], size=(self.n, 2))
        angle = rng.uniform(0, 2 * np.pi, size=self.n)
        speed = rng.uniform(40, 90, size=self.n)
        self.vel = np.stack([np.cos(angle) * speed, np.sin(angle) * speed], axis=1)
        self.trails: list[list[tuple[float, float]]] = [[] for _ in range(self.n)]
        self.pred = np.array([self.width * 0.2, self.height * 0.3], dtype=np.float64)
        self.attract = np.array([self.width * 0.7, self.height * 0.6], dtype=np.float64)
        self.mean_speed = float(np.mean(speed))
        self.cohesion_radius = 0.14 * min(self.width, self.height)
        self.separation_radius = 0.026 * min(self.width, self.height)

    def step(self, dt: float) -> None:
        self.time += dt
        self.step_index += 1
        w, h = self.width, self.height
        self.pred = np.array(
            [
                w * (0.5 + 0.38 * np.cos(self.time * 0.7)),
                h * (0.5 + 0.32 * np.sin(self.time * 0.9)),
            ]
        )
        self.attract = np.array(
            [
                w * (0.5 + 0.28 * np.sin(self.time * 0.45)),
                h * (0.5 + 0.24 * np.cos(self.time * 0.38)),
            ]
        )
        sep_r = self.separation_radius
        coh_r = self.cohesion_radius
        acc = np.zeros_like(self.vel)
        # Spatial hash
        cell = max(coh_r, 8.0)
        buckets: dict[tuple[int, int], list[int]] = {}
        keys = np.floor(self.pos / cell).astype(int)
        for i, (cx, cy) in enumerate(keys):
            buckets.setdefault((int(cx), int(cy)), []).append(i)
        for i in range(self.n):
            cx, cy = int(keys[i, 0]), int(keys[i, 1])
            neighbors: list[int] = []
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    neighbors.extend(buckets.get((cx + ox, cy + oy), []))
            if not neighbors:
                continue
            idx = np.array(neighbors, dtype=np.int32)
            delta = self.pos[idx] - self.pos[i]
            dist = np.linalg.norm(delta, axis=1) + 1e-6
            sep_mask = (dist < sep_r) & (idx != i)
            coh_mask = (dist < coh_r) & (idx != i)
            if np.any(sep_mask):
                acc[i] -= (
                    np.sum(delta[sep_mask] / dist[sep_mask, None] ** 2, axis=0) * self.w_sep
                )
            if np.any(coh_mask):
                center = np.mean(self.pos[idx[coh_mask]], axis=0)
                acc[i] += (center - self.pos[i]) * self.w_coh
                avg_v = np.mean(self.vel[idx[coh_mask]], axis=0)
                acc[i] += (avg_v - self.vel[i]) * self.w_ali
        # Predator flee + attractor seek
        dpred = self.pos - self.pred
        dp = np.linalg.norm(dpred, axis=1, keepdims=True) + 1e-6
        flee = np.clip(90.0 / dp, 0.0, 8.0)
        acc += dpred / dp * flee * 220.0
        datt = self.attract - self.pos
        da = np.linalg.norm(datt, axis=1, keepdims=True) + 1e-6
        acc += datt / da * 28.0
        # Soft walls
        margin = 36.0
        acc[:, 0] += np.where(self.pos[:, 0] < margin, 180.0, 0.0)
        acc[:, 0] -= np.where(self.pos[:, 0] > w - margin, 180.0, 0.0)
        acc[:, 1] += np.where(self.pos[:, 1] < margin, 180.0, 0.0)
        acc[:, 1] -= np.where(self.pos[:, 1] > h - margin, 180.0, 0.0)

        self.vel += acc * dt
        speed = np.linalg.norm(self.vel, axis=1, keepdims=True) + 1e-6
        max_speed = 140.0
        min_speed = 36.0
        self.vel *= np.clip(speed, min_speed, max_speed) / speed
        self.pos += self.vel * dt
        self.pos[:, 0] = np.clip(self.pos[:, 0], 2, w - 3)
        self.pos[:, 1] = np.clip(self.pos[:, 1], 2, h - 3)
        self.mean_speed = float(np.mean(np.linalg.norm(self.vel, axis=1)))
        for i in range(self.n):
            self.trails[i].append((float(self.pos[i, 0]), float(self.pos[i, 1])))
            if len(self.trails[i]) > 28:
                self.trails[i] = self.trails[i][-28:]

    def render(self) -> np.ndarray:
        canvas = self._canvas(stars=True, grid=self.theme_name == "blueprint")
        canvas.stamp_disk(
            float(self.attract[0]),
            float(self.attract[1]),
            7.0,
            self.theme.accent,
            intensity=0.55,
            glow=18.0,
        )
        canvas.stamp_disk(
            float(self.pred[0]),
            float(self.pred[1]),
            8.0,
            self.theme.accent2,
            intensity=0.9,
            glow=16.0,
        )
        speeds = np.linalg.norm(self.vel, axis=1)
        smax = max(float(np.max(speeds)), 1e-6)
        for i in range(self.n):
            trail = self.trails[i]
            heading = self.vel[i] / (speeds[i] + 1e-6)
            color = _mix(self.theme.accent, self.theme.trail, float(speeds[i] / smax))
            if len(trail) >= 2:
                canvas.stamp_polyline(
                    np.asarray(trail, dtype=np.float32),
                    color,
                    thickness=1.45,
                    intensity=0.85,
                    glow=4.0,
                )
            x, y = float(self.pos[i, 0]), float(self.pos[i, 1])
            canvas.stamp_disk(x, y, 2.1, self.theme.ink, intensity=1.05, glow=4.2)
            canvas.stamp_segment(
                x,
                y,
                x + heading[0] * 11.0,
                y + heading[1] * 11.0,
                color,
                thickness=1.25,
                intensity=0.95,
                glow=2.4,
            )
        return self._finish(canvas)

    def telemetry(self) -> dict[str, str]:
        return {
            "step": f"{self.step_index:05d}",
            "boids": str(self.n),
            "speed": f"{self.mean_speed:0.1f}",
            "energy": f"{0.5 * self.mean_speed ** 2:0.0f}",
        }

    def emit_audio(self, soundtrack: Soundtrack, frame: int, fps: int) -> None:
        t = frame / float(fps)
        centroid = np.mean(self.pos, axis=0)
        pan = float(np.clip((centroid[0] / self.width) * 2 - 1, -1, 1))
        hz = soundtrack.value_hz(self.mean_speed, 36.0, 140.0, 55, 79)
        soundtrack.drone("swarm", hz, amp=0.055, pan=pan)
        soundtrack.drone("swarm5", hz * 1.5, amp=0.03, pan=-pan)
        if frame % max(1, fps // 5) == 0:
            soundtrack.add_note(
                t,
                hz * 2.0,
                duration=0.35,
                amp=0.05,
                pan=pan * 0.7,
                voice="chime",
            )

    def showcase(self) -> None:
        for _ in range(70):
            self.step(1.0 / 30.0)


def _mix(
    a: tuple[float, float, float], b: tuple[float, float, float], t: float
) -> tuple[float, float, float]:
    t = float(np.clip(t, 0.0, 1.0))
    return tuple(float((1 - t) * x + t * y) for x, y in zip(a, b, strict=True))
