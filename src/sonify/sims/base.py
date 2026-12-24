"""Shared simulation interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from sonify.audio import Soundtrack
from sonify.canvas import Canvas
from sonify.themes import Theme, get_theme


class Simulation(ABC):
    title: str = "Simulation"
    formula: str = ""

    def __init__(
        self,
        width: int,
        height: int,
        theme_name: str,
        preset: str | None = None,
        path: str | None = None,
        algo: str | None = None,
        seed: int = 7,
        params: dict | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.theme: Theme = get_theme(theme_name)
        self.theme_name = theme_name
        self.preset = preset
        self.path = path
        self.algo = algo
        self.seed = seed
        self.params = dict(params or {})
        self.step_index = 0
        self.time = 0.0

    def param(self, key: str, default):
        value = self.params.get(key, default)
        return default if value is None else value

    @abstractmethod
    def step(self, dt: float) -> None:
        raise NotImplementedError

    @abstractmethod
    def render(self) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def telemetry(self) -> dict[str, str]:
        raise NotImplementedError

    def emit_audio(self, soundtrack: Soundtrack, frame: int, fps: int) -> None:
        """Record frame-accurate audio events. Default is silence."""
        return None

    def showcase(self) -> None:
        """Advance to a visually representative state for gallery stills."""
        for _ in range(24):
            self.step(1.0 / 30.0)

    def _canvas(self, stars: bool = True, grid: bool = False) -> Canvas:
        canvas = Canvas(self.width, self.height, self.theme)
        canvas.fill_background(stars=stars, grid=grid)
        return canvas

    def _finish(self, canvas: Canvas) -> np.ndarray:
        canvas.bloom()
        canvas.vignette()
        return canvas.tonemap_u8()
