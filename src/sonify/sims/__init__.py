"""Simulation registry."""

from __future__ import annotations

from sonify.sims.base import Simulation
from sonify.sims.boids import BoidsSim
from sonify.sims.fourier import FourierSim
from sonify.sims.orbital import OrbitalSim
from sonify.sims.sorting import SortingSim
from sonify.sims.waves import WavesSim

SIMS = {
    "fourier": FourierSim,
    "orbital": OrbitalSim,
    "waves": WavesSim,
    "boids": BoidsSim,
    "sorting": SortingSim,
}

PRESETS = {
    "fourier": ("treble", "star", "heart", "spiral"),
    "orbital": ("figure8", "solar", "binary"),
    "waves": ("doubleslit", "ripple", "cavity"),
    "boids": ("flock",),
    "sorting": ("quicksort", "mergesort", "heapsort", "radix", "shell"),
}


def create_simulation(
    name: str,
    width: int,
    height: int,
    theme_name: str,
    preset: str | None = None,
    path: str | None = None,
    algo: str | None = None,
    seed: int = 7,
    params: dict | None = None,
) -> Simulation:
    if name not in SIMS:
        known = ", ".join(SIMS)
        raise ValueError(f"unknown simulation {name!r}; choose one of: {known}")
    cls = SIMS[name]
    return cls(
        width=width,
        height=height,
        theme_name=theme_name,
        preset=preset,
        path=path,
        algo=algo,
        seed=seed,
        params=params,
    )
