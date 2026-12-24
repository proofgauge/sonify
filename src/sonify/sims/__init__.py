"""Simulation registry."""

from __future__ import annotations

from sonify.sims.base import Simulation
from sonify.sims.boids import BoidsSim
from sonify.sims.fourier import FourierSim
from sonify.sims.orbital import OrbitalSim
from sonify.sims.pendulum import PendulumSim
from sonify.sims.sorting import SortingSim
from sonify.sims.waves import WavesSim

SIMS = {
    "fourier": FourierSim,
    "pendulum": PendulumSim,
    "orbital": OrbitalSim,
    "waves": WavesSim,
    "boids": BoidsSim,
    "sorting": SortingSim,
}

SIM_ALIASES = {
    "nbody": "orbital",
    "wave": "waves",
    "sort": "sorting",
}

PRESETS = {
    "fourier": ("treble", "star", "heart", "spiral"),
    "pendulum": ("double",),
    "orbital": ("figure8", "solar", "binary"),
    "waves": ("doubleslit", "ripple", "cavity"),
    "boids": ("flock",),
    "sorting": ("quicksort", "mergesort", "heapsort", "radix", "shell"),
}


def resolve_sim_name(name: str) -> str:
    key = name.strip().lower()
    key = SIM_ALIASES.get(key, key)
    if key not in SIMS:
        known = ", ".join([*SIMS, *SIM_ALIASES])
        raise ValueError(f"unknown simulation {name!r}; choose one of: {known}")
    return key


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
    name = resolve_sim_name(name)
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
