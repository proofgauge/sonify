from __future__ import annotations

import numpy as np
import pytest

from sonify.sims import SIMS, create_simulation

SIM_CASES = [
    ("fourier", "treble", None),
    ("fourier", "star", None),
    ("fourier", "heart", None),
    ("fourier", "spiral", None),
    ("orbital", "figure8", None),
    ("orbital", "solar", None),
    ("orbital", "binary", None),
    ("waves", "doubleslit", None),
    ("waves", "ripple", None),
    ("waves", "cavity", None),
    ("boids", "flock", None),
    ("sorting", "quicksort", "quicksort"),
    ("sorting", "mergesort", "mergesort"),
    ("sorting", "heapsort", "heapsort"),
    ("sorting", "radix", "radix"),
    ("sorting", "shell", "shell"),
    ("pendulum", "double", None),
    ("nbody", "figure8", None),
    ("wave", "ripple", None),
    ("sort", "quicksort", "quicksort"),
]


@pytest.mark.parametrize("name,preset,algo", SIM_CASES)
def test_simulation_steps_and_renders(name: str, preset: str, algo: str | None) -> None:
    sim = create_simulation(
        name,
        width=320,
        height=180,
        theme_name="obsidian",
        preset=preset,
        algo=algo,
        seed=3,
    )
    sim.step(1.0 / 30.0)
    sim.step(1.0 / 30.0)
    frame = sim.render()
    assert frame.shape == (180, 320, 3)
    assert frame.dtype == np.uint8
    assert int(frame.max()) > 0
    telemetry = sim.telemetry()
    assert "step" in telemetry
    assert sim.title
    assert sim.formula


def test_all_simulations_registered() -> None:
    assert set(SIMS) == {"fourier", "pendulum", "orbital", "waves", "boids", "sorting"}


def test_unknown_simulation_raises() -> None:
    with pytest.raises(ValueError):
        create_simulation("plasma", 64, 64, "obsidian")
