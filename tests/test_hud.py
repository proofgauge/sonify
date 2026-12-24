from __future__ import annotations

import numpy as np

from sonify.hud import draw_hud
from sonify.sims import create_simulation
from sonify.themes import get_theme


def test_hud_changes_frame_and_keeps_shape() -> None:
    sim = create_simulation("fourier", 320, 180, "emerald", preset="heart")
    sim.step(1.0 / 30.0)
    frame = sim.render()
    painted = draw_hud(
        frame,
        get_theme("emerald"),
        sim.title,
        sim.telemetry(),
        formula=sim.formula,
    )
    assert painted.shape == frame.shape
    assert painted.dtype == np.uint8
    assert not np.array_equal(painted, frame)
    # Title bar occupies the top strip.
    assert painted[:12].mean() != frame[:12].mean()


def test_hud_themes() -> None:
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    for name in ("obsidian", "blueprint", "solar", "emerald"):
        out = draw_hud(frame, get_theme(name), "Title", {"step": "00001"}, formula="x = 1")
        assert out.shape == frame.shape
        assert out.max() > 0


def test_hud_wraps_long_telemetry() -> None:
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    telemetry = {
        "step": "00090",
        "preset": "star",
        "harmonics": "72",
        "freq": "440.0 Hz",
        "phase": "0.500",
        "scale": "pentatonic",
        "root": "A3",
        "synth": "sine",
    }
    painted = draw_hud(frame, get_theme("obsidian"), "Fourier Epicycles", telemetry, formula="z(t)")
    short = draw_hud(
        frame,
        get_theme("obsidian"),
        "Fourier Epicycles",
        {"step": "00090"},
        formula="z(t)",
    )
    assert painted.shape == frame.shape
    assert painted[-48:].mean() > short[-48:].mean()
