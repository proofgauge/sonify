"""Frame loop that renders a simulation, synthesizes audio, and muxes MP4."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

from sonify.audio import Soundtrack
from sonify.hud import draw_hud
from sonify.mux import FrameWriter, even, mux_av
from sonify.sims import create_simulation

ASPECTS = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
}


def resolve_size(
    aspect: str, width: int | None = None, height: int | None = None
) -> tuple[int, int]:
    if width and height:
        return even(width), even(height)
    if aspect not in ASPECTS:
        raise ValueError("aspect must be 16:9 or 9:16")
    w, h = ASPECTS[aspect]
    if width:
        w = even(width)
        h = even(int(round(w * (9 / 16 if aspect == "16:9" else 16 / 9))))
    return even(w), even(h)


def render_video(
    sim_name: str,
    out_path: str | Path,
    aspect: str = "16:9",
    fps: int = 30,
    duration: float = 10.0,
    theme: str = "obsidian",
    hud: bool = False,
    preset: str | None = None,
    path: str | None = None,
    algo: str | None = None,
    seed: int = 7,
    width: int | None = None,
    height: int | None = None,
    progress: bool = True,
) -> Path:
    if fps not in (30, 60) and fps > 0:
        # Allow test fps values while documenting 30/60 as the studio defaults.
        pass
    if fps <= 0:
        raise ValueError("fps must be positive")
    if duration <= 0:
        raise ValueError("duration must be positive")
    frame_w, frame_h = resolve_size(aspect, width, height)
    sim = create_simulation(
        sim_name,
        frame_w,
        frame_h,
        theme,
        preset=preset,
        path=path,
        algo=algo,
        seed=seed,
    )
    n_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / float(fps)
    soundtrack = Soundtrack(duration=n_frames / float(fps), fps=fps)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="sonify-") as tmp:
        silent = Path(tmp) / "video.mp4"
        wav = Path(tmp) / "audio.wav"
        writer = FrameWriter(silent, frame_w, frame_h, fps)
        try:
            for i in range(n_frames):
                sim.step(dt)
                frame = sim.render()
                if hud:
                    frame = draw_hud(
                        frame,
                        sim.theme,
                        sim.title,
                        sim.telemetry(),
                        formula=sim.formula,
                    )
                sim.emit_audio(soundtrack, i, fps)
                writer.write(frame)
                if progress and (i % max(1, fps) == 0 or i == n_frames - 1):
                    pct = 100.0 * (i + 1) / n_frames
                    print(
                        f"\rrender {sim_name}  {i + 1}/{n_frames}  {pct:5.1f}%",
                        end="",
                        file=sys.stderr,
                    )
            if progress:
                print(file=sys.stderr)
        finally:
            writer.close()
        soundtrack.write_wav(wav)
        mux_av(silent, wav, out)
    return out


def render_still(
    sim_name: str,
    aspect: str = "16:9",
    theme: str = "obsidian",
    hud: bool = False,
    preset: str | None = None,
    path: str | None = None,
    algo: str | None = None,
    seed: int = 7,
    width: int | None = None,
    height: int | None = None,
) -> np.ndarray:
    frame_w, frame_h = resolve_size(aspect, width, height)
    sim = create_simulation(
        sim_name,
        frame_w,
        frame_h,
        theme,
        preset=preset,
        path=path,
        algo=algo,
        seed=seed,
    )
    sim.showcase()
    frame = sim.render()
    if hud:
        frame = draw_hud(frame, sim.theme, sim.title, sim.telemetry(), formula=sim.formula)
    return frame
