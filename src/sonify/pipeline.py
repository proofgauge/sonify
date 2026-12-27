"""Frame loop that renders a simulation, synthesizes audio, and muxes MP4."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

from sonify._output import check_outputs, staged_outputs
from sonify.audio import Soundtrack
from sonify.chapters import write_chapters
from sonify.hud import draw_hook_title, draw_hud
from sonify.mux import FrameWriter, even, mux_av
from sonify.sims import create_simulation, resolve_sim_name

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
    params: dict | None = None,
    scale: str = "pentatonic",
    root: str = "A3",
    synth: str = "sine",
    reverb: float = 0.0,
    export_wav: str | Path | None = None,
    export_midi: str | Path | None = None,
    midi_type: int = 1,
    hook_title: str | None = None,
    export_chapters: str | Path | None = None,
    *,
    config_path: str | Path | None = None,
) -> Path:
    if fps <= 0:
        raise ValueError("fps must be positive")
    if duration <= 0:
        raise ValueError("duration must be positive")
    out = Path(out_path)
    image = (params or {}).get("image")
    inputs = tuple(Path(p) for p in (config_path, path, image) if p)
    sidecars = tuple(Path(p) for p in (export_wav, export_midi, export_chapters) if p)
    # Check the full set before simulation, and publish the main video last.
    outputs = (*sidecars, out)
    check_outputs(outputs, inputs)
    sim_name = resolve_sim_name(sim_name)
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
        params=params,
    )
    n_frames = max(1, int(round(duration * fps)))
    dt = 1.0 / float(fps)
    soundtrack = Soundtrack(
        duration=n_frames / float(fps),
        fps=fps,
        scale_name=scale,
        root_name=root,
        synth=synth,
        reverb=reverb,
    )
    with (
        tempfile.TemporaryDirectory(prefix="sonify-") as tmp,
        staged_outputs(outputs, inputs=inputs) as staged,
    ):
        silent = Path(tmp) / "video.mp4"
        wav = Path(tmp) / "audio.wav"
        with FrameWriter(silent, frame_w, frame_h, fps) as writer:
            for i in range(n_frames):
                sim.step(dt)
                frame = sim.render()
                telemetry = dict(sim.telemetry())
                if hud:
                    telemetry.update(
                        {
                            "scale": scale,
                            "root": root,
                            "synth": synth,
                        }
                    )
                    frame = draw_hud(
                        frame,
                        sim.theme,
                        sim.title,
                        telemetry,
                        formula=sim.formula,
                    )
                if hook_title:
                    frame = draw_hook_title(frame, sim.theme, hook_title, i / float(fps))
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
        soundtrack.write_wav(wav)
        mux_av(silent, wav, staged[out])
        if export_wav:
            soundtrack.write_wav(staged[Path(export_wav)])
        if export_midi:
            soundtrack.write_midi(staged[Path(export_midi)], midi_type=midi_type)
        if export_chapters:
            write_chapters(
                staged[Path(export_chapters)], sim_name, soundtrack.duration, hook_title
            )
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
    params: dict | None = None,
    hook_title: str | None = None,
    hook_time: float = 0.4,
    scale: str | None = None,
    root: str | None = None,
    synth: str | None = None,
) -> np.ndarray:
    sim_name = resolve_sim_name(sim_name)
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
        params=params,
    )
    sim.showcase()
    frame = sim.render()
    if hud:
        telemetry = dict(sim.telemetry())
        if scale:
            telemetry["scale"] = scale
        if root:
            telemetry["root"] = root
        if synth:
            telemetry["synth"] = synth
        frame = draw_hud(frame, sim.theme, sim.title, telemetry, formula=sim.formula)
    if hook_title:
        frame = draw_hook_title(frame, sim.theme, hook_title, hook_time)
    return frame
