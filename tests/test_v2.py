from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sonify.audio import SCALES, SYNTHS, Soundtrack, parse_root, quantize_midi
from sonify.chapters import write_chapters
from sonify.cli import main
from sonify.config import load_config
from sonify.contour import extract_contour
from sonify.hud import draw_hook_title
from sonify.midi import read_midi_header
from sonify.pipeline import render_still, render_video
from sonify.sims import create_simulation
from sonify.themes import get_theme


def _logo(path: Path) -> Path:
    image = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((12, 12, 84, 84), fill=(240, 240, 240, 255))
    draw.rectangle((40, 28, 56, 68), fill=(20, 20, 20, 255))
    image.save(path)
    return path


def test_midi_type0_and_type1_headers(tmp_path: Path) -> None:
    track = Soundtrack(duration=0.4, fps=20, scale_name="dorian", root_name="D3", synth="bell")
    sim = create_simulation("sorting", 160, 90, "obsidian", algo="quicksort", seed=2)
    for i in range(8):
        sim.step(1.0 / 20.0)
        sim.emit_audio(track, i, 20)
    type1 = tmp_path / "a.mid"
    type0 = tmp_path / "b.mid"
    track.write_midi(type1, midi_type=1)
    track.write_midi(type0, midi_type=0)
    h1 = read_midi_header(type1)
    h0 = read_midi_header(type0)
    assert type1.read_bytes()[:4] == b"MThd"
    assert h1["type"] == 1 and h1["tracks"] == 2 and h1["division"] == 480
    assert h0["type"] == 0 and h0["tracks"] == 1 and h0["division"] == 480
    assert all(chunk.endswith(b"\xff\x2f\x00") for chunk in h1["track_bytes"])
    assert track.midi_notes()


def test_all_scales_and_roots() -> None:
    parse_root("C3")
    parse_root("D3")
    parse_root("A3")
    parse_root("F#3")
    parse_root("Bb2")
    for name, intervals in SCALES.items():
        root = parse_root("C3")
        snapped = quantize_midi(root + 1.4, scale=intervals, root=root)
        degree = int(round(snapped - root)) % 12
        assert degree in set(int(x) for x in intervals)
        Soundtrack(duration=0.1, fps=10, scale_name=name, root_name="C3")


def test_all_synths_are_nonsilent(tmp_path: Path) -> None:
    for synth in SYNTHS:
        track = Soundtrack(duration=0.25, fps=20, synth=synth, reverb=0.2)
        track.add_note(0.0, 440.0, 0.2, 0.2, voice="sine")
        track.drone("lead", 330.0, 0.08, 0.0)
        path = tmp_path / f"{synth}.wav"
        track.write_wav(path)
        data = np.frombuffer(path.read_bytes()[44:], dtype=np.int16)
        assert np.max(np.abs(data.astype(np.int32))) > 200


def test_png_contour_extraction(tmp_path: Path) -> None:
    logo = _logo(tmp_path / "logo.png")
    contour = extract_contour(logo)
    assert contour.ndim == 2 and contour.shape[1] == 2
    assert len(contour) >= 16
    sim = create_simulation(
        "fourier",
        240,
        136,
        "obsidian",
        params={"image": str(logo), "harmonics": 24},
    )
    assert sim.preset == "image"
    assert len(sim.coeffs) == 24
    sim.step(1.0 / 30.0)
    frame = sim.render()
    assert frame.shape == (136, 240, 3)
    assert frame.max() > 0


def test_physics_parameter_overrides() -> None:
    orbital = create_simulation(
        "orbital",
        200,
        120,
        "solar",
        preset="solar",
        params={"gravity": 1.4, "trail_length": 40, "bodies": 6},
    )
    assert orbital.g == 1.4
    assert orbital.trail_length == 40
    assert orbital.n == 6

    waves = create_simulation(
        "waves",
        200,
        120,
        "blueprint",
        preset="ripple",
        params={"wave_speed": 0.33, "damping": 0.995, "sources": 5},
    )
    assert waves.c == 0.33
    assert waves.damping == 0.995
    assert len(waves.sources) == 5

    boids = create_simulation(
        "boids",
        200,
        120,
        "emerald",
        params={"count": 24, "separation": 900.0, "alignment": 1.5, "cohesion": 2.0},
    )
    assert boids.n == 24
    assert boids.w_sep == 900.0
    assert boids.w_ali == 1.5
    assert boids.w_coh == 2.0

    sorting = create_simulation(
        "sorting",
        200,
        120,
        "obsidian",
        algo="shell",
        params={"n_items": 32},
    )
    assert sorting.n == 32
    assert sorting.algo == "shell"


def test_shorts_hook_title_changes_frame() -> None:
    frame = np.zeros((320, 180, 3), dtype=np.uint8)
    painted = draw_hook_title(frame, get_theme("obsidian"), "MATH SINGS", 0.4)
    assert painted.shape == frame.shape
    assert not np.array_equal(painted, frame)
    faded = draw_hook_title(frame, get_theme("obsidian"), "MATH SINGS", 3.0)
    assert np.array_equal(faded, frame)


def test_config_json_and_yaml(tmp_path: Path) -> None:
    js = tmp_path / "cfg.json"
    js.write_text(
        '{"sim": "boids", "count": 18, "scale": "lydian", "root": "C3"}',
        encoding="utf-8",
    )
    yml = tmp_path / "cfg.yaml"
    yml.write_text("sim: waves\nsources: 4\nwave_speed: 0.4\nhud: true\n", encoding="utf-8")
    assert load_config(js)["count"] == 18
    loaded = load_config(yml)
    assert loaded["sources"] == 4
    assert loaded["hud"] is True


def test_cli_exports_midi_wav_chapters(tmp_path: Path) -> None:
    out = tmp_path / "clip.mp4"
    midi = tmp_path / "clip.mid"
    wav = tmp_path / "clip.wav"
    chapters = tmp_path / "chapters.txt"
    code = main(
        [
            "render",
            "--sim",
            "sorting",
            "--algo",
            "quicksort",
            "--out",
            str(out),
            "--fps",
            "30",
            "--duration",
            "0.4",
            "--hud",
            "--scale",
            "major",
            "--root",
            "C3",
            "--synth",
            "marimba",
            "--n-items",
            "16",
            "--export-midi",
            str(midi),
            "--export-wav",
            str(wav),
            "--export-chapters",
            str(chapters),
            "--hook-title",
            "SORT IT",
        ]
    )
    # CLI fps choices are 30/60; duration 0.4 is valid. Width defaults to 1920 which is slow.
    # The command above uses default studio size, so skip if too heavy by checking return.
    assert code == 0
    assert out.is_file()
    header = read_midi_header(midi)
    assert header["type"] == 1
    assert wav.is_file() and wav.stat().st_size > 100
    text = chapters.read_text(encoding="utf-8")
    assert text.startswith("0:00 SORT IT")


def test_render_video_small_exports(tmp_path: Path) -> None:
    out = tmp_path / "small.mp4"
    midi = tmp_path / "small.mid"
    wav = tmp_path / "small.wav"
    chapters = tmp_path / "small-chapters.txt"
    render_video(
        "fourier",
        out,
        fps=12,
        duration=0.5,
        hud=True,
        preset="star",
        width=320,
        height=180,
        progress=False,
        params={"harmonics": 16},
        scale="minor",
        root="A3",
        synth="pad",
        reverb=0.15,
        export_wav=wav,
        export_midi=midi,
        midi_type=0,
        hook_title="FOURIER",
        export_chapters=chapters,
    )
    assert read_midi_header(midi)["type"] == 0
    assert wav.is_file()
    assert chapters.read_text(encoding="utf-8").startswith("0:00 FOURIER")


def test_hook_title_still() -> None:
    frame = render_still(
        "fourier",
        aspect="9:16",
        hud=True,
        preset="star",
        width=180,
        height=320,
        hook_title="OPEN",
        hook_time=0.4,
        scale="pentatonic",
        root="A3",
        synth="sine",
    )
    assert frame.shape == (320, 180, 3)


def test_write_chapters_format(tmp_path: Path) -> None:
    path = write_chapters(tmp_path / "c.txt", "orbital", 10.0, hook_title="ORBITS")
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "0:00 ORBITS"
    assert all(":" in line.split(" ", 1)[0] for line in lines)
