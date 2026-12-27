"""Regression checks for render destinations. Only silent synthetic input is used."""

import json
import shutil
import wave
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sonify import gallery, mux, pipeline
from sonify._output import staged_outputs
from sonify.chapters import write_chapters
from sonify.cli import main
from sonify.midi import write_midi

OUTPUTS = ("out_path", "export_wav", "export_midi", "export_chapters")


def fail_if_started(*args, **kwargs):
    pytest.fail("Unsafe paths should be rejected before rendering")


@pytest.mark.parametrize("flag", ["--out", "--export-wav", "--export-midi", "--export-chapters"])
@pytest.mark.parametrize("source", ["plan.json", "points.txt", "outline.png"])
def test_merged_config_protects_all_sources(tmp_path, monkeypatch, capsys, flag, source):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pipeline, "create_simulation", fail_if_started)
    plan = {"sim": "fourier", "out": "clip.mp4", "path": "points.txt", "image": "outline.png"}
    Path("plan.json").write_text(json.dumps(plan), encoding="utf-8")
    Path("points.txt").write_text("0 0\n1 1\n", encoding="utf-8")
    Image.new("RGB", (8, 8)).save("outline.png")
    target = Path("alias")
    target.hardlink_to(source)
    before = target.read_bytes()
    assert main(["render", "--config", "plan.json", flag, str(target)]) == 1
    assert "separate" in capsys.readouterr().err
    assert target.samefile(source) and target.read_bytes() == before
    assert not Path("clip.mp4").exists()


@pytest.mark.parametrize(("left", "right"), list(combinations(OUTPUTS, 2)))
def test_even_missing_outputs_must_be_distinct(tmp_path, monkeypatch, left, right):
    monkeypatch.setattr(pipeline, "create_simulation", fail_if_started)
    paths = {name: tmp_path / name for name in OUTPUTS}
    paths[right] = tmp_path / "sub" / ".." / paths[left].name
    with pytest.raises(ValueError, match="separate"):
        pipeline.render_video("waves", **paths)
    assert not list(tmp_path.iterdir())


def test_outputs_through_linked_parent_are_checked_before_creation(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "create_simulation", fail_if_started)
    parent = tmp_path / "alias"
    try:
        parent.symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("Directory links unavailable")
    clip = tmp_path / "new.mp4"
    with pytest.raises(ValueError, match="separate"):
        pipeline.render_video("waves", clip, export_chapters=parent / clip.name)
    assert not clip.exists()


def test_recheck_catches_an_alias_created_during_render(tmp_path):
    source = tmp_path / "plan.json"
    clip = tmp_path / "out.mp4"
    text = tmp_path / "chapters.txt"
    source.write_bytes(b"source")
    clip.write_bytes(b"approved")
    with (
        pytest.raises(ValueError, match="separate"),
        staged_outputs((clip, text), inputs=(source,)) as files,
    ):
        for path in files.values():
            path.write_bytes(b"complete")
        text.hardlink_to(source)
    assert source.read_bytes() == b"source" and text.samefile(source)
    assert clip.read_bytes() == b"approved"
    assert set(tmp_path.iterdir()) == {source, clip, text}


def test_output_cannot_be_a_sidecar_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "create_simulation", fail_if_started)
    clip = tmp_path / "clip.mp4"
    with pytest.raises(ValueError, match="separate"):
        pipeline.render_video("waves", clip, export_chapters=clip / "list.txt")
    assert not clip.exists()


@pytest.mark.parametrize("which", [0, 1])
def test_mux_rejects_alias_of_either_input(tmp_path, monkeypatch, which):
    monkeypatch.setattr(mux, "require_ffmpeg", fail_if_started)
    sources = (tmp_path / "video.mp4", tmp_path / "audio.wav")
    for source in sources:
        source.write_bytes(b"input")
    target = tmp_path / "output.mp4"
    target.hardlink_to(sources[which])
    with pytest.raises(ValueError, match="separate"):
        mux.mux_av(*sources, target)
    assert target.samefile(sources[which]) and target.read_bytes() == b"input"


def test_incomplete_chapters_preserve_existing_bytes(tmp_path, monkeypatch):
    old = tmp_path / "chapter list.txt"
    old.write_bytes(b"approved")

    def full_disk(path, *args, **kwargs):
        path.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", full_disk)
    with pytest.raises(OSError, match="disk full"):
        write_chapters(old, "waves", 600, "Opening" * 40)
    assert old.read_bytes() == b"approved"
    assert list(tmp_path.iterdir()) == [old]


def test_short_metadata_write_keeps_previous_file(tmp_path, monkeypatch):
    old = tmp_path / "empty.mid"
    old.write_bytes(b"approved")
    write = Path.write_bytes
    monkeypatch.setattr(Path, "write_bytes", lambda p, data: write(p, data[:4]))
    with pytest.raises(OSError, match="Incomplete"):
        write_midi(old, [], duration=0.1)
    assert old.read_bytes() == b"approved"


def test_validate_every_file_before_replacing_first(tmp_path):
    first, second = tmp_path / "text.txt", tmp_path / "clip.mp4"
    first.write_bytes(b"approved")
    with pytest.raises(RuntimeError, match="No data"), staged_outputs((first, second)) as files:
        files[first].write_bytes(b"complete")
        files[second].touch()
    assert first.read_bytes() == b"approved"
    assert list(tmp_path.iterdir()) == [first]


def test_proof_sheet_protects_logo_and_gallery_survives_failed_save(tmp_path, monkeypatch):
    logo = tmp_path / "logo.png"
    Image.new("RGB", (8, 8)).save(logo)
    before = logo.read_bytes()
    with pytest.raises(ValueError, match="separate"):
        gallery.render_v2_proof_sheet(logo, logo)

    def interrupted(image, path, **kwargs):
        Path(path).write_bytes(b"partial")
        raise OSError("interrupted")

    monkeypatch.setattr(Image.Image, "save", interrupted)
    monkeypatch.setattr(gallery, "PANELS", [])
    with pytest.raises(OSError, match="interrupted"):
        gallery.render_gallery(logo, width=320, height=240)
    assert logo.read_bytes() == before


class SilentFrame:
    def step(self, dt):
        pass

    def render(self):
        return np.zeros((36, 64, 3), dtype=np.uint8)

    def telemetry(self):
        return {}

    def emit_audio(self, *args):
        pass


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_render_preserves_whole_set_on_late_write_error_then_retries(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "create_simulation", lambda *a, **kw: SilentFrame())
    paths = dict(
        zip(
            OUTPUTS, (tmp_path / f"clip.{ext}" for ext in ("mp4", "wav", "mid", "txt")), strict=True
        )
    )
    for path in paths.values():
        path.write_bytes(b"approved")

    def render():
        return pipeline.render_video(
            "waves", **paths, width=64, height=36, duration=0.1, progress=False
        )

    def fail(path, *args):
        path.write_bytes(b"partial")
        raise OSError("full disk")

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "write_chapters", fail)
        with pytest.raises(OSError, match="full disk"):
            render()
    assert all(path.read_bytes() == b"approved" for path in paths.values())
    assert set(tmp_path.iterdir()) == set(paths.values())

    assert render() == paths["out_path"]
    assert paths["out_path"].read_bytes()[4:8] == b"ftyp"
    assert paths["export_midi"].read_bytes().startswith(b"MThd")
    with wave.open(str(paths["export_wav"]), "rb") as stream:
        pcm = stream.readframes(stream.getnframes())
        assert pcm and not any(pcm)
    assert paths["export_chapters"].read_text(encoding="utf-8").startswith("0:00 Opening")
