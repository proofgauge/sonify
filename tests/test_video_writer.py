import subprocess

import numpy as np
import pytest

from sonify.mux import FrameWriter


def frame(w=64, h=36):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_abort_reaps_encoder_and_keeps_original(tmp_path):
    out = tmp_path / "delivery.mp4"
    out.write_bytes(b"old")
    with pytest.raises(KeyboardInterrupt), FrameWriter(out, 64, 36, 12) as writer:
        writer.write(frame())
        raise KeyboardInterrupt
    assert writer.proc.poll() is not None
    assert out.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [out]


def test_small_frame_aborts_even_without_context_manager(tmp_path):
    out = tmp_path / "delivery.mp4"
    out.write_bytes(b"old")
    writer = FrameWriter(out, 64, 36, 12)
    writer.write(frame())
    with pytest.raises(ValueError):
        writer.write(frame(63))
    writer.close()
    assert writer.proc.poll() is not None
    assert out.read_bytes() == b"old"


def test_empty_stream_cannot_replace_delivery(tmp_path):
    out = tmp_path / "delivery.mp4"
    with pytest.raises(ValueError, match="No frames"), FrameWriter(out, 64, 36, 12):
        pass
    assert not out.exists()


def test_odd_input_and_idempotent_close(tmp_path):
    out = tmp_path / "delivery.mp4"
    with FrameWriter(out, 65, 37, 12) as writer:
        for _ in range(3):
            writer.write(frame(65, 37))
    writer.close()
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    assert len(raw) == 3 * 64 * 36 * 3
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize("shape", [(36, 64), (36, 64, 4)])
def test_reject_non_rgb(tmp_path, shape):
    with (
        pytest.raises(ValueError, match="RGB"),
        FrameWriter(tmp_path / "video.mp4", 64, 36, 8) as writer,
    ):
        writer.write(np.zeros(shape, dtype=np.uint8))
