"""ffmpeg helpers for H.264 video and AAC muxing."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

from sonify._output import staged_output
from sonify._writer import RGBStream


def require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError("ffmpeg is required on PATH to write MP4 files")
    return path


def even(value: int) -> int:
    return value if value % 2 == 0 else value - 1


class FrameWriter(RGBStream):
    def __init__(self, path: str | Path, width: int, height: int, fps: int) -> None:
        if width < 2 or height < 2 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Expected positive fps and a frame of at least 2 by 2 pixels")
        self.path = Path(path)
        self.width = even(width)
        self.height = even(height)
        self.fps = fps
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = require_ffmpeg()
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "medium",
            "-crf",
            "18",
        ]
        self._start(cmd, self.path)

    def write(self, frame: np.ndarray) -> None:
        try:
            if (
                frame.ndim != 3 or frame.shape[2] != 3
                or frame.shape[0] < self.height or frame.shape[1] < self.width
            ):
                raise ValueError(f"Expected RGB input of at least {self.width} x {self.height}")
            rgb = frame[: self.height, : self.width]
            self._send(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
        except BaseException as exc:
            self._abort(exc)
            raise


def mux_av(video_path: str | Path, audio_path: str | Path, out_path: str | Path) -> Path:
    final = Path(out_path)
    with staged_output(final, inputs=(Path(video_path), Path(audio_path))) as out:
        ffmpeg = require_ffmpeg()
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-af",
            "apad",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out),
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg mux failed: {proc.stderr.decode()[-800:]}")
        return final
