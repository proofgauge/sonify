"""ffmpeg helpers for H.264 video and AAC muxing."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

from sonify._output import staged_output


def require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError("ffmpeg is required on PATH to write MP4 files")
    return path


def even(value: int) -> int:
    return value if value % 2 == 0 else value - 1


class FrameWriter:
    def __init__(self, path: str | Path, width: int, height: int, fps: int) -> None:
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
            str(self.path),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            frame = frame[: self.height, : self.width]
        if self.proc.stdin is None:
            raise RuntimeError("ffmpeg stdin is closed")
        self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def close(self) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        stderr = self.proc.stderr.read() if self.proc.stderr is not None else b""
        code = self.proc.wait()
        if code != 0:
            raise RuntimeError(f"ffmpeg video encode failed ({code}): {stderr.decode()[-800:]}")


def mux_av(video_path: str | Path, audio_path: str | Path, out_path: str | Path) -> Path:
    ffmpeg = require_ffmpeg()
    final = Path(out_path)
    with staged_output(final) as out:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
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
