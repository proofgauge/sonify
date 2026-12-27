"""Publish a complete RGB stream only on a successful encoder exit."""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import BinaryIO

from sonify._output import staged_output


def _detail(log: BinaryIO) -> str:
    size = log.seek(0, 2)
    log.seek(max(0, size - 2048))
    return log.read().decode(errors="replace").strip()


@contextmanager
def _encode(command: list[str], path: Path) -> Iterator[subprocess.Popen[bytes]]:
    with staged_output(path) as target, tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(
            [*command, str(target)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log
        )
        assert proc.stdin is not None
        try:
            yield proc
            proc.stdin.close()
            code = proc.wait()
            if code:
                raise RuntimeError(f"FFmpeg encode failed (exit {code}): {_detail(log)}")
        except BrokenPipeError as exc:
            raise RuntimeError(f"FFmpeg stopped reading frames: {_detail(log)}") from exc
        finally:
            if proc.poll() is None:
                proc.kill()
            with suppress(OSError):
                proc.stdin.close()
            proc.wait()


class RGBStream:
    """Support explicit close() and abort on any error in a with block."""

    def _start(self, command: list[str], path: Path) -> None:
        self.count = 0
        self._closed = False
        self._session = _encode(command, path)
        self.proc = self._session.__enter__()

    def _send(self, data: bytes) -> None:
        if self._closed or self.proc.stdin is None:
            raise RuntimeError("Frame writer is closed")
        if self.proc.stdin.write(data) != len(data):
            raise BrokenPipeError("Incomplete frame write")
        self.count += 1

    def _abort(self, exc: BaseException) -> None:
        if not self._closed:
            self._closed = True
            self._session.__exit__(type(exc), exc, exc.__traceback__)

    def close(self) -> None:
        if self._closed:
            return
        if not self.count:
            error = ValueError("No frames were written")
            self._abort(error)
            raise error
        self._closed = True
        self._session.__exit__(None, None, None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if exc is None:
            self.close()
        else:
            self._abort(exc)
