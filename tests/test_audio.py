from __future__ import annotations

import numpy as np

from sonify.audio import SAMPLE_RATE, Soundtrack, read_wav, write_wav
from sonify.sims import create_simulation


def test_soundtrack_is_nonsilent_stereo_wav(tmp_path) -> None:
    duration = 0.4
    fps = 20
    track = Soundtrack(duration=duration, fps=fps)
    sim = create_simulation("sorting", 160, 90, "obsidian", algo="quicksort", seed=1)
    n_frames = int(duration * fps)
    for i in range(n_frames):
        sim.step(1.0 / fps)
        sim.emit_audio(track, i, fps)
    path = tmp_path / "tone.wav"
    track.write_wav(path)
    rate, data = read_wav(path)
    assert rate == SAMPLE_RATE
    assert data.ndim == 2 and data.shape[1] == 2
    assert data.shape[0] >= int(0.35 * SAMPLE_RATE)
    assert np.max(np.abs(data.astype(np.int32))) > 200
    # Soft limiting: no full-scale slam on every sample.
    peak = np.max(np.abs(data.astype(np.int32)))
    assert peak <= 32767
    clipped = np.mean(np.abs(data.astype(np.int32)) > 32000)
    assert clipped < 0.01


def test_write_wav_roundtrip(tmp_path) -> None:
    n = 2048
    t = np.arange(n) / SAMPLE_RATE
    left = 0.2 * np.sin(2 * np.pi * 440 * t)
    right = 0.2 * np.sin(2 * np.pi * 554 * t)
    path = tmp_path / "stereo.wav"
    write_wav(path, left, right)
    rate, data = read_wav(path)
    assert rate == SAMPLE_RATE
    assert data.shape == (n, 2)
    assert not np.array_equal(data[:, 0], data[:, 1])
