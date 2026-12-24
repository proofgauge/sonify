"""44.1 kHz stereo procedural synthesizer with scale quantization and soft limiting."""

from __future__ import annotations

import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SAMPLE_RATE = 44100
PENTATONIC = np.array([0, 2, 4, 7, 9], dtype=np.int32)
HARMONIC = np.array([0, 2, 4, 5, 7, 9, 11], dtype=np.int32)


def midi_to_hz(midi: float) -> float:
    return float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))


def quantize_midi(midi: float, scale: np.ndarray = PENTATONIC, root: int = 57) -> float:
    rel = midi - root
    octave = np.floor(rel / 12.0)
    degree = rel - 12.0 * octave
    nearest = scale[np.argmin(np.abs(scale.astype(np.float64) - degree))]
    return float(root + 12.0 * octave + nearest)


def quantize_hz(freq: float, scale: np.ndarray = PENTATONIC, root: int = 57) -> float:
    freq = float(np.clip(freq, 40.0, 4000.0))
    midi = 69.0 + 12.0 * np.log2(freq / 440.0)
    return midi_to_hz(quantize_midi(midi, scale=scale, root=root))


def value_to_hz(
    value: float, lo: float, hi: float, midi_lo: float = 52, midi_hi: float = 88
) -> float:
    t = 0.0 if hi <= lo else float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))
    midi = midi_lo + t * (midi_hi - midi_lo)
    return midi_to_hz(quantize_midi(midi))


@dataclass
class Note:
    time: float
    freq: float
    duration: float
    amp: float
    pan: float = 0.0
    voice: str = "sine"


@dataclass
class ContinuousVoice:
    freqs: np.ndarray
    amps: np.ndarray
    pans: np.ndarray
    kind: str = "drone"


@dataclass
class Soundtrack:
    duration: float
    fps: int
    notes: list[Note] = field(default_factory=list)
    voices: list[ContinuousVoice] = field(default_factory=list)
    _drones: dict[str, dict[str, list[float]]] = field(default_factory=dict)

    def add_note(
        self,
        time: float,
        freq: float,
        duration: float,
        amp: float,
        pan: float = 0.0,
        voice: str = "sine",
    ) -> None:
        if amp <= 0.0 or duration <= 0.0:
            return
        self.notes.append(
            Note(
                time=float(time),
                freq=float(quantize_hz(freq)),
                duration=float(duration),
                amp=float(amp),
                pan=float(np.clip(pan, -1.0, 1.0)),
                voice=voice,
            )
        )

    def drone(
        self,
        channel: str,
        freq: float,
        amp: float,
        pan: float = 0.0,
    ) -> None:
        slot = self._drones.setdefault(channel, {"freq": [], "amp": [], "pan": []})
        slot["freq"].append(float(quantize_hz(freq)))
        slot["amp"].append(float(np.clip(amp, 0.0, 1.0)))
        slot["pan"].append(float(np.clip(pan, -1.0, 1.0)))

    def add_voice(
        self,
        freqs: np.ndarray,
        amps: np.ndarray,
        pans: np.ndarray,
        kind: str = "drone",
    ) -> None:
        self.voices.append(
            ContinuousVoice(
                freqs=np.asarray(freqs, dtype=np.float64),
                amps=np.asarray(amps, dtype=np.float64),
                pans=np.asarray(pans, dtype=np.float64),
                kind=kind,
            )
        )

    def render(self) -> tuple[np.ndarray, np.ndarray]:
        n = max(1, int(round(self.duration * SAMPLE_RATE)))
        left = np.zeros(n, dtype=np.float64)
        right = np.zeros(n, dtype=np.float64)
        for slot in self._drones.values():
            if not slot["freq"]:
                continue
            self.add_voice(
                np.asarray(slot["freq"], dtype=np.float64),
                np.asarray(slot["amp"], dtype=np.float64),
                np.asarray(slot["pan"], dtype=np.float64),
                kind="drone",
            )
        self._drones.clear()
        for voice in self.voices:
            vl, vr = _render_continuous(voice, n, self.fps)
            left += vl
            right += vr
        for note in self.notes:
            nl, nr = _render_note(note, n)
            left += nl
            right += nr
        return _master(left, right)

    def write_wav(self, path: str | Path) -> Path:
        left, right = self.render()
        return write_wav(path, left, right)


def write_wav(
    path: str | Path,
    left: np.ndarray,
    right: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    n = min(len(left), len(right))
    interleaved = np.empty(n * 2, dtype=np.int16)
    interleaved[0::2] = np.clip(left[:n] * 32767.0, -32767, 32767).astype(np.int16)
    interleaved[1::2] = np.clip(right[:n] * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(target), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(interleaved.tobytes())
    return target


def read_wav(path: str | Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
        width = wf.getsampwidth()
    if width != 2:
        raise ValueError("expected 16-bit WAV")
    data = np.frombuffer(frames, dtype=np.int16)
    if channels == 2:
        data = data.reshape(-1, 2)
    return rate, data


def _pan_gains(pan: float) -> tuple[float, float]:
    pan = float(np.clip(pan, -1.0, 1.0))
    angle = (pan + 1.0) * 0.25 * np.pi
    return float(np.cos(angle)), float(np.sin(angle))


def _adsr(n: int, attack: float, decay: float, sustain: float, release: float) -> np.ndarray:
    env = np.zeros(n, dtype=np.float64)
    a = min(n, max(1, int(attack * SAMPLE_RATE)))
    d = min(max(0, n - a), max(1, int(decay * SAMPLE_RATE)))
    r = min(n, max(1, int(release * SAMPLE_RATE)))
    env[:a] = np.linspace(0.0, 1.0, a, endpoint=False)
    if d:
        env[a : a + d] = np.linspace(1.0, sustain, d, endpoint=False)
    sustain_end = max(a + d, n - r)
    if sustain_end > a + d:
        env[a + d : sustain_end] = sustain
    if n - sustain_end > 0:
        start = env[sustain_end - 1] if sustain_end > 0 else sustain
        env[sustain_end:] = np.linspace(start, 0.0, n - sustain_end)
    return env


def _render_note(note: Note, total: int) -> tuple[np.ndarray, np.ndarray]:
    start = int(round(note.time * SAMPLE_RATE))
    if start >= total:
        return np.zeros(total), np.zeros(total)
    n = min(total - start, max(1, int(round(note.duration * SAMPLE_RATE))))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    freq = note.freq
    if note.voice == "marimba":
        wave_ = (
            np.sin(2 * np.pi * freq * t)
            + 0.28 * np.sin(2 * np.pi * freq * 4.0 * t) * np.exp(-t * 18.0)
            + 0.08 * np.sin(2 * np.pi * freq * 9.2 * t) * np.exp(-t * 28.0)
        )
        env = _adsr(n, 0.004, 0.08, 0.18, min(0.22, note.duration * 0.6))
        env *= np.exp(-t * 3.4)
    elif note.voice == "chime":
        wave_ = (
            np.sin(2 * np.pi * freq * t)
            + 0.45 * np.sin(2 * np.pi * freq * 2.01 * t)
            + 0.22 * np.sin(2 * np.pi * freq * 2.76 * t)
            + 0.12 * np.sin(2 * np.pi * freq * 5.12 * t)
        )
        env = _adsr(n, 0.003, 0.12, 0.22, min(0.45, note.duration * 0.7))
        env *= np.exp(-t * 2.2)
    elif note.voice == "droplet":
        sweep = freq * (1.0 + 0.35 * np.exp(-t * 14.0))
        phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
        wave_ = np.sin(phase) + 0.2 * np.sin(2.0 * phase)
        env = _adsr(n, 0.002, 0.05, 0.12, min(0.18, note.duration * 0.7))
        env *= np.exp(-t * 6.0)
    else:
        wave_ = np.sin(2 * np.pi * freq * t) + 0.12 * np.sin(4 * np.pi * freq * t)
        env = _adsr(n, 0.008, 0.06, 0.55, min(0.12, note.duration * 0.5))
    sample = wave_ * env * note.amp
    gl, gr = _pan_gains(note.pan)
    left = np.zeros(total, dtype=np.float64)
    right = np.zeros(total, dtype=np.float64)
    left[start : start + n] = sample * gl
    right[start : start + n] = sample * gr
    return left, right


def _upsample_control(values: np.ndarray, n: int, fps: int) -> np.ndarray:
    if values.size == 0:
        return np.zeros(n, dtype=np.float64)
    frame_times = np.arange(values.size, dtype=np.float64) / float(fps)
    sample_times = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    return np.interp(sample_times, frame_times, values, left=values[0], right=values[-1])


def _render_continuous(voice: ContinuousVoice, n: int, fps: int) -> tuple[np.ndarray, np.ndarray]:
    freqs = np.maximum(voice.freqs, 20.0)
    amps = np.clip(voice.amps, 0.0, 1.0)
    pans = np.clip(voice.pans, -1.0, 1.0)
    freq_s = _upsample_control(freqs, n, fps)
    amp_s = _upsample_control(amps, n, fps)
    pan_s = _upsample_control(pans, n, fps)
    # Smooth zipper noise from frame-rate control.
    if n > 8:
        kernel = np.hanning(65)
        kernel /= kernel.sum()
        freq_s = np.convolve(freq_s, kernel, mode="same")
        amp_s = np.convolve(amp_s, kernel, mode="same")
        pan_s = np.convolve(pan_s, kernel, mode="same")
    phase = 2 * np.pi * np.cumsum(freq_s) / SAMPLE_RATE
    if voice.kind == "drone":
        wave_ = (
            np.sin(phase)
            + 0.35 * np.sin(phase * 2.0)
            + 0.18 * np.sin(phase * 0.5)
            + 0.08 * np.sin(phase * 3.01)
        )
    else:
        wave_ = np.sin(phase) + 0.15 * np.sin(2.0 * phase)
    sample = wave_ * amp_s
    angle = (pan_s + 1.0) * 0.25 * np.pi
    return sample * np.cos(angle), sample * np.sin(angle)


def _master(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Gentle high-shelf tame via one-pole lowpass mix, then tanh limit.
    left = _soften(left)
    right = _soften(right)
    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-9)
    target = 0.86
    if peak > target:
        left *= target / peak
        right *= target / peak
    left = np.tanh(left * 1.08) / np.tanh(1.08)
    right = np.tanh(right * 1.08) / np.tanh(1.08)
    fade = min(len(left), int(0.02 * SAMPLE_RATE))
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade)
        left[:fade] *= ramp
        right[:fade] *= ramp
        left[-fade:] *= ramp[::-1]
        right[-fade:] *= ramp[::-1]
    return left.astype(np.float64), right.astype(np.float64)


def _soften(signal: np.ndarray) -> np.ndarray:
    # One-pole lowpass around 9 kHz to keep highs silky.
    alpha = 0.28
    kernel = np.array([alpha, 1.0 - alpha], dtype=np.float64)
    filtered = np.convolve(signal, kernel, mode="same")
    return 0.72 * signal + 0.28 * filtered
