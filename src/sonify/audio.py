"""44.1 kHz stereo procedural synthesizer with scale quantization and soft limiting."""

from __future__ import annotations

import re
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sonify._output import staged_output
from sonify.midi import MidiNote, hz_to_midi, write_midi

SAMPLE_RATE = 44100
SCALES: dict[str, np.ndarray] = {
    "pentatonic": np.array([0, 2, 4, 7, 9], dtype=np.int32),
    "major": np.array([0, 2, 4, 5, 7, 9, 11], dtype=np.int32),
    "minor": np.array([0, 2, 3, 5, 7, 8, 10], dtype=np.int32),
    "dorian": np.array([0, 2, 3, 5, 7, 9, 10], dtype=np.int32),
    "lydian": np.array([0, 2, 4, 6, 7, 9, 11], dtype=np.int32),
    "chromatic": np.arange(12, dtype=np.int32),
}
PENTATONIC = SCALES["pentatonic"]
HARMONIC = SCALES["major"]
SYNTHS = ("sine", "marimba", "bell", "pad")
_NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_ROOT_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d+)$")


def midi_to_hz(midi: float) -> float:
    return float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))


def parse_root(name: str) -> int:
    match = _ROOT_RE.match(name.strip())
    if match is None:
        raise ValueError(f"invalid root note {name!r}; use forms like C3, D#3, or Bb2")
    letter, accidental, octave = match.groups()
    pc = _NOTE_PC[letter.upper()]
    if accidental == "#":
        pc += 1
    elif accidental == "b":
        pc -= 1
    midi = (int(octave) + 1) * 12 + pc
    if not 0 <= midi <= 127:
        raise ValueError(f"root note {name!r} is outside the MIDI range")
    return midi


def scale_intervals(name: str) -> np.ndarray:
    try:
        return SCALES[name]
    except KeyError as exc:
        known = ", ".join(SCALES)
        raise ValueError(f"unknown scale {name!r}; choose one of: {known}") from exc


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
    value: float,
    lo: float,
    hi: float,
    midi_lo: float = 52,
    midi_hi: float = 88,
    scale: np.ndarray = PENTATONIC,
    root: int = 57,
) -> float:
    t = 0.0 if hi <= lo else float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))
    midi = midi_lo + t * (midi_hi - midi_lo)
    return midi_to_hz(quantize_midi(midi, scale=scale, root=root))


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
    scale_name: str = "pentatonic"
    root_name: str = "A3"
    synth: str = "sine"
    reverb: float = 0.0
    notes: list[Note] = field(default_factory=list)
    voices: list[ContinuousVoice] = field(default_factory=list)
    _drones: dict[str, dict[str, list[float]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.scale = scale_intervals(self.scale_name)
        self.root_midi = parse_root(self.root_name)
        if self.synth not in SYNTHS:
            known = ", ".join(SYNTHS)
            raise ValueError(f"unknown synth {self.synth!r}; choose one of: {known}")
        self.reverb = float(np.clip(self.reverb, 0.0, 1.0))

    def q_hz(self, freq: float) -> float:
        return quantize_hz(freq, scale=self.scale, root=self.root_midi)

    def value_hz(
        self, value: float, lo: float, hi: float, midi_lo: float = 52, midi_hi: float = 88
    ) -> float:
        return value_to_hz(
            value,
            lo,
            hi,
            midi_lo=midi_lo,
            midi_hi=midi_hi,
            scale=self.scale,
            root=self.root_midi,
        )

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
        chosen = self.synth if voice in {"sine", "marimba", "chime", "bell", "pad"} else voice
        if chosen == "bell":
            chosen = "chime"
        self.notes.append(
            Note(
                time=float(time),
                freq=float(self.q_hz(freq)),
                duration=float(duration),
                amp=float(amp),
                pan=float(np.clip(pan, -1.0, 1.0)),
                voice=chosen,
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
        slot["freq"].append(float(self.q_hz(freq)))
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
        voices = list(self.voices)
        kind = "drone" if self.synth == "sine" else self.synth
        for slot in self._drones.values():
            if not slot["freq"]:
                continue
            voices.append(
                ContinuousVoice(
                    freqs=np.asarray(slot["freq"], dtype=np.float64),
                    amps=np.asarray(slot["amp"], dtype=np.float64),
                    pans=np.asarray(slot["pan"], dtype=np.float64),
                    kind=kind,
                )
            )
        for voice in voices:
            vl, vr = _render_continuous(voice, n, self.fps)
            left += vl
            right += vr
        for note in self.notes:
            nl, nr = _render_note(note, n)
            left += nl
            right += nr
        left, right = _master(left, right)
        if self.reverb > 0.0:
            left, right = _apply_reverb(left, right, self.reverb)
        return left, right

    def write_wav(self, path: str | Path) -> Path:
        left, right = self.render()
        return write_wav(path, left, right)

    def midi_notes(self) -> list[MidiNote]:
        notes: list[MidiNote] = []
        for note in self.notes:
            notes.append(
                MidiNote(
                    time=note.time,
                    duration=note.duration,
                    pitch=hz_to_midi(note.freq),
                    velocity=_amp_to_velocity(note.amp),
                    channel=0,
                )
            )
        frame_dt = 1.0 / float(self.fps)
        for channel_i, slot in enumerate(self._drones.values()):
            active_pitch = None
            start = 0.0
            last_amp = 0.0
            for i, (freq, amp) in enumerate(zip(slot["freq"], slot["amp"], strict=True)):
                pitch = hz_to_midi(freq)
                t = i * frame_dt
                if amp < 0.012:
                    if active_pitch is not None:
                        notes.append(
                            MidiNote(
                                start,
                                max(frame_dt, t - start),
                                active_pitch,
                                _amp_to_velocity(last_amp),
                                1,
                            )
                        )
                        active_pitch = None
                    continue
                if active_pitch is None:
                    active_pitch = pitch
                    start = t
                    last_amp = amp
                elif pitch != active_pitch:
                    notes.append(
                        MidiNote(
                            start,
                            max(frame_dt, t - start),
                            active_pitch,
                            _amp_to_velocity(last_amp),
                            1,
                        )
                    )
                    active_pitch = pitch
                    start = t
                    last_amp = amp
                else:
                    last_amp = max(last_amp, amp)
            if active_pitch is not None:
                notes.append(
                    MidiNote(
                        start,
                        max(frame_dt, self.duration - start),
                        active_pitch,
                        _amp_to_velocity(last_amp),
                        1,
                    )
                )
            _ = channel_i
        return notes

    def write_midi(self, path: str | Path, midi_type: int = 1) -> Path:
        return write_midi(
            path,
            self.midi_notes(),
            duration=self.duration,
            midi_type=midi_type,
            track_name=f"sonify {self.scale_name} {self.root_name}",
        )


def write_wav(
    path: str | Path,
    left: np.ndarray,
    right: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    final = Path(path)
    with staged_output(final) as target:
        n = min(len(left), len(right))
        interleaved = np.empty(n * 2, dtype=np.int16)
        interleaved[0::2] = np.clip(left[:n] * 32767.0, -32767, 32767).astype(np.int16)
        interleaved[1::2] = np.clip(right[:n] * 32767.0, -32767, 32767).astype(np.int16)
        with wave.open(str(target), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(interleaved.tobytes())
        return final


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
    elif note.voice == "pad":
        wave_ = (
            np.sin(2 * np.pi * freq * t)
            + 0.42 * np.sin(2 * np.pi * freq * 1.003 * t)
            + 0.22 * np.sin(2 * np.pi * freq * 0.5 * t)
            + 0.10 * np.sin(2 * np.pi * freq * 2.0 * t)
        )
        env = _adsr(n, 0.04, 0.10, 0.72, min(0.28, note.duration * 0.55))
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
    if voice.kind == "pad":
        wave_ = (
            np.sin(phase)
            + 0.40 * np.sin(phase * 1.003)
            + 0.22 * np.sin(phase * 0.5)
            + 0.10 * np.sin(phase * 2.0)
        )
    elif voice.kind == "marimba":
        wave_ = np.sin(phase) + 0.22 * np.sin(phase * 4.0)
    elif voice.kind in {"bell", "chime"}:
        wave_ = np.sin(phase) + 0.40 * np.sin(phase * 2.01) + 0.18 * np.sin(phase * 2.76)
    elif voice.kind == "drone":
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


def _amp_to_velocity(amp: float) -> int:
    return int(np.clip(round(28 + amp * 420.0), 1, 127))


def _apply_reverb(
    left: np.ndarray, right: np.ndarray, amount: float
) -> tuple[np.ndarray, np.ndarray]:
    wet_l = _reverb_channel(left, seed=3)
    wet_r = _reverb_channel(right, seed=9)
    mix = float(np.clip(amount, 0.0, 1.0))
    out_l = (1.0 - 0.55 * mix) * left + (0.55 * mix) * wet_l
    out_r = (1.0 - 0.55 * mix) * right + (0.55 * mix) * wet_r
    peak = max(float(np.max(np.abs(out_l))), float(np.max(np.abs(out_r))), 1e-9)
    if peak > 0.89:
        out_l *= 0.89 / peak
        out_r *= 0.89 / peak
    return out_l, out_r


def _reverb_channel(signal: np.ndarray, seed: int) -> np.ndarray:
    delays = (1557, 1617, 1491, 1422, 1277, 1356)
    decays = (0.78, 0.74, 0.71, 0.68, 0.62, 0.58)
    acc = np.zeros_like(signal)
    for delay, decay in zip(delays, decays, strict=True):
        buf = np.zeros(delay, dtype=np.float64)
        idx = 0
        out = np.empty_like(signal)
        for i, sample in enumerate(signal):
            delayed = buf[idx]
            buf[idx] = sample + delayed * decay
            out[i] = delayed
            idx += 1
            if idx >= delay:
                idx = 0
        acc += out
    acc /= len(delays)
    # Mild diffusion.
    kernel = np.array([0.15, 0.7, 0.15], dtype=np.float64)
    _ = seed
    return np.convolve(acc, kernel, mode="same")
