"""Pure-Python Standard MIDI File writer (SMF Type 0 and Type 1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sonify._output import staged_output

PPQ = 480
DEFAULT_BPM = 120.0


@dataclass(frozen=True)
class MidiNote:
    time: float
    duration: float
    pitch: int
    velocity: int
    channel: int = 0


def hz_to_midi(freq: float) -> int:
    import math

    midi = 69.0 + 12.0 * math.log2(max(freq, 1e-6) / 440.0)
    return int(max(0, min(127, round(midi))))


def write_midi(
    path: str | Path,
    notes: list[MidiNote],
    duration: float,
    midi_type: int = 1,
    bpm: float = DEFAULT_BPM,
    track_name: str = "sonify",
) -> Path:
    if midi_type not in (0, 1):
        raise ValueError("MIDI type must be 0 or 1")
    target = Path(path)
    tempo_us = int(round(60_000_000 / max(bpm, 1.0)))
    if midi_type == 0:
        track = _track_bytes(
            _tempo_events(tempo_us, track_name) + _note_events(notes, bpm),
            duration,
            bpm,
        )
        payload = _header(0, 1) + track
    else:
        conductor = _track_bytes(_tempo_events(tempo_us, track_name), duration, bpm)
        music = _track_bytes(_note_events(notes, bpm), duration, bpm)
        payload = _header(1, 2) + conductor + music
    with staged_output(target) as staged:
        if staged.write_bytes(payload) != len(payload):
            raise OSError("Incomplete MIDI export")
    return target


def read_midi_header(path: str | Path) -> dict[str, int | bytes]:
    data = Path(path).read_bytes()
    if data[:4] != b"MThd":
        raise ValueError("missing MThd header")
    header_len = int.from_bytes(data[4:8], "big")
    midi_type = int.from_bytes(data[8:10], "big")
    ntrks = int.from_bytes(data[10:12], "big")
    division = int.from_bytes(data[12:14], "big")
    tracks = []
    offset = 8 + header_len
    for _ in range(ntrks):
        if data[offset : offset + 4] != b"MTrk":
            raise ValueError("missing MTrk chunk")
        size = int.from_bytes(data[offset + 4 : offset + 8], "big")
        tracks.append(data[offset + 8 : offset + 8 + size])
        offset += 8 + size
    return {
        "type": midi_type,
        "tracks": ntrks,
        "division": division,
        "header": data[:14],
        "track_bytes": tracks,
    }


def _header(midi_type: int, ntrks: int) -> bytes:
    return b"MThd" + (6).to_bytes(4, "big") + midi_type.to_bytes(2, "big") + ntrks.to_bytes(
        2, "big"
    ) + PPQ.to_bytes(2, "big")


def _track_bytes(events: list[tuple[int, bytes]], duration: float, bpm: float) -> bytes:
    body = bytearray()
    last = 0
    for tick, payload in sorted(events, key=lambda item: item[0]):
        delta = max(0, tick - last)
        body.extend(_vlq(delta))
        body.extend(payload)
        last = tick
    end_tick = max(last, _seconds_to_ticks(duration, bpm))
    body.extend(_vlq(max(0, end_tick - last)))
    body.extend(b"\xff\x2f\x00")
    return b"MTrk" + len(body).to_bytes(4, "big") + bytes(body)


def _tempo_events(tempo_us: int, track_name: str) -> list[tuple[int, bytes]]:
    name = track_name.encode("ascii", "replace")[:127]
    return [
        (0, b"\xff\x03" + bytes([len(name)]) + name),
        (0, b"\xff\x51\x03" + tempo_us.to_bytes(3, "big")),
        (0, b"\xff\x58\x04\x04\x02\x18\x08"),
    ]


def _note_events(notes: list[MidiNote], bpm: float) -> list[tuple[int, bytes]]:
    events: list[tuple[int, bytes]] = []
    for note in notes:
        pitch = int(max(0, min(127, note.pitch)))
        velocity = int(max(1, min(127, note.velocity)))
        channel = int(max(0, min(15, note.channel)))
        start = _seconds_to_ticks(note.time, bpm)
        end = _seconds_to_ticks(note.time + max(note.duration, 0.03), bpm)
        if end <= start:
            end = start + 1
        events.append((start, bytes([0x90 | channel, pitch, velocity])))
        events.append((end, bytes([0x80 | channel, pitch, 0])))
    return events


def _seconds_to_ticks(seconds: float, bpm: float) -> int:
    return int(round(max(0.0, seconds) * (bpm / 60.0) * PPQ))


def _vlq(value: int) -> bytes:
    value = int(max(0, value))
    buffer = [value & 0x7F]
    value >>= 7
    while value:
        buffer.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(buffer))
