"""Sorting algorithms rendered as glowing spectra with pitched comparison tones."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from sonify.audio import Soundtrack
from sonify.sims.base import Simulation

ALGOS = ("quicksort", "mergesort", "heapsort", "radix", "shell")


class SortingSim(Simulation):
    title = "Sorting Spectrum"
    formula = "compare  →  swap  →  order"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        algo = (self.algo or self.preset or "quicksort").lower()
        if algo not in ALGOS:
            known = ", ".join(ALGOS)
            raise ValueError(f"unknown sorting algorithm {algo!r}; choose one of: {known}")
        self.algo = algo
        self.preset = algo
        default_n = 72 if self.width >= self.height else 56
        self.n = int(self.param("n_items", default_n))
        if not 8 <= self.n <= 256:
            raise ValueError("n-items must be between 8 and 256")
        rng = np.random.default_rng(self.seed)
        self.values = rng.permutation(self.n).astype(np.int32) + 1
        self.events = list(_events_for(self.algo, self.values.copy()))
        self.event_i = 0
        self.comparisons = 0
        self.swaps = 0
        self.active: tuple[int, int] | None = None
        self.highlight: set[int] = set()
        self.ops_per_frame = 3
        self.last_pitch_value = 1
        self.did_swap = False
        self.finished = False

    def step(self, dt: float) -> None:
        self.time += dt
        self.step_index += 1
        self.did_swap = False
        self.highlight = set()
        budget = self.ops_per_frame
        while budget > 0 and self.event_i < len(self.events):
            kind, a, b = self.events[self.event_i]
            self.event_i += 1
            budget -= 1
            if kind == "compare":
                self.comparisons += 1
                self.active = (a, b)
                self.highlight.update((a, b))
                self.last_pitch_value = int(self.values[a])
            elif kind == "swap":
                self.values[a], self.values[b] = self.values[b], self.values[a]
                self.swaps += 1
                self.did_swap = True
                self.active = (a, b)
                self.highlight.update((a, b))
                self.last_pitch_value = int(self.values[a])
            elif kind == "write":
                self.values[a] = b
                self.swaps += 1
                self.did_swap = True
                self.highlight.add(a)
                self.last_pitch_value = int(b)
            elif kind == "pivot":
                self.highlight.add(a)
        if self.event_i >= len(self.events):
            self.finished = True
            # Hold the sorted spectrum briefly, then reshuffle for long renders.
            if self.step_index % 45 == 0:
                rng = np.random.default_rng(self.seed + self.step_index)
                self.values = rng.permutation(self.n).astype(np.int32) + 1
                self.events = list(_events_for(self.algo, self.values.copy()))
                self.event_i = 0
                self.finished = False

    def render(self) -> np.ndarray:
        canvas = self._canvas(stars=True, grid=self.theme_name == "blueprint")
        if self.width >= self.height:
            self._render_bars(canvas)
        else:
            self._render_radial(canvas)
        return self._finish(canvas)

    def _render_bars(self, canvas) -> None:
        margin_x = self.width * 0.08
        base = self.height * 0.82
        top = self.height * 0.18
        usable_w = self.width - 2 * margin_x
        usable_h = base - top
        gap = 1.5
        bar_w = max(2.0, usable_w / self.n - gap)
        vmax = float(self.n)
        for i, value in enumerate(self.values):
            x = margin_x + i * (usable_w / self.n) + bar_w * 0.5
            h = usable_h * (float(value) / vmax)
            y0 = base
            y1 = base - h
            active = i in self.highlight
            color = self.theme.accent2 if active else self.theme.accent
            canvas.stamp_segment(
                x,
                y0,
                x,
                y1,
                color,
                thickness=max(1.4, bar_w * 0.38),
                intensity=1.15 if active else 0.78,
                glow=7.0 if active else 3.8,
            )
            canvas.stamp_disk(
                x, y1, 2.0 if active else 1.3, self.theme.ink, intensity=0.9, glow=4.0
            )

    def _render_radial(self, canvas) -> None:
        cx, cy = self.width * 0.5, self.height * 0.54
        r0 = 0.12 * min(self.width, self.height)
        r1 = 0.40 * min(self.width, self.height)
        vmax = float(self.n)
        for i, value in enumerate(self.values):
            ang = -0.5 * np.pi + 2 * np.pi * i / self.n
            length = r0 + (r1 - r0) * (float(value) / vmax)
            x0 = cx + r0 * np.cos(ang)
            y0 = cy + r0 * np.sin(ang)
            x1 = cx + length * np.cos(ang)
            y1 = cy + length * np.sin(ang)
            active = i in self.highlight
            color = self.theme.accent2 if active else self.theme.accent
            canvas.stamp_segment(
                x0,
                y0,
                x1,
                y1,
                color,
                thickness=2.0,
                intensity=1.15 if active else 0.8,
                glow=6.5 if active else 3.5,
            )

    def telemetry(self) -> dict[str, str]:
        return {
            "step": f"{self.step_index:05d}",
            "algo": self.algo,
            "cmp": str(self.comparisons),
            "swap": str(self.swaps),
            "n": str(self.n),
        }

    def emit_audio(self, soundtrack: Soundtrack, frame: int, fps: int) -> None:
        t = frame / float(fps)
        hz = soundtrack.value_hz(float(self.last_pitch_value), 1.0, float(self.n), 52, 88)
        pan = 0.0
        if self.active is not None:
            pan = float(self.active[0] / max(self.n - 1, 1) * 2 - 1)
        voice = "marimba" if self.did_swap else "sine"
        soundtrack.add_note(
            t,
            hz,
            duration=0.09 if not self.did_swap else 0.16,
            amp=0.11,
            pan=pan,
            voice=voice,
        )
        if self.did_swap:
            soundtrack.add_note(t, hz * 1.5, duration=0.12, amp=0.05, pan=-pan, voice="marimba")

    def showcase(self) -> None:
        target = max(18, len(self.events) // 8)
        for _ in range(target):
            self.step(1.0 / 30.0)


def _events_for(algo: str, values: np.ndarray) -> Iterator[tuple[str, int, int]]:
    arr = values.astype(np.int32)
    if algo == "quicksort":
        yield from _quicksort(arr, 0, len(arr) - 1)
    elif algo == "mergesort":
        yield from _mergesort(arr, 0, len(arr))
    elif algo == "heapsort":
        yield from _heapsort(arr)
    elif algo == "radix":
        yield from _radix(arr)
    elif algo == "shell":
        yield from _shell(arr)
    else:
        raise ValueError(algo)


def _quicksort(arr: np.ndarray, lo: int, hi: int) -> Iterator[tuple[str, int, int]]:
    if lo >= hi:
        return
    pivot = int(arr[hi])
    yield ("pivot", hi, pivot)
    i = lo
    for j in range(lo, hi):
        yield ("compare", j, hi)
        if arr[j] < pivot:
            if i != j:
                arr[i], arr[j] = arr[j], arr[i]
                yield ("swap", i, j)
            i += 1
    if i != hi:
        arr[i], arr[hi] = arr[hi], arr[i]
        yield ("swap", i, hi)
    yield from _quicksort(arr, lo, i - 1)
    yield from _quicksort(arr, i + 1, hi)


def _mergesort(arr: np.ndarray, lo: int, hi: int) -> Iterator[tuple[str, int, int]]:
    if hi - lo <= 1:
        return
    mid = (lo + hi) // 2
    yield from _mergesort(arr, lo, mid)
    yield from _mergesort(arr, mid, hi)
    left = arr[lo:mid].copy()
    right = arr[mid:hi].copy()
    i = j = 0
    k = lo
    while i < len(left) and j < len(right):
        yield ("compare", lo + i, mid + j)
        if left[i] <= right[j]:
            arr[k] = left[i]
            yield ("write", k, int(left[i]))
            i += 1
        else:
            arr[k] = right[j]
            yield ("write", k, int(right[j]))
            j += 1
        k += 1
    while i < len(left):
        arr[k] = left[i]
        yield ("write", k, int(left[i]))
        i += 1
        k += 1
    while j < len(right):
        arr[k] = right[j]
        yield ("write", k, int(right[j]))
        j += 1
        k += 1


def _heapsort(arr: np.ndarray) -> Iterator[tuple[str, int, int]]:
    n = len(arr)

    def sift(start: int, end: int) -> Iterator[tuple[str, int, int]]:
        root = start
        while True:
            child = 2 * root + 1
            if child >= end:
                return
            swap_i = root
            yield ("compare", swap_i, child)
            if arr[swap_i] < arr[child]:
                swap_i = child
            if child + 1 < end:
                yield ("compare", swap_i, child + 1)
                if arr[swap_i] < arr[child + 1]:
                    swap_i = child + 1
            if swap_i == root:
                return
            arr[root], arr[swap_i] = arr[swap_i], arr[root]
            yield ("swap", root, swap_i)
            root = swap_i

    for start in range(n // 2 - 1, -1, -1):
        yield from sift(start, n)
    for end in range(n - 1, 0, -1):
        arr[0], arr[end] = arr[end], arr[0]
        yield ("swap", 0, end)
        yield from sift(0, end)


def _radix(arr: np.ndarray) -> Iterator[tuple[str, int, int]]:
    n = len(arr)
    max_val = int(arr.max()) if n else 0
    exp = 1
    buf = np.zeros(n, dtype=np.int32)
    while max_val // exp > 0:
        count = [0] * 10
        for i in range(n):
            digit = (int(arr[i]) // exp) % 10
            count[digit] += 1
            yield ("compare", i, i)
        for d in range(1, 10):
            count[d] += count[d - 1]
        for i in range(n - 1, -1, -1):
            digit = (int(arr[i]) // exp) % 10
            count[digit] -= 1
            buf[count[digit]] = arr[i]
        for i in range(n):
            arr[i] = buf[i]
            yield ("write", i, int(arr[i]))
        exp *= 10


def _shell(arr: np.ndarray) -> Iterator[tuple[str, int, int]]:
    n = len(arr)
    gap = n // 2
    while gap > 0:
        for i in range(gap, n):
            j = i
            while j >= gap:
                yield ("compare", j - gap, j)
                if arr[j - gap] <= arr[j]:
                    break
                arr[j], arr[j - gap] = arr[j - gap], arr[j]
                yield ("swap", j, j - gap)
                j -= gap
        gap //= 2
