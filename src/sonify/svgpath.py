"""Minimal SVG path and point-list loaders for Fourier curves."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_TOKEN = re.compile(
    r"([MmLlHhVvCcSsQqTtZz])|([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
)


def load_path(path: str | Path, samples_per_curve: int = 24) -> np.ndarray:
    target = Path(path)
    text = target.read_text(encoding="utf-8")
    if target.suffix.lower() == ".svg" or "<svg" in text[:400].lower() or 'd="' in text:
        return parse_svg(text, samples_per_curve=samples_per_curve)
    return parse_points(text)


def parse_points(text: str) -> np.ndarray:
    pts: list[tuple[float, float]] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = re.split(r"[,\s]+", line)
        if len(parts) < 2:
            continue
        pts.append((float(parts[0]), float(parts[1])))
    if len(pts) < 4:
        raise ValueError("point path needs at least 4 samples")
    return np.asarray(pts, dtype=np.float64)


def parse_svg(text: str, samples_per_curve: int = 24) -> np.ndarray:
    match = re.search(r'\bd\s*=\s*"([^"]+)"', text)
    if match is None:
        match = re.search(r"\bd\s*=\s*'([^']+)'", text)
    if match is None:
        raise ValueError("SVG path data (d=) not found")
    return parse_path_d(match.group(1), samples_per_curve=samples_per_curve)


def parse_path_d(d: str, samples_per_curve: int = 24) -> np.ndarray:
    tokens = _tokenize(d)
    if not tokens:
        raise ValueError("empty SVG path")
    i = 0
    cx = cy = 0.0
    sx = sy = 0.0
    last_cmd = ""
    last_cubic = (0.0, 0.0)
    last_quad = (0.0, 0.0)
    points: list[tuple[float, float]] = []

    def take(n: int) -> list[float]:
        nonlocal i
        vals = []
        for _ in range(n):
            if i >= len(tokens) or isinstance(tokens[i], str):
                raise ValueError("truncated SVG path")
            vals.append(float(tokens[i]))
            i += 1
        return vals

    while i < len(tokens):
        token = tokens[i]
        if isinstance(token, str):
            cmd = token
            i += 1
        else:
            if not last_cmd:
                raise ValueError("SVG path must start with a command")
            cmd = "L" if last_cmd == "M" else "l" if last_cmd == "m" else last_cmd
        rel = cmd.islower()
        op = cmd.upper()
        if op == "M":
            x, y = take(2)
            if rel:
                x += cx
                y += cy
            cx, cy = x, y
            sx, sy = x, y
            points.append((cx, cy))
        elif op == "L":
            x, y = take(2)
            if rel:
                x += cx
                y += cy
            cx, cy = x, y
            points.append((cx, cy))
        elif op == "H":
            x = take(1)[0]
            cx = cx + x if rel else x
            points.append((cx, cy))
        elif op == "V":
            y = take(1)[0]
            cy = cy + y if rel else y
            points.append((cx, cy))
        elif op == "C":
            x1, y1, x2, y2, x, y = take(6)
            if rel:
                x1 += cx
                y1 += cy
                x2 += cx
                y2 += cy
                x += cx
                y += cy
            points.extend(_cubic(cx, cy, x1, y1, x2, y2, x, y, samples_per_curve))
            last_cubic = (x2, y2)
            cx, cy = x, y
        elif op == "S":
            x2, y2, x, y = take(4)
            if rel:
                x2 += cx
                y2 += cy
                x += cx
                y += cy
            if last_cmd.upper() in {"C", "S"}:
                x1 = 2 * cx - last_cubic[0]
                y1 = 2 * cy - last_cubic[1]
            else:
                x1, y1 = cx, cy
            points.extend(_cubic(cx, cy, x1, y1, x2, y2, x, y, samples_per_curve))
            last_cubic = (x2, y2)
            cx, cy = x, y
        elif op == "Q":
            x1, y1, x, y = take(4)
            if rel:
                x1 += cx
                y1 += cy
                x += cx
                y += cy
            points.extend(_quad(cx, cy, x1, y1, x, y, samples_per_curve))
            last_quad = (x1, y1)
            cx, cy = x, y
        elif op == "T":
            x, y = take(2)
            if rel:
                x += cx
                y += cy
            if last_cmd.upper() in {"Q", "T"}:
                x1 = 2 * cx - last_quad[0]
                y1 = 2 * cy - last_quad[1]
            else:
                x1, y1 = cx, cy
            points.extend(_quad(cx, cy, x1, y1, x, y, samples_per_curve))
            last_quad = (x1, y1)
            cx, cy = x, y
        elif op == "Z":
            if (cx, cy) != (sx, sy):
                points.append((sx, sy))
            cx, cy = sx, sy
        else:
            raise ValueError(f"unsupported SVG command {cmd}")
        last_cmd = cmd

    if len(points) < 4:
        raise ValueError("SVG path produced too few points")
    return np.asarray(points, dtype=np.float64)


def _tokenize(d: str) -> list[str | float]:
    out: list[str | float] = []
    for cmd, num in _TOKEN.findall(d.replace(",", " ")):
        if cmd:
            out.append(cmd)
        else:
            out.append(float(num))
    return out


def _cubic(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    x3: float,
    y3: float,
    n: int,
) -> list[tuple[float, float]]:
    pts = []
    for k in range(1, n + 1):
        t = k / n
        u = 1.0 - t
        x = u**3 * x0 + 3 * u**2 * t * x1 + 3 * u * t**2 * x2 + t**3 * x3
        y = u**3 * y0 + 3 * u**2 * t * y1 + 3 * u * t**2 * y2 + t**3 * y3
        pts.append((x, y))
    return pts


def _quad(
    x0: float, y0: float, x1: float, y1: float, x2: float, y2: float, n: int
) -> list[tuple[float, float]]:
    pts = []
    for k in range(1, n + 1):
        t = k / n
        u = 1.0 - t
        x = u**2 * x0 + 2 * u * t * x1 + t**2 * x2
        y = u**2 * y0 + 2 * u * t * y1 + t**2 * y2
        pts.append((x, y))
    return pts
