"""YouTube chapter timestamp export."""

from __future__ import annotations

from pathlib import Path


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def chapter_marks(
    sim_name: str,
    duration: float,
    hook_title: str | None = None,
) -> list[tuple[float, str]]:
    marks: list[tuple[float, str]] = [(0.0, hook_title.strip() if hook_title else "Opening")]
    labels = {
        "fourier": ("Harmonic lock", "Pen trace", "Closed curve"),
        "orbital": ("Initial choreography", "Close approach", "Resonant return"),
        "waves": ("Source onset", "Interference", "Caustic field"),
        "boids": ("Scatter", "Flock alignment", "Swarm drift"),
        "sorting": ("Shuffle", "Comparisons", "Ordered spectrum"),
        "pendulum": ("Release", "Chaos onset", "Trail bloom"),
    }
    names = labels.get(sim_name, ("Development", "Climax", "Resolve"))
    fractions = (0.18, 0.48, 0.78)
    for frac, name in zip(fractions, names, strict=True):
        t = duration * frac
        if t >= 1.0 and t < duration - 0.25:
            marks.append((t, name))
    return marks


def write_chapters(
    path: str | Path,
    sim_name: str,
    duration: float,
    hook_title: str | None = None,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{format_timestamp(time)} {title}"
        for time, title in chapter_marks(sim_name, duration, hook_title)
    ]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
