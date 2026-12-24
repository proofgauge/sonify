# sonify

Studio-grade, CPU-only physics and mathematics visualization with frame-accurate procedural sonification.

`sonify` renders five simulations to H.264 MP4 (16:9 widescreen or 9:16 Shorts) and muxes a 44.1 kHz stereo soundtrack synthesized from the live simulation state.

## Install

```bash
pip install -e ".[dev]"
```

Runtime requirements: Python 3.10+, NumPy, Pillow, and `ffmpeg` on `PATH`.

## CLI

```bash
sonify render --sim fourier --out video.mp4 --aspect 16:9 --fps 30 --duration 10 --theme obsidian --hud
sonify render --sim orbital --out short.mp4 --aspect 9:16 --fps 60 --duration 8 --theme solar --hud
sonify gallery --out sheet.png
```

### Simulations

| `--sim` | What it shows | Useful flags |
| --- | --- | --- |
| `fourier` | Fourier epicycles tracing a closed curve | `--preset treble\|star\|heart\|spiral`, `--path curve.svg` |
| `orbital` | N-body gravitational choreography | `--preset figure8\|solar\|binary` |
| `waves` | 2D wave-equation interference | `--preset doubleslit\|ripple\|cavity` |
| `boids` | Reynolds flocking with predator and attractor | `--preset flock` |
| `sorting` | Sorting algorithms as a luminous spectrum | `--algo quicksort\|mergesort\|heapsort\|radix\|shell` |

Themes: `obsidian`, `blueprint`, `solar`, `emerald`.

`--hud` draws the simulation title, live telemetry, and formula overlay.

## Development

```bash
ruff check
pytest
```
