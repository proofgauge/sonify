# sonify

![sonify Fourier and physics sonification demo](docs/demo.gif)

![sonify proof sheet](docs/proof-sheet.png)

Studio-grade, CPU-only physics and mathematics visualization with frame-accurate procedural sonification.

`sonify` v2.1.0 (Studio UI + Visual README) renders six simulations to H.264 MP4 (16:9 widescreen or 9:16 Shorts), muxes a 44.1 kHz stereo soundtrack, and can export Standard MIDI, WAV stems, and YouTube chapter timestamps. A local dark-mode studio is available as `sonify studio`.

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
sonify studio --host 127.0.0.1 --port 8768
```

### Studio UI

```bash
sonify studio [--host 127.0.0.1] [--port 8768] [--no-open]
```

`sonify studio` starts a local web app with the Python standard library only (`http.server` / `ThreadingHTTPServer`). The dark-mode page lets you pick mode (`fourier`, `pendulum`, `nbody`, `wave`, `boids`, `sort`), scale, root note, synth timbre, aspect ratio (`16:9` / `9:16`), harmonic count, body count, sort algorithm, and hook title. **Render preview** posts to `/api/preview` and shows a PNG still. **Copy CLI Command** copies the matching `sonify render` invocation.

`--no-open` keeps the server from launching a browser window.

### MIDI, scales, and synth voices

```bash
sonify render --sim sorting --algo heapsort --out sort.mp4 --hud \
  --scale dorian --root D3 --synth marimba --reverb 0.28 \
  --export-wav sort.wav --export-midi sort.mid
```

Scales: `pentatonic`, `major`, `minor`, `dorian`, `lydian`, `chromatic`.

Root notes use scientific pitch, for example `C3`, `D3`, `A3`, `F#3`, `Bb2`.

Synth voices: `sine`, `marimba`, `bell`, `pad`. `--reverb` accepts `0..1`.

`--export-midi` writes a Standard MIDI File (Type 1 by default, Type 0 with `--midi-type 0`) with the quantized notes, velocities, and timing from the render.

### Fourier PNG / SVG contours

```bash
sonify render --sim fourier --image logo.png --harmonics 96 --out logo.mp4 --hud \
  --scale lydian --root C3 --synth bell --export-midi logo.mid
```

`--image` extracts the outer contour of a PNG and traces it with Fourier epicycles. `--path` still accepts an SVG or `x y` point list. `--harmonics` sets how many DFT coefficients are kept.

### Physics parameters

| Simulation | Parameters |
| --- | --- |
| `fourier` | `--harmonics N`, `--image logo.png`, `--path curve.svg` |
| `pendulum` | `--gravity G`, `--damping D`, `--trail-length N` |
| `orbital` | `--gravity G`, `--trail-length N`, `--bodies N` |
| `waves` | `--wave-speed C`, `--damping D`, `--sources N` |
| `boids` | `--count N`, `--separation W`, `--alignment W`, `--cohesion W` |
| `sorting` | `--algo quicksort\|mergesort\|heapsort\|radix\|shell`, `--n-items N` |

Studio aliases `nbody`, `wave`, and `sort` map to `orbital`, `waves`, and `sorting`.

The same keys can live in `--config render.json` or `--config render.yaml`. CLI flags override the file.

```yaml
sim: waves
out: waves.mp4
preset: ripple
wave_speed: 0.38
damping: 0.996
sources: 5
scale: minor
root: A3
synth: pad
reverb: 0.2
hud: true
```

### Shorts hook titles and chapters

```bash
sonify render --sim fourier --preset treble --aspect 9:16 --out hook.mp4 --hud \
  --hook-title "WHAT IF MATH COULD SING?" \
  --export-chapters chapters.txt
```

`--hook-title` draws an animated opening title, sized for 9:16 Shorts. `--export-chapters` writes YouTube timestamp chapters starting at `0:00`.

### Simulations

| `--sim` | What it shows | Useful flags |
| --- | --- | --- |
| `fourier` | Fourier epicycles tracing a closed curve | `--preset treble\|star\|heart\|spiral`, `--path`, `--image` |
| `pendulum` | Chaotic double pendulum with luminous trails | `--preset double`, `--gravity`, `--damping` |
| `orbital` | N-body gravitational choreography | `--preset figure8\|solar\|binary` |
| `waves` | 2D wave-equation interference | `--preset doubleslit\|ripple\|cavity` |
| `boids` | Reynolds flocking with predator and attractor | `--preset flock` |
| `sorting` | Sorting algorithms as a luminous spectrum | `--algo`, `--n-items` |

Themes: `obsidian`, `blueprint`, `solar`, `emerald`.

`--hud` draws the simulation title, live telemetry (including scale, root, and synth), and formula overlay.

## Development

```bash
ruff check
pytest
```

## Protecting input files and previous exports

Use separate files for `--out`, `--export-wav`, `--export-midi` and
`--export-chapters`. The CLI checks the merged command and configuration
before rendering. No output may refer to `--config`, `--path`, `--image` or
another output. This includes hard links, paths through a linked directory
and different spellings of a file that does not yet exist. The CLI returns
exit code 1 for a conflict. Symlinks and directories are rejected as file
destinations. Existing unrelated regular files can be updated.

In Python, `render_video` protects the supplied path and image. If you loaded
a configuration yourself, pass `config_path=...` so that file is also
protected. This argument only identifies the file. It does not load options.
`mux_av` checks both input streams, and the proof sheet protects its input logo.

Each requested file is prepared beside its destination. Allow room for all
new files plus the working video and audio. If an encoder or chapter write
fails, the previous set stays in place. Once every result is nonempty and
the paths have been checked again, Sonify replaces the auxiliary files and
then the MP4. Each rename is atomic on a local filesystem. A crash or rename
failure during this last step can leave a mixture of versions. Avoid moving
or editing the files during export.

Standalone WAV, MIDI, chapter, video and gallery writers also use temporary
files. A nonempty file can still contain invalid data. Verify important
exports by opening them in the target application.

Run the following checks with the development dependencies and FFmpeg.
They include an interrupted export followed by a successful retry with
three silent synthetic frames.

```sh
python -m pytest -q tests/test_export_paths.py tests/test_output_commit.py tests/test_video_writer.py
```

## Safe video output

Use `with FrameWriter(path, width, height, fps) as writer:` and call `writer.write(frame)` inside the block. Only a successful block with at least one frame replaces the destination. An error or interrupt stops FFmpeg and discards partial output. Explicit `close()` is also supported. Dimensions are cropped to the even output size. Smaller frames are rejected. Supply RGB arrays with three channels.

### Checking Studio menus

To test the native menu colors, form labels and preview at eight window widths,
start Studio on loopback and pass its printed URL to the test. Run this from
the repository root with Node.js, Playwright and its Chromium browser installed
for testing.

```sh
node tests/check-studio.cjs http://127.0.0.1:8000/
```

Set `STUDIO_BROWSER` to `webkit` or `firefox` to use that Playwright browser.
