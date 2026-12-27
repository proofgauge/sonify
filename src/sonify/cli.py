"""Command-line interface for sonify."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sonify.config import load_config
from sonify.gallery import render_gallery
from sonify.pipeline import render_video
from sonify.sims import PRESETS, SIM_ALIASES, SIMS, resolve_sim_name
from sonify.studio import run_studio

_CONFIG_KEYS = {
    "sim",
    "out",
    "aspect",
    "fps",
    "duration",
    "theme",
    "hud",
    "preset",
    "path",
    "algo",
    "seed",
    "scale",
    "root",
    "synth",
    "reverb",
    "export_wav",
    "export_midi",
    "midi_type",
    "hook_title",
    "export_chapters",
    "harmonics",
    "image",
    "gravity",
    "trail_length",
    "bodies",
    "wave_speed",
    "damping",
    "sources",
    "count",
    "separation",
    "alignment",
    "cohesion",
    "n_items",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sonify",
        description="Physics and mathematics visualization with procedural sonification.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    render = sub.add_parser("render", help="Render a simulation to H.264 MP4 with soundtrack")
    render.add_argument("--config", default=None, type=Path, help="JSON or YAML parameter file")
    render.add_argument("--sim", default=None, choices=sorted([*SIMS, *SIM_ALIASES]))
    render.add_argument("--out", default=None, type=Path)
    render.add_argument("--aspect", default="16:9", choices=["16:9", "9:16"])
    render.add_argument("--fps", default=30, type=int, choices=[30, 60])
    render.add_argument("--duration", default=10.0, type=float)
    render.add_argument(
        "--theme",
        default="obsidian",
        choices=["obsidian", "blueprint", "solar", "emerald"],
    )
    render.add_argument("--hud", action="store_true")
    render.add_argument("--preset", default=None)
    render.add_argument("--path", default=None, help="Custom Fourier SVG or x y point path")
    render.add_argument(
        "--algo",
        default=None,
        choices=["quicksort", "mergesort", "heapsort", "radix", "shell"],
    )
    render.add_argument("--seed", default=7, type=int)
    render.add_argument(
        "--scale",
        default="pentatonic",
        choices=["pentatonic", "major", "minor", "dorian", "lydian", "chromatic"],
    )
    render.add_argument("--root", default="A3")
    render.add_argument("--synth", default="sine", choices=["sine", "marimba", "bell", "pad"])
    render.add_argument("--reverb", default=0.0, type=float)
    render.add_argument("--export-wav", default=None, type=Path)
    render.add_argument("--export-midi", default=None, type=Path)
    render.add_argument("--midi-type", default=1, type=int, choices=[0, 1])
    render.add_argument("--hook-title", default=None)
    render.add_argument("--export-chapters", default=None, type=Path)
    render.add_argument("--harmonics", default=None, type=int)
    render.add_argument(
        "--image",
        default=None,
        help="PNG whose outer contour becomes a Fourier path",
    )
    render.add_argument("--gravity", default=None, type=float)
    render.add_argument("--trail-length", default=None, type=int)
    render.add_argument("--bodies", default=None, type=int)
    render.add_argument("--wave-speed", default=None, type=float)
    render.add_argument("--damping", default=None, type=float)
    render.add_argument("--sources", default=None, type=int)
    render.add_argument("--count", default=None, type=int)
    render.add_argument("--separation", default=None, type=float)
    render.add_argument("--alignment", default=None, type=float)
    render.add_argument("--cohesion", default=None, type=float)
    render.add_argument("--n-items", default=None, type=int)

    gallery = sub.add_parser("gallery", help="Render a showcase sheet of all simulations")
    gallery.add_argument("--out", required=True, type=Path)
    gallery.add_argument("--width", default=3200, type=int)
    gallery.add_argument("--height", default=1800, type=int)

    studio = sub.add_parser("studio", help="Open the local dark-mode studio web UI")
    studio.add_argument("--host", default="127.0.0.1")
    studio.add_argument("--port", default=8768, type=int)
    studio.add_argument(
        "--no-open",
        action="store_true",
        help="Do not open a browser window automatically",
    )
    return parser


def _explicit_flags(argv: list[str] | None) -> set[str]:
    tokens = sys.argv[1:] if argv is None else argv
    flags = set()
    for token in tokens:
        if token.startswith("--"):
            flags.add(token[2:].split("=", 1)[0].replace("-", "_"))
    return flags


def _merge_config(args: argparse.Namespace, argv: list[str] | None) -> argparse.Namespace:
    if args.config is None:
        return args
    data = load_config(args.config)
    explicit = _explicit_flags(argv)
    for key, value in data.items():
        norm = str(key).replace("-", "_")
        if norm not in _CONFIG_KEYS:
            raise ValueError(f"unknown config key {key!r}")
        if norm in explicit:
            continue
        if norm in {"out", "export_wav", "export_midi", "export_chapters", "image", "path"}:
            value = Path(value) if value is not None else None
        setattr(args, norm, value)
    return args


def _params_from_args(args: argparse.Namespace) -> dict:
    mapping = {
        "harmonics": args.harmonics,
        "image": str(args.image) if args.image else None,
        "gravity": args.gravity,
        "trail_length": args.trail_length,
        "bodies": args.bodies,
        "wave_speed": args.wave_speed,
        "damping": args.damping,
        "sources": args.sources,
        "count": args.count,
        "separation": args.separation,
        "alignment": args.alignment,
        "cohesion": args.cohesion,
        "n_items": args.n_items,
    }
    return {key: value for key, value in mapping.items() if value is not None}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "render":
            args = _merge_config(args, argv)
            if args.sim is None or args.out is None:
                raise ValueError("render requires --sim and --out, or a config that sets them")
            args.sim = resolve_sim_name(args.sim)
            if args.preset is not None:
                allowed = PRESETS[args.sim]
                custom = args.sim == "fourier" and (args.path or args.image)
                if args.preset not in allowed and not custom:
                    raise ValueError(
                        f"unknown preset {args.preset!r} for {args.sim}; "
                        f"choose one of: {', '.join(allowed)}"
                    )
            if not 0.0 <= float(args.reverb) <= 1.0:
                raise ValueError("reverb must be between 0 and 1")
            render_video(
                sim_name=args.sim,
                out_path=args.out,
                aspect=args.aspect,
                fps=args.fps,
                duration=args.duration,
                theme=args.theme,
                hud=bool(args.hud),
                preset=args.preset,
                path=str(args.path) if args.path else None,
                algo=args.algo,
                seed=args.seed,
                params=_params_from_args(args),
                scale=args.scale,
                root=args.root,
                synth=args.synth,
                reverb=float(args.reverb),
                export_wav=args.export_wav,
                export_midi=args.export_midi,
                midi_type=int(args.midi_type),
                hook_title=args.hook_title,
                export_chapters=args.export_chapters,
                config_path=args.config,
            )
            print(args.out)
            return 0
        if args.command == "gallery":
            render_gallery(args.out, width=args.width, height=args.height)
            print(args.out)
            return 0
        if args.command == "studio":
            run_studio(host=args.host, port=args.port, open_browser=not args.no_open)
            return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"sonify: {exc}", file=sys.stderr)
        return 1
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
