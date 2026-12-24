"""Command-line interface for sonify."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sonify.gallery import render_gallery
from sonify.pipeline import render_video
from sonify.sims import PRESETS, SIMS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sonify",
        description="Physics and mathematics visualization with procedural sonification.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    render = sub.add_parser("render", help="Render a simulation to H.264 MP4 with soundtrack")
    render.add_argument("--sim", required=True, choices=sorted(SIMS))
    render.add_argument("--out", required=True, type=Path)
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

    gallery = sub.add_parser("gallery", help="Render a showcase sheet of all simulations")
    gallery.add_argument("--out", required=True, type=Path)
    gallery.add_argument("--width", default=3200, type=int)
    gallery.add_argument("--height", default=1800, type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "render":
            if args.preset is not None:
                allowed = PRESETS[args.sim]
                if args.sim == "sorting":
                    allowed = PRESETS["sorting"]
                if args.preset not in allowed and not (args.sim == "fourier" and args.path):
                    raise ValueError(
                        f"unknown preset {args.preset!r} for {args.sim}; "
                        f"choose one of: {', '.join(allowed)}"
                    )
            render_video(
                sim_name=args.sim,
                out_path=args.out,
                aspect=args.aspect,
                fps=args.fps,
                duration=args.duration,
                theme=args.theme,
                hud=args.hud,
                preset=args.preset,
                path=args.path,
                algo=args.algo,
                seed=args.seed,
            )
            print(args.out)
            return 0
        if args.command == "gallery":
            render_gallery(args.out, width=args.width, height=args.height)
            print(args.out)
            return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"sonify: {exc}", file=sys.stderr)
        return 1
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
