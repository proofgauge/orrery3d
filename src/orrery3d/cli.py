"""Command-line interface for orrery3d."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from orrery3d import __version__
from orrery3d.observations import EVENTS, mars_observations
from orrery3d.presets import PRESET_NAMES, PRESETS


def parse_resolution(value: str) -> tuple[int, int]:
    try:
        w, h = value.lower().split("x")
        return int(w), int(h)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"resolution must look like 1280x720, got {value!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orrery3d",
        description="Procedural Keplerian solar-system orrery, retrograde loop and eclipse simulator (CPU-only).",
    )
    parser.add_argument("--version", action="version", version=f"orrery3d {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("render", help="render a still (PNG) or animation (GIF/MP4)")
    r.add_argument("-p", "--preset", default="inner-solar", choices=PRESET_NAMES)
    r.add_argument("-o", "--output", default="orrery.png", help="output path (.png, .gif or .mp4)")
    r.add_argument("-f", "--format", choices=("png", "gif", "mp4"), help="override format from extension")
    r.add_argument("--tilt", type=float, default=None, help="camera elevation above the ecliptic, degrees (3-90)")
    r.add_argument("--azimuth", type=float, default=None, help="camera azimuth, degrees")
    r.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier (1 = preset pacing)")
    epoch = r.add_mutually_exclusive_group()
    epoch.add_argument("--days", type=float, default=None,
                       help="simulation epoch: J2000 days for inner/outer, 0-1 progress for other diagrams")
    epoch.add_argument("--event", choices=tuple(EVENTS.values()), help="start mars-retrograde at a model event")
    r.add_argument("--trails", type=float, default=1.0, help="trail length multiplier (0 disables trails)")
    r.add_argument("--seed", type=int, default=None, help="background star/texture seed")
    r.add_argument("--no-labels", action="store_true", help="hide titles and labels")
    r.add_argument("--duration", type=float, default=6.0, help="animation length in seconds")
    r.add_argument("--fps", type=float, default=24.0)
    r.add_argument("--frame", type=int, help="Save a zero-based animation frame as PNG using --duration and --fps")
    r.add_argument("--resolution", type=parse_resolution, default=(1280, 720), help="WxH, e.g. 1920x1080")
    r.add_argument("--progress", action="store_true", help="print frame progress to stderr")
    r.add_argument("--json", action="store_true", help="print a JSON report")

    obs = sub.add_parser("observe", help="tabulate the Mars retrograde scene in CSV or JSON")
    obs.add_argument("-o", "--output", type=Path, help="table path (default: standard output)")
    obs.add_argument("-f", "--format", choices=("csv", "json"), help="default: file extension, or CSV on stdout")
    mode = obs.add_mutually_exclusive_group()
    mode.add_argument("--samples", type=int, default=211, help="uniform samples (2-10001), plus four exact model events")
    mode.add_argument("--events-only", action="store_true", help="just the stations, closest approach and opposition")

    s = sub.add_parser("sheet", help="render the 6-preset proof sheet")
    s.add_argument("-o", "--output", default="proof-sheet.png")
    s.add_argument("--cell-width", type=int, default=800)
    s.add_argument("--seed", type=int, default=None)

    d = sub.add_parser("demo", help="render the animated demo montage GIF")
    d.add_argument("-o", "--output", default="demo.gif")
    d.add_argument("--width", type=int, default=480)
    d.add_argument("--fps", type=int, default=12)

    st = sub.add_parser("studio", help="launch the local dark-mode Web UI")
    st.add_argument("--host", default="127.0.0.1")
    st.add_argument("--port", type=int, default=8765)
    st.add_argument("--open", action="store_true", help="open the browser automatically")

    sub.add_parser("list", help="list presets")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "render":
            from orrery3d.export import render_to_file

            w, h = args.resolution
            if args.event:
                if args.preset != "mars-retrograde":
                    raise ValueError("--event requires --preset mars-retrograde")
                events = mars_observations(events_only=True)
                args.days = next(e.progress for e in events if e.event == args.event)

            def progress(done: int, total: int) -> None:
                print("\r" + f"orrery3d: frame {done}/{total}", end="", file=sys.stderr, flush=True)
                if done == total:
                    print(file=sys.stderr)

            report = render_to_file(
                args.output,
                args.preset,
                fmt=args.format,
                width=w,
                height=h,
                duration=args.duration,
                fps=args.fps,
                snapshot_frame=args.frame,
                progress=progress if args.progress else None,
                tilt=args.tilt,
                azimuth=args.azimuth,
                speed=args.speed,
                days=args.days,
                trails=args.trails,
                seed=args.seed,
                labels=not args.no_labels,
            )
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                plural = "s" if report["frames"] != 1 else ""
                print(
                    f"orrery3d: {report['preset']} -> {report['output']} "
                    f"({report['format']}, {report['frames']} frame{plural}, {report['resolution']})"
                )
            return 0
        if args.command == "observe":
            from orrery3d.observations import observation_table

            fmt = args.format or (args.output.suffix.lower()[1:] if args.output else "csv")
            table = observation_table(fmt, args.samples, events_only=args.events_only)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(table, encoding="utf-8", newline="")
            else:
                sys.stdout.write(table)
            return 0
        if args.command == "sheet":
            from orrery3d.sheet import build_proof_sheet

            out = build_proof_sheet(args.output, cell_width=args.cell_width, seed=args.seed)
            print(f"orrery3d: proof sheet -> {out}")
            return 0
        if args.command == "demo":
            from orrery3d.sheet import build_demo_gif

            out = build_demo_gif(args.output, width=args.width, fps=args.fps)
            print(f"orrery3d: demo montage -> {out}")
            return 0
        if args.command == "studio":
            from orrery3d.studio import run_studio

            run_studio(host=args.host, port=args.port, open_browser=args.open)
            return 0
        if args.command == "list":
            for name in PRESET_NAMES:
                print(f"  {name:<20} {PRESETS[name].description}")
            return 0
    except BrokenPipeError:
        return 1
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        print(f"orrery3d: error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
