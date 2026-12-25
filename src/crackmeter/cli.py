"""Command line interface.

Sub-commands:

* ``measure IMAGE`` measures cracks in a photo (scale from ``--marker-mm`` or ``--mm-per-px``).
* ``synth`` writes synthetic samples with ground truth to a directory.
* ``bench`` runs the seeded benchmark and writes a Markdown table.
* ``demo`` renders the four-panel demo figure from one synthetic sample.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from crackmeter.evaluate import render_markdown, run_bench
from crackmeter.pipeline import measure
from crackmeter.report import render_demo, render_overlay, write_json
from crackmeter.synth import make_crack_sample, write_sample


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="crackmeter", description="Crack detection and width in millimetres.")
    sub = parser.add_subparsers(dest="command", required=True)

    measure_p = sub.add_parser("measure", help="measure cracks in a photo")
    measure_p.add_argument("image", type=Path, help="grey or colour image file (PNG, JPEG, ...)")
    scale = measure_p.add_mutually_exclusive_group()
    scale.add_argument("--mm-per-px", type=float, help="known scale of the image")
    scale.add_argument("--marker-mm", type=float, help="side of the printed square marker in mm")
    measure_p.add_argument("-o", "--overlay", type=Path, help="write the width overlay image here")
    measure_p.add_argument("--json", type=Path, help="write the JSON report here")

    synth_p = sub.add_parser("synth", help="write synthetic samples with ground truth")
    synth_p.add_argument("--n", type=int, default=1, help="number of samples")
    synth_p.add_argument("--seed", type=int, default=0, help="seed of the first sample")
    synth_p.add_argument("--size", type=int, default=192, help="image side in pixels")
    synth_p.add_argument("--marker", action="store_true", help="print a scale marker in the image")
    synth_p.add_argument("--out", type=Path, required=True, help="output directory")

    bench_p = sub.add_parser("bench", help="run the synthetic benchmark")
    bench_p.add_argument("--n", type=int, default=40, help="number of samples")
    bench_p.add_argument("--seed", type=int, default=3, help="seed of the first sample")
    bench_p.add_argument("--size", type=int, default=192, help="image side in pixels")
    bench_p.add_argument("--out", type=Path, help="write the Markdown table here (default: stdout)")

    demo_p = sub.add_parser("demo", help="render the demo figure from one synthetic sample")
    demo_p.add_argument("--out", type=Path, default=Path("docs"), help="output directory")
    demo_p.add_argument("--seed", type=int, default=3, help="seed of the demo sample")
    demo_p.add_argument("--size", type=int, default=192, help="image side in pixels")
    return parser


def _cmd_measure(args: argparse.Namespace) -> int:
    image = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"cannot read image: {args.image}")
    result = measure(image, mm_per_px=args.mm_per_px, marker_mm=args.marker_mm)
    print(f"scale: {result.mm_per_px:.5f} mm/px ({result.scale_source})")
    print(f"cracks: {len(result.cracks)}  total length: {result.total_length_mm:.1f} mm")
    for crack in result.cracks:
        print(
            f"  crack {crack.index}: length {crack.length_mm:.1f} mm, "
            f"width max {crack.width_max_mm:.2f} mm, p95 {crack.width_p95_mm:.2f} mm, {crack.severity}"
        )
    if args.overlay is not None:
        render_overlay(image, result, args.overlay)
        print(f"overlay written to {args.overlay}")
    if args.json is not None:
        write_json(result, args.json)
        print(f"report written to {args.json}")
    return 0


def _cmd_synth(args: argparse.Namespace) -> int:
    for i in range(args.n):
        seed = args.seed + i
        sample = make_crack_sample(size=args.size, seed=seed, marker=args.marker)
        paths = write_sample(sample, args.out, f"crack_{seed:04d}")
        print(f"sample seed {seed}: {paths[0]}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    report = run_bench(n=args.n, seed=args.seed, size=args.size)
    text = render_markdown(report)
    if args.out is None:
        print(text)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"benchmark table written to {args.out}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    sample = make_crack_sample(size=args.size, seed=args.seed, marker=True)
    result = measure(sample.image, marker_mm=sample.marker_mm)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "demo.png"
    render_demo(sample, result, target)
    print(f"demo figure written to {target}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns the process exit code (2 for user errors)."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    handlers = {"measure": _cmd_measure, "synth": _cmd_synth, "bench": _cmd_bench, "demo": _cmd_demo}
    try:
        return handlers[args.command](args)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
