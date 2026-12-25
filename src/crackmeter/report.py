"""Outputs of a measurement: JSON report, width overlay and the demo figure.

Figures are drawn with the object-oriented matplotlib API and the Agg canvas, so no display is needed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from crackmeter.enhance import to_gray_unit
from crackmeter.pipeline import Measurement
from crackmeter.synth import CrackSample


def _round(value: float) -> float | None:
    return round(float(value), 4) if math.isfinite(value) else None


def measurement_to_dict(measurement: Measurement) -> dict[str, object]:
    """JSON-serialisable summary of a measurement, including every crack's centreline and widths."""
    cracks: list[dict[str, object]] = []
    for crack in measurement.cracks:
        cracks.append(
            {
                "index": crack.index,
                "length_mm": _round(crack.length_mm),
                "width_max_mm": _round(crack.width_max_mm),
                "width_mean_mm": _round(crack.width_mean_mm),
                "width_p95_mm": _round(crack.width_p95_mm),
                "severity": crack.severity,
                "pixels_rc": [[int(r), int(c)] for r, c in crack.pixels.tolist()],
                "width_mm": [_round(v) for v in crack.width_mm.tolist()],
            }
        )
    return {
        "mm_per_px": _round(measurement.mm_per_px),
        "scale_source": measurement.scale_source,
        "n_cracks": len(measurement.cracks),
        "total_length_mm": _round(measurement.total_length_mm),
        "max_width_mm": _round(measurement.max_width_mm),
        "cracks": cracks,
    }


def write_json(measurement: Measurement, path: str | Path) -> None:
    """Write :func:`measurement_to_dict` to ``path`` as indented UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(measurement_to_dict(measurement), indent=2), encoding="utf-8")


def _canvas(width_in: float, height_in: float, dpi: int = 100) -> Figure:
    fig = Figure(figsize=(width_in, height_in), dpi=dpi)
    FigureCanvasAgg(fig)
    return fig


def render_overlay(image: NDArray[Any], measurement: Measurement, path: str | Path, dpi: int = 120) -> None:
    """Grey image with every skeleton pixel coloured by its sub-pixel width, with a colour bar."""
    gray = to_gray_unit(image)
    h, w = gray.shape
    fig = _canvas(w / 60.0 + 1.0, h / 60.0 + 0.6, dpi)
    ax = fig.add_subplot(1, 1, 1)
    ax.imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    pix, sub, _ = measurement.points()
    ok = np.isfinite(sub)
    if ok.any():
        vmax = max(float(sub[ok].max()), 0.5)
        scatter = ax.scatter(pix[ok, 1], pix[ok, 0], c=sub[ok], s=6, cmap="turbo", vmin=0.0, vmax=vmax)
        fig.colorbar(scatter, ax=ax, label="crack width (mm)", fraction=0.046, pad=0.04)
    ax.set_title(
        f"{len(measurement.cracks)} cracks, max width {measurement.max_width_mm:.2f} mm, "
        f"{measurement.mm_per_px:.4f} mm/px ({measurement.scale_source})",
        fontsize=9,
    )
    ax.axis("off")
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight")


def render_demo(sample: CrackSample, measurement: Measurement, path: str | Path, dpi: int = 100) -> None:
    """Four-panel figure: input, Frangi response, skeleton coloured by width, width along the main crack."""
    gray = to_gray_unit(sample.image)
    fig = _canvas(12.0, 9.0, dpi)
    axes = fig.subplots(2, 2)
    ax_in, ax_resp = axes[0][0], axes[0][1]
    ax_skel, ax_prof = axes[1][0], axes[1][1]

    ax_in.imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    ax_in.set_title("input (synthetic, with marker)")
    ax_in.axis("off")

    ax_resp.imshow(measurement.response, cmap="magma")
    ax_resp.set_title("Frangi response (max over scales)")
    ax_resp.axis("off")

    ax_skel.imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    pix, sub, _ = measurement.points()
    ok = np.isfinite(sub)
    if ok.any():
        vmax = max(float(sub[ok].max()), 0.5)
        sc = ax_skel.scatter(pix[ok, 1], pix[ok, 0], c=sub[ok], s=5, cmap="turbo", vmin=0.0, vmax=vmax)
        fig.colorbar(sc, ax=ax_skel, label="width (mm)", fraction=0.046, pad=0.04)
    ax_skel.set_title("skeleton coloured by measured width")
    ax_skel.axis("off")

    ax_prof.set_title("width along the main crack")
    ax_prof.set_xlabel("arc length along ground-truth centreline (mm)")
    ax_prof.set_ylabel("width (mm)")
    if sample.polylines:
        main = sample.polylines[0]
        steps = np.hypot(*np.diff(main.pts, axis=0).T)
        arc = np.concatenate([[0.0], np.cumsum(steps)]) * sample.mm_per_px
        ax_prof.plot(arc, main.width_mm, color="black", label="ground truth")
        if len(pix) and ok.any():
            tree = cKDTree(pix[ok].astype(np.float64))
            rows_cols = main.pts[:, ::-1]
            dist, idx = tree.query(rows_cols, distance_upper_bound=3.0)
            found = np.isfinite(dist)
            measured_idx = np.nonzero(ok)[0][idx[found]]
            ax_prof.scatter(arc[found], sub[measured_idx], s=8, color="tab:orange", label="measured")
        ax_prof.legend(loc="best")
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight")
