"""Evaluation against synthetic ground truth.

* Pixel precision, recall and F1 of the predicted crack mask against the ground-truth centreline, with a
  2 px tolerance (a predicted pixel is correct if it lies within 2 px of the centreline, and a centreline
  pixel is found if a predicted pixel lies within 2 px of it).
* Width error in mm: every ground-truth centreline pixel is matched to the nearest measured skeleton
  pixel within 2 px, and the measured width is compared with the true width. Errors are reported for
  the sub-pixel profile estimator and for the distance-transform baseline, and broken down by width bin.
* Length error (%) against the ground-truth polyline length and scale error (%) of the marker calibration.
* ``run_bench`` runs the whole pipeline on a seeded set of synthetic samples and pools the results.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.spatial import cKDTree

from crackmeter.pipeline import CrackConfig, Measurement, measure
from crackmeter.ridge import blackhat_mask
from crackmeter.synth import CrackSample, make_crack_sample

FloatArray = NDArray[np.float64]
WIDTH_BINS: tuple[tuple[str, float, float], ...] = (
    ("lt_0.3mm", 0.0, 0.3),
    ("0.3_to_1mm", 0.3, 1.0),
    ("gt_1mm", 1.0, float("inf")),
)


@dataclass
class PixelScores:
    """Precision, recall and F1 with a pixel tolerance."""

    precision: float
    recall: float
    f1: float


def pixel_scores(pred_mask: NDArray[np.bool_], gt_centreline: NDArray[np.bool_], tol_px: float = 2.0) -> PixelScores:
    """Tolerance-based precision, recall and F1 of a predicted mask against a ground-truth centreline."""
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_centreline, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError("prediction and ground truth must have the same shape")
    precision = 0.0
    recall = 0.0
    if pred.any() and gt.any():
        d_gt = ndimage.distance_transform_edt(~gt)
        d_pred = ndimage.distance_transform_edt(~pred)
        precision = float(np.mean(d_gt[pred] <= tol_px))
        recall = float(np.mean(d_pred[gt] <= tol_px))
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return PixelScores(precision=precision, recall=recall, f1=f1)


def match_widths(
    gt_pts: FloatArray,
    gt_w: FloatArray,
    pred_pts: FloatArray,
    pred_w: FloatArray,
    max_dist_px: float = 2.0,
) -> tuple[FloatArray, FloatArray]:
    """Match ground-truth points to the nearest prediction within ``max_dist_px``.

    Returns the ground-truth widths of matched points and the signed errors ``predicted - true`` (mm).
    Points with a NaN width on either side are dropped.
    """
    if len(gt_pts) == 0 or len(pred_pts) == 0:
        return np.zeros(0), np.zeros(0)
    tree = cKDTree(np.asarray(pred_pts, dtype=np.float64))
    dist, idx = tree.query(np.asarray(gt_pts, dtype=np.float64), distance_upper_bound=max_dist_px)
    valid = np.isfinite(dist)
    gw = np.asarray(gt_w, dtype=np.float64)[valid]
    pw = np.asarray(pred_w, dtype=np.float64)[idx[valid]]
    ok = np.isfinite(gw) & np.isfinite(pw)
    return gw[ok], (pw - gw)[ok]


@dataclass
class SampleScores:
    """Scores of one synthetic sample. Width arrays hold one entry per matched ground-truth pixel."""

    precision: float
    recall: float
    f1: float
    baseline_f1: float
    length_error_pct: float
    scale_error_pct: float
    gt_widths_mm: FloatArray
    subpixel_errors_mm: FloatArray
    edt_gt_widths_mm: FloatArray
    edt_errors_mm: FloatArray


def _nanmean(values: FloatArray) -> float:
    vals = values[np.isfinite(values)]
    return float(vals.mean()) if vals.size else float("nan")


def evaluate_sample(
    sample: CrackSample,
    measurement: Measurement,
    baseline_mask: NDArray[np.bool_] | None = None,
) -> SampleScores:
    """Compare a measurement with the ground truth of the sample they were made from."""
    scores = pixel_scores(measurement.mask, sample.centerline)
    base_f1 = float("nan")
    if baseline_mask is not None:
        base_f1 = pixel_scores(baseline_mask, sample.centerline).f1
    gt_rows, gt_cols = np.nonzero(np.isfinite(sample.width_map_mm))
    gt_pts = np.column_stack([gt_rows, gt_cols]).astype(np.float64)
    gt_w = np.asarray(sample.width_map_mm[gt_rows, gt_cols], dtype=np.float64)
    pix, sub, edt = measurement.points()
    gw_sub, err_sub = match_widths(gt_pts, gt_w, pix.astype(np.float64), sub)
    gw_edt, err_edt = match_widths(gt_pts, gt_w, pix.astype(np.float64), edt)
    length_err = float("nan")
    if sample.length_mm > 0:
        length_err = 100.0 * abs(measurement.total_length_mm - sample.length_mm) / sample.length_mm
    scale_err = float("nan")
    if measurement.scale_source == "marker" and sample.mm_per_px > 0:
        scale_err = 100.0 * abs(measurement.mm_per_px - sample.mm_per_px) / sample.mm_per_px
    return SampleScores(
        precision=scores.precision,
        recall=scores.recall,
        f1=scores.f1,
        baseline_f1=base_f1,
        length_error_pct=length_err,
        scale_error_pct=scale_err,
        gt_widths_mm=gw_sub,
        subpixel_errors_mm=err_sub,
        edt_gt_widths_mm=gw_edt,
        edt_errors_mm=err_edt,
    )


@dataclass
class BenchReport:
    """Per-sample scores of a benchmark run plus the parameters that produced them."""

    n: int
    seed: int
    size: int
    scores: list[SampleScores] = field(default_factory=list)

    def summary(self) -> dict[str, float]:
        """Pooled and averaged metrics over all samples."""

        def mean_of(values: list[float]) -> float:
            return _nanmean(np.asarray(values, dtype=np.float64))

        sub_err = _cat([s.subpixel_errors_mm for s in self.scores])
        sub_gt = _cat([s.gt_widths_mm for s in self.scores])
        edt_err = _cat([s.edt_errors_mm for s in self.scores])
        edt_gt = _cat([s.edt_gt_widths_mm for s in self.scores])
        out: dict[str, float] = {
            "precision": mean_of([s.precision for s in self.scores]),
            "recall": mean_of([s.recall for s in self.scores]),
            "f1": mean_of([s.f1 for s in self.scores]),
            "baseline_f1": mean_of([s.baseline_f1 for s in self.scores]),
            "length_error_pct": mean_of([s.length_error_pct for s in self.scores]),
            "scale_error_pct": mean_of([s.scale_error_pct for s in self.scores]),
            "width_mae_subpixel_mm": _mae(sub_err),
            "width_rmse_subpixel_mm": _rmse(sub_err),
            "width_mae_edt_mm": _mae(edt_err),
            "width_rmse_edt_mm": _rmse(edt_err),
            "matched_pixels": float(sub_err.size),
        }
        for name, lo, hi in WIDTH_BINS:
            m_sub = (sub_gt >= lo) & (sub_gt < hi)
            m_edt = (edt_gt >= lo) & (edt_gt < hi)
            out[f"mae_subpixel_{name}_mm"] = _mae(sub_err[m_sub])
            out[f"mae_edt_{name}_mm"] = _mae(edt_err[m_edt])
            out[f"count_{name}"] = float(m_sub.sum())
        return out


def _cat(parts: list[FloatArray]) -> FloatArray:
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)


def _mae(err: FloatArray) -> float:
    return float(np.mean(np.abs(err))) if err.size else float("nan")


def _rmse(err: FloatArray) -> float:
    return float(np.sqrt(np.mean(err * err))) if err.size else float("nan")


def run_bench(n: int = 40, seed: int = 3, size: int = 192, config: CrackConfig | None = None) -> BenchReport:
    """Run the pipeline on ``n`` seeded synthetic samples (with a printed marker) and score them.

    The baseline is a black-hat threshold on the raw image, with the marker region excluded.
    """
    report = BenchReport(n=n, seed=seed, size=size)
    for i in range(n):
        sample = make_crack_sample(size=size, seed=seed + i, marker=True)
        meas = measure(sample.image, marker_mm=sample.marker_mm, config=config)
        baseline = blackhat_mask(sample.image, kernel_px=15, threshold=0.12) & ~meas.excluded
        report.scores.append(evaluate_sample(sample, meas, baseline))
    return report


def _fmt(value: float) -> str:
    return "n/a" if not np.isfinite(value) else f"{value:.3f}"


def render_markdown(report: BenchReport) -> str:
    """Markdown table of the benchmark summary, written by the ``bench`` command."""
    s = report.summary()
    lines = [
        "# Benchmark results",
        "",
        f"Command: `crackmeter bench --n {report.n} --seed {report.seed} --size {report.size}`",
        "",
        "Synthetic samples with exact ground truth and a printed marker for scale. Pixel tolerance 2 px.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Pixel precision | {_fmt(s['precision'])} |",
        f"| Pixel recall | {_fmt(s['recall'])} |",
        f"| Pixel F1 | {_fmt(s['f1'])} |",
        f"| Baseline (black-hat) F1 | {_fmt(s['baseline_f1'])} |",
        f"| Length error, mean (%) | {_fmt(s['length_error_pct'])} |",
        f"| Scale error, mean (%) | {_fmt(s['scale_error_pct'])} |",
        f"| Width MAE, sub-pixel (mm) | {_fmt(s['width_mae_subpixel_mm'])} |",
        f"| Width RMSE, sub-pixel (mm) | {_fmt(s['width_rmse_subpixel_mm'])} |",
        f"| Width MAE, distance transform (mm) | {_fmt(s['width_mae_edt_mm'])} |",
        f"| Width RMSE, distance transform (mm) | {_fmt(s['width_rmse_edt_mm'])} |",
        f"| Matched centreline pixels | {int(s['matched_pixels'])} |",
        "",
        "| Width bin (true width) | Pixels | MAE sub-pixel (mm) | MAE distance transform (mm) |",
        "|---|---|---|---|",
    ]
    for name, _, _ in WIDTH_BINS:
        lines.append(
            f"| {name} | {int(s[f'count_{name}'])} | {_fmt(s[f'mae_subpixel_{name}_mm'])} "
            f"| {_fmt(s[f'mae_edt_{name}_mm'])} |"
        )
    lines.append("")
    return "\n".join(lines)
