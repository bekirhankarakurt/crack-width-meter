"""Metrics: pixel scores with a tolerance, width matching and pooled summaries."""

from __future__ import annotations

import numpy as np
import pytest

from crackmeter.evaluate import (
    BenchReport,
    SampleScores,
    match_widths,
    pixel_scores,
    render_markdown,
)


def _line_mask(size: int = 40, row: int = 20) -> np.ndarray:
    mask = np.zeros((size, size), dtype=bool)
    mask[row, 5 : size - 5] = True
    return mask


def test_identical_masks_score_one() -> None:
    line = _line_mask()
    scores = pixel_scores(line, line)
    assert scores.precision == pytest.approx(1.0)
    assert scores.recall == pytest.approx(1.0)
    assert scores.f1 == pytest.approx(1.0)


def test_shift_beyond_tolerance_scores_zero() -> None:
    gt = _line_mask(row=20)
    pred = _line_mask(row=26)
    assert pixel_scores(pred, gt, tol_px=2.0).f1 == pytest.approx(0.0)


def test_shift_within_tolerance_still_scores_one() -> None:
    gt = _line_mask(row=20)
    pred = _line_mask(row=21)
    assert pixel_scores(pred, gt, tol_px=2.0).f1 == pytest.approx(1.0)


def test_empty_prediction_scores_zero() -> None:
    gt = _line_mask()
    scores = pixel_scores(np.zeros_like(gt), gt)
    assert scores.f1 == 0.0


def test_shape_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError):
        pixel_scores(np.zeros((4, 4), bool), np.zeros((5, 5), bool))


def test_match_widths_returns_signed_errors() -> None:
    gt_pts = np.array([[10.0, 1.0], [10.0, 2.0], [10.0, 3.0]])
    gt_w = np.array([0.5, 0.5, 0.5])
    pred_pts = np.array([[10.0, 1.0], [10.0, 2.0], [10.0, 3.0]])
    pred_w = np.array([0.6, 0.45, 0.5])
    gw, err = match_widths(gt_pts, gt_w, pred_pts, pred_w)
    assert gw.shape == (3,)
    assert np.allclose(err, [0.1, -0.05, 0.0])


def test_match_widths_ignores_points_beyond_distance() -> None:
    gt_pts = np.array([[10.0, 1.0]])
    gt_w = np.array([0.5])
    pred_pts = np.array([[30.0, 30.0]])
    pred_w = np.array([0.5])
    gw, err = match_widths(gt_pts, gt_w, pred_pts, pred_w, max_dist_px=2.0)
    assert gw.size == 0
    assert err.size == 0


def test_match_widths_with_no_predictions_is_empty() -> None:
    gw, err = match_widths(np.array([[1.0, 1.0]]), np.array([0.3]), np.zeros((0, 2)), np.zeros(0))
    assert gw.size == 0 and err.size == 0


def test_summary_pools_errors_and_bins() -> None:
    sc = SampleScores(
        precision=1.0,
        recall=1.0,
        f1=1.0,
        baseline_f1=0.5,
        length_error_pct=2.0,
        scale_error_pct=1.0,
        gt_widths_mm=np.array([0.2, 0.5, 1.5]),
        subpixel_errors_mm=np.array([0.1, -0.1, 0.2]),
        edt_gt_widths_mm=np.array([0.2, 0.5, 1.5]),
        edt_errors_mm=np.array([0.3, 0.3, 0.3]),
    )
    report = BenchReport(n=1, seed=0, size=64, scores=[sc])
    s = report.summary()
    assert s["f1"] == pytest.approx(1.0)
    assert s["width_mae_subpixel_mm"] == pytest.approx((0.1 + 0.1 + 0.2) / 3)
    assert s["width_mae_edt_mm"] == pytest.approx(0.3)
    assert s["count_lt_0.3mm"] == 1.0
    assert s["mae_subpixel_gt_1mm_mm"] == pytest.approx(0.2)


def test_markdown_contains_table_and_command() -> None:
    sc = SampleScores(1.0, 1.0, 1.0, 0.5, 0.0, 0.0, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
    text = render_markdown(BenchReport(n=2, seed=7, size=64, scores=[sc]))
    assert "crackmeter bench --n 2 --seed 7 --size 64" in text
    assert "| Pixel F1 |" in text
