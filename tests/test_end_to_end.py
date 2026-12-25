"""Benchmark subset: pixel F1 and sub-pixel width MAE on a few seeded synthetic samples."""

from __future__ import annotations

from crackmeter.evaluate import run_bench


def test_benchmark_subset_meets_accuracy_targets() -> None:
    report = run_bench(n=3, seed=40, size=160)
    summary = report.summary()
    assert summary["f1"] > 0.8
    assert summary["width_mae_subpixel_mm"] < 0.15
