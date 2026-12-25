"""The end-to-end measure() function: scale handling and output structure on synthetic images."""

from __future__ import annotations

import numpy as np
import pytest

from crackmeter.pipeline import CrackConfig, measure
from crackmeter.synth import make_crack_sample


def test_measure_with_marker_recovers_scale_and_finds_cracks() -> None:
    s = make_crack_sample(size=160, seed=21, marker=True)
    result = measure(s.image, marker_mm=s.marker_mm)
    assert result.scale_source == "marker"
    assert result.mm_per_px == pytest.approx(s.mm_per_px, rel=0.02)
    assert len(result.cracks) >= 1
    assert result.total_length_mm > 0


def test_each_crack_has_consistent_arrays_and_severity() -> None:
    s = make_crack_sample(size=160, seed=22, marker=True)
    result = measure(s.image, marker_mm=s.marker_mm)
    for crack in result.cracks:
        assert crack.pixels.shape[1] == 2
        assert len(crack.width_mm) == len(crack.pixels)
        assert len(crack.edt_width_mm) == len(crack.pixels)
        assert crack.severity in {"hairline", "medium", "wide", "unknown"}
        assert crack.length_mm > 0


def test_given_scale_is_used_without_marker() -> None:
    img = np.full((64, 64), 0.6, dtype=np.float32)
    result = measure(img, mm_per_px=0.2)
    assert result.scale_source == "given"
    assert result.mm_per_px == 0.2
    assert result.cracks == []
    assert np.isnan(result.max_width_mm)


def test_measure_requires_some_scale() -> None:
    with pytest.raises(ValueError):
        measure(np.full((40, 40), 0.6, dtype=np.float32))


def test_marker_requested_but_absent_raises() -> None:
    with pytest.raises(RuntimeError):
        measure(np.full((64, 64), 0.6, dtype=np.float32), marker_mm=20.0)


def test_non_positive_scale_is_rejected() -> None:
    with pytest.raises(ValueError):
        measure(np.full((40, 40), 0.6, dtype=np.float32), mm_per_px=0.0)


def test_custom_config_is_accepted() -> None:
    s = make_crack_sample(size=128, seed=23, marker=True)
    cfg = CrackConfig(high=0.3, low=0.08, min_crack_px=20.0)
    result = measure(s.image, marker_mm=s.marker_mm, config=cfg)
    assert all(c.length_mm >= 20.0 * result.mm_per_px - 1e-9 for c in result.cracks)
