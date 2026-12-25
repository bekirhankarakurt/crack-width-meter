"""Ground truth produced by the synthetic renderer is consistent and deterministic."""

from __future__ import annotations

import numpy as np
import pytest

from crackmeter.synth import make_crack_sample, make_texture


def test_same_seed_gives_identical_sample() -> None:
    a = make_crack_sample(size=96, seed=11)
    b = make_crack_sample(size=96, seed=11)
    assert np.array_equal(a.image, b.image)
    assert np.array_equal(a.centerline, b.centerline)
    assert a.mm_per_px == b.mm_per_px


def test_different_seeds_give_different_images() -> None:
    a = make_crack_sample(size=96, seed=1)
    b = make_crack_sample(size=96, seed=2)
    assert not np.array_equal(a.image, b.image)


def test_width_map_is_finite_exactly_on_centreline() -> None:
    s = make_crack_sample(size=128, seed=4)
    assert s.centerline.any()
    assert np.array_equal(np.isfinite(s.width_map_mm), s.centerline)


def test_widths_stay_within_configured_range() -> None:
    s = make_crack_sample(size=128, seed=5, wmin_mm=0.2, wmax_mm=2.0)
    widths = s.width_map_mm[np.isfinite(s.width_map_mm)]
    assert widths.min() >= 0.2 - 1e-6
    assert widths.max() <= 2.0 + 1e-6


def test_crack_is_darker_than_surroundings_and_image_in_range() -> None:
    s = make_crack_sample(size=128, seed=6, noise=0.0)
    assert s.mask.any()
    assert s.image.min() >= 0.0
    assert s.image.max() <= 1.0
    assert s.image[s.mask].mean() < s.image[~s.mask].mean() - 0.1


def test_ground_truth_length_equals_polyline_length_in_mm() -> None:
    s = make_crack_sample(size=128, seed=7, mm_per_px=0.2)
    assert s.mm_per_px == 0.2
    expected = 0.0
    for pl in s.polylines:
        steps = np.diff(pl.pts, axis=0)
        expected += float(np.hypot(steps[:, 0], steps[:, 1]).sum()) * 0.2
    assert s.length_mm > 0
    assert s.length_mm == pytest.approx(expected)


def test_texture_has_requested_shape_and_range() -> None:
    tex = make_texture(64, np.random.default_rng(0))
    assert tex.shape == (64, 64)
    assert tex.dtype == np.float32
    assert tex.min() >= 0.05
    assert tex.max() <= 0.98
