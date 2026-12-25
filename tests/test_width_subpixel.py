"""Sub-pixel width of straight cracks of known width (1.5, 3 and 6 px) is within a quarter pixel."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import ndtr

from crackmeter.width import profile_width_px, tangent_at

SIGMA = 0.75


def _render(width_px: float, size: int = 80, centre: float = 40.0) -> np.ndarray:
    """Horizontal dark crack: a box of ``width_px`` blurred by a Gaussian of sigma 0.75 px."""
    y = np.arange(size, dtype=np.float64)[:, None]
    coverage = ndtr((y - centre + width_px / 2) / SIGMA) - ndtr((y - centre - width_px / 2) / SIGMA)
    return np.broadcast_to(0.6 - 0.3 * coverage, (size, size)).copy()


@pytest.mark.parametrize("width_px", [1.5, 3.0, 6.0])
def test_subpixel_width_within_quarter_pixel(width_px: float) -> None:
    img = _render(width_px)
    estimates = [profile_width_px(img, 40, x, (0.0, 1.0), half_window=10.0) for x in range(20, 60, 2)]
    assert abs(float(np.median(estimates)) - width_px) < 0.25


def test_width_grows_monotonically_with_true_width() -> None:
    widths = []
    for true_w in (1.5, 3.0, 6.0):
        img = _render(true_w)
        widths.append(profile_width_px(img, 40, 40, (0.0, 1.0), half_window=10.0))
    assert widths[0] < widths[1] < widths[2]


def test_profile_fit_on_flat_image_is_finite_and_non_negative() -> None:
    img = np.full((40, 40), 0.6)
    value = profile_width_px(img, 20, 20, (0.0, 1.0), half_window=6.0)
    assert np.isfinite(value)
    assert value >= 0.0


def test_tangent_of_horizontal_points_is_horizontal() -> None:
    path = np.array([[10, x] for x in range(20)], dtype=np.int64)
    ty, tx = tangent_at(path, 10, half=4)
    assert abs(abs(ty)) < 1e-9
    assert abs(abs(tx) - 1.0) < 1e-9


def test_tangent_of_diagonal_points_is_diagonal() -> None:
    path = np.array([[i, i] for i in range(20)], dtype=np.int64)
    ty, tx = tangent_at(path, 10, half=4)
    assert abs(abs(ty) - abs(tx)) < 1e-6
