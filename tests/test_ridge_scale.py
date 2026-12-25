"""Scale selection of the Frangi filter grows with the width of the dark line."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from crackmeter.ridge import frangi_response, hessian_eigenvalues


def _line(size: int, width: float, centre: float) -> np.ndarray:
    y = np.arange(size, dtype=np.float64)[:, None]
    coverage = ndtr((y - centre + width / 2) / 0.75) - ndtr((y - centre - width / 2) / 0.75)
    return np.broadcast_to(0.6 - 0.3 * coverage, (size, size)).copy()


def test_selected_scale_is_monotone_in_width() -> None:
    scales = []
    for width in (4.0, 8.0, 16.0):
        rr = frangi_response(_line(120, width, 60.0))
        scales.append(float(rr.scale_map[60, 60]))
    assert scales[0] <= scales[1] <= scales[2]
    assert scales[2] > scales[0]


def test_hessian_of_linear_ramp_is_zero() -> None:
    ramp = np.tile(np.linspace(0.0, 1.0, 64), (64, 1))
    lam1, lam2 = hessian_eigenvalues(ramp, 2.0)
    interior = (slice(10, 54), slice(10, 54))
    assert float(np.abs(lam1[interior]).max()) < 1e-6
    assert float(np.abs(lam2[interior]).max()) < 1e-6


def test_eigenvalues_are_ordered_by_magnitude() -> None:
    lam1, lam2 = hessian_eigenvalues(_line(64, 4.0, 32.0), 1.5)
    assert np.all(np.abs(lam1) <= np.abs(lam2) + 1e-12)
