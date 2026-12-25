"""On a thin crack the sub-pixel profile width is closer to the truth than the distance-transform width."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.special import ndtr

from crackmeter.width import edt_width_px, profile_width_px


def _render(width_px: float, size: int = 80, centre: float = 40.0) -> np.ndarray:
    y = np.arange(size, dtype=np.float64)[:, None]
    coverage = ndtr((y - centre + width_px / 2) / 0.75) - ndtr((y - centre - width_px / 2) / 0.75)
    return np.broadcast_to(0.6 - 0.3 * coverage, (size, size)).copy()


def test_subpixel_error_is_smaller_than_edt_error_on_thin_crack() -> None:
    true_w = 1.5
    img = _render(true_w)
    mask = img < 0.45  # pixels with more than half coverage
    edt_w = edt_width_px(mask)
    sub_est = np.median([profile_width_px(img, 40, x, (0.0, 1.0), half_window=8.0) for x in range(20, 60, 2)])
    edt_est = float(np.median(edt_w[40, 20:60:2]))
    assert abs(sub_est - true_w) < abs(edt_est - true_w)


def test_edt_width_is_twice_distance_to_background() -> None:
    mask = np.zeros((9, 9), dtype=bool)
    mask[2:7, 2:7] = True
    width = edt_width_px(mask)
    expected = 2.0 * ndimage.distance_transform_edt(mask)
    assert np.allclose(width, expected)
    assert float(width[4, 4]) == 6.0


def test_edt_width_of_empty_mask_is_zero() -> None:
    assert float(edt_width_px(np.zeros((5, 5), dtype=bool)).max()) == 0.0
