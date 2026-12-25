"""Frangi response: zero on flat regions, peaks on dark lines, ignores bright lines in dark mode."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from crackmeter.ridge import frangi_response


def _line(size: int, width: float, centre: float, dark: bool = True) -> np.ndarray:
    """Horizontal line (constant along x) with a box profile of ``width`` px blurred by sigma 0.75 px."""
    y = np.arange(size, dtype=np.float64)[:, None]
    coverage = ndtr((y - centre + width / 2) / 0.75) - ndtr((y - centre - width / 2) / 0.75)
    profile = 0.6 - 0.3 * coverage if dark else 0.6 + 0.3 * coverage
    return np.broadcast_to(profile, (size, size)).copy()


def test_flat_image_has_zero_response() -> None:
    rr = frangi_response(np.full((48, 48), 0.5))
    assert float(rr.response.max()) == 0.0


def test_dark_line_response_peaks_on_the_line() -> None:
    img = _line(96, 4.0, 48.0)
    rr = frangi_response(img)
    column = rr.response[:, 48]
    assert 46 <= int(np.argmax(column)) <= 50
    assert float(column[5]) < 0.05 * float(column.max())


def test_response_is_normalised_to_unit_range() -> None:
    rr = frangi_response(_line(64, 3.0, 32.0))
    assert float(rr.response.min()) >= 0.0
    assert float(rr.response.max()) <= 1.0


def test_bright_line_is_rejected_in_dark_mode() -> None:
    dark_peak = float(frangi_response(_line(96, 4.0, 48.0)).response.max())
    bright = frangi_response(_line(96, 4.0, 48.0, dark=False), dark_ridges=True)
    assert float(bright.response[48, 48]) < 0.01 * dark_peak


def test_bright_line_is_detected_when_requested() -> None:
    rr = frangi_response(_line(96, 4.0, 48.0, dark=False), dark_ridges=False)
    assert 46 <= int(np.argmax(rr.response[:, 48])) <= 50
