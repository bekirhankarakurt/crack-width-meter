"""Illumination flattening removes a linear gradient and keeps a dark line."""

from __future__ import annotations

import numpy as np
import pytest

from crackmeter.enhance import flatten_background, to_gray_unit


def _gradient_with_line(size: int = 80) -> np.ndarray:
    xx = np.arange(size, dtype=np.float32)[None, :].repeat(size, axis=0)
    img = 0.3 + 0.6 * xx / (size - 1)
    img[40, :] -= 0.5
    return img.astype(np.float32)


def test_flattening_removes_linear_gradient_from_background() -> None:
    img = _gradient_with_line()
    flat = flatten_background(img, kernel_px=31)
    background = flat[0:20, :]
    assert float(background.std()) < 0.05
    assert float(background.mean()) == pytest.approx(1.0, abs=0.05)


def test_flattening_keeps_dark_line_darker_than_background() -> None:
    img = _gradient_with_line()
    flat = flatten_background(img, kernel_px=31)
    assert flat[40, 40] < 0.8 * flat[5, 40]


def test_flattening_rejects_even_kernel() -> None:
    with pytest.raises(ValueError):
        flatten_background(np.ones((8, 8), np.float32), kernel_px=10)


def test_to_gray_unit_scales_uint8_and_averages_colour() -> None:
    grey = np.full((4, 4), 255, dtype=np.uint8)
    out = to_gray_unit(grey)
    assert out.dtype == np.float32
    assert float(out.max()) == pytest.approx(1.0)
    colour = np.zeros((4, 4, 3), dtype=np.uint8)
    colour[..., 0] = 255
    assert float(to_gray_unit(colour).mean()) == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_to_gray_unit_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        to_gray_unit(np.zeros(5))
