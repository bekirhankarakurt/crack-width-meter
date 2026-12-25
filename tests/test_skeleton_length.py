"""Skeleton length of straight horizontal and diagonal lines matches the geometric length."""

from __future__ import annotations

import math

import numpy as np
import pytest

from crackmeter.skeleton import skeleton_length_px


def test_horizontal_line_length_within_3_percent() -> None:
    skel = np.zeros((20, 80), dtype=bool)
    skel[10, 5:66] = True  # 61 pixels, 60 unit steps
    assert skeleton_length_px(skel) == pytest.approx(60.0, rel=0.03)


def test_diagonal_line_length_within_3_percent() -> None:
    skel = np.zeros((80, 80), dtype=bool)
    for i in range(50):
        skel[i + 5, i + 5] = True  # 49 diagonal steps
    expected = 49 * math.sqrt(2.0)
    assert skeleton_length_px(skel) == pytest.approx(expected, rel=0.03)


def test_vertical_line_length_is_exact() -> None:
    skel = np.zeros((60, 20), dtype=bool)
    skel[3:43, 10] = True  # 40 pixels, 39 steps
    assert skeleton_length_px(skel) == pytest.approx(39.0)


def test_empty_skeleton_has_zero_length() -> None:
    assert skeleton_length_px(np.zeros((5, 5), dtype=bool)) == 0.0


def test_length_is_not_affected_by_a_single_isolated_pixel() -> None:
    skel = np.zeros((20, 40), dtype=bool)
    skel[10, 5:25] = True  # 19 steps
    skel[2, 30] = True  # isolated pixel, zero length
    assert skeleton_length_px(skel) == pytest.approx(19.0)
