"""Marker calibration recovers the mm-per-pixel scale within 2 percent and reports no false marker."""

from __future__ import annotations

import numpy as np

from crackmeter.calibrate import detect_marker
from crackmeter.synth import make_crack_sample


def test_marker_scale_within_two_percent() -> None:
    s = make_crack_sample(size=192, seed=5, marker=True)
    det = detect_marker(s.image)
    assert det is not None
    estimated = s.marker_mm / det.side_px
    assert abs(estimated / s.mm_per_px - 1.0) < 0.02


def test_marker_scale_within_two_percent_for_another_seed() -> None:
    s = make_crack_sample(size=192, seed=17, marker=True)
    det = detect_marker(s.image)
    assert det is not None
    estimated = s.marker_mm / det.side_px
    assert abs(estimated / s.mm_per_px - 1.0) < 0.02


def test_no_marker_on_flat_image() -> None:
    assert detect_marker(np.full((128, 128), 0.6, dtype=np.float32)) is None


def test_detected_marker_mask_is_dark_and_inside_frame() -> None:
    s = make_crack_sample(size=192, seed=5, marker=True)
    det = detect_marker(s.image)
    assert det is not None
    assert det.mask.any()
    assert float(s.image[det.mask].mean()) < 0.2
