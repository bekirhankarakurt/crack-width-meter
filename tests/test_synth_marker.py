"""The printed marker is drawn into the image and its size matches the mm-per-pixel scale."""

from __future__ import annotations

import numpy as np

from crackmeter.synth import make_crack_sample


def test_marker_is_present_and_dark_at_its_centre() -> None:
    s = make_crack_sample(size=192, seed=8, marker=True)
    assert s.marker_quad is not None
    assert s.marker_quad.shape == (4, 2)
    assert s.marker_mm > 0
    cx, cy = s.marker_quad.mean(axis=0)
    assert s.image[int(round(cy)), int(round(cx))] < 0.2


def test_marker_side_in_pixels_matches_marker_mm() -> None:
    s = make_crack_sample(size=192, seed=9, marker=True)
    assert s.marker_quad is not None
    side_px = float(np.linalg.norm(s.marker_quad[1] - s.marker_quad[0]))
    assert abs(side_px * s.mm_per_px - s.marker_mm) / s.marker_mm < 0.05


def test_marker_absent_by_default() -> None:
    s = make_crack_sample(size=96, seed=10)
    assert s.marker_quad is None
    assert s.marker_mm == 0.0


def test_cracks_do_not_enter_the_marker_paper() -> None:
    s = make_crack_sample(size=192, seed=12, marker=True, n_branches=2)
    assert s.marker_quad is not None
    cx, cy = s.marker_quad.mean(axis=0)
    r0, r1 = int(cy) - 10, int(cy) + 10
    c0, c1 = int(cx) - 10, int(cx) + 10
    assert not s.centerline[r0:r1, c0:c1].any()
