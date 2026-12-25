"""Zhang-Suen thinning turns a thick bar into a single connected centreline."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from crackmeter.skeleton import degree_map, zhang_suen


def test_thick_bar_thins_to_centre_row() -> None:
    mask = np.zeros((30, 70), dtype=bool)
    mask[10:15, 5:61] = True
    sk = zhang_suen(mask)
    rows = np.nonzero(sk)[0]
    assert rows.min() >= 10
    assert rows.max() <= 14
    assert int(np.count_nonzero(sk[12])) >= 40


def test_thinning_keeps_one_component() -> None:
    mask = np.zeros((30, 70), dtype=bool)
    mask[10:15, 5:61] = True
    sk = zhang_suen(mask)
    _, n = ndimage.label(sk, structure=np.ones((3, 3), dtype=bool))
    assert n == 1


def test_skeleton_is_subset_of_mask_and_thin() -> None:
    mask = np.zeros((40, 40), dtype=bool)
    mask[5:35, 15:25] = True
    sk = zhang_suen(mask)
    assert not (sk & ~mask).any()
    assert int(degree_map(sk).max()) <= 8


def test_empty_mask_gives_empty_skeleton() -> None:
    assert not zhang_suen(np.zeros((10, 10), dtype=bool)).any()
