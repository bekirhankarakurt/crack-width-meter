"""Short spurs are pruned, the main branch is kept."""

from __future__ import annotations

import numpy as np

from crackmeter.skeleton import prune_spurs


def test_short_spur_is_removed_and_main_line_kept() -> None:
    skel = np.zeros((30, 70), dtype=bool)
    skel[20, 5:61] = True
    skel[17:20, 30] = True  # three-pixel spur above the line
    pruned = prune_spurs(skel, min_length_px=6.0)
    assert not pruned[17, 30]
    assert not pruned[18, 30]
    assert pruned[20, 10:51].all()


def test_long_branch_is_kept() -> None:
    skel = np.zeros((40, 70), dtype=bool)
    skel[20, 5:61] = True
    skel[10:20, 30] = True  # ten-pixel branch
    pruned = prune_spurs(skel, min_length_px=6.0)
    assert pruned[12:19, 30].all()


def test_isolated_short_fragment_is_removed() -> None:
    skel = np.zeros((20, 20), dtype=bool)
    skel[5, 5:8] = True
    skel[15, 2:18] = True
    pruned = prune_spurs(skel, min_length_px=6.0)
    assert not pruned[5, 5:8].any()
    assert pruned[15, 2:18].all()
