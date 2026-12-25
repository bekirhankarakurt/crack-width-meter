"""Hysteresis keeps only weak pixels connected to strong ones; the component filter removes blobs."""

from __future__ import annotations

import numpy as np
import pytest

from crackmeter.segment import bridge_gaps, filter_components, hysteresis


def test_hysteresis_keeps_weak_chain_attached_to_strong_pixel() -> None:
    resp = np.zeros((5, 20), dtype=np.float32)
    resp[2, 2:6] = 0.3
    resp[2, 6] = 0.5
    resp[2, 7:10] = 0.3
    resp[0, 15] = 0.15
    resp[4, 0:3] = 0.2
    mask = hysteresis(resp, low=0.1, high=0.4)
    assert mask[2, 2:10].all()
    assert not mask[0, 15]
    assert not mask[4, 0:3].any()


def test_hysteresis_rejects_invalid_thresholds() -> None:
    with pytest.raises(ValueError):
        hysteresis(np.zeros((3, 3)), low=0.5, high=0.1)


def test_filter_keeps_line_and_removes_blob_and_speck() -> None:
    mask = np.zeros((40, 60), dtype=bool)
    mask[20, 5:55] = True
    mask[5:9, 5:9] = True
    mask[35, 40:42] = True
    out = filter_components(mask, min_area_px=12, min_elongation=3.0, large_area_px=150)
    assert out[20, 5:55].all()
    assert not out[5:9, 5:9].any()
    assert not out[35, 40:42].any()


def test_bridge_gaps_closes_one_pixel_break() -> None:
    mask = np.zeros((7, 15), dtype=bool)
    mask[3, 2:6] = True
    mask[3, 7:12] = True
    bridged = bridge_gaps(mask)
    assert bridged[3, 6]
