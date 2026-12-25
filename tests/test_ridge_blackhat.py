"""The black-hat baseline marks a dark line and nothing on a flat background."""

from __future__ import annotations

import numpy as np

from crackmeter.ridge import blackhat_mask


def test_blackhat_marks_dark_line_and_not_background() -> None:
    img = np.full((96, 96), 0.6, dtype=np.float32)
    img[46:50, :] = 0.3
    mask = blackhat_mask(img, kernel_px=15, threshold=0.1)
    assert float(mask[46:50, 20:76].mean()) > 0.8
    assert not mask[5:40, 5:90].any()


def test_blackhat_on_flat_image_is_empty() -> None:
    mask = blackhat_mask(np.full((32, 32), 0.5, dtype=np.float32), kernel_px=7, threshold=0.05)
    assert not mask.any()
