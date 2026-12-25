"""Cross-check of the Frangi response against scikit-image (skipped when scikit-image is not installed)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import ndtr

from crackmeter.ridge import frangi_response


def test_response_correlates_with_scikit_image_frangi() -> None:
    skimage_filters = pytest.importorskip("skimage.filters")
    size = 96
    y = np.arange(size, dtype=np.float64)[:, None]
    coverage = ndtr((y - 48 + 3.0) / 0.75) - ndtr((y - 48 - 3.0) / 0.75)
    img = np.broadcast_to(0.6 - 0.3 * coverage, (size, size)).copy()
    ours = frangi_response(img, sigmas=(1.0, 2.0, 3.0, 4.0), dark_ridges=True).response
    ref = skimage_filters.frangi(img, sigmas=[1.0, 2.0, 3.0, 4.0], black_ridges=True)
    corr = float(np.corrcoef(ours.ravel(), np.asarray(ref).ravel())[0, 1])
    assert corr > 0.5
