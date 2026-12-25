"""Crack segmentation from a ridge response: hysteresis, gap bridging and shape filtering.

Hysteresis keeps weak pixels (``>= low``) only if they are connected to a strong pixel (``>= high``).
Gap bridging closes one-pixel breaks with a 3x3 structuring element. The component filter removes
small specks and blob-like components (pebbles, stains) using the elongation of each component, which
is the square root of the ratio of its principal variances.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

_CONN8 = np.ones((3, 3), dtype=bool)


def hysteresis(response: NDArray[np.floating], low: float, high: float) -> NDArray[np.bool_]:
    """Two-threshold hysteresis on a response map."""
    if not 0.0 <= low <= high:
        raise ValueError("thresholds must satisfy 0 <= low <= high")
    weak = response >= low
    strong = response >= high
    labels, n = ndimage.label(weak, structure=_CONN8)
    if n == 0:
        return np.zeros(response.shape, dtype=bool)
    keep = np.zeros(n + 1, dtype=bool)
    keep[np.unique(labels[strong])] = True
    keep[0] = False
    return np.asarray(keep[labels], dtype=bool)


def bridge_gaps(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Close one-pixel gaps in a binary mask with a 3x3 binary closing."""
    return np.asarray(ndimage.binary_closing(np.asarray(mask, dtype=bool), structure=_CONN8), dtype=bool)


def filter_components(
    mask: NDArray[np.bool_],
    min_area_px: int = 12,
    min_elongation: float = 3.0,
    large_area_px: int = 150,
) -> NDArray[np.bool_]:
    """Keep components that are large enough and either elongated or very large.

    A component is kept when its area is at least ``min_area_px`` and its elongation is at least
    ``min_elongation``, or when its area is at least ``large_area_px``. The elongation uses the second
    moments of the pixel coordinates, regularised by 1/12 (the variance of a unit pixel).
    """
    binary = np.asarray(mask, dtype=bool)
    labels, n = ndimage.label(binary, structure=_CONN8)
    out = np.zeros(binary.shape, dtype=bool)
    if n == 0:
        return out
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        local = labels[sl] == k
        ys, xs = np.nonzero(local)
        area = int(ys.size)
        if area < min_area_px:
            continue
        dy = ys - ys.mean()
        dx = xs - xs.mean()
        cyy = float(np.mean(dy * dy)) + 1.0 / 12.0
        cxx = float(np.mean(dx * dx)) + 1.0 / 12.0
        cxy = float(np.mean(dy * dx))
        trace = cyy + cxx
        disc = float(np.sqrt(max((cyy - cxx) ** 2 / 4.0 + cxy * cxy, 0.0)))
        lam_hi = trace / 2.0 + disc
        lam_lo = trace / 2.0 - disc
        elongation = float(np.sqrt(lam_hi / max(lam_lo, 1e-12)))
        if elongation >= min_elongation or area >= large_area_px:
            out[sl] = out[sl] | local
    return out
