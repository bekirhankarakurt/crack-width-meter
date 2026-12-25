"""Crack width along a skeleton, in pixels and millimetres.

Two estimators are provided.

* Distance transform (baseline): the width at a centreline pixel is twice the Euclidean distance to the
  nearest background pixel of the binary mask. Its resolution is one pixel and it over-estimates thin
  cracks by about one pixel.
* Sub-pixel profile fit: the grey profile is sampled along the normal of the local centreline tangent
  (principal direction of neighbouring skeleton pixels). It is fitted with a blurred box model
  ``base - depth * (Phi((s - c + w/2) / sigma) - Phi((s - c - w/2) / sigma))``, where Phi is the normal
  CDF, ``w`` is the crack width and ``sigma`` the optical blur (fixed, see ``DEFAULT_PSF_SIGMA``).
  The width is the fitted box width.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.optimize import least_squares
from scipy.special import ndtr

DEFAULT_PSF_SIGMA = 0.75  # optical blur in pixels used by the box model


@dataclass(frozen=True)
class WidthBins:
    """Severity thresholds in millimetres: hairline < hairline_max <= medium <= medium_max < wide."""

    hairline_max_mm: float = 0.3
    medium_max_mm: float = 1.0


def classify_severity(width_mm: float, bins: WidthBins | None = None) -> str:
    """Return ``hairline``, ``medium``, ``wide`` or ``unknown`` (for NaN) for a width in mm."""
    if not math.isfinite(width_mm):
        return "unknown"
    limits = bins if bins is not None else WidthBins()
    if width_mm < limits.hairline_max_mm:
        return "hairline"
    if width_mm <= limits.medium_max_mm:
        return "medium"
    return "wide"


def edt_width_px(mask: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Distance-transform width map in pixels: twice the distance to the nearest background pixel."""
    return np.asarray(2.0 * distance_transform_edt(np.asarray(mask, dtype=bool)), dtype=np.float64)


def tangent_at(path: NDArray[np.int64], index: int, half: int = 4) -> tuple[float, float]:
    """Unit tangent ``(ty, tx)`` at ``path[index]`` from the principal axis of the neighbouring points."""
    lo = max(0, index - half)
    hi = min(len(path), index + half + 1)
    seg = np.asarray(path[lo:hi], dtype=np.float64)
    if len(seg) < 2:
        return (0.0, 1.0)
    centred = seg - seg.mean(axis=0)
    cov = centred.T @ centred
    _, vecs = np.linalg.eigh(cov)
    return float(vecs[0, -1]), float(vecs[1, -1])


def _model(p: NDArray[np.float64], s: NDArray[np.float64], sigma: float) -> NDArray[np.float64]:
    c, w, depth, base = float(p[0]), float(p[1]), float(p[2]), float(p[3])
    coverage = ndtr((s - c + 0.5 * w) / sigma) - ndtr((s - c - 0.5 * w) / sigma)
    return np.asarray(base - depth * coverage, dtype=np.float64)


def profile_width_px(
    image: NDArray[np.floating],
    y: float,
    x: float,
    tangent: tuple[float, float],
    half_window: float,
    psf_sigma: float = DEFAULT_PSF_SIGMA,
) -> float:
    """Sub-pixel width in pixels of a dark crack crossing the point ``(y, x)``.

    ``tangent`` is ``(ty, tx)``; the profile is sampled over ``[-half_window, half_window]`` along the
    normal. Returns NaN when the fit fails.
    """
    ty, tx = tangent
    ny, nx = tx, -ty
    r = float(half_window)
    s = np.linspace(-r, r, int(round(4.0 * r)) + 1)
    coords = np.vstack([y + s * ny, x + s * nx])
    # Cubic sampling follows the smooth blurred profile. Linear interpolation widens a thin crack.
    prof = np.asarray(
        map_coordinates(np.asarray(image, dtype=np.float64), coords, order=3, mode="nearest"), dtype=np.float64
    )
    outer = np.abs(s) >= 0.6 * r
    base0 = float(np.median(prof[outer]))
    depth0 = max(base0 - float(prof.min()), 1e-3)
    below = prof < base0 - 0.5 * depth0
    step = float(s[1] - s[0])
    w0 = float(np.clip(float(below.sum()) * step, 0.2, 2.0 * r - 0.5))
    lo = np.array([-0.5 * r, 0.05, 0.0, 0.0])
    hi = np.array([0.5 * r, 2.0 * r, 1.5, 1.5])
    p0 = np.clip(np.array([0.0, w0, depth0, base0]), lo + 1e-6, hi - 1e-6)

    def residual(p: NDArray[np.float64]) -> NDArray[np.float64]:
        return _model(p, np.asarray(s, dtype=np.float64), psf_sigma) - prof

    try:
        fit = least_squares(residual, p0, bounds=(lo, hi), max_nfev=80)
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        return float("nan")
    return float(abs(fit.x[1]))


def path_widths_mm(
    image: NDArray[np.floating],
    edt_px: NDArray[np.float64],
    path: NDArray[np.int64],
    mm_per_px: float,
    psf_sigma: float = DEFAULT_PSF_SIGMA,
    tangent_half: int = 4,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sub-pixel and distance-transform widths (mm) at every point of one skeleton chain.

    The profile window grows with the local distance-transform width so that wide cracks are covered.
    """
    k = len(path)
    sub = np.full(k, np.nan, dtype=np.float64)
    edt_mm = np.zeros(k, dtype=np.float64)
    img64 = np.asarray(image, dtype=np.float64)
    for i in range(k):
        y, x = int(path[i, 0]), int(path[i, 1])
        e_px = float(edt_px[y, x])
        edt_mm[i] = 2.0 * e_px * mm_per_px
        half = float(min(max(4.0, math.ceil(e_px) + 4.0), 30.0))
        tangent = tangent_at(path, i, tangent_half)
        sub[i] = profile_width_px(img64, y, x, tangent, half, psf_sigma) * mm_per_px
    return sub, edt_mm
