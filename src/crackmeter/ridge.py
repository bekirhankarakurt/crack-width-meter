"""Multi-scale ridge detection: Hessian eigenvalues and the Frangi vesselness filter.

For each scale sigma the Hessian of the (scale-normalised) image is computed from Gaussian derivatives.
Its eigenvalues ``lam1`` (smaller magnitude) and ``lam2`` (larger magnitude) describe the local shape:
a dark line has ``lam2 > 0`` and ``|lam1|`` small. The Frangi vesselness of Frangi et al. (1998) combines
the blob ratio ``|lam1| / |lam2|`` and the structure strength ``S = sqrt(lam1^2 + lam2^2)``; the response
is the maximum over scales, and the arg-max scale is kept as a scale map.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

FloatImage = NDArray[np.float32]
DEFAULT_SIGMAS: tuple[float, ...] = (0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0)


@dataclass
class RidgeResponse:
    """Frangi response in [0, 1] and the scale (sigma in px) at which each pixel peaks."""

    response: FloatImage
    scale_map: FloatImage
    sigmas: tuple[float, ...]


def _scale_normalised_derivative(
    image: NDArray[np.float64], sigma: float, order: tuple[int, int]
) -> NDArray[np.float64]:
    """Scale-normalised Gaussian derivative of ``order`` at ``sigma``.

    A sampled Gaussian-derivative kernel does not sum to zero, so a linear ramp leaks into the
    second derivative in proportion to the image value. Subtracting that constant gain removes the
    leak; the second derivative of a linear function is then zero away from the border.
    """
    raw = np.asarray(gaussian_filter(image, sigma, order=order), dtype=np.float64)
    gain = np.asarray(gaussian_filter(np.ones(image.shape, dtype=np.float64), sigma, order=order), dtype=np.float64)
    return np.asarray((raw - gain * image) * (sigma * sigma), dtype=np.float64)


def hessian_eigenvalues(image: NDArray[np.floating], sigma: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Scale-normalised Hessian eigenvalues ``(lam1, lam2)`` with ``|lam1| <= |lam2|`` at one scale."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    img = np.asarray(image, dtype=np.float64)
    hxx = _scale_normalised_derivative(img, sigma, (0, 2))
    hyy = _scale_normalised_derivative(img, sigma, (2, 0))
    hxy = _scale_normalised_derivative(img, sigma, (1, 1))
    mean = 0.5 * (hxx + hyy)
    root = np.sqrt(0.25 * (hxx - hyy) ** 2 + hxy**2)
    e_hi = mean + root
    e_lo = mean - root
    small = np.abs(e_hi) <= np.abs(e_lo)
    lam1 = np.where(small, e_hi, e_lo)
    lam2 = np.where(small, e_lo, e_hi)
    return np.asarray(lam1, np.float64), np.asarray(lam2, np.float64)


def frangi_response(
    image: NDArray[np.floating],
    sigmas: tuple[float, ...] = DEFAULT_SIGMAS,
    dark_ridges: bool = True,
    beta: float = 0.5,
) -> RidgeResponse:
    """Multi-scale Frangi vesselness for dark (default) or bright ridges.

    ``beta`` controls the sensitivity to the blob ratio. The structure threshold ``c`` is half the largest
    structure strength over all scales and pixels, as in the original paper.
    """
    if not sigmas:
        raise ValueError("at least one scale is required")
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("frangi_response expects a 2-D image")
    pairs: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
    s_max = 0.0
    for sigma in sigmas:
        lam1, lam2 = hessian_eigenvalues(img, sigma)
        if dark_ridges:
            lam1, lam2 = -lam1, -lam2  # dark valleys become bright ridges (lam2 < 0)
        pairs.append((lam1, lam2))
        s_max = max(s_max, float(np.sqrt(lam1 * lam1 + lam2 * lam2).max()))
    c = max(0.5 * s_max, 1e-12)
    best = np.zeros(img.shape, dtype=np.float64)
    scale_map = np.zeros(img.shape, dtype=np.float64)
    for sigma, (lam1, lam2) in zip(sigmas, pairs, strict=True):
        strength = np.sqrt(lam1 * lam1 + lam2 * lam2)
        blob_ratio = np.abs(lam1) / np.maximum(np.abs(lam2), 1e-12)
        blob_term = np.exp(-(blob_ratio * blob_ratio) / (2.0 * beta * beta))
        structure_term = 1.0 - np.exp(-(strength * strength) / (2.0 * c * c))
        v = blob_term * structure_term
        v = np.where(lam2 < 0, v, 0.0)
        better = v > best
        best = np.where(better, v, best)
        scale_map = np.where(better, sigma, scale_map)
    return RidgeResponse(
        np.asarray(best, np.float32),
        np.asarray(scale_map, np.float32),
        tuple(float(s) for s in sigmas),
    )


def blackhat_mask(image: NDArray[np.floating], kernel_px: int = 15, threshold: float = 0.1) -> NDArray[np.bool_]:
    """Baseline detector: black-hat (closing minus image) thresholded at ``threshold``."""
    img = np.asarray(image, dtype=np.float32)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_px, kernel_px))
    closed = np.asarray(cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel), dtype=np.float32)
    return np.asarray((closed - img) > threshold, dtype=bool)
