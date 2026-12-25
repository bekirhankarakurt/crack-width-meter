"""Image preparation: grey conversion and illumination flattening.

Dark cracks are compared against a smooth estimate of the local background. The background is the grey
closing of the image (closing removes dark structures narrower than the structuring element), smoothed
by a Gaussian. Dividing by it removes slow illumination gradients and shadows while keeping the dark
crack contrast, so one threshold works across the whole frame.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

Image = NDArray[np.float32]


def to_gray_unit(image: NDArray[Any]) -> Image:
    """Convert an image array to a 2-D float32 grey image with values in [0, 1].

    Integer images are scaled by their maximum value first, then colour channels are averaged.
    Averaging before the scale would mix the channels in integer arithmetic.
    """
    arr = np.asarray(image)
    if np.issubdtype(arr.dtype, np.integer):
        scaled = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    else:
        scaled = arr.astype(np.float32)
    if scaled.ndim == 3:
        scaled = scaled[..., :3].mean(axis=2)
    if scaled.ndim != 2:
        raise ValueError(f"expected a 2-D or 3-channel image, got shape {arr.shape}")
    return np.asarray(scaled, dtype=np.float32)


def _extrapolate_linear(image: NDArray[np.float32], pad: int) -> NDArray[np.float32]:
    """Pad by continuing the one-pixel edge slope, so a linear ramp stays linear outside the frame."""
    if pad <= 0:
        return np.asarray(image, dtype=np.float32)
    h, w = image.shape
    out = np.empty((h + 2 * pad, w + 2 * pad), dtype=np.float32)
    out[pad : pad + h, pad : pad + w] = image
    if w >= 2:
        left = image[:, 0] - image[:, 1]
        right = image[:, -1] - image[:, -2]
    else:
        left = np.zeros(h, dtype=np.float32)
        right = left
    for k in range(1, pad + 1):
        out[pad : pad + h, pad - k] = image[:, 0] + left * k
        out[pad : pad + h, pad + w - 1 + k] = image[:, -1] + right * k
    rows = out[pad : pad + h]
    if h >= 2:
        top = rows[0] - rows[1]
        bottom = rows[-1] - rows[-2]
    else:
        top = np.zeros(rows.shape[1], dtype=np.float32)
        bottom = top
    for k in range(1, pad + 1):
        out[pad - k] = rows[0] + top * k
        out[pad + h - 1 + k] = rows[-1] + bottom * k
    return out


def flatten_background(image: Image, kernel_px: int = 41) -> Image:
    """Divide the image by its smooth background so that the background level becomes about 1.

    ``kernel_px`` must be odd and larger than the widest crack that should be treated as foreground;
    cracks narrower than the kernel are excluded from the background estimate. The frame is extended
    by linear extrapolation first: a reflected or replicated border bends a ramp, and dividing by
    that bent background leaves a residual gradient.
    """
    if kernel_px < 3 or kernel_px % 2 == 0:
        raise ValueError("kernel_px must be an odd integer >= 3")
    img = np.asarray(image, dtype=np.float32)
    pad = int(kernel_px)
    extended = _extrapolate_linear(img, pad)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_px, kernel_px))
    closed = np.asarray(cv2.morphologyEx(extended, cv2.MORPH_CLOSE, kernel), dtype=np.float32)
    smooth = np.asarray(gaussian_filter(closed, kernel_px / 6.0), dtype=np.float32)
    background = smooth[pad : pad + img.shape[0], pad : pad + img.shape[1]]
    return np.asarray(img / np.maximum(background, 1e-3), dtype=np.float32)
