"""Scale calibration from a printed square marker of known side length.

The marker is a dark, roughly square, convex blob completely inside the frame. It is found by Otsu
thresholding, contour extraction and shape tests (four polygon vertices, convexity, near-unit aspect and
high rectangularity). Its side in pixels is estimated from the area of the dark region, with a
sub-pixel coverage correction at the edges (the edge pixels are weighted by their grey-level coverage).
The millimetres-per-pixel scale is the marker side in millimetres divided by this side in pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

MIN_AREA_FRACTION = 1e-4
MAX_AREA_FRACTION = 0.2
MIN_CONTRAST = 0.2


@dataclass
class MarkerDetection:
    """A detected marker: ``quad`` are four (x, y) corners, ``side_px`` the estimated side in pixels,
    and ``mask`` the boolean region of the dark marker core."""

    quad: NDArray[np.float64]
    side_px: float
    mask: NDArray[np.bool_]


def detect_marker(gray: NDArray[np.floating]) -> MarkerDetection | None:
    """Find the printed square marker in a grey image with values in [0, 1].

    Returns ``None`` when no candidate passes the shape and contrast tests.
    """
    img = np.asarray(gray, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError("detect_marker expects a 2-D grey image")
    h, w = img.shape
    frame = float(h * w)
    u8 = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    dark = (u8 <= otsu).astype(np.uint8)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_cnt = None
    best_rect = None
    best_area = 0.0
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if not (MIN_AREA_FRACTION * frame <= area <= MAX_AREA_FRACTION * frame):
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bx <= 0 or by <= 0 or bx + bw >= w or by + bh >= h:
            continue
        approx = cv2.approxPolyDP(cnt, 0.03 * cv2.arcLength(cnt, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        rect = cv2.minAreaRect(cnt)
        rw, rh = float(rect[1][0]), float(rect[1][1])
        if rw <= 0 or rh <= 0:
            continue
        if min(rw, rh) / max(rw, rh) < 0.8 or area / (rw * rh) < 0.85:
            continue
        if area > best_area:
            best_area = area
            best_cnt = cnt
            best_rect = rect
    if best_cnt is None or best_rect is None:
        return None
    filled = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(filled, [best_cnt], -1, 1, thickness=-1)
    kernel = np.ones((3, 3), dtype=np.uint8)
    inner = cv2.erode(filled, kernel, iterations=2) > 0
    near = cv2.dilate(filled, kernel, iterations=2) > 0
    far = cv2.dilate(filled, kernel, iterations=4) > 0
    ring = far & ~near
    if not inner.any() or not ring.any():
        return None
    dark_level = float(np.median(img[inner]))
    paper_level = float(np.median(img[ring]))
    contrast = paper_level - dark_level
    if contrast < MIN_CONTRAST:
        return None
    darkness = np.clip(1.0 - (img - dark_level) / contrast, 0.0, 1.0)
    side_px = float(np.sqrt(np.sum(darkness[near])))
    quad = np.asarray(cv2.boxPoints(best_rect), dtype=np.float64)
    return MarkerDetection(quad=quad, side_px=side_px, mask=filled > 0)
