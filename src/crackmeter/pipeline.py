"""End-to-end measurement: scale, flattening, Frangi ridge filter, segmentation, skeleton and widths.

Stages (each lives in its own module):

1. ``calibrate.detect_marker``: optional scale from the printed marker, and the marker is excluded.
2. ``enhance.flatten_background``: illumination flattening.
3. ``ridge.frangi_response``: multi-scale dark-ridge vesselness.
4. ``segment``: hysteresis on the normalised response, gap bridging and shape filtering.
5. ``skeleton``: Zhang-Suen thinning, spur pruning and the pixel-chain graph.
6. ``width``: distance-transform and sub-pixel profile widths along every chain.

The image is assumed to show dark cracks on a brighter background.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from crackmeter.calibrate import MarkerDetection, detect_marker
from crackmeter.enhance import flatten_background, to_gray_unit
from crackmeter.ridge import DEFAULT_SIGMAS, frangi_response
from crackmeter.segment import bridge_gaps, filter_components, hysteresis
from crackmeter.skeleton import Edge, build_graph, prune_spurs, zhang_suen
from crackmeter.width import DEFAULT_PSF_SIGMA, WidthBins, classify_severity, path_widths_mm

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass
class CrackConfig:
    """Tunable parameters of the pipeline.

    ``low`` and ``high`` are set so that texture ridges fall below hysteresis while a dark crack
    stays connected. They are not tuned on real photographs.
    """

    sigmas: tuple[float, ...] = DEFAULT_SIGMAS
    bg_kernel_px: int = 41
    low: float = 0.15
    high: float = 0.35
    min_area_px: int = 12
    min_elongation: float = 3.0
    large_area_px: int = 150
    prune_px: float = 6.0
    min_crack_px: float = 10.0
    psf_sigma_px: float = DEFAULT_PSF_SIGMA
    marker_guard_px: int = 18
    severity: WidthBins = field(default_factory=WidthBins)


@dataclass
class Crack:
    """One connected crack: skeleton pixels, widths along them and summary statistics."""

    index: int
    pixels: NDArray[np.int64]
    width_mm: FloatArray
    edt_width_mm: FloatArray
    length_mm: float
    width_max_mm: float
    width_mean_mm: float
    width_p95_mm: float
    severity: str


@dataclass
class Measurement:
    """Result of :func:`measure`. All lengths are in millimetres, all widths in millimetres."""

    mm_per_px: float
    scale_source: str
    cracks: list[Crack]
    mask: BoolArray
    skeleton: BoolArray
    response: NDArray[np.float32]
    excluded: BoolArray
    marker_quad: FloatArray | None = None

    @property
    def total_length_mm(self) -> float:
        """Sum of all crack lengths."""
        return float(sum(c.length_mm for c in self.cracks))

    @property
    def max_width_mm(self) -> float:
        """Largest finite sub-pixel width over all cracks (NaN when there are none)."""
        widths = [c.width_max_mm for c in self.cracks if np.isfinite(c.width_max_mm)]
        return float(max(widths)) if widths else float("nan")

    def points(self) -> tuple[NDArray[np.int64], FloatArray, FloatArray]:
        """All measured skeleton pixels with their sub-pixel and distance-transform widths (mm)."""
        if not self.cracks:
            return np.zeros((0, 2), np.int64), np.zeros(0), np.zeros(0)
        pix = np.vstack([c.pixels for c in self.cracks])
        sub = np.concatenate([c.width_mm for c in self.cracks])
        edt = np.concatenate([c.edt_width_mm for c in self.cracks])
        return pix, sub, edt


def measure(
    image: NDArray[Any],
    mm_per_px: float | None = None,
    marker_mm: float | None = None,
    config: CrackConfig | None = None,
) -> Measurement:
    """Detect and measure cracks in a grey or colour image.

    Give either ``mm_per_px`` directly or ``marker_mm`` (the side of the printed square marker, which must
    be found in the image). Raises ``ValueError`` when no scale is given and ``RuntimeError`` when the
    marker is requested but not found.
    """
    cfg = config if config is not None else CrackConfig()
    if mm_per_px is None and marker_mm is None:
        raise ValueError("a scale is required: pass mm_per_px or marker_mm")
    if mm_per_px is not None and mm_per_px <= 0:
        raise ValueError("mm_per_px must be positive")
    img = to_gray_unit(image)
    detection: MarkerDetection | None = detect_marker(img)
    excluded: BoolArray = np.zeros(img.shape, dtype=bool)
    quad: FloatArray | None = None
    if detection is not None:
        quad = detection.quad
        guard = np.ones((2 * cfg.marker_guard_px + 1, 2 * cfg.marker_guard_px + 1), dtype=np.uint8)
        excluded = np.asarray(cv2.dilate(detection.mask.astype(np.uint8), guard) > 0, dtype=bool)
    if mm_per_px is not None:
        mpp = float(mm_per_px)
        source = "given"
    else:
        if marker_mm is None:
            raise ValueError("a scale is required: pass mm_per_px or marker_mm")
        if detection is None:
            raise RuntimeError("no scale marker found in the image; pass mm_per_px instead")
        mpp = float(marker_mm) / detection.side_px
        source = "marker"

    flat = flatten_background(img, cfg.bg_kernel_px)
    if excluded.any():
        # The marker is a high-contrast square. Filling it removes the step edge that otherwise
        # outranks the crack in the vesselness response.
        flat = flat.copy()
        flat[excluded] = np.float32(1.0)
    ridge = frangi_response(flat, cfg.sigmas, dark_ridges=True)
    response = ridge.response
    peak = float(response.max()) if response.size else 0.0
    norm = np.asarray(response / peak, dtype=np.float32) if peak > 0 else np.zeros_like(response)
    norm = np.where(excluded, 0.0, norm).astype(np.float32)

    region = hysteresis(norm, cfg.low, cfg.high)
    region = bridge_gaps(region)
    region = filter_components(region, cfg.min_area_px, cfg.min_elongation, cfg.large_area_px)
    skel = zhang_suen(region)
    skel = prune_spurs(skel, cfg.prune_px)

    # Distance transform uses the segmented region (it needs the crack's width). The mask compared
    # with a ground-truth centreline is the pruned skeleton: a thick response band would count as
    # false pixels once it is more than the tolerance away from that centreline.
    edt = np.asarray(ndimage.distance_transform_edt(region), dtype=np.float64)
    graph = build_graph(skel)
    labels, _ = ndimage.label(skel, structure=np.ones((3, 3), dtype=bool))
    width_at: dict[tuple[int, int], tuple[float, float]] = {}
    comp_edges: dict[int, list[Edge]] = {}
    for edge in graph.edges:
        r0, c0 = int(edge.path[0, 0]), int(edge.path[0, 1])
        label = int(labels[r0, c0])
        if label == 0:
            continue
        comp_edges.setdefault(label, []).append(edge)
        sub, edt_mm = path_widths_mm(flat, edt, edge.path, mpp, cfg.psf_sigma_px)
        for (r, c), sw, ew in zip(edge.path.tolist(), sub.tolist(), edt_mm.tolist(), strict=True):
            width_at.setdefault((int(r), int(c)), (sw, ew))

    cracks: list[Crack] = []
    for label in sorted(comp_edges):
        edges = comp_edges[label]
        length_px = float(sum(e.length_px for e in edges))
        if length_px < cfg.min_crack_px:
            continue
        pixels = list(dict.fromkeys((int(p[0]), int(p[1])) for e in edges for p in e.path.tolist()))
        sub_w = np.asarray([width_at[p][0] for p in pixels], dtype=np.float64)
        edt_w = np.asarray([width_at[p][1] for p in pixels], dtype=np.float64)
        finite = sub_w[np.isfinite(sub_w)]
        if finite.size:
            w_max = float(finite.max())
            w_mean = float(finite.mean())
            w_p95 = float(np.percentile(finite, 95))
        else:
            w_max = w_mean = w_p95 = float("nan")
        cracks.append(
            Crack(
                index=len(cracks),
                pixels=np.asarray(pixels, dtype=np.int64),
                width_mm=sub_w,
                edt_width_mm=edt_w,
                length_mm=length_px * mpp,
                width_max_mm=w_max,
                width_mean_mm=w_mean,
                width_p95_mm=w_p95,
                severity=classify_severity(w_p95, cfg.severity),
            )
        )
    return Measurement(
        mm_per_px=mpp,
        scale_source=source,
        cracks=cracks,
        mask=np.asarray(skel, dtype=bool),
        skeleton=np.asarray(skel, dtype=bool),
        response=response,
        excluded=excluded,
        marker_quad=quad,
    )
