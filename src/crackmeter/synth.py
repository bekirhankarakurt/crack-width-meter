"""Synthetic concrete / asphalt photos with cracks of known width.

Cracks are rendered from a centreline with a smoothly varying width in millimetres. Coverage is
computed on an 8x supersampled canvas, blurred by a small optical PSF and used to darken a procedural
texture, so sub-pixel widths exist and the exact width along the centreline is known. Distractors
(pebbles, stains, speckles, illumination gradient) and an optional printed square marker under mild
perspective are added. Every sample is fully determined by its seed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

Image = NDArray[np.float32]
FloatArray = NDArray[np.float64]
SS = 8  # supersampling factor for crack coverage rendering
PSF_SIGMA_PX = 0.75  # optical blur used by the renderer (pixels); matches the width model's PSF
MARKER_SS = 4  # supersampling used to rasterise marker polygons


@dataclass
class Polyline:
    """A crack centreline: ``pts`` is an (n, 2) array of (x, y) pixels, ``width_mm`` has length n."""

    pts: FloatArray
    width_mm: FloatArray


@dataclass
class CrackSample:
    """One synthetic photo together with its ground truth.

    ``width_map_mm`` is indexed as ``[row, col]`` and holds the true width on centreline pixels and NaN
    elsewhere. ``marker_quad`` holds the four (x, y) corners of the printed marker when present.
    """

    image: Image
    mask: NDArray[np.bool_]
    centerline: NDArray[np.bool_]
    width_map_mm: NDArray[np.float32]
    polylines: list[Polyline]
    mm_per_px: float
    marker_quad: FloatArray | None = None
    marker_mm: float = 0.0
    meta: dict[str, float] = field(default_factory=dict)

    @property
    def length_mm(self) -> float:
        """Total ground-truth crack length in millimetres (sum over all centreline polylines)."""
        total = 0.0
        for pl in self.polylines:
            total += float(np.hypot(*np.diff(pl.pts, axis=0).T).sum()) * self.mm_per_px
        return total


def _value_noise(h: int, w: int, rng: np.random.Generator, cells: int) -> Image:
    """Smooth random field in [0, 1] made by cubic upscaling of a coarse random grid."""
    coarse = rng.random((cells + 3, cells + 3)).astype(np.float32)
    return np.asarray(cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC), np.float32)


def make_texture(size: int, rng: np.random.Generator, noise: float = 0.012) -> Image:
    """Concrete-like grey texture with speckles, stains, pebbles and an illumination gradient."""
    h = w = size
    coarse = 0.5 * _value_noise(h, w, rng, 4) + 0.3 * _value_noise(h, w, rng, 16)
    fine = _value_noise(h, w, rng, 48)
    tex = (0.62 + 0.10 * (coarse + 0.2 * fine - 0.5)).astype(np.float32)
    speck = (rng.random((h, w)) < 0.03).astype(np.float32) * rng.uniform(-0.18, 0.12, (h, w)).astype(np.float32)
    tex = tex + np.asarray(gaussian_filter(speck, 0.6), np.float32) * 1.6
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(int(rng.integers(2, 4))):  # soft stains
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(0.12, 0.25) * size
        tex = tex - rng.uniform(0.04, 0.1) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))
    for _ in range(int(rng.integers(3, 7))):  # pebbles: dark soft disks (not elongated)
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(2.0, 5.0)
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        tex = tex - rng.uniform(0.12, 0.25) / (1.0 + np.exp(np.clip((d - r) / 0.8, -40.0, 40.0)))
    ang = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(ang) * (xx / w - 0.5) + np.sin(ang) * (yy / h - 0.5)) * rng.uniform(0.1, 0.25)
    tex = tex + grad
    tex = tex + rng.normal(0, noise, (h, w)).astype(np.float32)
    return np.asarray(np.clip(tex, 0.05, 0.98), dtype=np.float32)


def _directed_walk(
    start: FloatArray,
    heading: float,
    n: int,
    rng: np.random.Generator,
    *,
    wiggle: float,
    margin: float,
    size: int,
    avoid: NDArray[np.bool_] | None = None,
) -> FloatArray:
    """Walk along ``heading`` with a small correlated bend, stopping at the margin or ``avoid``.

    The heading is the initial direction plus a bounded offset. Integrating that offset would make
    the heading diffuse, so the polyline would spiral and leave most of its length outside the frame.
    """
    pts: list[NDArray[np.float64]] = []
    p = np.asarray(start, dtype=np.float64).copy()
    drift = 0.0
    lo = float(margin)
    hi = float(size - 1) - float(margin)
    step = 0.75
    for _ in range(n):
        if p[0] < lo or p[0] > hi or p[1] < lo or p[1] > hi:
            break
        if avoid is not None:
            xi = int(np.clip(round(float(p[0])), 0, size - 1))
            yi = int(np.clip(round(float(p[1])), 0, size - 1))
            if bool(avoid[yi, xi]):
                break
        pts.append(p.copy())
        drift = 0.92 * drift + float(rng.normal(0.0, wiggle))
        hd = float(heading) + drift
        p = p + step * np.array([np.cos(hd), np.sin(hd)])
    if not pts:
        return np.zeros((0, 2), dtype=np.float64)
    return np.vstack(pts)


def _width_profile(n: int, wmin: float, wmax: float, rng: np.random.Generator) -> FloatArray:
    """Smoothly varying width between ``wmin`` and ``wmax`` with tapered ends."""
    s = np.linspace(0, 1, n)
    f = np.zeros(n)
    for k in range(1, 4):
        f += rng.uniform(0.3, 1.0) / k * np.sin(2 * np.pi * (k * 0.7 * s * rng.uniform(0.6, 1.4) + rng.random()))
    f = (f - f.min()) / max(float(np.ptp(f)), 1e-9)
    taper = np.minimum(1.0, np.minimum(s, 1 - s) * 8 + 0.35)
    return np.asarray(wmin + (wmax - wmin) * f * taper, dtype=np.float64)


def _polygon_coverage(poly: FloatArray, size: int) -> FloatArray:
    """Anti-aliased area coverage in [0, 1] of a convex polygon given in pixel coordinates."""
    big = np.zeros((size * MARKER_SS, size * MARKER_SS), np.float32)
    cv2.fillConvexPoly(big, np.round(poly * MARKER_SS).astype(np.int32), 1.0)
    return np.asarray(cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA), np.float64)


def _render_marker(
    img: Image, mm_per_px: float, rng: np.random.Generator
) -> tuple[Image, FloatArray, float, NDArray[np.bool_]]:
    """Draw a dark square marker on white paper in the bottom-right corner, under mild perspective.

    Returns the image with the marker drawn in, the marker corners (x, y), the marker side in mm and
    a boolean region covering the paper (cracks are kept out of it).
    """
    size = img.shape[0]
    side_px = float(rng.uniform(30, 40))
    marker_mm = round(side_px * mm_per_px * 2) / 2 or 0.5
    side_px = marker_mm / mm_per_px
    pad = 0.35 * side_px
    margin = 6.0
    c = size - margin - pad - side_px / 2
    centre = np.array([c, c], dtype=np.float64)
    half = side_px / 2
    persp = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [rng.uniform(-3e-4, 3e-4), rng.uniform(-3e-4, 3e-4), 1.0]])

    def warp(p: FloatArray) -> FloatArray:
        q = np.c_[p - centre, np.ones(len(p))] @ persp.T
        return np.asarray(q[:, :2] / q[:, 2:3] + centre, dtype=np.float64)

    square = np.array([[-half, -half], [half, -half], [half, half], [-half, half]]) + centre
    e = half + pad
    paper_sq = np.array([[-e, -e], [e, -e], [e, e], [-e, e]]) + centre
    quad_w = warp(square)
    paper_cov = _polygon_coverage(warp(paper_sq), size)
    quad_cov = _polygon_coverage(quad_w, size)
    out = img * (1.0 - paper_cov) + 0.9 * paper_cov
    out = out * (1.0 - quad_cov) + 0.04 * quad_cov
    return np.asarray(out, np.float32), quad_w, marker_mm, paper_cov > 0.0


def make_crack_sample(
    size: int = 192,
    seed: int = 0,
    mm_per_px: float | None = None,
    wmin_mm: float = 0.2,
    wmax_mm: float = 2.0,
    n_branches: int | None = None,
    marker: bool = False,
    noise: float = 0.012,
    depth: float = 0.55,
) -> CrackSample:
    """Render a synthetic crack photo with ground-truth mask, centreline and width map (mm).

    The main crack starts just inside a random border and runs inward until the opposite margin or
    the marker paper. Branches are grown from it. With ``marker`` a square of known side length is
    printed in the bottom-right corner and cracks are kept out of it.
    """
    rng = np.random.default_rng(seed)
    mpp = float(rng.uniform(0.1, 0.25)) if mm_per_px is None else float(mm_per_px)
    tex = make_texture(size, rng, noise)
    marker_quad: FloatArray | None = None
    marker_mm = 0.0
    keep_region: NDArray[np.bool_] = np.zeros((size, size), dtype=bool)
    if marker:
        tex, marker_quad, marker_mm, keep_region = _render_marker(tex, mpp, rng)
    margin = 6.0
    headings = (0.0, np.pi / 2, np.pi, -np.pi / 2)
    avoid = keep_region if marker else None
    first_edge = int(rng.integers(0, 4))
    walk: NDArray[np.float64] = np.zeros((0, 2), dtype=np.float64)
    base_heading = headings[first_edge]
    for attempt in range(4):
        edge = (first_edge + attempt) % 4
        t = float(rng.uniform(0.12, 0.88) * size)
        border = (
            np.array([0.0, t]),
            np.array([t, 0.0]),
            np.array([size - 1.0, t]),
            np.array([t, size - 1.0]),
        )[edge]
        nominal = headings[edge]
        inward = np.array([np.cos(nominal), np.sin(nominal)])
        start = np.clip(border + inward * (margin + 0.5), margin, size - 1.0 - margin)
        heading = nominal + float(rng.uniform(-0.25, 0.25))
        candidate = _directed_walk(
            start,
            heading,
            int(2.2 * size / 0.75),
            rng,
            wiggle=0.05,
            margin=margin,
            size=size,
            avoid=avoid,
        )
        if len(candidate) > len(walk):
            walk = candidate
            base_heading = heading
        if len(walk) >= int(0.55 * size):
            break
    widths = _width_profile(len(walk), wmin_mm, wmax_mm, rng) if len(walk) else np.zeros(0)
    polys = [Polyline(walk, widths)] if len(walk) >= 2 else []
    nb = int(rng.integers(0, 3)) if n_branches is None else n_branches
    if len(walk) > 40:
        lo = max(1, len(walk) // 5)
        hi = max(lo + 1, 4 * len(walk) // 5)
        for _ in range(nb):
            k = int(rng.integers(lo, hi))
            hd = base_heading + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.45, 1.05))
            br = _directed_walk(
                walk[k],
                hd,
                int(0.5 * size / 0.75),
                rng,
                wiggle=0.05,
                margin=margin,
                size=size,
                avoid=avoid,
            )
            if len(br) > 18:
                bw = np.minimum(_width_profile(len(br), wmin_mm, wmax_mm * 0.6, rng), widths[k])
                polys.append(Polyline(br, np.maximum(bw, wmin_mm)))
    cov = np.zeros((size * SS, size * SS), np.uint8)
    cl_mask = np.zeros((size, size), dtype=bool)
    width_map = np.full((size, size), np.nan, dtype=np.float32)
    shift = 4
    for pl in polys:
        for (x, y), w_mm in zip(pl.pts.tolist(), pl.width_mm.tolist(), strict=True):
            r = 0.5 * w_mm / mpp * SS
            cx = int(round((x + 0.5) * SS * (1 << shift) - 0.5 * (1 << shift)))
            cy = int(round((y + 0.5) * SS * (1 << shift) - 0.5 * (1 << shift)))
            cv2.circle(cov, (cx, cy), max(1, int(round(r * (1 << shift)))), 255, -1, cv2.LINE_8, shift)
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < size and 0 <= yi < size:
                cl_mask[yi, xi] = True
                width_map[yi, xi] = w_mm
    coverage = np.asarray(cv2.resize(cov, (size, size), interpolation=cv2.INTER_AREA), np.float32) / 255.0
    cov_blur = np.asarray(gaussian_filter(coverage, PSF_SIGMA_PX), np.float32)
    img = tex * (1.0 - depth * cov_blur)
    mask = coverage > 0.5
    img = np.asarray(np.clip(img, 0.0, 1.0), dtype=np.float32)
    return CrackSample(img, mask, cl_mask, width_map, polys, mpp, marker_quad, marker_mm)


def make_dataset(n: int, seed: int = 0, size: int = 192, marker: bool = True) -> list[CrackSample]:
    """Return ``n`` samples with seeds ``seed, seed + 1, ...``."""
    return [make_crack_sample(size=size, seed=seed + i, marker=marker) for i in range(n)]


def write_sample(sample: CrackSample, out_dir: str | Path, stem: str) -> list[Path]:
    """Write the image (PNG), mask and centreline (PNG), ground truth (NPZ) and metadata (JSON).

    Returns the list of written paths.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img_path = out / f"{stem}.png"
    mask_path = out / f"{stem}_mask.png"
    centre_path = out / f"{stem}_centerline.png"
    gt_path = out / f"{stem}_gt.npz"
    meta_path = out / f"{stem}.json"
    cv2.imwrite(str(img_path), np.round(sample.image * 255.0).astype(np.uint8))
    cv2.imwrite(str(mask_path), sample.mask.astype(np.uint8) * 255)
    cv2.imwrite(str(centre_path), sample.centerline.astype(np.uint8) * 255)
    np.savez_compressed(
        gt_path,
        width_map_mm=sample.width_map_mm,
        centerline=sample.centerline,
        mask=sample.mask,
    )
    meta: dict[str, object] = {
        "mm_per_px": sample.mm_per_px,
        "marker_mm": sample.marker_mm,
        "length_mm": sample.length_mm,
        "marker_quad": sample.marker_quad.tolist() if sample.marker_quad is not None else None,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return [img_path, mask_path, centre_path, gt_path, meta_path]
