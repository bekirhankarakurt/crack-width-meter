"""Synthetic samples are written with the expected files and metadata."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from crackmeter.synth import make_crack_sample, write_sample


def test_write_sample_creates_all_files(tmp_path: Path) -> None:
    s = make_crack_sample(size=96, seed=3, marker=True)
    paths = write_sample(s, tmp_path, "t0")
    assert len(paths) == 5
    assert all(p.exists() for p in paths)


def test_ground_truth_archive_round_trips(tmp_path: Path) -> None:
    s = make_crack_sample(size=96, seed=3)
    write_sample(s, tmp_path, "t1")
    gt = np.load(tmp_path / "t1_gt.npz")
    assert np.array_equal(gt["centerline"], s.centerline)
    assert np.array_equal(gt["mask"], s.mask)
    assert np.array_equal(np.isfinite(gt["width_map_mm"]), s.centerline)


def test_metadata_json_holds_scale_and_marker(tmp_path: Path) -> None:
    s = make_crack_sample(size=128, seed=5, marker=True)
    write_sample(s, tmp_path, "t2")
    meta = json.loads((tmp_path / "t2.json").read_text(encoding="utf-8"))
    assert meta["mm_per_px"] == pytest.approx(s.mm_per_px)
    assert meta["marker_mm"] == pytest.approx(s.marker_mm)
    assert len(meta["marker_quad"]) == 4


def test_image_file_is_8_bit_png(tmp_path: Path) -> None:
    import cv2

    s = make_crack_sample(size=64, seed=1)
    write_sample(s, tmp_path, "t3")
    img = cv2.imread(str(tmp_path / "t3.png"), cv2.IMREAD_GRAYSCALE)
    assert img is not None
    assert img.shape == (64, 64)
