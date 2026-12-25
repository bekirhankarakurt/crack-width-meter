"""Report outputs: JSON file, overlay and demo figure are written and contain the expected fields."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from crackmeter.pipeline import Measurement, measure
from crackmeter.report import measurement_to_dict, render_demo, render_overlay, write_json
from crackmeter.synth import make_crack_sample


def test_json_report_has_summary_and_per_crack_fields(tmp_path: Path) -> None:
    s = make_crack_sample(size=128, seed=9, marker=True)
    m = measure(s.image, marker_mm=s.marker_mm)
    target = tmp_path / "nested" / "report.json"
    write_json(m, target)
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["n_cracks"] == len(m.cracks)
    assert data["scale_source"] == "marker"
    assert len(data["cracks"]) == len(m.cracks)
    for crack in data["cracks"]:
        assert len(crack["width_mm"]) == len(crack["pixels_rc"])


def test_measurement_dict_replaces_nan_with_null() -> None:
    empty = Measurement(
        mm_per_px=0.2,
        scale_source="given",
        cracks=[],
        mask=np.zeros((4, 4), bool),
        skeleton=np.zeros((4, 4), bool),
        response=np.zeros((4, 4), np.float32),
        excluded=np.zeros((4, 4), bool),
    )
    data = measurement_to_dict(empty)
    assert data["max_width_mm"] is None
    assert data["cracks"] == []


def test_overlay_and_demo_are_written(tmp_path: Path) -> None:
    s = make_crack_sample(size=128, seed=9, marker=True)
    m = measure(s.image, marker_mm=s.marker_mm)
    overlay = tmp_path / "overlay.png"
    render_overlay(s.image, m, overlay)
    assert overlay.exists()
    assert overlay.stat().st_size > 0
    demo = tmp_path / "demo.png"
    render_demo(s, m, demo)
    assert demo.exists()
    assert demo.stat().st_size > 0
