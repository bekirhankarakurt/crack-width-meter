"""CLI integration: synth, measure (marker and given scale), bench and error handling, in a temp folder."""

from __future__ import annotations

import json
from pathlib import Path

from crackmeter.cli import main


def test_synth_then_measure_with_marker(tmp_path: Path) -> None:
    out = tmp_path / "data"
    assert main(["synth", "--n", "1", "--seed", "2", "--size", "160", "--marker", "--out", str(out)]) == 0
    meta = json.loads((out / "crack_0002.json").read_text(encoding="utf-8"))
    report = tmp_path / "report.json"
    overlay = tmp_path / "overlay.png"
    code = main(
        [
            "measure",
            str(out / "crack_0002.png"),
            "--marker-mm",
            str(meta["marker_mm"]),
            "--json",
            str(report),
            "-o",
            str(overlay),
        ]
    )
    assert code == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert "cracks" in data
    assert data["scale_source"] == "marker"
    assert overlay.exists()


def test_measure_with_given_scale(tmp_path: Path) -> None:
    out = tmp_path / "data"
    main(["synth", "--n", "1", "--seed", "4", "--size", "128", "--out", str(out)])
    report = tmp_path / "given.json"
    code = main(["measure", str(out / "crack_0004.png"), "--mm-per-px", "0.2", "--json", str(report)])
    assert code == 0
    assert json.loads(report.read_text(encoding="utf-8"))["mm_per_px"] == 0.2


def test_measure_without_scale_returns_user_error(tmp_path: Path) -> None:
    out = tmp_path / "data"
    main(["synth", "--n", "1", "--seed", "4", "--size", "96", "--out", str(out)])
    assert main(["measure", str(out / "crack_0004.png")]) == 2


def test_measure_missing_file_returns_user_error(tmp_path: Path) -> None:
    assert main(["measure", str(tmp_path / "missing.png"), "--mm-per-px", "0.2"]) == 2


def test_bench_writes_markdown_table(tmp_path: Path) -> None:
    target = tmp_path / "docs" / "results.md"
    code = main(["bench", "--n", "2", "--seed", "1", "--size", "128", "--out", str(target)])
    assert code == 0
    text = target.read_text(encoding="utf-8")
    assert "| Metric | Value |" in text
    assert "| Pixel F1 |" in text
