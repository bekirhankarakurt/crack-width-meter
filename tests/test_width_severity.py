"""Severity classes follow the configurable width thresholds."""

from __future__ import annotations

import math

from crackmeter.width import WidthBins, classify_severity


def test_default_classes() -> None:
    assert classify_severity(0.1) == "hairline"
    assert classify_severity(0.5) == "medium"
    assert classify_severity(1.5) == "wide"


def test_boundaries_follow_bins() -> None:
    assert classify_severity(0.3) == "medium"
    assert classify_severity(1.0) == "medium"
    assert classify_severity(1.01) == "wide"


def test_nan_is_unknown() -> None:
    assert classify_severity(math.nan) == "unknown"


def test_custom_bins_change_the_classes() -> None:
    bins = WidthBins(hairline_max_mm=0.2, medium_max_mm=0.5)
    assert classify_severity(0.25, bins) == "medium"
    assert classify_severity(0.6, bins) == "wide"
