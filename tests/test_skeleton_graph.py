"""The skeleton graph has endpoint and junction nodes, and edges between them."""

from __future__ import annotations

import numpy as np
import pytest

from crackmeter.skeleton import build_graph, zhang_suen


def test_polyline_has_two_endpoints_and_one_edge() -> None:
    skel = np.zeros((20, 40), dtype=bool)
    skel[10, 5:31] = True
    graph = build_graph(skel)
    assert int((graph.degrees == 1).sum()) == 2
    assert len(graph.edges) == 1
    assert graph.edges[0].length_px == pytest.approx(25.0)
    assert len(graph.edges[0].path) == 26


def test_closed_loop_becomes_one_self_edge() -> None:
    skel = np.zeros((20, 20), dtype=bool)
    skel[5, 5:15] = True
    skel[14, 5:15] = True
    skel[5:15, 5] = True
    skel[5:15, 14] = True
    graph = build_graph(skel)
    assert len(graph.edges) == 1
    assert graph.edges[0].start == graph.edges[0].end
    assert graph.edges[0].length_px == pytest.approx(36.0)


def test_t_junction_from_thinned_mask_has_junction_and_three_endpoints() -> None:
    mask = np.zeros((70, 70), dtype=bool)
    mask[18:23, 5:66] = True
    mask[22:66, 30:35] = True
    graph = build_graph(zhang_suen(mask))
    assert bool((graph.degrees >= 3).any())
    assert int((graph.degrees == 1).sum()) == 3


def test_empty_skeleton_gives_empty_graph() -> None:
    graph = build_graph(np.zeros((6, 6), dtype=bool))
    assert graph.edges == []
    assert len(graph.nodes) == 0
