"""Skeletonisation, pruning and the pixel-chain graph of a crack skeleton.

The skeleton is thinned with the Zhang-Suen algorithm (vectorised with NumPy). The skeleton graph has
nodes at endpoints (degree 1) and junctions (degree >= 3); a closed loop with no such pixel gets one
node so that every edge runs between two nodes. Edge lengths are the sums of step lengths along the
pixel chain, with diagonal steps weighted by sqrt(2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

# Clockwise from north. Consecutive entries are 8-adjacent, so runs of them are one branch.
_CIRCULAR: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)
_CONN8 = np.ones((3, 3), dtype=bool)


@dataclass
class Edge:
    """A pixel chain between two graph nodes. ``path`` is (k, 2) rows/cols, first and last are nodes."""

    path: NDArray[np.int64]
    length_px: float
    start: int
    end: int


@dataclass
class SkeletonGraph:
    """Nodes (endpoints and junctions) with their degrees and the chains between them."""

    nodes: NDArray[np.int64]
    degrees: NDArray[np.int64]
    edges: list[Edge]


def _neighbours(img: NDArray[np.bool_]) -> list[NDArray[np.bool_]]:
    """Return P2..P9 (north, then clockwise) for every interior pixel of a zero-padded image."""
    h, w = img.shape[0] - 2, img.shape[1] - 2

    def sh(dy: int, dx: int) -> NDArray[np.bool_]:
        return img[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]

    return [sh(-1, 0), sh(-1, 1), sh(0, 1), sh(1, 1), sh(1, 0), sh(1, -1), sh(0, -1), sh(-1, -1)]


def zhang_suen(mask: NDArray[np.bool_], max_iter: int = 1000) -> NDArray[np.bool_]:
    """Thin a binary region to a one-pixel-wide 8-connected skeleton (Zhang and Suen, 1984)."""
    skel = np.asarray(mask, dtype=bool).copy()
    for _ in range(max_iter):
        removed_any = False
        for first_pass in (True, False):
            p = _neighbours(np.pad(skel, 1))
            nb = np.stack(p).astype(np.int8)
            count = nb.sum(axis=0)
            transitions = ((nb == 0) & (np.roll(nb, -1, axis=0) == 1)).sum(axis=0)
            p2, p4, p6, p8 = p[0], p[2], p[4], p[6]
            if first_pass:
                cond = ~(p2 & p4 & p6) & ~(p4 & p6 & p8)
            else:
                cond = ~(p2 & p4 & p8) & ~(p2 & p6 & p8)
            delete = skel & (count >= 2) & (count <= 6) & (transitions == 1) & cond
            if delete.any():
                skel = skel & ~delete
                removed_any = True
        if not removed_any:
            break
    return skel


def _branch_groups(skel: NDArray[np.bool_], row: int, col: int) -> list[list[tuple[int, int]]]:
    """Neighbours of ``(row, col)`` grouped into 8-connected branches, in clockwise order.

    A square corner touches the adjacent edge pixel diagonally, so a raw neighbour count treats that
    corner as a junction. Grouping consecutive neighbours counts it as one branch.
    """
    h, w = skel.shape
    present: list[tuple[int, int] | None] = []
    for dy, dx in _CIRCULAR:
        rr, cc = row + dy, col + dx
        if 0 <= rr < h and 0 <= cc < w and skel[rr, cc]:
            present.append((rr, cc))
        else:
            present.append(None)
    filled = [p for p in present if p is not None]
    if not filled:
        return []
    if len(filled) == 8:
        return [filled]
    gap = next(i for i, p in enumerate(present) if p is None)
    groups: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    for k in range(8):
        pix = present[(gap + 1 + k) % 8]
        if pix is None:
            if current:
                groups.append(current)
                current = []
        else:
            current.append(pix)
    if current:
        groups.append(current)
    return groups


def _step(row: int, col: int, group: list[tuple[int, int]]) -> tuple[int, int]:
    """Next pixel of one branch: the 4-connected neighbour when the branch also touches diagonally."""
    orthogonal = [pix for pix in group if abs(pix[0] - row) + abs(pix[1] - col) == 1]
    return orthogonal[0] if orthogonal else group[0]


def degree_map(skel: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Number of distinct 8-connected branches leaving every skeleton pixel (0 elsewhere)."""
    sk = np.asarray(skel, dtype=bool)
    deg = np.zeros(sk.shape, dtype=np.int64)
    rows, cols = np.nonzero(sk)
    for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
        deg[r, c] = len(_branch_groups(sk, int(r), int(c)))
    return deg


def _make_edge(path: list[tuple[int, int]], start: int, end: int) -> Edge:
    arr = np.asarray(path, dtype=np.int64)
    steps = np.diff(arr, axis=0).astype(np.float64)
    length = float(np.hypot(steps[:, 0], steps[:, 1]).sum()) if len(arr) > 1 else 0.0
    return Edge(path=arr, length_px=length, start=start, end=end)


def build_graph(skel: NDArray[np.bool_]) -> SkeletonGraph:
    """Build the endpoint/junction graph of a one-pixel skeleton."""
    sk = np.asarray(skel, dtype=bool)
    h, w = sk.shape
    deg = degree_map(sk)
    is_node = sk & (deg != 2)
    labels, n_lab = ndimage.label(sk, structure=_CONN8)
    has_node = np.zeros(n_lab + 1, dtype=bool)
    has_node[np.unique(labels[is_node])] = True
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None or has_node[k]:
            continue
        r0, c0 = np.argwhere(labels[sl] == k)[0]
        is_node[sl[0].start + r0, sl[1].start + c0] = True
    node_pts = np.argwhere(is_node).astype(np.int64)
    node_index = np.full((h, w), -1, dtype=np.int64)
    if len(node_pts):
        node_index[is_node] = np.arange(len(node_pts))
    visited = np.zeros((h, w), dtype=bool)
    edges: list[Edge] = []
    for i, (r_raw, c_raw) in enumerate(node_pts.tolist()):
        r, c = int(r_raw), int(c_raw)
        for group in _branch_groups(sk, r, c):
            sr, sc = _step(r, c, group)
            if is_node[sr, sc]:
                j = int(node_index[sr, sc])
                if j > i:
                    edges.append(_make_edge([(r, c), (sr, sc)], i, j))
                continue
            if visited[sr, sc]:
                continue
            path = [(r, c), (sr, sc)]
            visited[sr, sc] = True
            prev = (r, c)
            cur = (sr, sc)
            while not is_node[cur[0], cur[1]]:
                nxt: tuple[int, int] | None = None
                for branch in _branch_groups(sk, cur[0], cur[1]):
                    if prev in branch:
                        continue
                    cand = _step(cur[0], cur[1], branch)
                    if is_node[cand[0], cand[1]] or not visited[cand[0], cand[1]]:
                        nxt = cand
                        break
                if nxt is None:
                    break
                path.append(nxt)
                prev, cur = cur, nxt
                if not is_node[cur[0], cur[1]]:
                    visited[cur[0], cur[1]] = True
            if is_node[cur[0], cur[1]]:
                edges.append(_make_edge(path, i, int(node_index[cur[0], cur[1]])))
    degrees: NDArray[np.int64]
    if len(node_pts) == 0:
        degrees = np.zeros(0, dtype=np.int64)
    else:
        degrees = np.asarray(deg[node_pts[:, 0], node_pts[:, 1]], dtype=np.int64)
    return SkeletonGraph(nodes=node_pts, degrees=degrees, edges=edges)


def prune_spurs(skel: NDArray[np.bool_], min_length_px: float = 6.0, iterations: int = 2) -> NDArray[np.bool_]:
    """Remove short terminal branches (spurs) and isolated short fragments.

    An edge is removed when its length is below ``min_length_px`` and at least one of its ends is an
    endpoint whose other end is not a plain chain pixel. Junction pixels are kept.
    """
    sk = np.asarray(skel, dtype=bool).copy()
    for _ in range(iterations):
        deg = degree_map(sk)
        graph = build_graph(sk)
        removed = False
        for edge in graph.edges:
            if edge.length_px >= min_length_px:
                continue
            ds = int(graph.degrees[edge.start])
            de = int(graph.degrees[edge.end])
            if not (ds == 1 or de == 1) or min(ds, de) == 2:
                continue
            for r_raw, c_raw in edge.path:
                r, c = int(r_raw), int(c_raw)
                if deg[r, c] < 3:
                    sk[r, c] = False
            removed = True
        if not removed:
            break
    return sk


def skeleton_length_px(skel: NDArray[np.bool_]) -> float:
    """Total length in pixels of all edges of a skeleton (diagonal steps count sqrt(2))."""
    return float(sum(edge.length_px for edge in build_graph(skel).edges))
