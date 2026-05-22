"""PythonSOP/Project_spline_seams_on_mesh.py."""

from collections import defaultdict
from collections.abc import Sequence
import heapq

import numpy as np


Adjacency = dict[int, list[tuple[int, float]]]


def build_edge_adjacency(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
) -> Adjacency:
    """Build weighted point adjacency from triangular mesh faces."""
    positions = np.array(vertices, dtype=np.float64)
    adjacency: Adjacency = defaultdict(list)
    edge_set: set[tuple[int, int]] = set()

    for face in faces:
        if len(face) != 3:
            continue

        tri = [int(point) for point in face]
        for i in range(3):
            a = tri[i]
            b = tri[(i + 1) % 3]
            key = (min(a, b), max(a, b))
            if key in edge_set:
                continue

            edge_set.add(key)
            length = float(np.linalg.norm(positions[a] - positions[b]))
            adjacency[a].append((b, length))
            adjacency[b].append((a, length))

    return dict(adjacency)


def dijkstra_path(
    src: int,
    tgt: int,
    adjacency: Adjacency,
    n_vertices: int,
) -> list[int] | None:
    """Return the shortest vertex path between src and tgt."""
    src = int(src)
    tgt = int(tgt)
    if src == tgt:
        return [src]

    dist = [float("inf")] * n_vertices
    prev = [-1] * n_vertices
    visited = [False] * n_vertices
    dist[src] = 0.0
    queue: list[tuple[float, int]] = [(0.0, src)]

    while queue:
        current_dist, current = heapq.heappop(queue)
        if visited[current]:
            continue

        visited[current] = True
        if current == tgt:
            break

        for neighbor, weight in adjacency.get(current, []):
            next_dist = current_dist + weight
            if next_dist < dist[neighbor]:
                dist[neighbor] = next_dist
                prev[neighbor] = current
                heapq.heappush(queue, (next_dist, neighbor))

    if dist[tgt] == float("inf"):
        return None

    path = []
    current = tgt
    while current != -1:
        path.append(current)
        current = prev[current]

    return path[::-1]


def snap_spline_to_vertices(
    vertices: Sequence[Sequence[float]],
    spline_points: Sequence[Sequence[float]],
) -> list[int]:
    """Snap every spline sample to the nearest mesh vertex and remove repeats."""
    positions = np.array(vertices, dtype=np.float64)
    snapped: list[int] = []

    for sample in spline_points:
        sample_position = np.array(sample, dtype=np.float64)
        distances = np.linalg.norm(positions - sample_position, axis=1)
        nearest = int(np.argmin(distances))
        if not snapped or snapped[-1] != nearest:
            snapped.append(nearest)

    return snapped


def project_splines_to_seams(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    splines: Sequence[Sequence[Sequence[float]]],
    *,
    close_splines: bool = True,
) -> list[list[int]]:
    """Convert spline samples into shortest paths along mesh edges."""
    adjacency = build_edge_adjacency(vertices, faces)
    n_vertices = len(vertices)
    all_seams: list[list[int]] = []

    for spline_points in splines:
        if len(spline_points) < 2:
            continue

        snapped = snap_spline_to_vertices(vertices, spline_points)
        if len(snapped) < 2:
            continue

        seam_vertices = [snapped[0]]
        for i in range(len(snapped) - 1):
            path = dijkstra_path(snapped[i], snapped[i + 1], adjacency, n_vertices)
            if path is None:
                raise ValueError(f"Spline samples {snapped[i]} and {snapped[i + 1]} are disconnected")
            seam_vertices.extend(path[1:])

        if close_splines:
            path = dijkstra_path(snapped[-1], snapped[0], adjacency, n_vertices)
            if path is not None:
                seam_vertices.extend(path[1:])

        compacted = [
            vertex
            for i, vertex in enumerate(seam_vertices)
            if i == 0 or vertex != seam_vertices[i - 1]
        ]
        all_seams.append(compacted)

    return all_seams


def flatten_seam_edges(seams: Sequence[Sequence[int]]) -> list[int]:
    """Match the Houdini detail int-array format: [a0, b0, a1, b1, ...]."""
    seam_edges_flat: list[int] = []

    for seam in seams:
        for i in range(len(seam) - 1):
            a = int(seam[i])
            b = int(seam[i + 1])
            seam_edges_flat.extend([min(a, b), max(a, b)])

    return seam_edges_flat

