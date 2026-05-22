"""Testable core for PythonSOP/give_ID.py."""

import colorsys
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence


Edge = tuple[int, int]


def normalize_edge(a: int, b: int) -> Edge:
    return (a, b) if a <= b else (b, a)


def seam_edges_from_flat(seam_edges_flat: Sequence[int]) -> set[Edge]:
    if len(seam_edges_flat) % 2 != 0:
        raise ValueError("seam_edges_flat must contain pairs of point numbers")

    seam_edges: set[Edge] = set()
    for i in range(0, len(seam_edges_flat), 2):
        seam_edges.add(normalize_edge(int(seam_edges_flat[i]), int(seam_edges_flat[i + 1])))
    return seam_edges


def assign_panel_ids(
    faces: Sequence[Sequence[int]],
    seam_edges: Iterable[Edge] | Sequence[int],
) -> tuple[list[int], int]:
    """Flood fill triangle faces while blocking traversal over seam edges."""
    if all(isinstance(value, int) for value in seam_edges):
        seam_edge_set = seam_edges_from_flat(seam_edges)  # type: ignore[arg-type]
    else:
        seam_edge_set = {normalize_edge(int(a), int(b)) for a, b in seam_edges}  # type: ignore[misc]

    edge_to_faces: dict[Edge, list[int]] = defaultdict(list)

    for face_index, face in enumerate(faces):
        if len(face) != 3:
            continue

        pts = [int(point) for point in face]
        for i in range(3):
            edge = normalize_edge(pts[i], pts[(i + 1) % 3])
            if edge in seam_edge_set:
                continue
            edge_to_faces[edge].append(face_index)

    face_adjacency: dict[int, list[int]] = defaultdict(list)
    for connected_faces in edge_to_faces.values():
        if len(connected_faces) == 2:
            f0, f1 = connected_faces
            face_adjacency[f0].append(f1)
            face_adjacency[f1].append(f0)

    panel_ids = [-1] * len(faces)
    next_panel_id = 0

    for start in range(len(faces)):
        if panel_ids[start] != -1:
            continue

        queue: deque[int] = deque([start])
        panel_ids[start] = next_panel_id

        while queue:
            current = queue.popleft()
            for neighbor in face_adjacency[current]:
                if panel_ids[neighbor] == -1:
                    panel_ids[neighbor] = next_panel_id
                    queue.append(neighbor)

        next_panel_id += 1

    return panel_ids, next_panel_id


def panel_debug_colors(n_panels: int) -> list[tuple[float, float, float]]:
    """Match the golden-ratio hue stepping used by the Houdini SOP."""
    colors = []
    for panel_id in range(n_panels):
        hue = (panel_id * 0.618033988749) % 1.0
        colors.append(colorsys.hsv_to_rgb(hue, 0.65, 0.95))
    return colors

