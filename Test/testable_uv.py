"""PythonSOP/transIDtoUV.py."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class UVLayout:
    vertex_uvs: dict[tuple[int, int], tuple[float, float, float]]
    uv_island_id: list[int]
    uv_cols: int
    uv_rows: int


def build_uv_islands(
    vertices: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    panel_ids: Sequence[int],
    *,
    padding: float = 0.06,
    keep_aspect: bool = True,
    flip_v: bool = False,
) -> UVLayout:
    """Build packed UV islands from per-face panel"""
    if len(faces) != len(panel_ids):
        raise ValueError("faces and panel_ids must have the same length")

    if not faces:
        raise ValueError("No panels found")

    positions = np.array(vertices, dtype=np.float64)
    panel_to_faces: dict[int, list[int]] = defaultdict(list)

    for face_index, panel_id in enumerate(panel_ids):
        panel_to_faces[int(panel_id)].append(face_index)

    sorted_panel_ids = sorted(panel_to_faces)
    n_panels = len(sorted_panel_ids)
    cols = int(math.ceil(math.sqrt(n_panels)))
    rows = int(math.ceil(float(n_panels) / float(cols)))

    cell_w = 1.0 / float(cols)
    cell_h = 1.0 / float(rows)
    vertex_uvs: dict[tuple[int, int], tuple[float, float, float]] = {}
    uv_island_id = [int(panel_id) for panel_id in panel_ids]

    for panel_index, panel_id in enumerate(sorted_panel_ids):
        face_indices = panel_to_faces[panel_id]
        point_numbers = sorted({int(point) for face_index in face_indices for point in faces[face_index]})
        if not point_numbers:
            continue

        panel_positions = np.array([positions[point] for point in point_numbers], dtype=np.float64)
        local_2d = _project_points_to_panel_2d(panel_positions)
        uv01 = _normalize_panel_uv(local_2d, keep_aspect=keep_aspect, flip_v=flip_v)

        point_to_uv = {point: uv01[i] for i, point in enumerate(point_numbers)}

        cell_x = panel_index % cols
        cell_y = panel_index // cols
        base_u = cell_x * cell_w
        base_v = cell_y * cell_h
        usable_w = cell_w * (1.0 - padding * 2.0)
        usable_h = cell_h * (1.0 - padding * 2.0)
        offset_u = base_u + cell_w * padding
        offset_v = base_v + cell_h * padding

        for face_index in face_indices:
            for local_vertex_index, point_number in enumerate(faces[face_index]):
                uv = point_to_uv[int(point_number)]
                final_u = offset_u + float(uv[0]) * usable_w
                final_v = offset_v + float(uv[1]) * usable_h
                vertex_uvs[(face_index, local_vertex_index)] = (final_u, final_v, 0.0)

    return UVLayout(
        vertex_uvs=vertex_uvs,
        uv_island_id=uv_island_id,
        uv_cols=cols,
        uv_rows=rows,
    )


def _project_points_to_panel_2d(panel_positions: np.ndarray) -> np.ndarray:
    center = panel_positions.mean(axis=0)
    centered = panel_positions - center
    n_points = len(panel_positions)

    if n_points >= 3:
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        axis_u = eigvecs[:, np.argmax(eigvals)]
        sorted_indices = np.argsort(eigvals)
        axis_v = eigvecs[:, sorted_indices[-2]]
        local_u = centered @ axis_u
        local_v = centered @ axis_v
    elif n_points == 2:
        direction = centered[1] - centered[0]
        length = np.linalg.norm(direction)
        if length < 1e-8:
            local_u = np.zeros(n_points)
            local_v = np.zeros(n_points)
        else:
            axis_u = direction / length
            local_u = centered @ axis_u
            local_v = np.zeros(n_points)
    else:
        local_u = np.zeros(n_points)
        local_v = np.zeros(n_points)

    return np.stack([local_u, local_v], axis=1)


def _normalize_panel_uv(
    local_2d: np.ndarray,
    *,
    keep_aspect: bool,
    flip_v: bool,
) -> np.ndarray:
    min_uv = local_2d.min(axis=0)
    max_uv = local_2d.max(axis=0)
    size_uv = max_uv - min_uv
    size_uv[size_uv < 1e-8] = 1.0

    if keep_aspect:
        max_size = max(size_uv[0], size_uv[1])
        uv01 = (local_2d - min_uv) / max_size
        used_size = size_uv / max_size
        offset = (1.0 - used_size) * 0.5
        uv01 += offset
    else:
        uv01 = (local_2d - min_uv) / size_uv

    if flip_v:
        uv01[:, 1] = 1.0 - uv01[:, 1]

    return uv01

