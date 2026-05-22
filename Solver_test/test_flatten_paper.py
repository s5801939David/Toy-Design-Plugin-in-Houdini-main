import numpy as np
import pytest

from conftest import triangle_signed_areas_2d
from inflatable import flatten


def _loop_edge_lengths(points, loop):
    return np.array(
        [
            np.linalg.norm(points[loop[(i + 1) % len(loop)]] - points[loop[i]])
            for i in range(len(loop))
        ]
    )


def test_boundary_loop_returns_ordered_disk_boundary(square_disk_mesh):
    _, faces = square_disk_mesh

    loop = flatten.boundary_loop(faces, n_verts=5)

    assert loop == [0, 1, 2, 3]


def test_tutte_flattening_produces_finite_nonflipped_disk(square_disk_mesh):
    verts, faces = square_disk_mesh

    uv = flatten.flatten_tutte(verts, faces)
    areas = triangle_signed_areas_2d(uv, faces)

    assert uv.shape == (5, 2)
    assert np.isfinite(uv).all()
    assert np.all(areas > 0.0) or np.all(areas < 0.0)

