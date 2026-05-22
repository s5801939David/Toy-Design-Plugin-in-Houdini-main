import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_LIB = PROJECT_ROOT / "python_lib"

for path in (PROJECT_ROOT, PYTHON_LIB):
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)


ABS_TOL = 1e-8
GRAD_TOL = 5e-5


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: solver and optimization checks that are slower than unit tests",
    )


@pytest.fixture
def square_disk_mesh():
    """One square disk with one interior vertex and four CST triangles."""
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 1, 4],
            [1, 2, 4],
            [2, 3, 4],
            [3, 0, 4],
        ],
        dtype=int,
    )
    return verts, faces


@pytest.fixture
def two_segment_square_mesh():
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    seg_id = np.array([0, 1], dtype=int)
    return verts, faces, seg_id


@pytest.fixture
def unit_triangle():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=float)
    x = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    faces = np.array([[0, 1, 2]], dtype=int)
    mat_to_world = np.array([0, 1, 2], dtype=int)
    return x, X, faces, mat_to_world


def finite_difference_gradient(func, x0, eps=1e-6):
    x0 = np.asarray(x0, dtype=float)
    flat = x0.reshape(-1)
    grad = np.zeros_like(flat)

    for i in range(len(flat)):
        xp = flat.copy()
        xm = flat.copy()
        xp[i] += eps
        xm[i] -= eps
        grad[i] = (func(xp.reshape(x0.shape)) - func(xm.reshape(x0.shape))) / (2.0 * eps)

    return grad.reshape(x0.shape)


def triangle_signed_areas_2d(uv, faces):
    uv = np.asarray(uv, dtype=float)
    areas = []
    for tri in faces:
        a, b, c = uv[tri]
        ab = b - a
        ac = c - a
        areas.append(0.5 * (ab[0] * ac[1] - ab[1] * ac[0]))
    return np.array(areas)
