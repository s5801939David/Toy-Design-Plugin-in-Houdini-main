import numpy as np
import pytest

from conftest import ABS_TOL, GRAD_TOL, finite_difference_gradient
from inflatable import objectives


def test_target_distance_is_zero_on_target_plane():
    x = np.array([[0.25, 0.5, 0.0]], dtype=float)
    target_verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    target_normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=float)

    E, grad = objectives.e_target(x, target_verts, target_normals, h=1.0)

    assert E == pytest.approx(0.0, abs=ABS_TOL)
    assert grad == pytest.approx(np.zeros_like(x), abs=ABS_TOL)


def test_target_distance_gaussian_mls_pulls_points_toward_target_surface():
    target_verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    target_normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=float)
    x_high = np.array([[0.25, 0.5, 0.5]], dtype=float)
    x_low = np.array([[0.25, 0.5, 0.25]], dtype=float)

    E_high, grad = objectives.e_target(x_high, target_verts, target_normals, h=1.0)
    E_low, _ = objectives.e_target(x_low, target_verts, target_normals, h=1.0)

    assert E_high > 0.0
    assert E_low < E_high
    assert grad[0, 2] > 0.0


def test_target_distance_gradient_matches_finite_difference():
    x = np.array([[0.25, 0.5, 0.5]], dtype=float)
    target_verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    target_normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=float)

    def f(x_world):
        return objectives.e_target(x_world, target_verts, target_normals, h=1.0)[0]

    _, grad = objectives.e_target(x, target_verts, target_normals, h=1.0)
    grad_fd = finite_difference_gradient(f, x)

    assert grad == pytest.approx(grad_fd, abs=GRAD_TOL, rel=GRAD_TOL)


def test_seam_objective_matches_weighted_l2_eq10():
    x = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
        ],
        dtype=float,
    )
    seam_ids = np.array([1, 2])
    targets = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    weights = np.array([2.0, 0.5])

    E, grad = objectives.e_seam(x, seam_ids, targets, weights=weights)

    assert E == pytest.approx(4.0)
    assert grad[0] == pytest.approx([0.0, 0.0, 0.0])
    assert grad[1] == pytest.approx([4.0, 0.0, 0.0])
    assert grad[2] == pytest.approx([0.0, 2.0, 0.0])


def test_length_objective_gradient_matches_finite_difference_eq11():
    X = np.array(
        [
            [0.0, 0.0],
            [1.2, 0.2],
            [0.0, 1.0],
            [0.8, 1.1],
        ],
        dtype=float,
    )
    seam_pairs = [((0, 1), (2, 3))]

    def f(X_mat):
        return objectives.e_length(X_mat, seam_pairs)[0]

    _, grad = objectives.e_length(X, seam_pairs)
    grad_fd = finite_difference_gradient(f, X)

    assert grad == pytest.approx(grad_fd, abs=GRAD_TOL, rel=GRAD_TOL)


def test_smooth_objective_gradient_matches_finite_difference_eq12():
    X = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.1],
            [1.2, 1.1],
            [-0.1, 1.0],
        ],
        dtype=float,
    )
    loops = [[0, 1, 2, 3]]

    def f(X_mat):
        return objectives.e_smooth(X_mat, loops)[0]

    _, grad = objectives.e_smooth(X, loops)
    grad_fd = finite_difference_gradient(f, X)

    assert grad == pytest.approx(grad_fd, abs=GRAD_TOL, rel=GRAD_TOL)


def test_laplace_objective_gradient_matches_finite_difference_eq13(square_disk_mesh):
    _, faces = square_disk_mesh
    X = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.48, 0.55],
        ],
        dtype=float,
    )

    def f(X_mat):
        return objectives.e_laplace(X_mat, faces)[0]

    _, grad = objectives.e_laplace(X, faces)
    grad_fd = finite_difference_gradient(f, X)

    assert grad == pytest.approx(grad_fd, abs=GRAD_TOL, rel=GRAD_TOL)
