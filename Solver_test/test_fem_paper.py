import numpy as np
import pytest

from conftest import ABS_TOL, GRAD_TOL, finite_difference_gradient
from inflatable import energy, fem


def test_deformation_gradient_for_identity_cst(unit_triangle):
    x, X, _, _ = unit_triangle

    F, area, dm_inv = fem.deformation_gradient(x, X)

    expected_F = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    assert F == pytest.approx(expected_F)
    assert area == pytest.approx(0.5)
    assert dm_inv == pytest.approx(np.eye(2))


def test_identity_triangle_has_zero_internal_force(unit_triangle):
    x, X, _, _ = unit_triangle

    E, force = fem.element_energy_force(x, X, energy.standard_neo_hookean)

    assert E == pytest.approx(0.0, abs=ABS_TOL)
    assert force == pytest.approx(np.zeros((3, 3)), abs=ABS_TOL)


def test_pressure_force_matches_eq6_area_normal_split(unit_triangle):
    x, _, faces, mat_to_world = unit_triangle

    pressure_force = fem.pressure_force(x, faces, mat_to_world, p=6.0).reshape(-1, 3)

    expected = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ]
    )
    assert pressure_force == pytest.approx(expected, abs=ABS_TOL)


def test_assemble_gradient_matches_finite_difference():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=float)
    x = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.2, 0.1, 0.0],
            [0.05, 0.9, 0.2],
        ],
        dtype=float,
    )
    faces = np.array([[0, 1, 2]], dtype=int)
    mat_to_world = np.array([0, 1, 2], dtype=int)

    def total_energy(x_world):
        E, _, _ = fem.assemble(
            x_world,
            X,
            faces,
            mat_to_world,
            energy.standard_neo_hookean,
            want_hessian=False,
        )
        return E

    _, grad, _ = fem.assemble(
        x,
        X,
        faces,
        mat_to_world,
        energy.standard_neo_hookean,
        want_hessian=False,
    )
    grad_fd = finite_difference_gradient(total_energy, x)

    assert grad.reshape(x.shape) == pytest.approx(grad_fd, abs=GRAD_TOL, rel=GRAD_TOL)
