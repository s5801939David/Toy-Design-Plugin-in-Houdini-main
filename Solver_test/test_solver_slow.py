import numpy as np
import pytest

from conftest import GRAD_TOL, finite_difference_gradient
from inflatable import energy, simulate, solver_energy


@pytest.fixture
def tetrahedron_mesh():
    x = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 1, 3],
            [0, 3, 2],
            [1, 2, 3],
        ],
        dtype=int,
    )
    mat_to_world = np.arange(4, dtype=int)
    return x, faces, mat_to_world


@pytest.mark.slow
def test_zero_pressure_equilibrium_keeps_flat_identity_triangle(unit_triangle):
    x0, X, faces, mat_to_world = unit_triangle

    x = simulate.solve_equilibrium(
        x0,
        X,
        faces,
        mat_to_world,
        pressure=0.0,
        pinned=[0],
        energy_fn=energy.standard_neo_hookean,
        max_iter=5,
    )

    assert x == pytest.approx(x0, abs=1e-10)


@pytest.mark.slow
def test_pinned_vertices_remain_fixed_during_newton_solve(unit_triangle):
    x0, X, faces, mat_to_world = unit_triangle

    x = solver_energy.solve_equilibrium_newton(
        x0,
        X,
        faces,
        mat_to_world,
        pressure=0.05,
        pinned=[0],
        energy_fn=energy.standard_neo_hookean,
        max_iter=2,
    )

    assert x[0] == pytest.approx(x0[0], abs=1e-12)


@pytest.mark.slow
def test_signed_volume_gradient_matches_finite_difference(tetrahedron_mesh):
    x, faces, mat_to_world = tetrahedron_mesh

    def volume(x_world):
        return solver_energy.signed_volume_and_grad(x_world, faces, mat_to_world)[0]

    _, grad = solver_energy.signed_volume_and_grad(x, faces, mat_to_world)
    grad_fd = finite_difference_gradient(volume, x)

    assert grad == pytest.approx(grad_fd, abs=GRAD_TOL, rel=GRAD_TOL)


@pytest.mark.slow
def test_volume_hessian_matches_finite_difference_of_volume_gradient(tetrahedron_mesh):
    x, faces, mat_to_world = tetrahedron_mesh
    H = solver_energy.volume_hessian(x, faces, mat_to_world).toarray()
    flat = x.reshape(-1)
    eps = 1e-6
    cols_to_check = [0, 4, 8, 11]

    for col in cols_to_check:
        xp = flat.copy()
        xm = flat.copy()
        xp[col] += eps
        xm[col] -= eps
        _, gp = solver_energy.signed_volume_and_grad(xp.reshape(x.shape), faces, mat_to_world)
        _, gm = solver_energy.signed_volume_and_grad(xm.reshape(x.shape), faces, mat_to_world)
        fd_col = (gp.reshape(-1) - gm.reshape(-1)) / (2.0 * eps)
        assert H[:, col] == pytest.approx(fd_col, abs=GRAD_TOL, rel=GRAD_TOL)
