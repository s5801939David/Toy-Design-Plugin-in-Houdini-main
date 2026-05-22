import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from . import fem as _fem
from . import energy as _energy
# This section was developed with the assistance of Claude Code

def _residual(xc, X_mat, faces, mat_to_world, pressure, energy_fn,
              pin_dofs):
    """Compute only the residual, without the Hessian, for cheap line search."""
    _, g, _ = _fem.assemble(xc, X_mat, faces, mat_to_world,
                            energy_fn, want_hessian=False)
    fp = _fem.pressure_force(xc, faces, mat_to_world, pressure)
    r = g - fp
    if len(pin_dofs):
        r[pin_dofs] = 0.0
    return r


def solve_equilibrium(x0, X_mat, faces, mat_to_world, pressure,
                       pinned=None, energy_fn=_energy.relaxed_energy,
                       max_iter=60, tol=1e-6, verbose=False, reg=1e-8):
    """Return the converged x_world array with shape (Nw,3)."""
    x = np.array(x0, dtype=float).copy()
    Nw = len(x)
    pin = sorted(int(i) for i in (pinned or []))
    pin_dofs = np.array([3 * i + d for i in pin for d in range(3)],
                        dtype=int)

    for it in range(max_iter):
        E, g, H = _fem.assemble(x, X_mat, faces, mat_to_world,
                                energy_fn, want_hessian=True)
        fp = _fem.pressure_force(x, faces, mat_to_world, pressure)
        r = g - fp
        if len(pin_dofs):
            r[pin_dofs] = 0.0
        rnorm = np.linalg.norm(r, np.inf)
        if verbose:
            print(f"  [sim] it={it:3d}  |r|inf={rnorm:.3e}  E={E:.4e}")
        if rnorm < tol:
            break

        K = (H + reg * sp.eye(3 * Nw, format="csr")).tolil()
        for d in pin_dofs:                       # Set pinned rows to identity.
            K.rows[d] = [d]
            K.data[d] = [1.0]
        K = K.tocsc()
        for d in pin_dofs:                       # Clear pinned columns to keep symmetry.
            s, e = K.indptr[d], K.indptr[d + 1]
            K.data[s:e] = 0.0
        K = K.tocsr()
        for d in pin_dofs:
            K[d, d] = 1.0
        K = K.tocsr()

        try:
            dx = spsolve(K, -r)
        except Exception:
            dx = spsolve(K + 1e-4 * sp.eye(3 * Nw, format="csr"), -r)
        dx = np.nan_to_num(dx).reshape(-1, 3)

        m0 = 0.5 * float(r @ r)
        alpha = 1.0
        for _ in range(20):
            rt = _residual(x + alpha * dx, X_mat, faces, mat_to_world,
                           pressure, energy_fn, pin_dofs)
            if 0.5 * float(rt @ rt) < m0:
                break
            alpha *= 0.5
        x = x + alpha * dx

    return x


def inflate_with_ramp(x0, X_mat, faces, mat_to_world, pressure_target,
                      pinned=None, energy_fn=_energy.relaxed_energy,
                      steps=6, **kw):
    """Pressure continuation: ramping the pressure is much more stable."""
    x = np.array(x0, dtype=float).copy()
    for s in range(1, steps + 1):
        p = pressure_target * s / steps
        x = solve_equilibrium(x, X_mat, faces, mat_to_world, p,
                               pinned=pinned, energy_fn=energy_fn, **kw)
    return x
