import numpy as np
import scipy.sparse as sp

from . import energy as _energy

# This section was developed with the assistance of Claude Code
# --------------------------------------------------------------------------
# Element layer, scalar reference implementation kept for API/tests.
# Hot paths use the batched implementation below.
# --------------------------------------------------------------------------
def deformation_gradient(x_tri, X_tri):
    """
    x_tri: (3,3) world points; X_tri: (3,2) material points.
    Return F(3x2), Ae(reference material area), and Dm_inv(2x2).
    """
    Dm = np.column_stack([X_tri[1] - X_tri[0], X_tri[2] - X_tri[0]])   # 2x2
    Ds = np.column_stack([x_tri[1] - x_tri[0], x_tri[2] - x_tri[0]])   # 3x2
    det = Dm[0, 0] * Dm[1, 1] - Dm[0, 1] * Dm[1, 0]
    Ae = 0.5 * abs(det)
    # Degenerate-triangle guard: near-zero material area makes Dm singular
    # and would contaminate the global solve. Return identity F and Ae=0 so
    # the element contributes no force or energy.
    if abs(det) < 1e-12:
        F = np.zeros((3, 2))
        F[0, 0] = 1.0
        F[1, 1] = 1.0
        return F, 0.0, np.eye(2)
    Dm_inv = np.array([[Dm[1, 1], -Dm[0, 1]],
                       [-Dm[1, 0], Dm[0, 0]]]) / det
    F = Ds @ Dm_inv
    if not np.isfinite(F).all():          # Extra guard for degenerate world triangles.
        F = np.zeros((3, 2)); F[0, 0] = 1.0; F[1, 1] = 1.0
        return F, 0.0, np.eye(2)
    return F, Ae, Dm_inv


def _svd32(F):
    """Thin SVD of F(3x2), with singular values sorted descending and >= 0."""
    U, s, Vt = np.linalg.svd(F, full_matrices=False)
    s = np.clip(s, 1e-9, None)   # Avoid 1/lam blowups when lam=0.
    return U, s, Vt


# --------------------------------------------------------------------------
# Batched element layer: process all triangles at once.
# --------------------------------------------------------------------------
def _batch_element_energy_force(x_tris, X_tris, energy_fn=_energy.relaxed_energy):
    """
    Batched element energy and internal force.
    x_tris: (M,3,3) world points; X_tris: (M,3,2) material points.
    Return (E_e (M,), f_e (M,3,3)): area-weighted element energy and
    three-node internal forces.
    """
    x_tris = np.asarray(x_tris, dtype=float)
    X_tris = np.asarray(X_tris, dtype=float)
    M = len(x_tris)

    # Dm (M,2,2): column 0 = X1-X0, column 1 = X2-X0; Ds is analogous.
    Dm = np.stack([X_tris[:, 1] - X_tris[:, 0],
                   X_tris[:, 2] - X_tris[:, 0]], axis=2)
    Ds = np.stack([x_tris[:, 1] - x_tris[:, 0],
                   x_tris[:, 2] - x_tris[:, 0]], axis=2)

    det = Dm[:, 0, 0] * Dm[:, 1, 1] - Dm[:, 0, 1] * Dm[:, 1, 0]
    deg = np.abs(det) < 1e-12
    safe_det = np.where(deg, 1.0, det)
    Ae = np.where(deg, 0.0, 0.5 * np.abs(det))

    # Analytic 2x2 inverse for Dm_inv. Avoid np.linalg.inv on singular blocks.
    Dm_inv = np.empty((M, 2, 2))
    Dm_inv[:, 0, 0] = Dm[:, 1, 1] / safe_det
    Dm_inv[:, 0, 1] = -Dm[:, 0, 1] / safe_det
    Dm_inv[:, 1, 0] = -Dm[:, 1, 0] / safe_det
    Dm_inv[:, 1, 1] = Dm[:, 0, 0] / safe_det

    F = Ds @ Dm_inv                                       # (M,3,2)
    bad = deg | ~np.isfinite(F).all(axis=(1, 2))
    F = np.where(bad[:, None, None], 0.0, F)              # Sanitize before eigensolve.

    # Principal stretches: analytic eigenvalues of symmetric C = F^T F.
    C = np.transpose(F, (0, 2, 1)) @ F                    # (M,2,2)
    c00 = C[:, 0, 0]; c01 = C[:, 0, 1]; c11 = C[:, 1, 1]
    tr = c00 + c11
    detC = c00 * c11 - c01 * c01
    disc = np.sqrt(np.maximum(0.0, tr * tr / 4.0 - detC))
    e1 = np.maximum(tr / 2.0 + disc, 1e-18)               # Larger eigenvalue.
    e2 = np.maximum(tr / 2.0 - disc, 1e-18)               # Smaller eigenvalue.
    l1 = np.maximum(np.sqrt(e1), 1e-9)
    l2 = np.maximum(np.sqrt(e2), 1e-9)

    psi, d1, d2 = energy_fn(l1, l2)
    E_e = np.where(bad, 0.0, Ae * psi)

    # Spectral projectors of C: P1 for e1, P2 = I - P1.
    I2 = np.broadcast_to(np.eye(2), (M, 2, 2))
    big = disc > 1e-12
    inv2disc = np.where(big, 1.0 / np.where(big, 2.0 * disc, 1.0), 0.0)
    P1 = (C - e2[:, None, None] * I2) * inv2disc[:, None, None]
    P1 = np.where(big[:, None, None], P1, 0.5 * I2)
    P2 = I2 - P1

    # G = (d1/l1) P1 + (d2/l2) P2 -> first Piola stress P = F @ G.
    G = (d1 / l1)[:, None, None] * P1 + (d2 / l2)[:, None, None] * P2
    Piola = F @ G                                         # (M,3,2)
    # Internal force: H = -Ae * P * Dm_inv^T; columns map to f1/f2.
    Hc = -Ae[:, None, None] * (Piola @ np.transpose(Dm_inv, (0, 2, 1)))
    f_e = np.empty((M, 3, 3))
    f_e[:, 1, :] = Hc[:, :, 0]
    f_e[:, 2, :] = Hc[:, :, 1]
    f_e[:, 0, :] = -(Hc[:, :, 0] + Hc[:, :, 1])
    f_e = np.where(bad[:, None, None], 0.0, f_e)

    return np.nan_to_num(E_e), np.nan_to_num(f_e)


def _batch_element_hessian(x_tris, X_tris, energy_fn=_energy.relaxed_energy,
                           h=1e-6):
    """
    Batched 9x9 element Hessian = -d(f_e)/d(x_tri) by central difference.
    Return (M,9,9), with each 9-vector laid out as node0 xyz, node1 xyz,
    node2 xyz. All 18 force evaluations are batched over all triangles.
    """
    x_tris = np.asarray(x_tris, dtype=float)
    X_tris = np.asarray(X_tris, dtype=float)
    M = len(x_tris)
    base = x_tris.reshape(M, 9)
    He = np.empty((M, 9, 9))
    for k in range(9):
        xp = base.copy(); xp[:, k] += h
        xm = base.copy(); xm[:, k] -= h
        _, fp = _batch_element_energy_force(xp.reshape(M, 3, 3), X_tris,
                                            energy_fn)
        _, fm = _batch_element_energy_force(xm.reshape(M, 3, 3), X_tris,
                                            energy_fn)
        # Hessian column = -d f / d x because f_e = -dE/dx.
        He[:, :, k] = -(fp.reshape(M, 9) - fm.reshape(M, 9)) / (2.0 * h)
    return 0.5 * (He + np.transpose(He, (0, 2, 1)))       # Symmetrize.


def element_energy_force(x_tri, X_tri, energy_fn=_energy.relaxed_energy):
    """Single-triangle energy and internal force wrapper for API/tests."""
    E, f = _batch_element_energy_force(np.asarray(x_tri, float)[None],
                                       np.asarray(X_tri, float)[None],
                                       energy_fn)
    return float(E[0]), f[0]


def element_hessian_numeric(x_tri, X_tri, energy_fn=_energy.relaxed_energy,
                            h=1e-6):
    """Single-triangle numeric 9x9 Hessian wrapper for API/tests."""
    return _batch_element_hessian(np.asarray(x_tri, float)[None],
                                  np.asarray(X_tri, float)[None],
                                  energy_fn, h)[0]


# --------------------------------------------------------------------------
# Global layer: full mesh, including multiple panels and shared seam DOFs.
# --------------------------------------------------------------------------
def assemble(x_world, X_mat, faces, mat_to_world,
             energy_fn=_energy.relaxed_energy, want_hessian=True):
    """
    Assemble all triangle energy, forces, and Hessians into global world DOFs.

    Parameters
    ----
    x_world      : (Nw, 3)  world vertices
    X_mat        : (Nm, 2)  material vertices
    faces        : (M, 3)   indices into material vertices
    mat_to_world : (Nm,)    material vertex -> world vertex, sharing seam nodes

    Return E, g(3*Nw,) = dE/dx_world, and sparse H(3Nw x 3Nw) or None.
    g is the energy gradient; simulate.py combines it with pressure forces.

    Performance note: want_hessian=False skips the batched numeric Hessian.
    Line search only needs residuals, so it should use the False path.
    """
    x_world = np.asarray(x_world, dtype=float)
    X_mat = np.asarray(X_mat, dtype=float)
    faces = np.asarray(faces, dtype=np.intp)
    mat_to_world = np.asarray(mat_to_world, dtype=np.intp)
    Nw = len(x_world)
    M = len(faces)

    w = mat_to_world[faces]                # (M,3) world indices
    X_tris = X_mat[faces]                  # (M,3,2)
    x_tris = x_world[w]                    # (M,3,3)

    E_e, f_e = _batch_element_energy_force(x_tris, X_tris, energy_fn)
    E = float(E_e.sum())

    # g = dE/dx = -force, scattered by world DOF; bincount handles seam sharing.
    g3 = np.zeros((Nw, 3))
    wf = w.ravel()                         # (3M,)
    cf = (-f_e).reshape(-1, 3)             # (3M,3)
    for d in range(3):
        g3[:, d] = np.bincount(wf, weights=cf[:, d], minlength=Nw)
    g = g3.reshape(-1)

    H = None
    if want_hessian:
        He = _batch_element_hessian(x_tris, X_tris, energy_fn)   # (M,9,9)
        gdof = (w[:, :, None] * 3 + np.arange(3)).reshape(M, 9)  # (M,9)
        rows = np.broadcast_to(gdof[:, :, None], (M, 9, 9)).ravel()
        cols = np.broadcast_to(gdof[:, None, :], (M, 9, 9)).ravel()
        H = sp.coo_matrix((He.ravel(), (rows, cols)),
                          shape=(3 * Nw, 3 * Nw)).tocsr()
    return E, g, H


def pressure_force(x_world, faces, mat_to_world, p):
    """
    Paper Equation (6): pressure force along the current normal, split equally
    over the three vertices. Returns a (3*Nw,) force vector, not a gradient.
    """
    x_world = np.asarray(x_world, dtype=float)
    faces = np.asarray(faces, dtype=np.intp)
    mat_to_world = np.asarray(mat_to_world, dtype=np.intp)
    Nw = len(x_world)

    w = mat_to_world[faces]                # (M,3)
    i, j, k = w[:, 0], w[:, 1], w[:, 2]
    # |cross| = 2*area, direction = normal, so 0.5*cross = area*unit normal.
    nA = 0.5 * np.cross(x_world[j] - x_world[i], x_world[k] - x_world[i])
    contrib = p * nA / 3.0                 # (M,3)
    fp = np.zeros((Nw, 3))
    for d in range(3):
        cd = contrib[:, d]
        fp[:, d] = (np.bincount(i, cd, minlength=Nw)
                    + np.bincount(j, cd, minlength=Nw)
                    + np.bincount(k, cd, minlength=Nw))
    return fp.reshape(-1)
