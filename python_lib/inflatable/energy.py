import numpy as np
# This section was developed with the assistance of Claude Code
# Shear modulus mu. Units are arbitrary; calibrate with real material data later.
# Changing this value does not affect the shape, only the global energy scale
# and the relative pressure magnitude.
MU = 1.0


def _psi_taut(l1, l2, mu=MU):
    """Equation (3): incompressible NH plane stress energy."""
    return 0.5 * mu * (l1 * l1 + l2 * l2 + 1.0 / (l1 * l1 * l2 * l2) - 3.0)


def _dpsi_taut(l1, l2, mu=MU):
    """Analytic derivatives of Psi with respect to (l1, l2) in the taut region."""
    # d/dl1 [ (l1 l2)^-2 ] = -2 l1^-3 l2^-2
    d1 = mu * (l1 - l1 ** (-3.0) * l2 ** (-2.0))
    d2 = mu * (l2 - l1 ** (-2.0) * l2 ** (-3.0))
    return d1, d2


def lam2_star(l1):
    """Equation (5): energy-minimizing transverse stretch in the wrinkled region."""
    return 1.0 / np.sqrt(l1)


def relaxed_energy(l1, l2, mu=MU, eps=1e-3):
    """
    Return (Psi, d1, d2). Three regimes with a smoothstep transition
    to keep C1 continuity and avoid Newton jitter.

    l1 and l2 can be scalars or same-shaped numpy arrays. Scalar input
    returns floats; array input returns arrays.

    eps is the half-width of the taut/wrinkled transition band. Increase it
    slightly, for example to 5e-3, if some triangles repeatedly switch regimes
    and the energy no longer decreases monotonically.
    """
    out_scalar = (np.ndim(l1) == 0 and np.ndim(l2) == 0)
    l1 = np.asarray(l1, dtype=float)
    l2 = np.asarray(l2, dtype=float)

    l2s = 1.0 / np.sqrt(l1)

    # ---- taut: fully tensioned; use the original (l1, l2) ----
    psi_taut = _psi_taut(l1, l2, mu)
    dt1, dt2 = _dpsi_taut(l1, l2, mu)

    # ---- wrinkled: wrinkles along direction 2; replace l2 with l2s ----
    psi_wr = _psi_taut(l1, l2s, mu)
    wdt1, wdt2 = _dpsi_taut(l1, l2s, mu)
    dl2s_dl1 = -0.5 * l1 ** (-1.5)
    dw1 = wdt1 + wdt2 * dl2s_dl1
    dw2 = np.zeros_like(psi_wr)

    # ---- transition band: smoothstep blend between taut and wrinkled samples ----
    # Equivalent to the old scalar implementation's two recursive relaxed_energy
    # calls in the transition band, expanded here to avoid recursion.
    l2_tr = l2s + eps + 1e-9
    p_tr = _psi_taut(l1, l2_tr, mu)
    ptr1, ptr2 = _dpsi_taut(l1, l2_tr, mu)
    t = np.clip((l2 - (l2s - eps)) / (2.0 * eps), 0.0, 1.0)
    s = t * t * (3.0 - 2.0 * t)          # smoothstep: s' is 0 at t=0,1 -> C1
    psi_bl = s * p_tr + (1.0 - s) * psi_wr
    d1_bl = s * ptr1 + (1.0 - s) * dw1
    d2_bl = s * ptr2 + (1.0 - s) * dw2

    # ---- select branch; slack overrides last ----
    is_taut = l2 >= l2s + eps
    is_wr = l2 <= l2s - eps
    is_slack = l1 <= 1.0 - eps

    psi = np.where(is_taut, psi_taut, np.where(is_wr, psi_wr, psi_bl))
    d1 = np.where(is_taut, dt1, np.where(is_wr, dw1, d1_bl))
    d2 = np.where(is_taut, dt2, np.where(is_wr, dw2, d2_bl))
    psi = np.where(is_slack, 0.0, psi)
    d1 = np.where(is_slack, 0.0, d1)
    d2 = np.where(is_slack, 0.0, d2)

    if out_scalar:
        return float(psi), float(d1), float(d2)
    return psi, d1, d2


def standard_neo_hookean(l1, l2, mu=MU):
    """
    Baseline used in stage 1: standard NH without tension-field relaxation,
    allowing compressive stored energy. Returns (Psi, d1, d2) for scalars
    or arrays. Use this first to validate FEM/Newton, then switch to
    relaxed_energy.
    """
    out_scalar = (np.ndim(l1) == 0 and np.ndim(l2) == 0)
    l1 = np.asarray(l1, dtype=float)
    l2 = np.asarray(l2, dtype=float)
    psi = _psi_taut(l1, l2, mu)
    d1, d2 = _dpsi_taut(l1, l2, mu)
    if out_scalar:
        return float(psi), float(d1), float(d2)
    return psi, d1, d2
