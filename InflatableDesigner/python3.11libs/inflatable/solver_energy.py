import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize

from . import fem as _fem
from . import energy as _energy
# This section was developed with the assistance of Claude Code

def _progress_update(progress, fraction=None, status=None):
    if progress is None:
        return
    if hasattr(progress, "update"):
        progress.update(fraction, status)
    elif callable(progress):
        progress(fraction, status)


def _progress_check(progress, status=None):
    if progress is None:
        return
    if hasattr(progress, "check"):
        progress.check(status)
    else:
        _progress_update(progress, None, status)


class _ProgressRange:
    def __init__(self, parent, start, end, label):
        self.parent = parent
        self.start = float(start)
        self.end = float(end)
        self.label = label

    def _status(self, status):
        if status:
            return "{}: {}".format(self.label, status)
        return self.label

    def update(self, fraction=None, status=None):
        if fraction is None:
            _progress_check(self.parent, self._status(status))
            return
        fraction = max(0.0, min(1.0, float(fraction)))
        mapped = self.start + (self.end - self.start) * fraction
        _progress_update(self.parent, mapped, self._status(status))

    def check(self, status=None):
        _progress_check(self.parent, self._status(status))


# =====================================================================
# Oriented volume V, gradient dV/dx, and analytic Hessian d2V/dx2
# =====================================================================
def signed_volume_and_grad(x_world, faces, mat_to_world):
    """Vectorized oriented volume V and dV/dx. V=(1/6) sum x_i.(x_j x x_k)."""
    x = np.asarray(x_world, dtype=float)
    faces = np.asarray(faces, dtype=np.intp)
    mat_to_world = np.asarray(mat_to_world, dtype=np.intp)
    Nw = len(x)
    w = mat_to_world[faces]                       # (M,3)
    a = x[w[:, 0]]; b = x[w[:, 1]]; c = x[w[:, 2]]
    bxc = np.cross(b, c)                          # (M,3)
    V = float(np.sum(a * bxc) / 6.0)
    # dV/da = (b×c)/6 ; dV/db = (c×a)/6 ; dV/dc = (a×b)/6
    cxa = np.cross(c, a)
    axb = np.cross(a, b)
    g = np.zeros((Nw, 3))
    for d in range(3):
        g[:, d] = (np.bincount(w[:, 0], bxc[:, d], minlength=Nw)
                   + np.bincount(w[:, 1], cxa[:, d], minlength=Nw)
                   + np.bincount(w[:, 2], axb[:, d], minlength=Nw)) / 6.0
    return V, g


def _skew_batch(v):
    """Batched cross-product matrices: v (M,3) -> S (M,3,3), so S @ u = v x u."""
    M = len(v)
    S = np.zeros((M, 3, 3))
    S[:, 0, 1] = -v[:, 2]; S[:, 0, 2] = v[:, 1]
    S[:, 1, 0] = v[:, 2]; S[:, 1, 2] = -v[:, 0]
    S[:, 2, 0] = -v[:, 1]; S[:, 2, 1] = v[:, 0]
    return S


def volume_hessian(x_world, faces, mat_to_world):
    """
    Analytic sparse Hessian d2V/dx2 of the volume, shape (3Nw,3Nw).
    Element volume V_e = (1/6) a.(b x c) is linear in each vertex, so
    diagonal blocks are zero and off-diagonal blocks are +/-skew/6.
    """
    x = np.asarray(x_world, dtype=float)
    faces = np.asarray(faces, dtype=np.intp)
    mat_to_world = np.asarray(mat_to_world, dtype=np.intp)
    Nw = len(x)
    M = len(faces)
    w = mat_to_world[faces]
    a = x[w[:, 0]]; b = x[w[:, 1]]; c = x[w[:, 2]]
    Sa = _skew_batch(a) / 6.0
    Sb = _skew_batch(b) / 6.0
    Sc = _skew_batch(c) / 6.0
    He = np.zeros((M, 9, 9))
    He[:, 0:3, 3:6] = -Sc; He[:, 0:3, 6:9] = Sb
    He[:, 3:6, 0:3] = Sc;  He[:, 3:6, 6:9] = -Sa
    He[:, 6:9, 0:3] = -Sb; He[:, 6:9, 3:6] = Sa
    gdof = (w[:, :, None] * 3 + np.arange(3)).reshape(M, 9)
    rows = np.broadcast_to(gdof[:, :, None], (M, 9, 9)).ravel()
    cols = np.broadcast_to(gdof[:, None, :], (M, 9, 9)).ravel()
    return sp.coo_matrix((He.ravel(), (rows, cols)),
                         shape=(3 * Nw, 3 * Nw)).tocsr()


# =====================================================================
# Projected Newton solver, the default path.
# =====================================================================
def solve_equilibrium_newton(x0, X_mat, faces, mat_to_world, pressure,
                             pinned=None, energy_fn=_energy.relaxed_energy,
                             max_iter=60, tol=1e-8, verbose=False,
                             progress=None):

    x = np.array(x0, dtype=float).copy()
    Nw = len(x)
    ndof = 3 * Nw
    faces = np.asarray(faces, dtype=np.intp)
    mat_to_world = np.asarray(mat_to_world, dtype=np.intp)
    pin = sorted(int(i) for i in (pinned or []))
    pin_dofs = np.array([3 * i + d for i in pin for d in range(3)],
                        dtype=int)
    is_pin = np.zeros(ndof, dtype=bool)
    is_pin[pin_dofs] = True
    free = np.where(~is_pin)[0]
    x_pin = x.reshape(-1)[pin_dofs].copy() if len(pin_dofs) else None
    Ifree = sp.eye(len(free), format="csr")

    def phi_only(xv):
        E, _, _ = _fem.assemble(xv, X_mat, faces, mat_to_world, energy_fn,
                                want_hessian=False)
        V, _ = signed_volume_and_grad(xv, faces, mat_to_world)
        return E - pressure * V

    tau = 1e-3
    recent = []
    for it in range(max_iter):
        _progress_update(
            progress,
            it / max(max_iter, 1),
            "Newton iteration {}/{}".format(it + 1, max_iter),
        )
        E, g_el, K = _fem.assemble(x, X_mat, faces, mat_to_world, energy_fn,
                                   want_hessian=True)
        V, gV = signed_volume_and_grad(x, faces, mat_to_world)
        phi = E - pressure * V
        grad = g_el - pressure * gV.reshape(-1)
        if len(pin_dofs):
            grad[pin_dofs] = 0.0
        gnorm = np.linalg.norm(grad, np.inf)
        if verbose:
            print(f"    [newton] it={it:2d}  |grad|inf={gnorm:.3e}  "
                  f"phi={phi:.6e}  tau={tau:.1e}")
        if gnorm < tol:
            _progress_update(progress, 1.0, "Newton converged")
            break
        # Real stagnation check: stop when the last six residuals are nearly
        # frozen, which usually means soft modes dominate and no further
        # decrease is available. During inflation residuals can rise before
        # falling, so this only checks freezing, not monotonic increase.
        recent.append(gnorm)
        if len(recent) > 6:
            recent.pop(0)
        if len(recent) == 6 and (max(recent) - min(recent)) < \
                1e-3 * max(recent):
            break

        HV = volume_hessian(x, faces, mat_to_world)
        Hff = (K - pressure * HV)[free][:, free].tocsr()
        gf = grad[free]
        # Floating-point noise tolerance for Phi evaluation. Near convergence,
        # the true decrease can be around 1e-11 and get lost in summation
        # roundoff. Rejecting a good Newton step because Phi appears to rise by
        # roundoff can make tau explode and freeze the solver. This tolerance
        # accepts tiny near-converged steps.
        eps_phi = 1e-10 * (abs(phi) + 1e-14)

        # LM inner loop: adjust tau until the step is accepted.
        accepted = False
        for _ in range(40):
            _progress_check(progress, "Newton line search")
            try:
                dxf = spsolve((Hff + tau * Ifree).tocsc(), -gf)
            except Exception:
                dxf = None
            if dxf is None or not np.all(np.isfinite(dxf)):
                tau = min(tau * 5.0, 1e12)
                continue
            dx = np.zeros(ndof)
            dx[free] = dxf
            phi_new = phi_only(x + dx.reshape(-1, 3))
            if np.isfinite(phi_new) and phi_new <= phi + eps_phi:
                x = x + dx.reshape(-1, 3)
                tau = max(tau * 0.5, 1e-10)   # Success: reduce damping toward Newton.
                accepted = True
                break
            tau = min(tau * 4.0, 1e12)        # Phi increased: add damping and retry.
        if not accepted:
            break

        _progress_update(
            progress,
            (it + 1) / max(max_iter, 1),
            "Newton iteration {}/{} complete".format(it + 1, max_iter),
        )

    if len(pin_dofs):
        xf = x.reshape(-1)
        xf[pin_dofs] = x_pin
        x = xf.reshape(-1, 3)
    return x


def inflate_with_ramp_newton(x0, X_mat, faces, mat_to_world, pressure_target,
                             pinned=None, energy_fn=_energy.relaxed_energy,
                             steps=5, verbose=False, progress=None, **kw):
    """Pressure ramping plus projected Newton, warm-started at each level."""
    x = np.array(x0, dtype=float).copy()
    for s in range(1, steps + 1):
        p = pressure_target * s / steps
        step_start = (s - 1) / max(steps, 1)
        step_end = s / max(steps, 1)
        step_progress = _ProgressRange(
            progress,
            step_start,
            step_end,
            "Pressure ramp {}/{}".format(s, steps),
        )
        _progress_update(
            progress,
            step_start,
            "Pressure ramp {}/{} p={:.4f}".format(s, steps, p),
        )
        x = solve_equilibrium_newton(x, X_mat, faces, mat_to_world, p,
                                     pinned=pinned, energy_fn=energy_fn,
                                     verbose=verbose,
                                     progress=step_progress, **kw)
        if verbose:
            bb = x.max(0) - x.min(0)
            print(f"  [ramp] step {s}/{steps} p={p:.4f} bounds={np.round(bb,3)}")
        _progress_update(
            progress,
            step_end,
            "Pressure ramp {}/{} complete".format(s, steps),
        )
    return x


# =====================================================================
# L-BFGS fallback: first-order, looser convergence, and less deterministic.
# Avoid when clean gradients are required.
# =====================================================================
def solve_equilibrium_energy(x0, X_mat, faces, mat_to_world, pressure,
                             pinned=None, energy_fn=_energy.relaxed_energy,
                             maxiter=400, gtol=1e-5, verbose=False):
    """Minimize Phi = E_elastic - p*V with L-BFGS-B. Prefer the Newton path."""
    x0 = np.asarray(x0, dtype=float)
    pin = sorted(int(i) for i in (pinned or []))
    pin_dofs = np.array([3 * i + d for i in pin for d in range(3)],
                        dtype=int)
    x_pin_val = x0.reshape(-1)[pin_dofs].copy() if len(pin_dofs) else None

    def phi_and_grad(xf):
        xw = xf.reshape(-1, 3)
        E, g_el, _ = _fem.assemble(xw, X_mat, faces, mat_to_world,
                                   energy_fn, want_hessian=False)
        Vv, gV = signed_volume_and_grad(xw, faces, mat_to_world)
        phi = E - pressure * Vv
        grad = g_el - pressure * gV.reshape(-1)
        if len(pin_dofs):
            grad[pin_dofs] = 0.0
        if not np.isfinite(phi):
            phi = 1e18
            grad = np.zeros_like(grad)
        return float(phi), grad

    res = minimize(phi_and_grad, x0.reshape(-1).copy(), jac=True,
                   method="L-BFGS-B",
                   options={"maxiter": maxiter, "gtol": gtol,
                            "ftol": 1e-12, "maxcor": 20, "disp": verbose})
    xf = res.x
    if len(pin_dofs):
        xf[pin_dofs] = x_pin_val
    return xf.reshape(-1, 3)


def inflate_with_ramp_energy(x0, X_mat, faces, mat_to_world,
                             pressure_target, pinned=None,
                             energy_fn=_energy.relaxed_energy,
                             steps=8, verbose=False, **kw):
    """Pressure ramping plus L-BFGS energy minimization fallback."""
    x = np.asarray(x0, dtype=float).copy()
    for s in range(1, steps + 1):
        p = pressure_target * s / steps
        x = solve_equilibrium_energy(x, X_mat, faces, mat_to_world, p,
                                     pinned=pinned, energy_fn=energy_fn,
                                     verbose=verbose, **kw)
        if verbose:
            bb = x.max(0) - x.min(0)
            print(f"  [ramp] step {s}/{steps} p={p:.4f} bounds={np.round(bb,3)}")
    return x
