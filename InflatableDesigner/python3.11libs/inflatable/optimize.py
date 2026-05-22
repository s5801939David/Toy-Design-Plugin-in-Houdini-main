import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize, NonlinearConstraint

from . import fem as _fem
from . import energy as _energy
from . import simulate as _sim
from . import objectives as _obj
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


class _CheckOnlyProgress:
    def __init__(self, parent, label):
        self.parent = parent
        self.label = label

    def _status(self, status):
        if status:
            return "{}: {}".format(self.label, status)
        return self.label

    def update(self, fraction=None, status=None):
        _progress_check(self.parent, self._status(status))

    def check(self, status=None):
        _progress_check(self.parent, self._status(status))


class InflatableProblem:
    """Package all data for one design task."""

    def __init__(self, X_mat, faces, mat_to_world,
                 tgt_verts, tgt_normals,
                 seam_world_ids=None, seam_targets=None,
                 seam_edge_pairs=None, boundary_loops=None,
                 pressure=0.1, pinned=None,
                 weights=None, mls_h=None,
                 energy_fn=_energy.relaxed_energy):
        self.X0 = np.asarray(X_mat, dtype=float).copy()
        self.faces = np.asarray(faces, dtype=int)
        self.m2w = np.asarray(mat_to_world, dtype=int)
        self.tgt_v = np.asarray(tgt_verts, dtype=float)
        self.tgt_n = np.asarray(tgt_normals, dtype=float)
        self.seam_ids = ([] if seam_world_ids is None
                         else np.asarray(seam_world_ids, dtype=int))
        self.seam_tg = (None if seam_targets is None
                        else np.asarray(seam_targets, dtype=float))
        self.seam_pairs = seam_edge_pairs or []
        self.bloops = boundary_loops or []
        self.pressure = pressure
        self.pinned = pinned or []
        self.energy_fn = energy_fn
        # Target mesh average scale -> MLS kernel radius; the paper uses 2x average edge length.
        if mls_h is None:
            el = []
            for tri in self.faces[:200]:
                v = self.tgt_v
                # A rough material-space scale is enough here.
            mls_h = 2.0 * np.mean(np.linalg.norm(
                self.tgt_v - self.tgt_v.mean(0), axis=1)) / max(
                1, len(self.tgt_v) ** 0.5)
        self.h = mls_h
        w = dict(target=1.0, seam=1.0, length=1.0,
                 smooth=0.05, laplace=0.05)
        if weights:
            w.update(weights)
        self.w = w
        self.Nw = int(self.m2w.max()) + 1
        self._x_cache = None

        # ---- Precompute static structures reused while the mesh is unchanged. ----
        M = len(self.faces)
        w = self.m2w[self.faces]                       # (M,3) world indices
        # Nine global world DOFs per triangle: node0 xyz, node1 xyz, node2 xyz.
        self._gdof = (w[:, :, None] * 3 + np.arange(3)).reshape(M, 9)
        self._pin_dofs = np.array([3 * i + d for i in self.pinned
                                   for d in range(3)], dtype=int)

    # ----- Forward solve: material panel X -> inflated shape x -----
    def forward(self, X_flat, warm=True, progress=None):
        X = X_flat.reshape(-1, 2)
        if warm and self._x_cache is not None:
            x0 = self._x_cache
        else:
            x0 = np.zeros((self.Nw, 3))
            x0[self.m2w] = np.column_stack(
                [X[:, 0], X[:, 1], np.zeros(len(X))])
        # Projected Newton solver: deterministic and can be tightened to high precision.
        # The adjoint gradient relies on the forward solve being a differentiable
        # function of X. fem is already vectorized.
        from . import solver_energy as _se
        x = _se.inflate_with_ramp_newton(
            x0, X, self.faces, self.m2w, self.pressure,
            pinned=self.pinned, energy_fn=self.energy_fn,
            steps=5, progress=progress)
        self._x_cache = x
        return x

    # ----- Scalar objective -----
    def objective(self, X_flat):
        progress = getattr(self, "_active_progress", None)
        _progress_check(progress, "Evaluating objective")
        X = X_flat.reshape(-1, 2)
        x = self.forward(
            X_flat,
            progress=_CheckOnlyProgress(progress, "Objective forward"),
        )
        E = 0.0
        Et, _ = _obj.e_target(x, self.tgt_v, self.tgt_n, self.h)
        E += self.w["target"] * Et
        if len(self.seam_ids):
            Es, _ = _obj.e_seam(x, self.seam_ids, self.seam_tg)
            E += self.w["seam"] * Es
        if self.seam_pairs:
            El, _ = _obj.e_length(X, self.seam_pairs)
            E += self.w["length"] * El
        if self.bloops:
            Esm, _ = _obj.e_smooth(X, self.bloops)
            E += self.w["smooth"] * Esm
        Elap, _ = _obj.e_laplace(X, self.faces)
        E += self.w["laplace"] * Elap
        return float(E)

    # ----- Adjoint gradient dE/dX -----
    def gradient(self, X_flat):
        progress = getattr(self, "_active_progress", None)
        _progress_check(progress, "Evaluating gradient")
        X = X_flat.reshape(-1, 2)
        x = self.forward(
            X_flat,
            progress=_CheckOnlyProgress(progress, "Gradient forward"),
        )
        Nw = self.Nw

        # dE/dx terms that depend on x: target and seam.
        dEdx = np.zeros((Nw, 3))
        Et, gt = _obj.e_target(x, self.tgt_v, self.tgt_n, self.h)
        dEdx += self.w["target"] * gt
        if len(self.seam_ids):
            _, gs = _obj.e_seam(x, self.seam_ids, self.seam_tg)
            dEdx += self.w["seam"] * gs

        # dE/dX terms that depend on X: length, smoothness, and Laplace.
        dEdX = np.zeros_like(X)
        if self.seam_pairs:
            _, gl = _obj.e_length(X, self.seam_pairs)
            dEdX += self.w["length"] * gl
        if self.bloops:
            _, gsm = _obj.e_smooth(X, self.bloops)
            dEdX += self.w["smooth"] * gsm
        _, glap = _obj.e_laplace(X, self.faces)
        dEdX += self.w["laplace"] * glap

        # Tangent stiffness K at equilibrium x; pinned DOFs become identity rows.
        _, _, H = _fem.assemble(x, X, self.faces, self.m2w,
                                self.energy_fn, want_hessian=True)
        K = (H + 1e-8 * sp.eye(3 * Nw, format="csr")).tolil()
        pin_dofs = [3 * i + d for i in self.pinned for d in range(3)]
        for d in pin_dofs:
            K.rows[d] = [d]
            K.data[d] = [1.0]
        K = K.tocsr()
        b = dEdx.reshape(-1).copy()
        for d in pin_dofs:
            b[d] = 0.0
        lam = spsolve(K, b)                      # K is symmetric -> adjoint solve.

        # d r / d X adjoint term by batched central differences, O(M).
        # r = g_elastic - f_p and f_p does not depend on X, so d r / d X is
        # d g_elastic / d X. Each triangle force depends only on its own three
        # material vertices, i.e. six local DOFs. Compute (M,9,6) local blocks,
        # contract with lam, then scatter back to global material DOFs. This
        # replaces the old O(Nm*M) loop over 2*Nm full-mesh assemblies.
        adj_term = self._adjoint_drdX(x, X, lam)

        grad = dEdX.reshape(-1) - adj_term
        return grad

    # ----- Batched adjoint term lam * (d r / d X), O(M) -----
    def _adjoint_drdX(self, x, X, lam, eps=1e-6):
        """
        Return the (2*Nm,) adj_term = lam * (d r / d X).

        Mathematically equivalent to the old O(Nm*M) central-difference loop,
        but rearranged from per-material-DOF full assemblies into per-triangle
        batched local blocks: 12 batched element-force evaluations, one einsum
        contraction, and one scatter.
        """
        x = np.asarray(x, dtype=float)
        X = np.asarray(X, dtype=float)
        faces = self.faces
        M = len(faces)
        Nm = len(X)
        w = self.m2w[faces]                       # (M,3)
        x_tris = x[w]                             # (M,3,3) fixed equilibrium shape
        X_tris = X[faces]                         # (M,3,2)

        # Pinned world DOFs have r==0, so d r / d X is zero in those rows.
        # Equivalently, zero lam in those rows.
        lam_m = np.array(lam, dtype=float)
        if len(self._pin_dofs):
            lam_m[self._pin_dofs] = 0.0
        lam_e = lam_m[self._gdof]                 # (M,9) lam on each triangle's world DOFs

        # d(element g contribution)/d(6 local material DOFs), batched central difference.
        dgc = np.empty((M, 9, 6))
        for q in range(6):
            a, c = q // 2, q % 2
            Xp = X_tris.copy(); Xp[:, a, c] += eps
            Xm = X_tris.copy(); Xm[:, a, c] -= eps
            _, fp = _fem._batch_element_energy_force(x_tris, Xp, self.energy_fn)
            _, fm = _fem._batch_element_energy_force(x_tris, Xm, self.energy_fn)
            # g contribution = -force; dg/dXq = -(fp-fm)/(2eps).
            dgc[:, :, q] = -(fp - fm).reshape(M, 9) / (2.0 * eps)

        # Per-triangle contributions to six local material DOFs, scattered globally.
        contrib = np.einsum("ej,ejq->eq", lam_e, dgc)        # (M,6)
        adj = np.zeros((Nm, 2))
        np.add.at(adj, faces.ravel(), contrib.reshape(-1, 2))
        return adj.reshape(-1)

    # ----- Optional hard equal-length seam constraint c(X)=0 -----
    def length_constraint(self, X_flat):
        X = X_flat.reshape(-1, 2)
        out = []
        for (a0, a1), (b0, b1) in self.seam_pairs:
            La = np.linalg.norm(X[a1] - X[a0])
            Lb = np.linalg.norm(X[b1] - X[b0])
            out.append(La - Lb)
        return np.array(out) if out else np.zeros(0)

    # ----- Run optimization -----
    def run(self, max_iter=40, hard_length=False, verbose=True,
            progress=None):
        cons = ()
        if hard_length and self.seam_pairs:
            cons = (NonlinearConstraint(self.length_constraint, 0, 0),)
        state = {"iteration": 0}

        def callback(*args, **kwargs):
            result = kwargs.get("intermediate_result")
            if result is None and len(args) >= 2:
                result = args[1]
            state["iteration"] += 1
            nit = getattr(result, "nit", None)
            if nit is None:
                nit = state["iteration"]
            frac = min(float(nit) / max(max_iter, 1), 1.0)
            _progress_update(
                progress,
                frac,
                "SQP iteration {}/{}".format(nit, max_iter),
            )
            return False

        old_progress = getattr(self, "_active_progress", None)
        self._active_progress = progress
        try:
            _progress_update(progress, 0.0, "Starting optimization")
            res = minimize(
                self.objective, self.X0.reshape(-1),
                jac=self.gradient, method="trust-constr",
                constraints=cons,
                callback=callback,
                options={"maxiter": max_iter,
                         "verbose": 2 if verbose else 0,
                         "initial_tr_radius": 0.1})
            _progress_update(progress, 1.0, "Optimization complete")
        finally:
            self._active_progress = old_progress
        Xopt = res.x.reshape(-1, 2)
        xopt = self.forward(
            res.x,
            progress=_CheckOnlyProgress(progress, "Final forward"),
        )
        return Xopt, xopt, res
