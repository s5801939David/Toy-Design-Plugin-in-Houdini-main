import numpy as np

# This section was developed with the assistance of Claude Code
# ---------------------------------------------------------------- E_target
def e_target(x_world, tgt_verts, tgt_normals, h):
    """
    Implicit MLS distance field, Equation (9).
    phi(p) = sum_k w_k (p-c_k).n_k / sum_k w_k,
    w_k = exp(-(|p-c_k|/h)^2), and E = sum_i phi(x_i)^2.
    Return (E, dE/dx), where dE/dx has shape (Nw,3).
    """
    x = x_world
    Nw = len(x)
    g = np.zeros((Nw, 3))
    E = 0.0
    h2 = h * h
    for i in range(Nw):
        diff = x[i] - tgt_verts            # (K,3)
        d2 = np.einsum("kj,kj->k", diff, diff)
        w = np.exp(-d2 / h2)               # (K,)
        sw = w.sum() + 1e-12
        sd = np.einsum("kj,kj->k", -diff, tgt_normals)  # (p-c).(-n)? See below.
        # phi = sum_k w_k (p - c_k).n_k / sum_k w_k
        proj = np.einsum("kj,kj->k", diff, tgt_normals)  # (K,)
        phi = (w @ proj) / sw
        E += phi * phi
        # Gradient with respect to x_i: dproj/dx = n_k; dw/dx = w*(-2 diff/h2).
        dw = (w[:, None] * (-2.0 * diff / h2))           # (K,3)
        num = w @ proj
        dnum = (dw * proj[:, None]).sum(axis=0) + (w[:, None]
                                                   * tgt_normals).sum(axis=0)
        dsw = dw.sum(axis=0)
        dphi = (dnum * sw - num * dsw) / (sw * sw)
        g[i] = 2.0 * phi * dphi
    return E, g


# ---------------------------------------------------------------- E_seam
def e_seam(x_world, seam_world_ids, seam_targets, weights=None):
    """
    Seam vertices attracted to target positions, Equation (10).
    seam_world_ids: length-S world vertex IDs.
    seam_targets: (S,3) target positions.
    Return (E, dE/dx).
    """
    Nw = len(x_world)
    g = np.zeros((Nw, 3))
    ids = np.asarray(seam_world_ids, dtype=int)
    tg = np.asarray(seam_targets, dtype=float)
    w = np.ones(len(ids)) if weights is None else np.asarray(weights)
    diff = x_world[ids] - tg                  # (S,3)
    E = float((w[:, None] * diff * diff).sum())
    np.add.at(g, ids, 2.0 * w[:, None] * diff)
    return E, g


# ---------------------------------------------------------------- E_length
def e_length(X_mat, seam_edge_pairs):
    """
    Equal-length corresponding seam edges, Equation (11), measured in
    material space.
    seam_edge_pairs: [((a0,a1),(b0,b1)), ...], each item pairing one edge
        on panel A with its corresponding edge on panel B.
    Return (E, dE/dX), with the same shape as X_mat.
    """
    g = np.zeros_like(X_mat, dtype=float)
    E = 0.0
    for (a0, a1), (b0, b1) in seam_edge_pairs:
        ea = X_mat[a1] - X_mat[a0]
        eb = X_mat[b1] - X_mat[b0]
        La = np.linalg.norm(ea) + 1e-12
        Lb = np.linalg.norm(eb) + 1e-12
        diff = La - Lb
        E += diff * diff
        ga = ea / La
        gb = eb / Lb
        g[a1] += 2.0 * diff * ga
        g[a0] -= 2.0 * diff * ga
        g[b1] -= 2.0 * diff * gb
        g[b0] += 2.0 * diff * gb
    return E, g


# ---------------------------------------------------------------- E_smooth
def e_smooth(X_mat, boundary_loops):
    """
    Squared discrete second differences on boundaries, Equation (12), to
    encourage smooth and cuttable boundaries.
    boundary_loops: ordered boundary vertex index loops for each panel.
    Return (E, dE/dX).
    """
    g = np.zeros_like(X_mat, dtype=float)
    E = 0.0
    for loop in boundary_loops:
        L = len(loop)
        for k in range(L):
            il, ic, ir = loop[(k - 1) % L], loop[k], loop[(k + 1) % L]
            lap = X_mat[il] - 2.0 * X_mat[ic] + X_mat[ir]
            E += float(lap @ lap)
            g[il] += 2.0 * lap
            g[ic] += -4.0 * lap
            g[ir] += 2.0 * lap
    return E, g


# ---------------------------------------------------------------- E_laplace
def e_laplace(X_mat, faces):
    """
    Tutte Laplacian regularizer, Equation (13): interior points stay near
    the neighbor average to prevent mesh drift. Return (E, dE/dX).
    """
    from collections import defaultdict
    nbr = defaultdict(set)
    for tri in faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        nbr[a] |= {b, c}
        nbr[b] |= {a, c}
        nbr[c] |= {a, b}
    g = np.zeros_like(X_mat, dtype=float)
    E = 0.0
    for i, ns in nbr.items():
        ns = list(ns)
        lap = X_mat[i] - X_mat[ns].mean(axis=0)
        E += float(lap @ lap)
        g[i] += 2.0 * lap
        for j in ns:
            g[j] += -2.0 * lap / len(ns)
    return E, g
