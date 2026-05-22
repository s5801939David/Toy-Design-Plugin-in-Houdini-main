import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
# This section was developed with the assistance of Claude Code

def boundary_loop(faces, n_verts):
    """Find the ordered boundary loop of a disk mesh."""
    from collections import defaultdict
    edge_count = defaultdict(int)
    edge_dir = {}
    for tri in faces:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (min(a, b), max(a, b))
            edge_count[key] += 1
            edge_dir[(int(a), int(b))] = True
    # Boundary edges are used by exactly one triangle.
    bedges = [e for e, c in edge_count.items() if c == 1]
    if not bedges:
        raise ValueError("No boundary found: this is not disk topology, possibly a closed surface")
    # Use directed edges to chain the boundary into a loop.
    nxt = {}
    bset = set(bedges)
    for (a, b) in edge_dir:
        if (min(a, b), max(a, b)) in bset:
            nxt.setdefault(a, []).append(b)
    start = bedges[0][0]
    loop = [start]
    cur = start
    seen = {start}
    while True:
        cand = [v for v in nxt.get(cur, []) if v not in seen]
        if not cand:
            break
        cur = cand[0]
        loop.append(cur)
        seen.add(cur)
        if len(loop) > n_verts:
            break
    return loop


def _cotan_laplacian(V, F):
    """Discrete cotangent Laplacian. Returns an (n,n) sparse matrix."""
    n = len(V)
    I, J, W = [], [], []
    for tri in F:
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            i, j, k = int(tri[a]), int(tri[b]), int(tri[c])
            u = V[i] - V[k]
            v = V[j] - V[k]
            cot = np.dot(u, v) / (np.linalg.norm(np.cross(u, v)) + 1e-12)
            w = 0.5 * cot
            I += [i, j, i, j]
            J += [j, i, i, j]
            W += [-w, -w, w, w]
    L = sp.coo_matrix((W, (I, J)), shape=(n, n)).tocsr()
    return L


def flatten_tutte(V3d, faces):
    """
    Tutte / harmonic embedding. Boundary vertices are placed on a circle
    according to 3D arc length, while interior points are solved from the
    harmonic Laplace equation. A convex boundary prevents flipped triangles.
    """
    V3d = np.asarray(V3d, dtype=float)
    n = len(V3d)
    loop = boundary_loop(faces, n)
    L = len(loop)

    # Convert cumulative 3D boundary edge lengths to circle angles.
    seg = np.array([np.linalg.norm(V3d[loop[(i + 1) % L]] - V3d[loop[i]])
                    for i in range(L)])
    peri = seg.sum()
    ang = 2.0 * np.pi * np.concatenate([[0.0], np.cumsum(seg)[:-1]]) / peri
    R = peri / (2.0 * np.pi)               # Match 2D perimeter to 3D perimeter.
    bnd_uv = np.column_stack([R * np.cos(ang), R * np.sin(ang)])

    # Harmonic solve: L_ii * u_i = sum_j w_ij u_j, with fixed boundary.
    Lap = _cotan_laplacian(V3d, faces)
    is_b = np.zeros(n, dtype=bool)
    is_b[loop] = True
    free = np.where(~is_b)[0]
    uv = np.zeros((n, 2))
    uv[loop] = bnd_uv
    if len(free):
        A = Lap[free][:, free]
        for d in range(2):
            rhs = -Lap[free][:, loop] @ bnd_uv[:, d]
            uv[free, d] = spsolve(A.tocsc(), rhs)
    return uv


def flatten_lscm(V3d, faces):
    """Optional libigl LSCM conformal flattening; falls back to flatten_tutte."""
    try:
        import igl
    except Exception:
        return flatten_tutte(V3d, faces)
    V3d = np.asarray(V3d, dtype=float)
    F = np.asarray(faces, dtype=np.int32)
    loop = boundary_loop(faces, len(V3d))
    b = np.array([loop[0], loop[len(loop) // 2]], dtype=np.int32)
    bc = np.array([[0.0, 0.0], [1.0, 0.0]])
    ok, uv = igl.lscm(V3d, F, b, bc)
    if not ok or np.isnan(uv).any():
        return flatten_tutte(V3d, faces)
    # Scale by the 3D perimeter.
    L = len(loop)
    L3 = sum(np.linalg.norm(V3d[loop[(i + 1) % L]] - V3d[loop[i]])
             for i in range(L))
    L2 = sum(np.linalg.norm(uv[loop[(i + 1) % L]] - uv[loop[i]])
             for i in range(L))
    if L2 > 1e-9:
        uv = uv * (L3 / L2)
    return uv
