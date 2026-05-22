import numpy as np
from collections import defaultdict


# =====================================================================
# This section was developed with the assistance of Claude Code
# Input cleanup: remove degenerate triangles before split_segments.
# =====================================================================
def clean_input_mesh(verts, faces, seg_id, dist_eps=None, verbose=False):
 
    V = np.asarray(verts, dtype=float)
    F = np.asarray(faces, dtype=int)
    S = np.asarray(seg_id)

    # Automatically estimate weld threshold as 2% of median edge length.
    sample = F[:min(len(F), 500)]
    el = [np.linalg.norm(V[t[a]] - V[t[b]])
          for t in sample for a, b in ((0, 1), (1, 2), (2, 0))]
    if dist_eps is None:
        dist_eps = 0.02 * (np.median(el) if el else 1.0)

    # Spatial-hash weld: quantize coordinates to the dist_eps grid.
    key = np.round(V / dist_eps).astype(np.int64)
    uniq = {}
    remap = np.empty(len(V), dtype=int)
    Vn = []
    for i, k in enumerate(map(tuple, key)):
        if k not in uniq:
            uniq[k] = len(Vn)
            Vn.append(V[i])
        remap[i] = uniq[k]
    Vn = np.array(Vn)

    # Remap triangles and drop those collapsed to fewer than three vertices.
    F2, S2 = [], []
    for tri, s in zip(F, S):
        t = (remap[tri[0]], remap[tri[1]], remap[tri[2]])
        if len(set(t)) == 3:
            F2.append(list(t))
            S2.append(s)
    F2 = np.array(F2, dtype=int)
    S2 = np.array(S2)

    if verbose:
        # Closure check: 0 open edges means the inflatable remains closed.
        ec = defaultdict(int)
        for tri in F2:
            for u, v in ((tri[0], tri[1]), (tri[1], tri[2]),
                         (tri[2], tri[0])):
                ec[(min(int(u), int(v)), max(int(u), int(v)))] += 1
        ob = sum(1 for c in ec.values() if c != 2)
        print(f"[clean] vertices {len(V)}->{len(Vn)}, "
              f"triangles {len(F)}->{len(F2)} "
              f"(removed degenerates {len(F)-len(F2)}), "
              f"open edges={ob} {'(closed OK)' if ob == 0 else '(warning: holes!)'}")

    return Vn, F2, S2


# ----------------------------------------------------------------- Split panels
def split_segments(verts3d, faces, seg_id):
    """
    verts3d : (Nv,3) original/remeshed target vertices
    faces   : (Nf,3) triangles
    seg_id  : (Nf,) per-triangle segmentation IDs from seam drawing

    Return a dict:
      panels[s] = {
        'V3d'   : (ns,3) panel vertices on the target surface
        'faces' : (ms,3) local vertex indices
        'glob'  : (ns,) local vertex -> original mesh vertex ID
      }
    """
    seg_id = np.asarray(seg_id)
    panels = {}
    for s in np.unique(seg_id):
        fmask = seg_id == s
        f = faces[fmask]
        used = np.unique(f)
        remap = {int(g): i for i, g in enumerate(used)}
        lf = np.array([[remap[int(a)] for a in tri] for tri in f])
        panels[int(s)] = {
            "V3d": verts3d[used].copy(),
            "faces": lf,
            "glob": used.astype(int),
        }
    return panels


# ------------------------------------------------- Assemble panels and seam map
def assemble_panels(panels):
    """
    Assemble multiple panels into the global arrays required by the solver.

    Returns
    ----
    X3d_all       : (Nm,3) all material vertex 3D positions before flattening
    faces_all     : (M,3) global material vertex indices
    glob_all      : (Nm,) original mesh vertex for each material vertex
    mat_to_world  : (Nm,) material vertex -> world DOF, merging seam nodes
    panel_slices  : {s:(start,end)} panel ranges inside the X array
    boundary_loops: ordered boundary loops in global material indices
    """
    X3d, faces_all, glob_all = [], [], []
    panel_slices = {}
    off = 0
    for s, P in panels.items():
        n = len(P["V3d"])
        panel_slices[s] = (off, off + n)
        X3d.append(P["V3d"])
        faces_all.append(P["faces"] + off)
        glob_all.append(P["glob"])
        off += n
    X3d = np.vstack(X3d)
    faces_all = np.vstack(faces_all)
    glob_all = np.concatenate(glob_all)

    # Seam correspondence: material vertices from the same original vertex
    # share the same world ID.
    world_of_glob = {}
    mat_to_world = np.empty(len(glob_all), dtype=int)
    nextw = 0
    for i, g in enumerate(glob_all):
        g = int(g)
        if g not in world_of_glob:
            world_of_glob[g] = nextw
            nextw += 1
        mat_to_world[i] = world_of_glob[g]

    # Boundary loop for each panel, used by E_smooth.
    from .flatten import boundary_loop
    boundary_loops = []
    for s, (a, b) in panel_slices.items():
        lf = faces_all[np.any((faces_all >= a) & (faces_all < b), axis=1)]
        lf_local = lf - a
        try:
            loop_local = boundary_loop(lf_local, b - a)
            boundary_loops.append([x + a for x in loop_local])
        except Exception:
            pass
    return X3d, faces_all, glob_all, mat_to_world, panel_slices, \
        boundary_loops


# --------------------------------------------- Equal-length seam edge pairs
def seam_edge_pairs(faces, seg_id, panels, panel_slices):
    """
    Find seam edges whose adjacent triangles belong to different segments.
    Each appears as one material edge in each panel, and the two material
    lengths should match by Equation (11).

    Return [((a0,a1),(b0,b1)), ...] indexing global material vertices.
    """
    seg_id = np.asarray(seg_id)
    # Original edge -> [(segment, triangle index)].
    edge_tris = defaultdict(list)
    for ti, (tri, s) in enumerate(zip(faces, seg_id)):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edge_tris[(min(int(a), int(b)),
                       max(int(a), int(b)))].append((int(s), ti, int(a),
                                                     int(b)))
    # For each panel: original vertex -> local material index.
    glob2local = {}
    for s, P in panels.items():
        st = panel_slices[s][0]
        glob2local[s] = {int(g): st + i for i, g in enumerate(P["glob"])}

    pairs = []
    for (ga, gb), lst in edge_tris.items():
        segs = sorted(set(e[0] for e in lst))
        if len(segs) == 2:                       # Two segments means a seam edge.
            sA, sB = segs
            if ga in glob2local[sA] and gb in glob2local[sA] \
               and ga in glob2local[sB] and gb in glob2local[sB]:
                a0, a1 = glob2local[sA][ga], glob2local[sA][gb]
                b0, b1 = glob2local[sB][ga], glob2local[sB][gb]
                pairs.append(((a0, a1), (b0, b1)))
    return pairs


# ----------------------------------------------- Thin Houdini wrappers
def geo_to_numpy(geo):
    """Convert hou.Geometry to (verts(Nv,3), faces(Nf,3))."""
    verts = np.array([list(p.position()) for p in geo.points()])
    faces = np.array([[v.point().number() for v in prim.vertices()]
                      for prim in geo.prims()], dtype=int)
    return verts, faces


def read_seg_id(geo, attr="seg_id"):
    """Read the primitive int segmentation attribute written by seam drawing."""
    return np.array([prim.attribValue(attr) for prim in geo.prims()],
                    dtype=int)


def write_mesh(geo, verts, faces, point_attrs=None):
    """Write a numpy mesh back to Houdini after clearing the geometry."""
    geo.clear()
    pts = []
    for v in verts:
        p = geo.createPoint()
        p.setPosition(tuple(float(c) for c in v))
        pts.append(p)
    for tri in faces:
        poly = geo.createPolygon()
        for vi in tri:
            poly.addVertex(pts[int(vi)])
    if point_attrs:
        for name, arr in point_attrs.items():
            geo.addAttrib(__import__("hou").attribType.Point, name, 0.0)
            for i, p in enumerate(pts):
                p.setAttribValue(name, float(arr[i]))
