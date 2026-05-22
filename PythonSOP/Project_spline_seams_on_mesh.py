"""
Inputs:
  0: target mesh
  1: spline curves
"""

import hou
import numpy as np
from collections import defaultdict
import heapq

node = hou.pwd()
geo = node.geometry()
splines_geo = node.inputs()[1].geometry() if len(node.inputs()) > 1 else None

# ---------- 1. Read mesh ----------
n_pts = len(geo.points())
V = np.array([list(p.position()) for p in geo.points()], dtype=np.float64)

F = []
for prim in geo.prims():
    pt_idx = [v.point().number() for v in prim.vertices()]
    if len(pt_idx) == 3:
        F.append(pt_idx)
F = np.array(F, dtype=np.int64)

# ---------- 2. Edge adjacency ----------
adj = defaultdict(list)
edge_set = set()
for tri in F:
    for i in range(3):
        a, b = int(tri[i]), int(tri[(i + 1) % 3])
        key = (min(a, b), max(a, b))
        if key not in edge_set:
            edge_set.add(key)
            length = float(np.linalg.norm(V[a] - V[b]))
            adj[a].append((b, length))
            adj[b].append((a, length))

# ---------- 3. Dijkstra ----------
def dijkstra_path(src, tgt, adj_dict, n_vertices):
    src = int(src); tgt = int(tgt)
    if src == tgt:
        return [src]
    dist = [float('inf')] * n_vertices
    prev = [-1] * n_vertices
    dist[src] = 0.0
    pq = [(0.0, src)]
    visited = [False] * n_vertices
    while pq:
        d, u = heapq.heappop(pq)
        if visited[u]:
            continue
        visited[u] = True
        if u == tgt:
            break
        for v, w in adj_dict[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    if dist[tgt] == float('inf'):
        return None
    path = []
    cur = tgt
    while cur != -1:
        path.append(cur)
        cur = prev[cur]
    return path[::-1]

# ---------- 4. Project splines ----------
all_seams = []
if splines_geo is not None:
    for spline_prim in splines_geo.prims():
        spline_pts = [list(v.point().position()) for v in spline_prim.vertices()]
        spline_pts = np.array(spline_pts, dtype=np.float64)
        if len(spline_pts) < 2:
            continue

        snapped = []
        for sp in spline_pts:
            dists = np.linalg.norm(V - sp, axis=1)
            snapped.append(int(np.argmin(dists)))
        snapped = [v for i, v in enumerate(snapped) 
                   if i == 0 or v != snapped[i - 1]]
        if len(snapped) < 2:
            continue

        is_closed = True

        seam_verts = [snapped[0]]
        for i in range(len(snapped) - 1):
            path = dijkstra_path(snapped[i], snapped[i + 1], adj, n_pts)
            if path is None:
                raise RuntimeError(f"Spline samples {snapped[i]} and "
                                   f"{snapped[i + 1]} are disconnected!")
            seam_verts.extend(path[1:])

        if is_closed:
            path = dijkstra_path(snapped[-1], snapped[0], adj, n_pts)
            if path is not None:
                seam_verts.extend(path[1:])

        seam_verts = [int(v) for i, v in enumerate(seam_verts) 
                      if i == 0 or v != seam_verts[i - 1]]
        all_seams.append(seam_verts)

# ---------- 5. Bake point attributes ----------
if not geo.findPointAttrib("is_seam_pt"):
    geo.addAttrib(hou.attribType.Point, "is_seam_pt", 0)
if not geo.findPointAttrib("seam_id"):
    geo.addAttrib(hou.attribType.Point, "seam_id", -1)
if not geo.findPointAttrib("seam_param"):
    geo.addAttrib(hou.attribType.Point, "seam_param", 0.0)

for pt in geo.points():
    pt.setAttribValue("is_seam_pt", 0)
    pt.setAttribValue("seam_id", -1)
    pt.setAttribValue("seam_param", 0.0)

for sid, seam in enumerate(all_seams):
    n = len(seam)
    for i, v in enumerate(seam):
        pt = geo.point(int(v))
        pt.setAttribValue("is_seam_pt", 1)
        pt.setAttribValue("seam_id", int(sid))
        pt.setAttribValue("seam_param", float(i) / max(n - 1, 1))

# ---------- 6. Store seam edges as detail int-array ----------
seam_edges_flat = []
for seam in all_seams:
    for i in range(len(seam) - 1):
        a = int(seam[i])
        b = int(seam[i + 1])
        seam_edges_flat.extend([min(a, b), max(a, b)])

existing = geo.findGlobalAttrib("seam_edges")
if existing is not None:
    existing.destroy()
geo.addArrayAttrib(hou.attribType.Global, "seam_edges", hou.attribData.Int)
geo.setGlobalAttribValue("seam_edges", seam_edges_flat)

# ---------- 7. Edge group "seam" ----------
if geo.findEdgeGroup("seam"):
    geo.findEdgeGroup("seam").destroy()
seam_grp = geo.createEdgeGroup("seam")
for i in range(0, len(seam_edges_flat), 2):
    a = int(seam_edges_flat[i])
    b = int(seam_edges_flat[i + 1])
    edge = geo.findEdge(geo.point(a), geo.point(b))
    if edge:
        seam_grp.add(edge)