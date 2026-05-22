"""
Input:
  0: mesh from Node 1 with seam attributes

Output:
  panel_id
  Cd
  n_panels
"""

import hou
import numpy as np
import colorsys
from collections import defaultdict, deque

node = hou.pwd()
geo = node.geometry()

# ---------- 1. Rebuild the seam edge set ----------
seam_edges_flat = geo.attribValue("seam_edges")  # works with array attrib
seam_edge_set = set()
for i in range(0, len(seam_edges_flat), 2):
    a = int(seam_edges_flat[i])
    b = int(seam_edges_flat[i + 1])
    seam_edge_set.add((min(a, b), max(a, b)))

# ---------- 2. Face-to-face adjacency, excluding seam edges ----------
edge_to_faces = defaultdict(list)
face_prims = list(geo.prims())
n_faces = len(face_prims)

for fidx, prim in enumerate(face_prims):
    pts = [int(v.point().number()) for v in prim.vertices()]
    if len(pts) != 3:
        continue
    for i in range(3):
        a, b = pts[i], pts[(i + 1) % 3]
        key = (min(a, b), max(a, b))
        if key in seam_edge_set:
            continue
        edge_to_faces[key].append(fidx)

face_adj = defaultdict(list)
for edge, faces in edge_to_faces.items():
    if len(faces) == 2:
        f0, f1 = faces
        face_adj[f0].append(f1)
        face_adj[f1].append(f0)

# ---------- 3. Flood fill ----------
panel_id = [-1] * n_faces
next_id = 0
for start in range(n_faces):
    if panel_id[start] != -1:
        continue
    queue = deque([start])
    panel_id[start] = next_id
    while queue:
        cur = queue.popleft()
        for nb in face_adj[cur]:
            if panel_id[nb] == -1:
                panel_id[nb] = next_id
                queue.append(nb)
    next_id += 1

n_panels = next_id

# ---------- 4. Bake panel_id onto primitives ----------
if not geo.findPrimAttrib("panel_id"):
    geo.addAttrib(hou.attribType.Prim, "panel_id", -1)

for fidx, prim in enumerate(face_prims):
    prim.setAttribValue("panel_id", int(panel_id[fidx]))

# ---------- 5. Color-code panels for viewport debugging ----------
if not geo.findPointAttrib("Cd"):
    geo.addAttrib(hou.attribType.Point, "Cd", (1.0, 1.0, 1.0))

def hsv_to_rgb(h, s, v):
    return colorsys.hsv_to_rgb(h, s, v)

panel_colors = []
for p in range(n_panels):
    h = (p * 0.618033988749) % 1.0
    panel_colors.append(hsv_to_rgb(h, 0.65, 0.95))

point_color = [(1.0, 1.0, 1.0)] * len(geo.points())
for fidx, prim in enumerate(face_prims):
    color = panel_colors[panel_id[fidx]]
    for v in prim.vertices():
        point_color[int(v.point().number())] = color

for i, pt in enumerate(geo.points()):
    c = point_color[i]
    pt.setAttribValue("Cd", (float(c[0]), float(c[1]), float(c[2])))

# ---------- 6. Detail attribute for downstream ----------
if not geo.findGlobalAttrib("n_panels"):
    geo.addAttrib(hou.attribType.Global, "n_panels", 0)
geo.setGlobalAttribValue("n_panels", int(n_panels))