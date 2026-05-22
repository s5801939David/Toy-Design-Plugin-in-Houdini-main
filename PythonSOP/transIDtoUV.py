"""
Python SOP — Build UV islands from panel_id

Input:
  0: mesh with primitive attribute:
     panel_id : int

Output:
  uv              (vertex, vector3): UV islands split by panel_id
  uv_island_id    (prim, int): copied from panel_id
  uv_cols         (detail, int): UV packing columns
  uv_rows         (detail, int): UV packing rows
"""

import hou
import math
import numpy as np
from collections import defaultdict

node = hou.pwd()
geo = node.geometry()

# -----------------------------
# User settings
# -----------------------------
padding = 0.06          # padding inside every UV cell, 0.03 - 0.08 usually works
keep_aspect = True      # keep 3D panel aspect ratio in UV
flip_v = False          # set True if you want to flip V direction

# -----------------------------
# 1. Check panel_id
# -----------------------------
panel_attrib = geo.findPrimAttrib("panel_id")
if panel_attrib is None:
    raise hou.NodeError("Missing primitive attribute: panel_id")

prims = list(geo.prims())

# -----------------------------
# 2. Create vertex uv attribute
# Important:
# UV should be a vertex attribute, not point attribute.
# This allows shared seam points to have different UVs.
# -----------------------------
uv_attrib = geo.findVertexAttrib("uv")
if uv_attrib is None:
    uv_attrib = geo.addAttrib(hou.attribType.Vertex, "uv", (0.0, 0.0, 0.0))

# Optional primitive island id
if geo.findPrimAttrib("uv_island_id") is None:
    geo.addAttrib(hou.attribType.Prim, "uv_island_id", -1)

# -----------------------------
# 3. Group primitives by panel_id
# -----------------------------
panel_to_prims = defaultdict(list)

for prim in prims:
    pid = int(prim.attribValue("panel_id"))
    panel_to_prims[pid].append(prim)
    prim.setAttribValue("uv_island_id", pid)

panel_ids = sorted(panel_to_prims.keys())
n_panels = len(panel_ids)

if n_panels == 0:
    raise hou.NodeError("No panels found.")

# -----------------------------
# 4. Decide UV grid layout
# -----------------------------
cols = int(math.ceil(math.sqrt(n_panels)))
rows = int(math.ceil(float(n_panels) / float(cols)))

cell_w = 1.0 / float(cols)
cell_h = 1.0 / float(rows)

# -----------------------------
# 5. Build UVs per panel
# -----------------------------
for panel_index, pid in enumerate(panel_ids):
    panel_prims = panel_to_prims[pid]

    # Collect unique points in this panel
    point_nums = set()
    for prim in panel_prims:
        for vtx in prim.vertices():
            point_nums.add(vtx.point().number())

    point_nums = sorted(point_nums)

    if len(point_nums) == 0:
        continue

    # Point positions
    positions = []
    for ptnum in point_nums:
        pt = geo.point(ptnum)
        positions.append(np.array(pt.position(), dtype=np.float64))

    positions = np.array(positions, dtype=np.float64)

    # -----------------------------
    # 5.1 Local PCA projection
    # -----------------------------
    center = positions.mean(axis=0)
    centered = positions - center

    if len(point_nums) >= 3:
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)

        # largest two axes
        axis_u = eigvecs[:, np.argmax(eigvals)]

        # second largest axis
        sorted_indices = np.argsort(eigvals)
        axis_v = eigvecs[:, sorted_indices[-2]]

        # Project 3D points to local 2D
        local_u = centered @ axis_u
        local_v = centered @ axis_v

    elif len(point_nums) == 2:
        # Fallback for line-like panels
        direction = centered[1] - centered[0]
        length = np.linalg.norm(direction)

        if length < 1e-8:
            local_u = np.zeros(len(point_nums))
            local_v = np.zeros(len(point_nums))
        else:
            axis_u = direction / length
            local_u = centered @ axis_u
            local_v = np.zeros(len(point_nums))

    else:
        # Single-point fallback
        local_u = np.zeros(len(point_nums))
        local_v = np.zeros(len(point_nums))

    local_2d = np.stack([local_u, local_v], axis=1)

    # -----------------------------
    # 5.2 Normalize panel UV to 0-1
    # -----------------------------
    min_uv = local_2d.min(axis=0)
    max_uv = local_2d.max(axis=0)
    size_uv = max_uv - min_uv

    size_uv[size_uv < 1e-8] = 1.0

    if keep_aspect:
        max_size = max(size_uv[0], size_uv[1])
        uv01 = (local_2d - min_uv) / max_size

        # Center inside unit square
        used_size = size_uv / max_size
        offset = (1.0 - used_size) * 0.5
        uv01 += offset
    else:
        uv01 = (local_2d - min_uv) / size_uv

    if flip_v:
        uv01[:, 1] = 1.0 - uv01[:, 1]

    # Map point number to local UV
    point_to_uv = {}
    for i, ptnum in enumerate(point_nums):
        point_to_uv[ptnum] = uv01[i]

    # -----------------------------
    # 5.3 Pack this panel into its grid cell
    # -----------------------------
    cell_x = panel_index % cols
    cell_y = panel_index // cols

    base_u = cell_x * cell_w
    base_v = cell_y * cell_h

    usable_w = cell_w * (1.0 - padding * 2.0)
    usable_h = cell_h * (1.0 - padding * 2.0)

    offset_u = base_u + cell_w * padding
    offset_v = base_v + cell_h * padding

    # -----------------------------
    # 5.4 Assign vertex UVs
    # -----------------------------
    for prim in panel_prims:
        for vtx in prim.vertices():
            ptnum = vtx.point().number()
            uv = point_to_uv[ptnum]

            final_u = offset_u + uv[0] * usable_w
            final_v = offset_v + uv[1] * usable_h

            vtx.setAttribValue(uv_attrib, (float(final_u), float(final_v), 0.0))

# -----------------------------
# 6. Detail attributes for debug
# -----------------------------
if geo.findGlobalAttrib("uv_cols") is None:
    geo.addAttrib(hou.attribType.Global, "uv_cols", 0)

if geo.findGlobalAttrib("uv_rows") is None:
    geo.addAttrib(hou.attribType.Global, "uv_rows", 0)

geo.setGlobalAttribValue("uv_cols", int(cols))
geo.setGlobalAttribValue("uv_rows", int(rows))