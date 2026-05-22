# =====================================================================
# Houdini Python SOP entry for the inflatable solver.

# This section was developed with the assistance of Claude Code

# Input 0 must be a triangle mesh with primitive int attribute "seg_id".
# The input/seg_id/panel/seam preparation is intentionally outside the
# progress range. Progress starts at panel flattening.
# =====================================================================
import sys
import os
import json
import importlib
import time

import numpy as np
import hou


node = hou.pwd()
geo = node.geometry()


# ---- 1. Locate the local algorithm package ----
lib_dir = os.path.join(hou.getenv("HIP"), "python_lib")
if lib_dir not in sys.path:
    sys.path.insert(0, lib_dir)

import inflatable.mesh_io as mio
import inflatable.flatten as flat
import inflatable.optimize as opt
import inflatable.simulate as sim
import inflatable.energy as eng

# Development hot reload.
for m in (mio, flat, sim, eng, opt):
    importlib.reload(m)


class ProgressRange:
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
            self.parent.check(self._status(status))
            return
        fraction = max(0.0, min(1.0, float(fraction)))
        mapped = self.start + (self.end - self.start) * fraction
        self.parent.update(mapped, self._status(status))

    def check(self, status=None):
        self.parent.check(self._status(status))


class HoudiniProgress:
    def __init__(self, op, start_time):
        self.op = op
        self.start_time = start_time
        self.last_fraction = 0.0

    def _message(self, status):
        elapsed = time.perf_counter() - self.start_time
        if status:
            return "{} | {:.2f}s".format(status, elapsed)
        return "Solving | {:.2f}s".format(elapsed)

    def update(self, fraction=None, status=None):
        if fraction is None:
            fraction = self.last_fraction
        fraction = max(0.0, min(1.0, float(fraction)))
        self.last_fraction = fraction
        message = self._message(status)
        if hasattr(self.op, "updateLongProgress"):
            self.op.updateLongProgress(fraction, message)
        else:
            self.op.updateProgress(fraction)

    def check(self, status=None):
        self.update(None, status)

    def subrange(self, start, end, label):
        return ProgressRange(self, start, end, label)


def eval_parm(name, default=None, required=False):
    """Read a parameter from this Python SOP, parent HDA, or a default."""
    if node.parm(name) is not None:
        return node.evalParm(name)

    parent = node.parent()
    if parent is not None and parent.parm(name) is not None:
        return parent.evalParm(name)

    if not required:
        print("[inflatable] Missing parameter '{}'; using default {}.".format(
            name, default))
        return default

    raise hou.NodeError(
        "Missing parameter '{}'. Add it either on this Python SOP "
        "or on the parent HDA.".format(name)
    )


def set_global_attrib(name, value):
    if geo.findGlobalAttrib(name) is None:
        if isinstance(value, str):
            default = ""
        elif isinstance(value, int):
            default = 0
        else:
            default = 0.0
        geo.addAttrib(hou.attribType.Global, name, default)
    geo.setGlobalAttribValue(name, value)


def ensure_prim_attrib(name, default):
    if geo.findPrimAttrib(name) is None:
        geo.addAttrib(hou.attribType.Prim, name, default)


# ---- 2. Read input mesh and segmentation. Not counted in progress. ----
in_geo = node.inputGeometry(0)
verts, faces = mio.geo_to_numpy(in_geo)
try:
    seg_id = mio.read_seg_id(in_geo, "seg_id")
except Exception:
    raise hou.NodeError(
        "Input mesh is missing primitive attribute 'seg_id'. "
        "Run the seam drawing / segmentation SOP first."
    )


# ---- 3. Cut panels and seam pairs. Not counted in progress. ----
panels = mio.split_segments(verts, faces, seg_id)
X3d, Fall, glob, m2w, slices, bloops = mio.assemble_panels(panels)
pairs = mio.seam_edge_pairs(faces, seg_id, panels, slices)


# Lightweight target normals. Kept outside the progress range.
pnormals = np.zeros((len(verts), 3))
for tri in faces:
    a, b, c = tri
    n = np.cross(verts[b] - verts[a], verts[c] - verts[a])
    pnormals[a] += n
    pnormals[b] += n
    pnormals[c] += n
pnormals /= (np.linalg.norm(pnormals, axis=1, keepdims=True) + 1e-12)


# ---- 4. Read parameters. ----
pressure = eval_parm("pressure", 0.1)
n_iter = int(eval_parm("n_iter", 20))
do_opt = bool(eval_parm("do_optimize", 0))
weights = dict(target=eval_parm("w_target", 1.0),
               seam=1.0,
               length=eval_parm("w_length", 1.0),
               smooth=eval_parm("w_smooth", 0.05),
               laplace=eval_parm("w_laplace", 0.05))


# ---- 5. Solve with Houdini progress and ESC support. ----
solve_start = time.perf_counter()
solve_mode = "optimize" if do_opt else "preview"
solve_iterations = 0

with hou.InterruptableOperation(
        "Inflatable solver",
        long_operation_name="Solving inflatable structure",
        open_interrupt_dialog=True) as op:
    progress = HoudiniProgress(op, solve_start)

    # 0-20%: flatten panels.
    X2d = np.zeros((len(X3d), 2))
    panel_items = list(slices.items())
    panel_count = max(len(panel_items), 1)
    for idx, (s, (a, b)) in enumerate(panel_items):
        progress.update(
            0.20 * idx / panel_count,
            "Flatten panel {} ({}/{})".format(s, idx + 1, len(panel_items)),
        )
        lf = Fall[np.all((Fall >= a) & (Fall < b), axis=1)] - a
        X2d[a:b] = flat.flatten_tutte(X3d[a:b], lf)
    progress.update(0.20, "Flatten complete")

    prob = opt.InflatableProblem(
        X2d, Fall, m2w, verts, pnormals,
        seam_edge_pairs=pairs, boundary_loops=bloops,
        pressure=pressure, weights=weights,
        energy_fn=eng.relaxed_energy)

    # 20-85%: forward simulation or optimization.
    if do_opt:
        Xopt, xopt, res = prob.run(
            max_iter=n_iter,
            verbose=True,
            progress=progress.subrange(0.20, 0.85, "Optimization"),
        )
        solve_iterations = int(
            getattr(res, "nit", getattr(res, "niter", 0)) or 0)
    else:
        Xopt = X2d
        xopt = prob.forward(
            X2d.reshape(-1),
            progress=progress.subrange(0.20, 0.85, "Forward simulation"),
        )

    # 85-100%: write results back to Houdini geometry.
    progress.update(0.85, "Writing mesh")
    world_xyz = xopt
    mat_xyz = world_xyz[m2w]
    mio.write_mesh(geo, mat_xyz, Fall)

    progress.update(0.90, "Writing panel data")
    panels_out = {}
    for s, (a, b) in slices.items():
        panels_out[str(s)] = Xopt[a:b].tolist()
    set_global_attrib("panels_json", json.dumps(panels_out))

    progress.update(0.92, "Writing regime")
    import numpy.linalg as la

    ensure_prim_attrib("regime", 0)
    prims = list(geo.prims())
    face_count = max(len(Fall), 1)
    for pi, tri in enumerate(Fall):
        if pi % 25 == 0:
            progress.update(
                0.92 + 0.07 * pi / face_count,
                "Writing regime {}/{}".format(pi + 1, len(Fall)),
            )
        Xt = Xopt[tri]
        Dm = np.column_stack([Xt[1] - Xt[0], Xt[2] - Xt[0]])
        Ds = np.column_stack([mat_xyz[tri[1]] - mat_xyz[tri[0]],
                              mat_xyz[tri[2]] - mat_xyz[tri[0]]])
        try:
            F = Ds @ la.inv(Dm)
            sv = np.clip(la.svd(F, compute_uv=False), 1e-9, None)
            l1, l2 = float(sv[0]), float(sv[1])
            if l1 < 1.0:
                r = 0
            elif l2 < 1.0 / np.sqrt(l1):
                r = 1
            else:
                r = 2
        except Exception:
            r = 0
        prims[pi].setAttribValue("regime", r)

    elapsed = time.perf_counter() - solve_start
    set_global_attrib("solve_time_sec", float(elapsed))
    set_global_attrib("solve_status", "complete")
    set_global_attrib("solve_mode", solve_mode)
    set_global_attrib("solve_iterations", int(solve_iterations))
    progress.update(1.0, "Complete")
