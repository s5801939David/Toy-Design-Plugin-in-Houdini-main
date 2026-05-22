
import hou


class State(object):
    def __init__(self, state_name, scene_viewer):
        self.state_name = state_name
        self.scene_viewer = scene_viewer

        self.drag_point_num = None
        self.drag_curve_id = None
        self.drag_is_first_point = False
        self.drag_mode = None

    # -------------------------------------------------------------------------
    # Curve state
    # -------------------------------------------------------------------------

    def getActiveCurveId(self, node):
        parm = node.parm("active_curve")
        if parm is None:
            return 0

        return parm.evalAsInt()

    def setActiveCurveId(self, node, curve_id):
        parm = node.parm("active_curve")
        if parm is not None:
            parm.set(curve_id)
    def commitAndResetDrag(self, node):
        if self.drag_mode == "new" and self.drag_point_num is not None:
            self.setPointCommitted(node, self.drag_point_num, True)

        self.drag_point_num = None
        self.drag_curve_id = None
        self.drag_is_first_point = False
        self.drag_mode = None    
    def createNewCurve(self, node):
        num_curves_parm = node.parm("num_curves")
        if num_curves_parm is None:
            hou.ui.displayMessage(
                'Parameter "num_curves" was not found.'
            )
            return 0

        current_num = num_curves_parm.evalAsInt()
        new_curve_id = current_num + 1

        num_curves_parm.set(new_curve_id)
        self.setActiveCurveId(node, new_curve_id)

        closed_parm = node.parm(f"curve_closed{new_curve_id}")
        if closed_parm is not None:
            closed_parm.set(0)

        return new_curve_id

    def finishCurrentCurve(self, node):
        self.setActiveCurveId(node, 0)

        self.drag_point_num = None
        self.drag_curve_id = None
        self.drag_is_first_point = False
        self.drag_mode = None

    def closeCurrentCurve(self, node):
        active_curve_id = self.getActiveCurveId(node)

        if active_curve_id == 0:
            hou.ui.displayMessage(
                "There is no active curve to close."
            )
            return

        closed_parm = node.parm(f"curve_closed{active_curve_id}")

        if closed_parm is None:
            hou.ui.displayMessage(
                f'Parameter "curve_closed{active_curve_id}" was not found.\n'
                f"Please check your curve closed multiparm parameter names."
            )
            return

        closed_parm.set(1)
        self.finishCurrentCurve(node)

    # -------------------------------------------------------------------------
    # Point parameter
    # -------------------------------------------------------------------------

    def getPointPosition(self, node, point_num):
        # Option A: vector tuple named pt#
        pt_tuple = node.parmTuple(f"pt{point_num}")
        if pt_tuple is not None:
            values = pt_tuple.eval()
            return hou.Vector3(values[0], values[1], values[2])

        # Option B: float parms named pt#x / pt#y / pt#z
        px = node.parm(f"pt{point_num}x")
        py = node.parm(f"pt{point_num}y")
        pz = node.parm(f"pt{point_num}z")

        if px is not None and py is not None and pz is not None:
            return hou.Vector3(px.eval(), py.eval(), pz.eval())

        # Option C: float parms named pt#1 / pt#2 / pt#3
        px = node.parm(f"pt{point_num}1")
        py = node.parm(f"pt{point_num}2")
        pz = node.parm(f"pt{point_num}3")

        if px is not None and py is not None and pz is not None:
            return hou.Vector3(px.eval(), py.eval(), pz.eval())

        return None

    def setPointPosition(self, node, point_num, pos):
        # Option A: vector tuple named pt#
        pt_tuple = node.parmTuple(f"pt{point_num}")
        if pt_tuple is not None:
            pt_tuple.set((
                pos[0],
                pos[1],
                pos[2],
            ))
            return True

        # Option B: float parms named pt#x / pt#y / pt#z
        px = node.parm(f"pt{point_num}x")
        py = node.parm(f"pt{point_num}y")
        pz = node.parm(f"pt{point_num}z")

        if px is not None and py is not None and pz is not None:
            px.set(pos[0])
            py.set(pos[1])
            pz.set(pos[2])
            return True

        # Option C: float parms named pt#1 / pt#2 / pt#3
        px = node.parm(f"pt{point_num}1")
        py = node.parm(f"pt{point_num}2")
        pz = node.parm(f"pt{point_num}3")

        if px is not None and py is not None and pz is not None:
            px.set(pos[0])
            py.set(pos[1])
            pz.set(pos[2])
            return True

        hou.ui.displayMessage(
            f"Could not find the coordinate parameters for point {point_num}.\n"
            f"Expected pt{point_num}, "
            f"or pt{point_num}x / pt{point_num}y / pt{point_num}z, "
            f"or pt{point_num}1 / pt{point_num}2 / pt{point_num}3."
        )
        return False

    def getPointCurveId(self, node, point_num):
        parm = node.parm(f"curve_id{point_num}")
        if parm is None:
            return 0

        return parm.evalAsInt()

    def setPointCurveId(self, node, point_num, curve_id):
        parm = node.parm(f"curve_id{point_num}")
        if parm is not None:
            parm.set(curve_id)

    def setPointCommitted(self, node, point_num, committed):
        parm = node.parm(f"committed{point_num}")
        if parm is not None:
            parm.set(1 if committed else 0)

    def getPointCommitted(self, node, point_num):
        parm = node.parm(f"committed{point_num}")
        if parm is None:
            return True

        return parm.evalAsInt() != 0

    def countPointsInCurve(self, node, curve_id):
        parm_num = node.parm("num_clicks")
        if parm_num is None:
            return 0

        total_points = parm_num.evalAsInt()
        count = 0

        for i in range(1, total_points + 1):
            if self.getPointCurveId(node, i) != curve_id:
                continue

            if not self.getPointCommitted(node, i):
                continue

            count += 1

        return count

    def addPointToCurve(self, node, curve_id, pos, committed=False):
        parm_num = node.parm("num_clicks")
        if parm_num is None:
            hou.ui.displayMessage(
                'Parameter "num_clicks" was not found.'
            )
            return None

        current_num = parm_num.evalAsInt()
        new_point_num = current_num + 1

        parm_num.set(new_point_num)

        if not self.setPointPosition(node, new_point_num, pos):
            return None

        self.setPointCurveId(node, new_point_num, curve_id)
        self.setPointCommitted(node, new_point_num, committed)

        return new_point_num

    def getCurvePointPositions(self, node, curve_id):
        parm_num = node.parm("num_clicks")
        if parm_num is None:
            return []

        total_points = parm_num.evalAsInt()
        positions = []

        for i in range(1, total_points + 1):
            if self.getPointCurveId(node, i) != curve_id:
                continue

            if not self.getPointCommitted(node, i):
                continue

            pos = self.getPointPosition(node, i)
            if pos is not None:
                positions.append(pos)

        return positions

    # -------------------------------------------------------------------------
    # Snap helpers
    # -------------------------------------------------------------------------

    def closestPointOnSegment(self, p, a, b):
        ab = b - a
        ap = p - a

        length_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]

        if length_sq < 0.000001:
            return a

        dot_value = ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]
        t = dot_value / length_sq
        t = max(0.0, min(1.0, t))

        return a + ab * t

    def isCurveClosed(self, node, curve_id):
        parm = node.parm(f"curve_closed{curve_id}")
        if parm is None:
            return False

        return parm.evalAsInt() != 0

    def findSnapPositionOnExistingCurves(self, node, hit_pos, skip_curve_id=None):
        num_curves_parm = node.parm("num_curves")
        if num_curves_parm is None:
            return None

        snap_radius_parm = node.parm("snap_radius")
        if snap_radius_parm is not None:
            snap_radius = snap_radius_parm.eval()
        else:
            snap_radius = 0.05

        num_curves = num_curves_parm.evalAsInt()

        best_pos = None
        best_dist = snap_radius

        for curve_id in range(1, num_curves + 1):
            if skip_curve_id is not None and curve_id == skip_curve_id:
                continue

            positions = self.getCurvePointPositions(node, curve_id)

            if len(positions) < 2:
                continue

            for i in range(len(positions) - 1):
                a = positions[i]
                b = positions[i + 1]

                closest = self.closestPointOnSegment(hit_pos, a, b)
                dist = (hit_pos - closest).length()

                if dist <= best_dist:
                    best_dist = dist
                    best_pos = closest

            if self.isCurveClosed(node, curve_id) and len(positions) > 2:
                a = positions[-1]
                b = positions[0]

                closest = self.closestPointOnSegment(hit_pos, a, b)
                dist = (hit_pos - closest).length()

                if dist <= best_dist:
                    best_dist = dist
                    best_pos = closest

        return best_pos

    def findNearestExistingPoint(self, node, hit_pos):
        parm_num = node.parm("num_clicks")
        if parm_num is None:
            return None

        total_points = parm_num.evalAsInt()

        radius_parm = node.parm("edit_pick_radius")
        if radius_parm is not None:
            pick_radius = radius_parm.eval()
        else:
            pick_radius = 0.05

        best_point_num = None
        best_dist = pick_radius

        for i in range(1, total_points + 1):
            if not self.getPointCommitted(node, i):
                continue

            pos = self.getPointPosition(node, i)
            if pos is None:
                continue

            dist = (pos - hit_pos).length()

            if dist <= best_dist:
                best_dist = dist
                best_point_num = i

        return best_point_num

    # -------------------------------------------------------------------------
    # Geometry raycast
    # -------------------------------------------------------------------------

    def raycastOnInputGeometry(self, kwargs):
        ui_event = kwargs["ui_event"]
        node = kwargs["node"]

        inputs = node.inputs()
        if not inputs or inputs[0] is None:
            return None

        input_geo = inputs[0].geometry()
        if input_geo is None:
            return None

        origin, direction = ui_event.ray()

        hit_pos = hou.Vector3()
        normal = hou.Vector3()
        uvw = hou.Vector3()

        hit_prim_num = input_geo.intersect(
            origin,
            direction,
            hit_pos,
            normal,
            uvw,
            tolerance=0.05
        )

        if hit_prim_num < 0:
            return None

        return hit_pos

    # -------------------------------------------------------------------------
    # Delete / clear
    # -------------------------------------------------------------------------

    def deleteLastPoint(self, node):
        parm_num = node.parm("num_clicks")
        if parm_num is None:
            hou.ui.displayMessage(
                'Parameter "num_clicks" was not found.'
            )
            return False

        current_num = parm_num.evalAsInt()
        if current_num <= 0:
            return False

        parm_num.removeMultiParmInstance(current_num - 1)

        self.drag_point_num = None
        self.drag_curve_id = None
        self.drag_is_first_point = False
        self.drag_mode = None

        return True

    def clearAllPoints(self, node):
        parm_num = node.parm("num_clicks")
        if parm_num is not None:
            parm_num.set(0)

        num_curves_parm = node.parm("num_curves")
        if num_curves_parm is not None:
            num_curves_parm.set(0)

        active_curve_parm = node.parm("active_curve")
        if active_curve_parm is not None:
            active_curve_parm.set(0)

        self.drag_point_num = None
        self.drag_curve_id = None
        self.drag_is_first_point = False
        self.drag_mode = None

        return True

    # -------------------------------------------------------------------------
    # Keyboard
    # -------------------------------------------------------------------------

    def normalizeKeyEvent(self, device):
        raw_key = device.keyString().lower().strip()

        normalized = raw_key.replace("+", " ")
        tokens = normalized.split()

        shift = device.isShiftKey() or "shift" in tokens
        ctrl = device.isCtrlKey() or "ctrl" in tokens or "control" in tokens
        alt = device.isAltKey() or "alt" in tokens or "option" in tokens

        key = raw_key

        for token in ("shift", "ctrl", "control", "alt", "option"):
            key = key.replace(token, "")

        key = key.replace("+", "")
        key = key.replace(" ", "")
        key = key.strip()

        return key, shift, ctrl, alt, raw_key

    def onKeyEvent(self, kwargs):
        ui_event = kwargs["ui_event"]
        device = ui_event.device()

        key, shift, ctrl, alt, raw_key = self.normalizeKeyEvent(device)

        # Debug if needed:
        # print("Key:", raw_key, "Parsed:", key, "Shift:", shift, "Ctrl:", ctrl, "Alt:", alt)

        node = kwargs["node"]

        # Shift + F: finish current curve without closing it.
        if shift and not ctrl and not alt and key == "f":
            self.finishCurrentCurve(node)
            self.scene_viewer.curViewport().draw()
            return True

        # Shift + L: close current curve and finish it.
        if shift and not ctrl and not alt and key == "l":
            self.closeCurrentCurve(node)
            self.scene_viewer.curViewport().draw()
            return True

        # Shift + X: delete the last point.
        if shift and not ctrl and not alt and key == "x":
            if self.deleteLastPoint(node):
                self.scene_viewer.curViewport().draw()
            return True

        # Shift + C: clear all points.
        if shift and not ctrl and not alt and key == "c":
            if self.clearAllPoints(node):
                self.scene_viewer.curViewport().draw()
            return True

        return False

    # -------------------------------------------------------------------------
    # Mouse
    # -------------------------------------------------------------------------

    def onMouseEvent(self, kwargs):
        ui_event = kwargs["ui_event"]
        device = ui_event.device()
        reason = ui_event.reason()
        node = kwargs["node"]

        # Mouse release / finished drag.
        if reason == hou.uiEventReason.Changed:
            self.commitAndResetDrag(node)
            self.scene_viewer.curViewport().draw()
            return True

        if not device.isLeftButton():
            return False

        hit_pos = self.raycastOnInputGeometry(kwargs)
        if hit_pos is None:
            return True

        # Start creating or editing a point.
        if self.drag_point_num is None:
            active_curve_id = self.getActiveCurveId(node)

            # If there is no active curve, try to edit an existing point first.
            if active_curve_id == 0:
                point_to_edit = self.findNearestExistingPoint(node, hit_pos)

                if point_to_edit is not None:
                    self.drag_point_num = point_to_edit
                    self.drag_curve_id = self.getPointCurveId(node, point_to_edit)
                    self.drag_is_first_point = False
                    self.drag_mode = "edit"

                    self.setPointPosition(node, point_to_edit, hit_pos)
                    self.scene_viewer.curViewport().draw()

                    if reason == hou.uiEventReason.Picked:
                        self.commitAndResetDrag(node)

                    return True

                # If no existing point was picked, start a new curve.
                active_curve_id = self.createNewCurve(node)

                if active_curve_id == 0:
                    return True

            points_in_curve = self.countPointsInCurve(node, active_curve_id)
            is_first_point_of_curve = points_in_curve == 0

            # Only the first point of a new curve can snap to old curves.
            if is_first_point_of_curve:
                snap_pos = self.findSnapPositionOnExistingCurves(
                    node,
                    hit_pos,
                    skip_curve_id=active_curve_id
                )

                if snap_pos is not None:
                    hit_pos = snap_pos

            # Create a temporary point.
            new_point_num = self.addPointToCurve(
                node,
                active_curve_id,
                hit_pos,
                committed=False
            )

            if new_point_num is not None:
                self.drag_point_num = new_point_num
                self.drag_curve_id = active_curve_id
                self.drag_is_first_point = is_first_point_of_curve
                self.drag_mode = "new"

                # A quick click may produce Picked instead of Changed,
                # so commit the point immediately for click-only input.
                if reason == hou.uiEventReason.Picked:
                    self.commitAndResetDrag(node)

                self.scene_viewer.curViewport().draw()

            return True

        # Drag current point.
        if self.drag_point_num is not None:
            if self.drag_mode == "new" and self.drag_is_first_point:
                snap_pos = self.findSnapPositionOnExistingCurves(
                    node,
                    hit_pos,
                    skip_curve_id=self.drag_curve_id
                )

                if snap_pos is not None:
                    hit_pos = snap_pos

            self.setPointPosition(node, self.drag_point_num, hit_pos)

            # If this was a quick click event, finalize immediately.
            if reason == hou.uiEventReason.Picked:
                self.commitAndResetDrag(node)

            self.scene_viewer.curViewport().draw()

            return True

        return False


def createViewerStateTemplate():
    state_typename = kwargs["type"].definition().sections()["DefaultState"].contents()
    state_label = "Inflatable Pattern Designer"
    state_cat = hou.sopNodeTypeCategory()

    template = hou.ViewerStateTemplate(
        state_typename,
        state_label,
        state_cat
    )

    template.bindFactory(State)
    template.bindIcon(kwargs["type"].icon())

    return template