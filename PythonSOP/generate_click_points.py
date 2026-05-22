import hou

node = hou.pwd()
geo = node.geometry()
hda_node = node.parent()

# Clear old generated geometry.
geo.clear()

parm_num_clicks = hda_node.parm("num_clicks")

if parm_num_clicks is None:
    print("Error: Could not find parameter 'num_clicks' on the HDA.")
else:
    num_clicks = parm_num_clicks.evalAsInt()

    # Point attributes.
    curve_id_attrib = geo.addAttrib(hou.attribType.Point, "curve_id", 1)
    committed_attrib = geo.addAttrib(hou.attribType.Point, "committed", 1)
    draw_order_attrib = geo.addAttrib(hou.attribType.Point, "draw_order", 0)
    curve_closed_attrib = geo.addAttrib(hou.attribType.Point, "curve_closed", 0)

    for i in range(1, num_clicks + 1):

        # Coordinate parameter names.
        name_x = f"pt{i}x"
        name_y = f"pt{i}y"
        name_z = f"pt{i}z"

        px = hda_node.parm(name_x)
        py = hda_node.parm(name_y)
        pz = hda_node.parm(name_z)

        if px is None or py is None or pz is None:
            print(
                f"Warning: Could not find coordinate parameters for point {i}: "
                f"{name_x}, {name_y}, {name_z}."
            )
            continue

        x = px.eval()
        y = py.eval()
        z = pz.eval()

        curve_id_parm = hda_node.parm(f"curve_id{i}")
        if curve_id_parm is not None:
            curve_id = curve_id_parm.evalAsInt()
        else:
            curve_id = 1

        if curve_id <= 0:
            curve_id = 1

        committed_parm = hda_node.parm(f"committed{i}")
        if committed_parm is not None:
            committed = committed_parm.evalAsInt()
        else:
            committed = 1

        committed = 1 if committed != 0 else 0

        closed_parm = hda_node.parm(f"curve_closed{curve_id}")
        if closed_parm is not None:
            curve_closed = closed_parm.evalAsInt()
        else:
            curve_closed = 0

        curve_closed = 1 if curve_closed != 0 else 0

        # Create point.
        pt = geo.createPoint()
        pt.setPosition((x, y, z))

        # Write attributes.
        pt.setAttribValue(curve_id_attrib, curve_id)
        pt.setAttribValue(committed_attrib, committed)
        pt.setAttribValue(draw_order_attrib, i)
        pt.setAttribValue(curve_closed_attrib, curve_closed)