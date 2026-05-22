from Test.testable_panels import assign_panel_ids, panel_debug_colors, seam_edges_from_flat


def test_without_seam_connected_triangles_share_one_panel():
    faces = [
        [0, 1, 2],
        [0, 2, 3],
    ]

    panel_ids, n_panels = assign_panel_ids(faces, [])

    assert panel_ids == [0, 0]
    assert n_panels == 1


def test_seam_edge_blocks_face_adjacency_and_splits_panels():
    faces = [
        [0, 1, 2],
        [0, 2, 3],
    ]

    panel_ids, n_panels = assign_panel_ids(faces, [(2, 0)])

    assert panel_ids == [0, 1]
    assert n_panels == 2


def test_flat_seam_edge_array_is_normalized_into_edge_set():
    seam_edges = seam_edges_from_flat([2, 0, 3, 1])

    assert seam_edges == {(0, 2), (1, 3)}


def test_panel_debug_colors_are_deterministic():
    colors = panel_debug_colors(3)

    assert len(colors) == 3
    assert colors[0] == panel_debug_colors(3)[0]
    for color in colors:
        for channel in color:
            assert channel >= 0.0
            assert channel <= 1.0
