import numpy as np
import pytest

from inflatable import mesh_io, objectives


def test_split_segments_duplicates_seam_vertices_per_panel(two_segment_square_mesh):
    verts, faces, seg_id = two_segment_square_mesh

    panels = mesh_io.split_segments(verts, faces, seg_id)

    assert set(panels) == {0, 1}
    assert panels[0]["glob"].tolist() == [0, 1, 2]
    assert panels[1]["glob"].tolist() == [0, 2, 3]
    assert panels[0]["faces"].tolist() == [[0, 1, 2]]
    assert panels[1]["faces"].tolist() == [[0, 1, 2]]


def test_assemble_panels_maps_duplicated_seam_vertices_to_same_world_dof(two_segment_square_mesh):
    verts, faces, seg_id = two_segment_square_mesh
    panels = mesh_io.split_segments(verts, faces, seg_id)

    X3d, faces_all, glob_all, mat_to_world, panel_slices, boundary_loops = mesh_io.assemble_panels(panels)

    assert X3d.shape == (6, 3)
    assert faces_all.tolist() == [[0, 1, 2], [3, 4, 5]]
    assert glob_all.tolist() == [0, 1, 2, 0, 2, 3]
    assert panel_slices == {0: (0, 3), 1: (3, 6)}
    assert mat_to_world[0] == mat_to_world[3]
    assert mat_to_world[2] == mat_to_world[4]
    assert len(np.unique(mat_to_world)) == 4
    assert all(len(loop) == 3 for loop in boundary_loops)


def test_seam_edge_pairs_find_cross_segment_edges_for_eq11(two_segment_square_mesh):
    verts, faces, seg_id = two_segment_square_mesh
    panels = mesh_io.split_segments(verts, faces, seg_id)
    _, _, _, _, panel_slices, _ = mesh_io.assemble_panels(panels)

    pairs = mesh_io.seam_edge_pairs(faces, seg_id, panels, panel_slices)

    assert pairs == [((0, 2), (3, 4))]


def test_detected_seam_edge_pairs_have_zero_length_penalty_in_original_geometry(two_segment_square_mesh):
    verts, faces, seg_id = two_segment_square_mesh
    panels = mesh_io.split_segments(verts, faces, seg_id)
    X3d, _, _, _, panel_slices, _ = mesh_io.assemble_panels(panels)
    pairs = mesh_io.seam_edge_pairs(faces, seg_id, panels, panel_slices)

    E, grad = objectives.e_length(X3d[:, :2], pairs)

    assert E == pytest.approx(0.0, abs=1e-12)
    assert grad == pytest.approx(np.zeros((len(X3d), 2)), abs=1e-12)


def test_clean_input_mesh_welds_near_duplicate_vertices_and_removes_degenerate_faces():
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0 + 1e-5, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    seg_id = np.array([0, 0], dtype=int)

    verts2, faces2, seg2 = mesh_io.clean_input_mesh(verts, faces, seg_id, dist_eps=1e-3)

    assert len(verts2) == 3
    assert faces2.tolist() == [[0, 1, 2]]
    assert seg2.tolist() == [0]
