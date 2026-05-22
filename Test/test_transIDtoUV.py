import pytest

from Test.testable_uv import build_uv_islands


def test_single_panel_generates_vertex_uvs_inside_unit_range():
    vertices = [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
    ]
    faces = [
        [0, 1, 2],
        [0, 2, 3],
    ]
    panel_ids = [7, 7]

    layout = build_uv_islands(vertices, faces, panel_ids)

    assert layout.uv_cols == 1
    assert layout.uv_rows == 1
    assert layout.uv_island_id == [7, 7]
    assert len(layout.vertex_uvs) == 6

    for uv in layout.vertex_uvs.values():
        assert uv[0] >= 0.0
        assert uv[0] <= 1.0
        assert uv[1] >= 0.0
        assert uv[1] <= 1.0
        assert uv[2] == 0.0


def test_multiple_panels_are_packed_into_separate_grid_cells():
    vertices = [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (3, 0, 0),
        (4, 0, 0),
        (3, 1, 0),
    ]
    faces = [
        [0, 1, 2],
        [3, 4, 5],
    ]
    panel_ids = [10, 20]

    layout = build_uv_islands(vertices, faces, panel_ids)

    first_panel_us = [layout.vertex_uvs[(0, i)][0] for i in range(3)]
    second_panel_us = [layout.vertex_uvs[(1, i)][0] for i in range(3)]

    assert layout.uv_cols == 2
    assert layout.uv_rows == 1
    assert all(u < 0.5 for u in first_panel_us)
    assert all(u > 0.5 for u in second_panel_us)


def test_rejects_mismatched_face_and_panel_counts():
    with pytest.raises(ValueError, match="same length"):
        build_uv_islands([(0, 0, 0)], [[0, 0, 0]], [])


def test_collinear_panel_does_not_generate_nan_uvs():
    vertices = [
        (0, 0, 0),
        (1, 0, 0),
        (2, 0, 0),
    ]
    faces = [[0, 1, 2]]
    panel_ids = [0]

    layout = build_uv_islands(vertices, faces, panel_ids)

    for uv in layout.vertex_uvs.values():
        assert not uv[0] != uv[0]
        assert not uv[1] != uv[1]
