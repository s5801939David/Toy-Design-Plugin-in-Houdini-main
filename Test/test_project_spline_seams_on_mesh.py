from Test.testable_seams import (
    build_edge_adjacency,
    dijkstra_path,
    flatten_seam_edges,
    project_splines_to_seams,
    snap_spline_to_vertices,
)


def test_dijkstra_returns_shortest_path():
    adjacency = {
        0: [(1, 1.0), (2, 4.0)],
        1: [(0, 1.0), (2, 1.0)],
        2: [(0, 4.0), (1, 1.0)],
    }

    path = dijkstra_path(0, 2, adjacency, 3)

    assert path == [0, 1, 2]


def test_dijkstra_returns_none_for_disconnected_vertices():
    adjacency = {
        0: [(1, 1.0)],
        1: [(0, 1.0)],
        2: [],
    }

    path = dijkstra_path(0, 2, adjacency, 3)

    assert path is None


def test_build_edge_adjacency_uses_unique_triangle_edges():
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

    adjacency = build_edge_adjacency(vertices, faces)

    assert sorted(neighbor for neighbor, _ in adjacency[0]) == [1, 2, 3]
    assert sorted(neighbor for neighbor, _ in adjacency[2]) == [0, 1, 3]


def test_snaps_spline_samples_to_nearest_vertices_and_removes_repeats():
    vertices = [
        (0, 0, 0),
        (1, 0, 0),
        (2, 0, 0),
    ]
    spline = [
        (0.05, 0, 0),
        (0.06, 0, 0),
        (1.1, 0, 0),
        (1.9, 0, 0),
    ]

    snapped = snap_spline_to_vertices(vertices, spline)

    assert snapped == [0, 1, 2]


def test_projects_spline_to_closed_mesh_seam_and_flattens_edges():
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
    splines = [
        [
            (0.01, 0.01, 0),
            (0.95, 0.02, 0),
            (0.98, 0.9, 0),
        ]
    ]

    seams = project_splines_to_seams(vertices, faces, splines)
    flat_edges = flatten_seam_edges(seams)

    assert seams == [[0, 1, 2, 0]]
    assert flat_edges == [0, 1, 1, 2, 0, 2]
