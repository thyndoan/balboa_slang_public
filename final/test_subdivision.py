"""
Tests for Loop subdivision (no GPU needed).
Run: uv run python -m final.test_subdivision
"""

import time
import numpy as np

from final.subdivision import loop_subdivide
from final.subdivision_matrix import (EdgeTable, subdivision_matrix,
                                      loop_subdivide_matrix)


# 1. TEST MESHES

def tetrahedron():
    """Closed mesh, every vertex has 3 neighbors."""
    v = np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]], float)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return v, f


def cube():
    """Closed cube, 2 triangles per side."""
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1)
                  for z in (-1, 1)], float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
             (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    f = []
    for a, b, c, d in quads:
        f += [(a, b, c), (a, c, d)]
    return v, np.array(f)


def grid(n=4, plane=(0.0, 0.0, 0.0)):
    """Open grid on the plane z = a*x + b*y + c."""
    a, b, c = plane
    xs = np.linspace(-1, 1, n + 1)
    v = np.array([[x, y, a * x + b * y + c] for y in xs for x in xs])
    f = []
    for j in range(n):
        for i in range(n):
            p = j * (n + 1) + i
            f += [(p, p + 1, p + n + 2), (p, p + n + 2, p + n + 1)]
    return v, np.array(f)


def bumpy_sphere(levels=2, seed=0):
    """Irregular closed mesh: icosahedron + random noise."""
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
                  [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
                  [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                  [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    v, f = loop_subdivide_matrix(v, f, levels)
    rng = np.random.default_rng(seed)
    return v + 0.1 * rng.standard_normal(v.shape), f


MESHES = {"tetrahedron": tetrahedron(), "cube": cube(),
          "open grid": grid(), "bumpy sphere": bumpy_sphere()}


# 2. TESTS

def test_matrix_matches_reference():
    """Fast and slow versions give the same result."""
    # Try every test mesh at level 0, 1, and 2.
    for name, (v, f) in MESHES.items():
        for level in range(3):
            v_ref, f_ref = loop_subdivide(v, f, level)
            v_mat, f_mat = loop_subdivide_matrix(v, f, level)

            # Same triangles, and positions differ only by rounding error.
            assert np.array_equal(f_ref, f_mat), name
            assert np.abs(v_ref - v_mat).max() < 1e-12, name


def test_counts_and_euler():
    """4x triangles, V + E vertices, and V - E + F does not change."""
    for name, (v, f) in MESHES.items():
        # V - E + F before subdivision.
        table = EdgeTable(f, len(v))
        euler = len(v) - len(table.edges) + len(f)

        # Do one step and find the new edges.
        S, f1 = subdivision_matrix(f, len(v))
        t1 = EdgeTable(f1, S.shape[0])

        assert len(f1) == 4 * len(f), name                       # 4x triangles
        assert S.shape[0] == len(v) + len(table.edges), name     # one new vertex per edge
        assert S.shape[0] - len(t1.edges) + len(f1) == euler, name  # no new holes

        # Each boundary edge becomes 2 boundary edges.
        assert t1.is_boundary.sum() == 2 * table.is_boundary.sum(), name


def test_rows_sum_to_one():
    """Weights in each row of S add up to 1."""
    for name, (v, f) in MESHES.items():
        S, _ = subdivision_matrix(f, len(v))
        # Add up each row and compare with 1.
        assert np.allclose(np.asarray(S.sum(axis=1)).ravel(), 1.0), name


def test_plane_stays_plane():
    """A flat mesh stays on the same plane."""
    # Make a flat grid on the plane z = 0.3x - 0.2y + 1.
    a, b, c = 0.3, -0.2, 1.0
    v, f = grid(5, (a, b, c))

    # Subdivide 3 times.
    v3, _ = loop_subdivide_matrix(v, f, 3)

    # Every new vertex must still be on the plane.
    assert np.abs(v3[:, 2] - (a * v3[:, 0] + b * v3[:, 1] + c)).max() < 1e-12


def test_boundary_ignores_interior():
    """Moving interior vertices does not change the boundary."""
    # Find the vertices that are not on the boundary.
    v, f = grid(4)
    table = EdgeTable(f, len(v))
    interior = np.where(~table.is_boundary_vertex)[0]

    # Make a copy where only the interior vertices move up.
    v2 = v.copy()
    v2[interior, 2] += 1.0

    # Subdivide both meshes 2 times.
    a, _ = loop_subdivide_matrix(v, f, 2)
    b, f2 = loop_subdivide_matrix(v2, f, 2)
    t2 = EdgeTable(f2, len(a))

    # The boundary vertices must be the same in both results.
    assert np.abs(a[t2.is_boundary_vertex] - b[t2.is_boundary_vertex]).max() < 1e-12


def test_bad_input():
    """A broken mesh gives an error."""
    for bad in ([[0, 0, 1]],                          # repeated vertex
                [[0, 1, 9]],                          # index out of range
                [[0, 1, 2], [0, 1, 3], [0, 1, 4]]):   # 3 triangles on one edge
        # Each broken mesh must raise ValueError. If not, the test fails.
        try:
            EdgeTable(np.array(bad), 5)
        except ValueError:
            continue
        raise AssertionError(f"no error for {bad}")

# 3. SPEED

def speed_report():
    """Time one step for both versions."""
    v, f = bumpy_sphere(3)

    t = time.perf_counter()
    loop_subdivide(v, f, 1)
    slow = time.perf_counter() - t

    t = time.perf_counter()
    loop_subdivide_matrix(v, f, 1)
    fast = time.perf_counter() - t

    print(f"  {len(f)} faces -> {4 * len(f)} faces: "
          f"loops {slow * 1000:.0f} ms, matrix {fast * 1000:.0f} ms "
          f"({slow / fast:.0f}x faster)")


# Run every function whose name starts with "test_".
if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items()
             if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"All {len(tests)} tests passed.")
    speed_report()