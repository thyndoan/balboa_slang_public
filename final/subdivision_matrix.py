"""
Fast Loop subdivision version using a sparse matrix.

Each new vertex is a mix of a few old vertices. We save the weights
in one matrix S, so one step is new_vertices = S @ old_vertices.
"""

import numpy as np
import scipy.sparse as sp


# 1. BUILD MESH CONNECTIVITY

class EdgeTable:
    """
    Edges, neighbors, and boundary of a triangle mesh (no Python loops).

    edges:              each edge as (small index, big index), sorted
    opposite:           third vertex of each triangle next to the edge (-1 if none)
    is_boundary:        True if only one triangle uses the edge
    face_edges:         edge numbers of (a, b), (b, c), (c, a) for each triangle
    valence:            number of neighbors of each vertex
    is_boundary_vertex: True if the vertex is on the boundary
    """

    def __init__(self, faces, num_vertices):
        faces = np.asarray(faces, dtype=np.int64)

        # Check the input.
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("Loop subdivision needs faces with shape (F, 3).")
        if len(faces) > 0 and (faces.min() < 0 or faces.max() >= num_vertices):
            raise ValueError("A face has an invalid vertex index.")
        if np.any((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2])
                  | (faces[:, 2] == faces[:, 0])):
            raise ValueError("A face has repeated vertex indices.")

        n = num_vertices

        # 3 edges per triangle, and the third vertex of each edge.
        start = faces.reshape(-1)
        end = faces[:, [1, 2, 0]].reshape(-1)
        opp = faces[:, [2, 0, 1]].reshape(-1)

        # One number per edge, so (a, b) and (b, a) are the same.
        lo = np.minimum(start, end)
        hi = np.maximum(start, end)
        key = lo * n + hi

        # Unique edges, edge number of each triangle edge, triangles per edge.
        unique_keys, edge_id, counts = np.unique(
            key, return_inverse=True, return_counts=True)
        if np.any(counts > 2):
            raise ValueError("Non-manifold edge: more than two faces share it.")

        self.edges = np.stack((unique_keys // n, unique_keys % n), axis=1)
        self.is_boundary = counts == 1
        self.face_edges = edge_id.reshape(-1, 3)

        # Sort by edge number so both copies of an edge are next to each other.
        order = np.argsort(edge_id, kind="stable")
        first = np.searchsorted(edge_id[order], np.arange(len(unique_keys)))
        self.opposite = np.full((len(unique_keys), 2), -1, dtype=np.int64)
        self.opposite[:, 0] = opp[order[first]]
        two = counts == 2
        self.opposite[two, 1] = opp[order[first[two] + 1]]

        # Number of neighbors = number of edges at the vertex.
        self.valence = np.bincount(self.edges.reshape(-1), minlength=n)

        # A boundary vertex must have exactly 2 boundary edges.
        boundary_edges = self.edges[self.is_boundary]
        boundary_count = np.bincount(boundary_edges.reshape(-1), minlength=n)
        if np.any((boundary_count != 0) & (boundary_count != 2)):
            raise ValueError(
                "A boundary vertex must have exactly two boundary neighbors.")
        self.is_boundary_vertex = boundary_count == 2


# 2. LOOP WEIGHTS

def loop_beta(valence):
    """beta = 3/16 when n = 3, otherwise 3/(8n)."""
    valence = np.asarray(valence, dtype=np.float64)
    safe = np.maximum(valence, 1.0)  # avoid dividing by 0
    return np.where(valence == 3, 3.0 / 16.0, 3.0 / (8.0 * safe))


# 3. REBUILD TRIANGLES

def subdivided_faces(faces, table, num_vertices):
    """Split each triangle into 4 (same order as subdivision.py)."""
    faces = np.asarray(faces, dtype=np.int64)
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]

    # The new vertex on edge e has index num_vertices + e.
    ab = num_vertices + table.face_edges[:, 0]
    bc = num_vertices + table.face_edges[:, 1]
    ca = num_vertices + table.face_edges[:, 2]

    new_faces = np.stack([
        np.stack((a, ab, ca), axis=1),
        np.stack((b, bc, ab), axis=1),
        np.stack((c, ca, bc), axis=1),
        np.stack((ab, bc, ca), axis=1),
    ], axis=1)
    return new_faces.reshape(-1, 3).astype(np.int32)


# 4. BUILD THE SUBDIVISION MATRIX

def subdivision_matrix(faces, num_vertices):
    """
    Build S for one Loop step, and return (S, new faces).

    Row i, column j of S = how much of old vertex j goes into new vertex i.
    Rows 0 to V-1 are the old vertices, then one row per edge.
    """
    n = num_vertices
    table = EdgeTable(faces, n)
    E = len(table.edges)
    u, v = table.edges[:, 0], table.edges[:, 1]

    # Save only the numbers that are not 0: row, column, weight.
    rows, cols, vals = [], [], []

    def add(r, c, w):
        rows.append(np.asarray(r, dtype=np.int64))
        cols.append(np.asarray(c, dtype=np.int64))
        vals.append(np.broadcast_to(np.asarray(w, dtype=np.float64),
                                    np.shape(r)).copy())

    # ---- Old vertices ----
    boundary = table.is_boundary_vertex
    isolated = table.valence == 0
    interior = ~boundary & ~isolated
    beta = loop_beta(table.valence)

    # Weight of the vertex itself. Isolated vertices do not move.
    vertex_ids = np.arange(n)
    diag = np.ones(n)
    diag[interior] = 1.0 - table.valence[interior] * beta[interior]
    diag[boundary] = 0.75
    add(vertex_ids, vertex_ids, diag)

    # Interior: beta for each neighbor (edge (u, v) works both ways).
    for p, q in ((u, v), (v, u)):
        mask = interior[p]
        add(p[mask], q[mask], beta[p[mask]])

    # Boundary: 1/8 for each of the two boundary neighbors.
    bu, bv = u[table.is_boundary], v[table.is_boundary]
    for p, q in ((bu, bv), (bv, bu)):
        mask = boundary[p]
        add(p[mask], q[mask], 0.125)

    # ---- New edge vertices ----
    edge_rows = n + np.arange(E)
    bnd = table.is_boundary
    inn = ~bnd

    # Boundary edge: middle of the edge.
    add(edge_rows[bnd], u[bnd], 0.5)
    add(edge_rows[bnd], v[bnd], 0.5)

    # Interior edge: 3/8 of each end + 1/8 of each opposite vertex.
    add(edge_rows[inn], u[inn], 0.375)
    add(edge_rows[inn], v[inn], 0.375)
    add(edge_rows[inn], table.opposite[inn, 0], 0.125)
    add(edge_rows[inn], table.opposite[inn, 1], 0.125)

    S = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n + E, n))
    return S, subdivided_faces(faces, table, n)


# 5. REPEAT SUBDIVISION FOR MULTIPLE LEVELS

def loop_subdivide_matrix(vertices, faces, levels=1):
    """Subdivide `levels` times using S. Same result as loop_subdivide()."""
    if not isinstance(levels, (int, np.integer)) or levels < 0:
        raise ValueError("levels must be a non-negative integer.")

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    for _ in range(levels):
        S, faces = subdivision_matrix(faces, len(vertices))
        vertices = S @ vertices
    return vertices, faces

# 6. ONE MATRIX FOR MANY LEVELS

def subdivision_operator(faces, num_vertices, levels):
    """
    Join all levels into one matrix: S_total = S_levels @ ... @ S_1.
    Return (S_total, faces of the last level).

    If the cage moves but its faces stay the same, S_total stays the same.
    So each frame is only: new_vertices = S_total @ cage_vertices.
    """
    S_total = sp.identity(num_vertices, format="csr")
    faces = np.asarray(faces, dtype=np.int32)
    for _ in range(levels):
        S, faces = subdivision_matrix(faces, S_total.shape[0])
        S_total = (S @ S_total).tocsr()
    return S_total, faces