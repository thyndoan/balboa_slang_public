
import copy
import numpy as np


# 1. BUILD MESH CONNECTIVITY

def build_connectivity(faces, num_vertices):
    """
    Build the relationships between vertices, edges, and faces.

    edge_faces:
        Maps each edge to the faces sharing that edge.
        Also stores the opposite vertex in each adjacent triangle.

    vertex_neighbors:
        Stores all neighboring vertices for each vertex.

    boundary_edges:
        Edges belonging to only one face.

    boundary_neighbors:
        Stores the boundary neighbors of each vertex.
    """
    faces = np.asarray(faces, dtype=np.int64)

    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(
            "Loop subdivision requires triangular faces with shape (F, 3).")

    edge_faces = {}
    vertex_neighbors = [set() for _ in range(num_vertices)]

    # Visit every triangle and collect its connectivity information.
    for face_index, face in enumerate(faces):
        a, b, c = map(int, face)

        if min(a, b, c) < 0 or max(a, b, c) >= num_vertices:
            raise ValueError(
                f"Face {face_index} contains an invalid vertex index.")

        if len({a, b, c}) != 3:
            raise ValueError(
                f"Face {face_index} contains repeated vertex indices.")

        # Each vertex is connected to the other two vertices in its triangle.
        vertex_neighbors[a].update((b, c))
        vertex_neighbors[b].update((a, c))
        vertex_neighbors[c].update((a, b))

        # Store each edge using sorted vertex indices.
        # Sorting ensures that (a, b) and (b, a) represent the same edge.
        # The third vertex is stored because it is needed for Loop's edge rule.
        for u, v, opposite in ((a, b, c), (b, c, a), (c, a, b)):
            edge = (min(u, v), max(u, v))
            edge_faces.setdefault(edge, []).append((face_index, opposite))

    boundary_edges = set()
    boundary_neighbors = [set() for _ in range(num_vertices)]

    # An edge shared by one face is a boundary edge, two faces is an interior edge.
    for edge, adjacent_faces in edge_faces.items():
        if len(adjacent_faces) > 2:
            raise ValueError(
                f"Non-manifold edge {edge} has more than two adjacent faces.")

        if len(adjacent_faces) == 1:
            boundary_edges.add(edge)

            u, v = edge
            boundary_neighbors[u].add(v)
            boundary_neighbors[v].add(u)

    # A regular manifold boundary vertex should have exactly two boundary neighbors. Interior vertices have NONE.
    for vertex_index, neighbors in enumerate(boundary_neighbors):
        if len(neighbors) not in (0, 2):
            raise ValueError(
                f"Boundary vertex {vertex_index} has {len(neighbors)} boundary neighbors; "
                "a manifold boundary vertex must have exactly two."
            )

    return edge_faces, vertex_neighbors, boundary_edges, boundary_neighbors


# 2. UPDATE ORIGINAL VERTICES

def _updated_vertex_values(values, vertex_neighbors, boundary_neighbors):
    """
    Calculate the new positions of existing vertices.

    Interior vertex rule:
        V_new = (1 - n * beta) * V
                + beta * sum(neighbor vertices)

        beta = 3/16 when n = 3
        beta = 3/(8n) otherwise

    Boundary vertex rule:
        V_new = 3/4 * V
                + 1/8 * boundary_neighbor_1
                + 1/8 * boundary_neighbor_2
    """
    values = np.asarray(values, dtype=np.float64)
    updated = np.empty_like(values, dtype=np.float64)

    for vertex_index, neighbors in enumerate(vertex_neighbors):
        neighbor_list = sorted(neighbors)
        boundary_list = sorted(boundary_neighbors[vertex_index])

        # Boundary vertices use only their two boundary neighbors.
        if len(boundary_list) == 2:
            updated[vertex_index] = (
                0.75 * values[vertex_index]
                + 0.125 * values[boundary_list[0]]
                + 0.125 * values[boundary_list[1]]
            )

        # Keep an isolated vertex unchanged.
        elif len(neighbor_list) == 0:
            updated[vertex_index] = values[vertex_index]

        else:
            # n = number of neighboring vertices (vertex valence).
            valence = len(neighbor_list)

            # Loop subdivision uses a different beta weight for valence 3.
            if valence == 3:
                beta = 3.0 / 16.0
            else:
                beta = 3.0 / (8.0 * valence)

            # Move the original vertex toward the weighted average of all its neighboring vertices.
            updated[vertex_index] = (
                (1.0 - valence * beta) * values[vertex_index]
                + beta * np.sum(values[neighbor_list], axis=0)
            )

    return updated


# 3. SUBDIVIDE VERTEX ATTRIBUTES


def _subdivide_values(values, edge_faces, vertex_neighbors, boundary_edges,
                      boundary_neighbors):
    """
    Apply Loop subdivision weights to per-vertex attributes.

    This allows vertex colors and UV coordinates to follow the
    same subdivision process as vertex positions.
    """
    if values is None:
        return None

    values = np.asarray(values)

    if values.ndim == 0:
        raise ValueError("Per-vertex attributes must have a vertex dimension.")

    # First update the attributes of the existing vertices.
    updated_old = _updated_vertex_values(
        values, vertex_neighbors, boundary_neighbors
    )

    edge_values = []

    # Calculate an interpolated attribute for every new edge vertex.
    for edge in sorted(edge_faces):
        u, v = edge
        adjacent = edge_faces[edge]

        if edge in boundary_edges:
            # Boundary edge: take the average of its two endpoints.
            new_value = 0.5 * (values[u] + values[v])

        else:
            # Interior edge: use the same 3/8 and 1/8 rule as positions.
            opposite_1 = adjacent[0][1]
            opposite_2 = adjacent[1][1]

            new_value = (
                0.375 * (values[u] + values[v])
                + 0.125 * (values[opposite_1] + values[opposite_2])
            )

        edge_values.append(new_value)

    # Keep the updated original attributes first, followed by new edge attributes.
    if edge_values:
        edge_values = np.asarray(edge_values, dtype=np.float64)
        result = np.concatenate((updated_old, edge_values), axis=0)
    else:
        result = updated_old

    return result.astype(values.dtype, copy=False)


# 4. PERFORM ONE LOOP SUBDIVISION LEVEL


def _subdivide_once(vertices, faces, vertex_attributes=None):
    """
    Perform one complete Loop subdivision iteration.

    Each original triangle is divided into four smaller triangles.
    """
    vertices = np.asarray(vertices)
    faces = np.asarray(faces, dtype=np.int64)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (V, 3).")

    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(
            "faces must have shape (F, 3). Loop subdivision requires triangles.")

    # Get all vertex and edge relationships before changing the mesh.
    edge_faces, vertex_neighbors, boundary_edges, boundary_neighbors = (
        build_connectivity(faces, len(vertices))
    )

    # Calculate the new positions of the original vertices.
    updated_vertices = _updated_vertex_values(
        vertices, vertex_neighbors, boundary_neighbors
    )

    # Give each edge a unique index for its new vertex.
    # Sorting ensures that the edge-to-index mapping is consistent.
    sorted_edges = sorted(edge_faces)

    edge_vertex_indices = {
        edge: len(vertices) + index for index, edge in enumerate(sorted_edges)
    }

    new_edge_vertices = []

    # Calculate the position of every new edge vertex.
    for edge in sorted_edges:
        u, v = edge
        adjacent = edge_faces[edge]

        if edge in boundary_edges:
            # Boundary edge: place the new vertex at the midpoint.
            new_position = 0.5 * (vertices[u] + vertices[v])

        else:
            # Interior edge: find the opposite vertex from each adjacent face.
            opposite_1 = adjacent[0][1]
            opposite_2 = adjacent[1][1]

            # Loop interior edge rule:
            # 3/8 of each endpoint + 1/8 of each opposite vertex.
            new_position = (
                0.375 * (vertices[u] + vertices[v])
                + 0.125 * (vertices[opposite_1] + vertices[opposite_2])
            )

        new_edge_vertices.append(new_position)

    # Combine updated original vertices and newly calculated edge vertices.
    if new_edge_vertices:
        new_vertices = np.concatenate(
            (updated_vertices, np.asarray(new_edge_vertices)), axis=0
        )
    else:
        new_vertices = updated_vertices

    # REBUILD TRIANGLES

    new_faces = []

    for a, b, c in faces:
        a, b, c = int(a), int(b), int(c)

        # Find the new vertex placed on each of the triangle's three edges.
        ab = edge_vertex_indices[(min(a, b), max(a, b))]
        bc = edge_vertex_indices[(min(b, c), max(b, c))]
        ca = edge_vertex_indices[(min(c, a), max(c, a))]

        # One original triangle becomes four smaller triangles.
        # The ordering preserves the original winding.
        new_faces.extend((
            (a, ab, ca),
            (b, bc, ab),
            (c, ca, bc),
            (ab, bc, ca),
        ))

    new_faces = np.asarray(new_faces, dtype=np.int32).reshape((-1, 3))
    new_vertices = np.asarray(new_vertices, dtype=vertices.dtype)

    # Update any additional per-vertex attributes, such as colors and UVs.
    new_attributes = {}

    if vertex_attributes:
        for name, values in vertex_attributes.items():
            if values is None:
                new_attributes[name] = None
                continue

            if len(values) != len(vertices):
                raise ValueError(
                    f"Attribute '{name}' has {len(values)} entries, "
                    f"but the mesh has {len(vertices)} vertices."
                )

            new_attributes[name] = _subdivide_values(
                values, edge_faces, vertex_neighbors, boundary_edges,
                boundary_neighbors
            )

    return new_vertices, new_faces, new_attributes


# 5. REPEAT SUBDIVISION FOR MULTIPLE LEVELS


def loop_subdivide(vertices, faces, levels=1):
    """
    Subdivide a triangular mesh for the requested number of levels.

    Level 0: Original mesh.
    Level 1: Each face becomes 4 faces.
    Level 2: Each face becomes 16 faces.
    Level 3: Each face becomes 64 faces.
    """
    if not isinstance(levels, (int, np.integer)) or levels < 0:
        raise ValueError("levels must be a non-negative integer.")

    current_vertices = np.asarray(vertices)
    current_faces = np.asarray(faces, dtype=np.int32)

    # Use the output of one subdivision level as the input to the next.
    for _ in range(levels):
        current_vertices, current_faces, _ = _subdivide_once(
            current_vertices, current_faces
        )

    return current_vertices, current_faces


# 6. RECALCULATE VERTEX NORMALS

def compute_vertex_normals(vertices, faces):
    """
    Recalculate smooth vertex normals after subdivision.

    First calculate each face normal using the cross product.
    Then accumulate the face normals at their three vertices.
    Finally normalize the accumulated vectors.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)

    normals = np.zeros_like(vertices, dtype=np.float64)

    if len(faces) > 0:
        triangles = vertices[faces]

        # The cross product gives an area-weighted face normal.
        face_normals = np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0]
        )

        # Add each face normal to its three vertices.
        for corner in range(3):
            np.add.at(normals, faces[:, corner], face_normals)

    # Normalize each vertex normal to unit length.
    lengths = np.linalg.norm(normals, axis=1)
    nonzero = lengths > 0
    normals[nonzero] /= lengths[nonzero, None]

    return normals.astype(np.float32)


# 7. INTEGRATE WITH THE EXISTING MESH OBJECT


def subdivide_mesh(mesh, levels=1):
    """
    Return a subdivided copy of a hw2_scene.TriangleMesh-like object.

    Preserves other mesh properties, including transforms and material.
    Interpolates vertex colors and UVs when present.
    Recalculates vertex normals.
    """
    if not hasattr(mesh, "vertices") or not hasattr(mesh, "faces"):
        raise TypeError("mesh must have vertices and faces attributes.")

    if not isinstance(levels, (int, np.integer)) or levels < 0:
        raise ValueError("levels must be a non-negative integer.")

    # Copy the mesh so the original object is not modified.
    result = copy.copy(mesh)

    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    # Collect optional attributes that need to be interpolated.
    attributes = {}

    for name in ("vertex_colors", "vertex_uvs"):
        value = getattr(mesh, name, None)
        attributes[name] = None if value is None else np.asarray(value)

    # Subdivide positions, faces, and attributes together.
    for _ in range(levels):
        vertices, faces, attributes = _subdivide_once(
            vertices, faces, attributes
        )

    result.vertices = np.asarray(vertices, dtype=np.float32)
    result.faces = np.asarray(faces, dtype=np.int32)

    if attributes.get("vertex_colors") is not None:
        result.vertex_colors = np.asarray(
            attributes["vertex_colors"], dtype=np.float32
        )

    if attributes.get("vertex_uvs") is not None:
        result.vertex_uvs = np.asarray(
            attributes["vertex_uvs"], dtype=np.float32
        )

    # Normals must be recalculated because vertex positions have changed.
    result.vertex_normals = compute_vertex_normals(
        result.vertices, result.faces
    )

    return result

# 8. SANITY TESTS


def run_sanity_tests():
    """
    Test the main properties of Loop subdivision:

    1. Every triangle becomes four triangles.
    2. Euler characteristic V - E + F stays constant.
    3. A closed mesh remains closed.
    4. Boundary edges remain present on an open mesh.
    """

    # Create a closed tetrahedron as a simple test mesh.
    tetra_vertices = np.asarray([
        [1.0, 1.0, 1.0],
        [-1.0, -1.0, 1.0],
        [-1.0, 1.0, -1.0],
        [1.0, -1.0, -1.0],
    ], dtype=np.float64)

    tetra_faces = np.asarray([
        [0, 2, 1],
        [0, 1, 3],
        [0, 3, 2],
        [1, 2, 3],
    ], dtype=np.int32)

    # Calculate the original Euler characteristic.
    original_euler = len(tetra_vertices) - len(build_connectivity(
        tetra_faces, len(tetra_vertices)
    )[0]) + len(tetra_faces)

    # Test one subdivision level.
    vertices_1, faces_1 = loop_subdivide(tetra_vertices, tetra_faces, 1)

    # Each original face must produce exactly four new faces.
    assert len(faces_1) == 4 * len(tetra_faces)

    # Check that the Euler characteristic has not changed.
    edge_count_1 = len(build_connectivity(faces_1, len(vertices_1))[0])
    assert len(vertices_1) - edge_count_1 + len(faces_1) == original_euler

    # A subdivided tetrahedron should still have no boundary edges.
    assert len(build_connectivity(faces_1, len(vertices_1))[2]) == 0

    # Test two subdivision levels.
    vertices_2, faces_2 = loop_subdivide(tetra_vertices, tetra_faces, 2)

    # After two levels, each original face produces 4 * 4 = 16 faces.
    assert len(faces_2) == 16 * len(tetra_faces)

    edge_count_2 = len(build_connectivity(faces_2, len(vertices_2))[0])
    assert len(vertices_2) - edge_count_2 + len(faces_2) == original_euler

    assert len(build_connectivity(faces_2, len(vertices_2))[2]) == 0

    # Create an open square made from two triangles.
    open_vertices = np.asarray([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ])

    open_faces = np.asarray([
        [0, 1, 2],
        [0, 2, 3]
    ], dtype=np.int32)

    # Subdivide the open mesh and verify its boundary still exists.
    open_v1, open_f1 = loop_subdivide(open_vertices, open_faces, 1)

    assert len(open_f1) == 4 * len(open_faces)

    _, _, boundary_edges, _ = build_connectivity(open_f1, len(open_v1))
    assert len(boundary_edges) > 0

    print("All Loop subdivision sanity tests passed.")


# Run tests when this file is executed directly.
# Importing this file from another Python file will not automatically run tests.
if __name__ == "__main__":
    run_sanity_tests()
