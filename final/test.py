import numpy as np
from subdivision import loop_subdivide

vertices = np.array([
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0]
], dtype=float)

faces = np.array([
    [0, 1, 2],
    [0, 2, 3]
])

for level in range(4):
    new_vertices, new_faces = loop_subdivide(
        vertices, faces, level
    )

    print("Level:", level)
    print("Vertices:", len(new_vertices))
    print("Faces:", len(new_faces))
    print()
