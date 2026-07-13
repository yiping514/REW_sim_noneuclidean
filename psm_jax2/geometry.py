"""Procedural meshers for the standard PSM2025 validation cases.

Pure NumPy. Produces (V, F) numpy arrays compatible with `meshio` and the
JAX operators in `operators.py`.

The two meshers below avoid any external triangulator (no `triangle`,
no `scipy.spatial.Delaunay`) — important because:
  - scipy's Delaunay can't handle the annular hole (it triangulates over).
  - `triangle` (the libigl wrapper) ties us to a C build.
  - For the standard validation shapes the procedural mesh is uniform and
    high-quality, which makes the dihedral-bending energy well-behaved.

For irregular shapes / external meshes, use meshio + MeshFromArrays — see
io.py.
"""
from __future__ import annotations
import numpy as np


def procedural_annulus(R: float, innerR: float,
                       n_radial: int = 16, n_circ: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Generate (V, F) for an annular disk: innerR ≤ r ≤ R, full revolution.

    The mesh has n_radial+1 rings and n_circ vertices per ring. Each pair of
    adjacent rings is split into 2*n_circ triangles by alternating diagonals.

    Returns:
        V: (n_pts, 3) float64; z = 0 for all vertices.
        F: (n_faces, 3) int32, face → vertex indices in CCW orientation
           (outward normal = +z).
    """
    if innerR <= 0 or innerR >= R:
        raise ValueError(f"need 0 < innerR < R; got innerR={innerR}, R={R}")

    radii = np.linspace(innerR, R, n_radial + 1)         # (n_radial+1,)
    angles = np.linspace(0.0, 2.0 * np.pi, n_circ, endpoint=False)
    cos_t, sin_t = np.cos(angles), np.sin(angles)
    # Vertices: vertex (i, j) is at index i*n_circ + j
    V = np.zeros((len(radii) * n_circ, 3), dtype=np.float64)
    for i, r in enumerate(radii):
        V[i * n_circ:(i + 1) * n_circ, 0] = r * cos_t
        V[i * n_circ:(i + 1) * n_circ, 1] = r * sin_t

    # Faces: between ring i and ring i+1, generate 2*n_circ triangles
    F = []
    for i in range(n_radial):
        for j in range(n_circ):
            j_next = (j + 1) % n_circ
            v00 = i * n_circ + j
            v01 = i * n_circ + j_next
            v10 = (i + 1) * n_circ + j
            v11 = (i + 1) * n_circ + j_next
            # Two triangles per quad. Use diagonals to keep triangles roughly
            # equilateral. Vertex order: CCW so the outward normal is +z.
            F.append([v00, v10, v11])
            F.append([v00, v11, v01])
    F = np.array(F, dtype=np.int32)
    return V, F


def procedural_rectangle(Lx: float, Ly: float,
                         nx: int = 32, ny: int = 32,
                         center: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Generate (V, F) for a rectangular plate of size Lx × Ly.

    Args:
        Lx, Ly: side lengths.
        nx, ny: number of subdivisions along each axis (so the mesh has
                (nx+1)*(ny+1) vertices and 2*nx*ny triangles).
        center: if True, the plate is centered on the origin (x ∈ [-Lx/2, +Lx/2]);
                if False, x ∈ [0, Lx], y ∈ [0, Ly].

    Returns:
        V: (n_pts, 3) float64; z=0
        F: (n_faces, 3) int32, CCW
    """
    xs = np.linspace(0.0, Lx, nx + 1)
    ys = np.linspace(0.0, Ly, ny + 1)
    if center:
        xs -= 0.5 * Lx
        ys -= 0.5 * Ly
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    V = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])

    F = []
    for i in range(nx):
        for j in range(ny):
            v00 = i * (ny + 1) + j
            v01 = i * (ny + 1) + (j + 1)
            v10 = (i + 1) * (ny + 1) + j
            v11 = (i + 1) * (ny + 1) + (j + 1)
            # Diagonal split (i+j) parity for slightly better isotropy
            if (i + j) % 2 == 0:
                F.append([v00, v10, v11])
                F.append([v00, v11, v01])
            else:
                F.append([v00, v10, v01])
                F.append([v01, v10, v11])
    F = np.array(F, dtype=np.int32)
    return V, F
