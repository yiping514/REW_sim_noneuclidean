import jax
import jax.numpy as jnp
import numpy as np

# Basis mapping from C++ a-form/b-form representation to psm_jax2/dcs representation.
M_basis = jnp.array([[0.0, -1.0], [1.0, -1.0]])

def to_jax_basis(a_cpp):
    """Convert a per-face 2x2 C++ metric tensor (F, 2, 2) to the JAX local basis."""
    return jnp.einsum("ki,nkl,lj->nij", M_basis, a_cpp, M_basis)

def _det_2x2(A):
    return A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]

def _inv_2x2(A):
    a = A[..., 0, 0]; b = A[..., 0, 1]
    c = A[..., 1, 0]; d = A[..., 1, 1]
    det = a * d - b * c
    safe = jnp.where(jnp.abs(det) > 1e-15, det, 1.0)
    inv = jnp.stack([
        jnp.stack([d, -b], axis=-1),
        jnp.stack([-c, a], axis=-1),
    ], axis=-2) / safe[..., None, None]
    return inv

def _trace_2x2(A):
    return A[..., 0, 0] + A[..., 1, 1]

def _trace_sq_2x2(A):
    return A[..., 0, 0] ** 2 + A[..., 1, 1] ** 2 + 2.0 * A[..., 0, 1] * A[..., 1, 0]

def _trace_prod_2x2(A, B):
    return A[..., 0, 0] * B[..., 0, 0] + A[..., 0, 1] * B[..., 1, 0] + A[..., 1, 0] * B[..., 0, 1] + A[..., 1, 1] * B[..., 1, 1]

def first_fundamental_form_edgebasis(V, F):
    v0 = V[F[:, 0]]; v1 = V[F[:, 1]]; v2 = V[F[:, 2]]
    e1 = v0 - v2; e2 = v1 - v0
    a11 = jnp.einsum("ni,ni->n", e1, e1)
    a12 = jnp.einsum("ni,ni->n", e1, e2)
    a22 = jnp.einsum("ni,ni->n", e2, e2)
    return jnp.stack([jnp.stack([a11, a12], -1), jnp.stack([a12, a22], -1)], -2)

def second_fundamental_form(V, F, theta_edge, phi_edge, face_edges, edge_face_a):
    v0 = V[F[:, 0]]; v1 = V[F[:, 1]]; v2 = V[F[:, 2]]
    e0 = v2 - v1; e1 = v0 - v2; e2 = v1 - v0
    cross = jnp.cross(e2, e0)
    twoA = jnp.linalg.norm(cross, axis=1)
    len0 = jnp.linalg.norm(e0, axis=1); len1 = jnp.linalg.norm(e1, axis=1); len2 = jnp.linalg.norm(e2, axis=1)
    h0 = twoA / jnp.maximum(len0, 1e-15)
    h1 = twoA / jnp.maximum(len1, 1e-15)
    h2 = twoA / jnp.maximum(len2, 1e-15)

    th = theta_edge[face_edges]  # (n_F, 3)
    ph = phi_edge[face_edges]    # (n_F, 3)
    
    n_faces = F.shape[0]
    face_idx_grid = jnp.arange(n_faces)[:, None]
    f_a = edge_face_a[face_edges]
    sign = jnp.where(face_idx_grid == f_a, 1.0, -1.0)
    
    alpha = 0.5 * th + sign * ph
    sa0 = jnp.sin(alpha[:, 0]); sa1 = jnp.sin(alpha[:, 1]); sa2 = jnp.sin(alpha[:, 2])

    n2_dot_e1 = +h2 * sa2
    n0_dot_e1 = -h0 * sa0
    n0_dot_e2 = -n0_dot_e1
    n1_dot_e2 = -h1 * sa1

    b11 = 2.0 * (n0_dot_e1 - n2_dot_e1)
    b12 = -2.0 * n0_dot_e1
    b22 = 2.0 * (n1_dot_e2 - n0_dot_e2)
    return jnp.stack([jnp.stack([b11, b12], -1), jnp.stack([b12, b22], -1)], -2)

def evaluate_two_layer_dcs_energy(V, phi_edge, F, face_edges, edge_face_a, edges_geom, a_bot_cpp, a_top_cpp, Y, nu, h):
    """Evaluate the exact C++ two-layer DCS energy.
    
    V: (n_vertices, 3) vertex coordinates
    phi_edge: (n_edges,) edge director DOFs (phi)
    F: (n_faces, 3) face vertex indices
    face_edges: (n_faces, 3) edge indices per face-local edge
    edge_face_a: (n_edges,) first incident face index per edge
    edges_geom: EdgeTopology object containing connectivity for dihedral calculation
    a_bot_cpp: (n_faces, 2, 2) bottom layer rest metric in C++ basis
    a_top_cpp: (n_faces, 2, 2) top layer rest metric in C++ basis
    Y, nu, h: uniform Young's modulus, Poisson ratio, thickness
    """
    # 1. Convert rest metrics to JAX basis
    a_bot = to_jax_basis(a_bot_cpp)
    a_top = to_jax_basis(a_top_cpp)
    
    # 2. Midsurface metrics
    a_cur = first_fundamental_form_edgebasis(V, F)
    
    # Slave theta to the geometric dihedral angle of V
    from psm_jax2.mesh import compute_triangle_info
    from psm_jax2.operators import _dihedral_angles
    info = compute_triangle_info(V, F)
    theta_edge = _dihedral_angles(V, edges_geom, info.normal)
    
    b_cur = second_fundamental_form(V, F, theta_edge, phi_edge, face_edges, edge_face_a)
    
    # 3. Lame parameters
    alpha = Y * nu / (1.0 - nu * nu)
    beta = Y / (2.0 * (1.0 + nu))
    
    # helper for one layer
    def compute_layer_energy(a_rest, h_aa, h_bb, h_ab):
        a_rest_inv = _inv_2x2(a_rest)
        
        S = jnp.einsum("nij,njk->nik", a_rest_inv, a_cur) - jnp.eye(2)
        B = jnp.einsum("nij,njk->nik", a_rest_inv, b_cur)
        
        trS = _trace_2x2(S)
        trS2 = _trace_sq_2x2(S)
        trB = _trace_2x2(B)
        trB2 = _trace_sq_2x2(B)
        trSB = _trace_prod_2x2(S, B)
        
        area = 0.5 * jnp.sqrt(jnp.maximum(_det_2x2(a_rest), 0.0))
        
        E_s = h_aa * (0.5 * alpha * trS * trS + beta * trS2) * area
        E_b = h_bb * (0.5 * alpha * trB * trB + beta * trB2) * area
        E_m = h_ab * (0.5 * alpha * trS * trB + beta * trSB) * area
        
        return jnp.sum(E_s + E_b + E_m)
        
    E_bot = compute_layer_energy(a_bot, h / 8.0, h ** 3 / 24.0, h ** 2 / 8.0)
    E_top = compute_layer_energy(a_top, h / 8.0, h ** 3 / 24.0, -h ** 2 / 8.0)
    
    return E_bot + E_top
