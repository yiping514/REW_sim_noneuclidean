"""Energy operators for the JAX PSM2025 rewrite — the elastic shell physics.

============================================================================
WHAT THIS FILE DOES
============================================================================

A non-Euclidean shell has two competing elastic energies:

  STRETCHING (∝ h)         How much does the current first fundamental form
                           a_c (intrinsic distances on the surface) deviate
                           from the prescribed rest a_r?  Stretching the
                           midsurface costs energy.

  BENDING    (∝ h³)        How much does the current second fundamental form
                           b_c (extrinsic curvature) deviate from the
                           prescribed rest b_r?  Bending the midsurface
                           also costs energy, but with h³ scaling — much
                           softer for thin plates.

The plate finds its equilibrium by minimizing the SUM of these two energies
over its vertex positions.  When (a_r, b_r) come from a *prescribed growth
metric* (multi-pass plastic deformation in our English-wheel context),
the equilibrium shape is the deformed sheet at rest.

Paper Eq. (1) — monolayer non-Euclidean shell energy density:

    E_ML = (1/2) ∫_U [ (h/4)  ‖ a_r⁻¹ a_c − I ‖²_e
                     + (h³/12) ‖ a_r⁻¹ (b_c − b_r) ‖²_e ] √det(a_r) dx dy

where U is the (flat) parameter domain (x, y), and √det(a_r) dx dy is the
"grown" rest 3-D area element.

Elastic energy norm (paper):
    ‖A‖²_e = α · Tr²(A) + 2β · Tr(A²)
    α      = Y · ν / (1 − ν²)        ← lateral / Poisson contribution
    β      = Y / (2 · (1 + ν))       ← shear contribution
(Y = Young's modulus, ν = Poisson ratio.  These are 2-D plane-stress
Lamé-style coefficients — the analog of (λ, μ) in 3-D.)

============================================================================
DISCRETE FORM
============================================================================

We discretize the midsurface as a triangle mesh.

Stretching, per face T (constant a_c per triangle = constant-strain triangle):
    E_s_T = (1/2) · (h/4) · ‖a_r⁻¹ a_c − I‖²_e · √det(a_r) · A_param(T)
          = (h/16) · ‖...‖²_e · √det(a_r)
where A_param(T) = 1/2 (each rest triangle is parameterized as a unit
2-simplex in (e_1, e_2) coordinates, which has area 1/2).

Bending — Grinspun-Hirani-Desbrun 2003 dihedral form, per interior edge e:
    E_b_e = (k_b · L_e² / A_e^dual) · (θ_e − θ_e^{rest})²
    k_b   = Y h³ / (12 (1 − ν²))     ← Kirchhoff plate bending modulus
    L_e   = rest edge length
    A_e^dual = (A_face_a + A_face_b) / 3
    θ_e   = current signed dihedral angle between the two adjacent face
            normals
    θ_e^{rest} = prescribed rest dihedral.  0 for unflexed plate; nonzero
            when there's a rest curvature (e.g. from a bilayer growth
            asymmetry).

Why dihedral DEC (not Tamstorf-Grinspun mid-edge directors like the C++):
the dihedral form is GREAT for autodiff (smooth in vertex positions, no
hidden constraints, no scalar DOF on edges to manage), at the cost of a
known mesh-dependence on irregular triangulations (see VIZ_INDEX.md and
test_6E_bilayer_timoshenko.py — the integrated bending Σ θ matches the
prescribed b_r to ~5%, but local cylinder fits show parity-induced
corrugation).  For our use case (forward sim + inverse design through
gradients) the autodiff-friendliness wins.

============================================================================
BILAYER EXTENSION (Phase 6.E)
============================================================================

A bilayer (a_r1, a_r2) reduces to the equivalent monolayer with:
    a_r_avg = (a_r1 + a_r2) / 2          (used in the stretching kernel)
    b_r     = (3 / (4h)) · (a_r1 - a_r2) (per-face rest second-FF — Paper Eq. 4)

Per edge:
    θ_e^{rest} = L_e · t̂_⊥^⊤ b_r t̂_⊥
where t̂_⊥ is the perpendicular-to-edge direction in the rest tangent plane.
This is the smooth-to-discrete limit of the rest dihedral on a surface with
the prescribed second fundamental form.

============================================================================
"""
from __future__ import annotations
from typing import NamedTuple
import jax
import jax.numpy as jnp

from .mesh import compute_triangle_info, first_fundamental_form


# --------------------------------------------------------------------------
# 2x2 helpers
# --------------------------------------------------------------------------

def _elastic_norm_sq(A: jax.Array, alpha: float, beta: float) -> jax.Array:
    """Elastic energy norm: ‖A‖²_e = α Tr²(A) + 2β Tr(A²) on a 2×2 tensor.

    For a symmetric A this reduces nicely to:
      tr(A)   = A_00 + A_11
      tr(A²)  = A_00² + A_11² + 2·A_01·A_10
                        ↑ for symmetric A, A_01 = A_10, so this is 2 A_01²
    The function works for arbitrary leading-axis shape (so .., 2, 2 →
    we get a per-face scalar back).

    Why this norm: it's the natural quadratic form for plane-stress 2-D
    elasticity, and reduces to the standard linear elastic energy density
    when A is the small in-plane strain.  α and β are the 2-D Lamé-style
    coefficients (see file docstring).
    """
    # Trace of A — a per-face scalar from each (2,2) slice.
    tr = A[..., 0, 0] + A[..., 1, 1]
    # Trace of A² — for symmetric A this is the sum of squared entries
    # with the off-diagonal counted twice.  The formula below works for
    # any 2×2 (it computes tr(A·A) = A_ij · A_ji directly).
    tr_a_sq = (A[..., 0, 0] ** 2 + A[..., 1, 1] ** 2
               + 2.0 * A[..., 0, 1] * A[..., 1, 0])
    return alpha * tr * tr + 2.0 * beta * tr_a_sq


def _inv_2x2(A: jax.Array) -> jax.Array:
    a = A[..., 0, 0]; b = A[..., 0, 1]
    c = A[..., 1, 0]; d = A[..., 1, 1]
    det = a * d - b * c
    safe = jnp.where(jnp.abs(det) > 0, det, 1.0)
    inv = jnp.stack([
        jnp.stack([d, -b], axis=-1),
        jnp.stack([-c, a], axis=-1),
    ], axis=-2) / safe[..., None, None]
    return inv


def _det_2x2(A: jax.Array) -> jax.Array:
    return A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]


# --------------------------------------------------------------------------
# Stretching energy (paper Eq. 1, term 1)
# --------------------------------------------------------------------------

def stretching_energy(V_cur: jax.Array,
                      V_rest: jax.Array,
                      F: jax.Array,
                      a_rest: jax.Array,
                      Y: float,
                      nu: float,
                      h: float) -> jax.Array:
    """Total stretching elastic energy on the mesh.

    Args:
        V_cur:  (n_pts, 3) current vertex positions (the optimization variable)
        V_rest: (n_pts, 3) initial (pre-growth) rest vertex positions; defines
                the parameter domain. For a fresh simulation V_rest == initial V.
        F:      (n_faces, 3)
        a_rest: (n_faces, 2, 2) rest first fundamental form (post-growth)
        Y, nu, h: uniform Young's modulus, Poisson ratio, thickness

    Returns:
        scalar total stretching energy (jit-friendly).
    """
    # Per-face geometric info from current and rest configs.
    # info_cur.{e0,e1,e2,normal,area} are 3-D quantities computed from
    # the input vertex positions; first_fundamental_form takes the dot
    # products to give the metric in the local (e_1, e_2) basis.
    info_cur = compute_triangle_info(V_cur, F)
    info_rest = compute_triangle_info(V_rest, F)
    a_cur = first_fundamental_form(info_cur)        # (n_F, 2, 2) symmetric

    # Argument to the elastic norm:  a_r⁻¹ · a_c − I
    # In the smooth limit this is twice the small in-plane Green-Lagrange
    # strain when a_r is close to a_c (no growth) — so this expression
    # quadratically penalizes the difference between the current and
    # prescribed metrics.
    A_diff = jnp.einsum("nij,njk->nik", _inv_2x2(a_rest), a_cur)
    eye = jnp.broadcast_to(jnp.eye(2), A_diff.shape)
    A_diff = A_diff - eye

    # 2-D Lamé-style coefficients.
    alpha = Y * nu / (1.0 - nu * nu)
    beta = Y / (2.0 * (1.0 + nu))
    # Energy norm squared, per face.
    norm_sq = _elastic_norm_sq(A_diff, alpha, beta)  # (n_F,)

    # Per paper Eq. 1, the integrand is (1/2) * (h/4) * ‖...‖² · √det(a_r)
    # integrated over the parameter domain. With (e_1, e_2) as parameter
    # basis (each triangle = unit 2-simplex of parameter area 1/2), we get:
    #   E_T = (1/2) · (h/4) · ‖...‖² · √det(a_r) · (1/2)
    #       = (h/16) · ‖...‖² · √det(a_r)
    # Note info_rest is unused here for the energy itself — it's only for
    # consistency with bending energy's per-edge dual area. We keep the
    # info_rest computation in case future growth conventions need it.
    _ = info_rest  # silence unused warning
    sqrt_det_ar = jnp.sqrt(jnp.maximum(_det_2x2(a_rest), 0.0))  # (n,)
    return jnp.sum((h / 16.0) * norm_sq * sqrt_det_ar)


stretching_energy_jit = jax.jit(stretching_energy, static_argnums=(4, 5, 6))


# --------------------------------------------------------------------------
# Bending energy (Phase 6.D — Grinspun-Hirani-Desbrun dihedral form)
# --------------------------------------------------------------------------

class EdgeTopology(NamedTuple):
    """Per-edge connectivity needed for the dihedral-angle bending operator.

    All arrays index into the rest-mesh's (V, F).

    Fields (each of length n_edges except as noted):
      edge_v0, edge_v1: the two endpoint vertices of the edge
      edge_face_a, edge_face_b: the two faces incident on the edge
        (boundary edges have edge_face_b = -1)
      edge_v_opp_a, edge_v_opp_b: the vertex of each incident face that is
        NOT on the edge (the "opposite" vertex)
      is_interior: bool, True if both incident faces exist
      rest_length: ‖V_rest[edge_v1] − V_rest[edge_v0]‖
      rest_dual_area: A_e^rest = (area_a + area_b) / 3 (Voronoi dual area
        commonly used in DEC; the (1/3) makes the bending stiffness map
        cleanly to continuum h³/12 modulus when the mesh is regular).
    """
    edge_v0: jax.Array
    edge_v1: jax.Array
    edge_face_a: jax.Array
    edge_face_b: jax.Array
    edge_v_opp_a: jax.Array
    edge_v_opp_b: jax.Array
    is_interior: jax.Array
    rest_length: jax.Array
    rest_dual_area: jax.Array


def build_edge_topology(V_rest: jax.Array, F: jax.Array) -> EdgeTopology:
    """Build the per-edge connectivity from rest mesh.

    Pure NumPy under the hood (called once at setup; not in the hot path).
    Returns JAX arrays for use in the energy kernel.
    """
    import numpy as np
    F_np = np.asarray(F)
    V_np = np.asarray(V_rest)
    n_F = F_np.shape[0]

    # Build a dict: undirected edge (min, max) → list of (face, opp_vertex)
    edge_dict: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for fi in range(n_F):
        v = F_np[fi]
        for i in range(3):
            a, b = int(v[i]), int(v[(i + 1) % 3])
            opp = int(v[(i + 2) % 3])
            key = (a, b) if a < b else (b, a)
            edge_dict.setdefault(key, []).append((fi, opp))

    # Pack into arrays
    edges = sorted(edge_dict.keys())
    n_edges = len(edges)
    edge_v0 = np.zeros(n_edges, dtype=np.int32)
    edge_v1 = np.zeros(n_edges, dtype=np.int32)
    edge_face_a = np.zeros(n_edges, dtype=np.int32)
    edge_face_b = np.full(n_edges, -1, dtype=np.int32)
    edge_v_opp_a = np.zeros(n_edges, dtype=np.int32)
    edge_v_opp_b = np.zeros(n_edges, dtype=np.int32)
    is_interior = np.zeros(n_edges, dtype=bool)
    for i, (a, b) in enumerate(edges):
        incident = edge_dict[(a, b)]
        edge_v0[i] = a; edge_v1[i] = b
        edge_face_a[i] = incident[0][0]
        edge_v_opp_a[i] = incident[0][1]
        if len(incident) >= 2:
            edge_face_b[i] = incident[1][0]
            edge_v_opp_b[i] = incident[1][1]
            is_interior[i] = True
        else:
            edge_v_opp_b[i] = incident[0][1]  # placeholder; not used on boundary

    # Rest length and dual area
    e_vec = V_np[edge_v1] - V_np[edge_v0]
    rest_length = np.linalg.norm(e_vec, axis=1)

    # Per-face area (rest)
    e1 = V_np[F_np[:, 0]] - V_np[F_np[:, 2]]
    e2 = V_np[F_np[:, 1]] - V_np[F_np[:, 0]]
    face_area_rest = 0.5 * np.linalg.norm(np.cross(e1, e2, axis=1), axis=1)
    area_a = face_area_rest[edge_face_a]
    # For boundary edges, edge_face_b = -1; protect indexing:
    area_b = np.where(edge_face_b >= 0, face_area_rest[np.maximum(edge_face_b, 0)], 0.0)
    rest_dual_area = (area_a + area_b) / 3.0
    # Boundary edges: only count area_a / 3.
    rest_dual_area = np.where(is_interior, rest_dual_area, area_a / 3.0)

    return EdgeTopology(
        edge_v0=jnp.asarray(edge_v0),
        edge_v1=jnp.asarray(edge_v1),
        edge_face_a=jnp.asarray(edge_face_a),
        edge_face_b=jnp.asarray(edge_face_b),
        edge_v_opp_a=jnp.asarray(edge_v_opp_a),
        edge_v_opp_b=jnp.asarray(edge_v_opp_b),
        is_interior=jnp.asarray(is_interior),
        rest_length=jnp.asarray(rest_length),
        rest_dual_area=jnp.asarray(rest_dual_area),
    )


def _dihedral_angles(V: jax.Array, edges: EdgeTopology,
                     face_normals: jax.Array) -> jax.Array:
    """Per-edge dihedral angle θ_e ∈ [-π, π].

    Definition: angle between face_normals[face_a] and face_normals[face_b]
    around the edge axis, signed by the convention that θ > 0 if the edge
    is a "valley" (face_a and face_b form a dihedral < π folding up).

    For boundary edges (edge_face_b == -1), returns 0.

    Uses the numerically stable formula:
        sin θ = (n_a × n_b) · ê_edge
        cos θ = n_a · n_b
        θ = atan2(sin θ, cos θ)
    """
    n_a = face_normals[edges.edge_face_a]
    n_b_safe_idx = jnp.maximum(edges.edge_face_b, 0)  # 0 for boundary; we mask after
    n_b = face_normals[n_b_safe_idx]
    e_vec = V[edges.edge_v1] - V[edges.edge_v0]
    e_unit = e_vec / (jnp.linalg.norm(e_vec, axis=1, keepdims=True) + 1e-30)

    cos_t = jnp.einsum("ni,ni->n", n_a, n_b)
    sin_t = jnp.einsum("ni,ni->n", jnp.cross(n_a, n_b), e_unit)
    theta = jnp.arctan2(sin_t, cos_t)
    return jnp.where(edges.is_interior, theta, 0.0)


def bending_energy_dihedral(V_cur: jax.Array,
                            F: jax.Array,
                            edges: EdgeTopology,
                            theta_rest: jax.Array,
                            Y: float,
                            nu: float,
                            h: float) -> jax.Array:
    """Total bending energy via Grinspun-Hirani-Desbrun 2003 dihedral form.

        E_b = sum_e (k_b · L_e² / A_e) · (θ_e − θ_e^rest)²

    Args:
        V_cur:      (n_pts, 3)
        F:          (n_faces, 3)
        edges:      EdgeTopology built from rest mesh once at setup.
        theta_rest: (n_edges,) prescribed rest dihedral angles. 0 for an
                    unflexed plate; nonzero for prescribed bilayer rest
                    curvature (Phase 6.E uses Gemini's b_r mapping).
        Y, nu, h:   material parameters.

    Returns:
        scalar total bending energy.
    """
    # Per-face current geometry → face normals → per-edge dihedral angles.
    # These are the only quantities depending on V_cur (vertex positions).
    info_cur = compute_triangle_info(V_cur, F)
    theta_cur = _dihedral_angles(V_cur, edges, info_cur.normal)

    # Mismatch between current and prescribed rest dihedrals.  This is what
    # gets squared and summed.
    delta_theta = theta_cur - theta_rest

    # Kirchhoff plate bending modulus
    #     D = Y h³ / (12 (1 - ν²))
    # multiplied by the per-edge weight L_e² / A_e^dual makes the discrete
    # sum consistent with the continuum ∫ D · κ² dA in the smooth-mesh
    # limit (Grinspun-Hirani-Desbrun 2003, §3.3).
    k_b = Y * h ** 3 / (12.0 * (1.0 - nu * nu))

    # Per-edge contribution.  +1e-30 in the denominator protects against a
    # degenerate dual area (shouldn't happen on a sane mesh, but safe).
    per_edge = k_b * (edges.rest_length ** 2 / (edges.rest_dual_area + 1e-30)) \
        * delta_theta ** 2

    # Boundary edges have only one incident face (no dihedral defined),
    # so we zero out their contribution.  is_interior is a per-edge bool
    # mask precomputed in build_edge_topology.
    per_edge = jnp.where(edges.is_interior, per_edge, 0.0)
    return jnp.sum(per_edge)


# --------------------------------------------------------------------------
# Bilayer support (Phase 6.E)
# --------------------------------------------------------------------------
#
# Paper Eq. 3-5 / SI §S1.3: a bilayer with rest metrics (a_r1, a_r2)
# (1 = bottom = "sharp" by our convention, 2 = top = "flat") is energetically
# equivalent to a monolayer with
#       a_r_avg = (a_r1 + a_r2) / 2
#       b_r     = (3 / (4 h)) · (a_r1 - a_r2)         (rest second-FF)
# That reduces "implement bilayer" to (i) feed a_r_avg to the existing
# stretching kernel and (ii) convert per-face b_r to per-edge θ_e^rest, then
# feed it to the existing dihedral bending kernel.
#
# DEC-limit formula for θ_e^rest:
#       θ_e^rest = L_e · t̂_⊥^T · b_r · t̂_⊥
# where t̂_⊥ is the perpendicular-to-edge direction in the rest tangent plane
# (ROTATED 90° from the edge tangent). That direction picks the normal
# curvature responsible for the dihedral fold across the edge — see
# Grinspun-Hirani-Desbrun 2003 §3.3 for the smooth-to-discrete limit.

def bilayer_metrics_to_avg_and_b(a_r_bot: jax.Array,
                                  a_r_top: jax.Array,
                                  h: float) -> tuple[jax.Array, jax.Array]:
    """Map per-face (a_r_bot, a_r_top) → (a_r_avg, b_r), both (n_F, 2, 2).

    Both inputs are first fundamental forms in the per-face local (e1, e2)
    edge basis. Outputs stay in the same basis.
    """
    a_r_avg = 0.5 * (a_r_bot + a_r_top)
    b_r = (3.0 / (4.0 * h)) * (a_r_bot - a_r_top)
    return a_r_avg, b_r


def compute_theta_rest_bilayer(V_rest: jax.Array,
                               F: jax.Array,
                               edges: EdgeTopology,
                               a_r_bot: jax.Array,
                               a_r_top: jax.Array,
                               h: float) -> jax.Array:
    """Build per-edge prescribed rest dihedral angle θ_e^rest from bilayer
    rest metrics, assuming a flat-rest plate (V_rest in xy plane).

    Limitation. On a right-isoceles split mesh (Δx ≠ Δy or parity-alternating
    diagonals), a true smooth cylinder of curvature κ has *non-uniform*
    per-edge dihedrals (alternating (2/3)Δx·κ and (4/3)Δx·κ for y-edges
    depending on which-parity-cell pair). The formula below produces a
    UNIFORM θ_e^rest = L_e · κ_n. The least-squares-compromise minimizer
    therefore **matches the integrated bending Σθ along a row to ~5% but
    the local morphology shows small parity-induced corrugation** that
    pulls a best-fit-cylinder radius down by up to 2×. Σθ-based metrics
    (and any quantity that integrates over a region larger than a cell)
    are physically reliable; per-vertex-position comparison is not. For
    1%-level absolute shape match, use the C++ Tamstorf-Grinspun path
    in `python_bindings/`.

    Steps per face:
      1. b_r_local = (3/4h)(a_r_bot − a_r_top)  in local (e1, e2) basis
      2. Convert to world xy: b_r_world = M^{-T} · b_r_local · M^{-1}
         where M = [e1 | e2] is the 2×2 change-of-basis (xy components of
         the local rest edge vectors).

    Per edge:
      3. Average b_r_world from the two incident faces (boundary edges:
         use only the one face).
      4. Compute the in-plane edge tangent t̂_e (xy unit vector).
      5. Rotate 90°: t̂_⊥ = (-t̂_y, t̂_x).
      6. θ_e^rest = L_e · t̂_⊥^T · b_r_world · t̂_⊥.

    Returns a (n_edges,) array. Boundary edges return 0 (handled by the
    bending kernel anyway).
    """
    # Step 1: local b_r per face
    _, b_r_local = bilayer_metrics_to_avg_and_b(a_r_bot, a_r_top, h)

    # Step 2: convert each b_r_local from local (e1, e2) basis to world xy.
    # Per face, build M = [e1_xy | e2_xy] (2x2).
    e1 = V_rest[F[:, 0]] - V_rest[F[:, 2]]   # (n_F, 3) — but z=0 for flat rest
    e2 = V_rest[F[:, 1]] - V_rest[F[:, 0]]   # (n_F, 3)
    e1_xy = e1[:, :2]                         # (n_F, 2)
    e2_xy = e2[:, :2]                         # (n_F, 2)
    M = jnp.stack([e1_xy, e2_xy], axis=-1)    # (n_F, 2, 2)  columns are e1, e2
    M_inv = _inv_2x2(M)                        # (n_F, 2, 2)
    M_invT = jnp.swapaxes(M_inv, -1, -2)
    # b_world = M^{-T} · b_local · M^{-1}
    b_r_world = jnp.einsum("nij,njk,nkl->nil", M_invT, b_r_local, M_inv)  # (n_F, 2, 2)

    # Step 3: average from the two incident faces (boundary: only face_a).
    b_r_face_a = b_r_world[edges.edge_face_a]
    safe_idx_b = jnp.maximum(edges.edge_face_b, 0)
    b_r_face_b = b_r_world[safe_idx_b]
    b_r_edge = jnp.where(edges.is_interior[:, None, None],
                         0.5 * (b_r_face_a + b_r_face_b),
                         b_r_face_a)

    # Step 4-5: in-plane edge tangent and its perpendicular
    e_vec = V_rest[edges.edge_v1] - V_rest[edges.edge_v0]
    e_xy = e_vec[:, :2]                                    # (n_edges, 2)
    L_e = jnp.linalg.norm(e_xy, axis=1)                    # (n_edges,)
    L_safe = jnp.where(L_e > 0, L_e, 1.0)
    t_hat = e_xy / L_safe[:, None]                          # (n_edges, 2)
    # Perpendicular in xy plane: rotate +90° (counter-clockwise)
    t_perp = jnp.stack([-t_hat[:, 1], t_hat[:, 0]], axis=1)  # (n_edges, 2)

    # Step 6: θ_e^rest = L_e · t_perp^T · b_r_edge · t_perp
    kappa_n = jnp.einsum("ni,nij,nj->n", t_perp, b_r_edge, t_perp)   # (n_edges,)
    theta_rest = L_e * kappa_n                                       # (n_edges,)
    # Mask boundary: 0 (no bending DOF anyway since bending kernel masks too).
    return jnp.where(edges.is_interior, theta_rest, 0.0)


def total_energy_bilayer(V_cur: jax.Array,
                          V_rest: jax.Array,
                          F: jax.Array,
                          a_r_bot: jax.Array,
                          a_r_top: jax.Array,
                          edges: EdgeTopology,
                          Y: float,
                          nu: float,
                          h: float) -> jax.Array:
    """Bilayer total energy — paper Eq. 3-5 reduction to monolayer-equivalent.

    Equivalent to:
        a_r_avg = (a_r_bot + a_r_top) / 2     used in stretching
        b_r     = (3/4h)(a_r_bot - a_r_top)   → per-edge θ_e^rest used in bending
    """
    a_r_avg, _ = bilayer_metrics_to_avg_and_b(a_r_bot, a_r_top, h)
    theta_rest = compute_theta_rest_bilayer(V_rest, F, edges, a_r_bot, a_r_top, h)
    return (stretching_energy(V_cur, V_rest, F, a_r_avg, Y, nu, h)
            + bending_energy_dihedral(V_cur, F, edges, theta_rest, Y, nu, h))


# --------------------------------------------------------------------------
# Combined operator (sum) — monolayer
# --------------------------------------------------------------------------

def total_energy(V_cur: jax.Array,
                 V_rest: jax.Array,
                 F: jax.Array,
                 a_rest: jax.Array,
                 edges: EdgeTopology,
                 theta_rest: jax.Array,
                 Y: float,
                 nu: float,
                 h: float) -> jax.Array:
    return (stretching_energy(V_cur, V_rest, F, a_rest, Y, nu, h)
            + bending_energy_dihedral(V_cur, F, edges, theta_rest, Y, nu, h))
