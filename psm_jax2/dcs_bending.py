"""B-op-heavy step 1: the DCS per-face second fundamental form from
(vertices, per-edge director θ), ported from the C++ ExtendedTriangleInfo.

Convention (verified: flat rest φ=0, dumped flat directors all 0):
  face-local edges (edge i opposite vertex i):
     e0 = v2-v1, e1 = v0-v2, e2 = v1-v0
  face_normal = (e2 x e0)/|.|,  2A = |e2 x e0|,  height_i = 2A/|e_i|
  director θ_e per edge (shared by 2 faces) ≈ the inter-face dihedral angle;
  α_i = ½θ_i + sign_i·φ_i, with φ_i=0 for a flat rest plate ⇒ α_i = ½θ_i.
  n_i·e_j = ±height_i·sin(α_i):
     n2·e1 = +h2 sin α2,  n0·e1 = −h0 sin α0,  n0·e2 = −n0·e1,  n1·e2 = −h1 sin α1
  secondFF = [[2(n0·e1−n2·e1), −2 n0·e1],[−2 n0·e1, 2(n1·e2−n0·e2)]]   (edge basis)

This is the full per-face curvature TENSOR (not psm_jax's per-edge scalar). The
director θ is an independent DOF in the C++; here we validate the builder by
feeding it the geometric dihedral of a known shape and checking secondFF = b.
"""
import jax
import jax.numpy as jnp
import numpy as np
from .mesh import compute_triangle_info
from .operators import _dihedral_angles


def build_face_edges(F, edges):
    """Map each face-local edge (opposite vertex i) to its global edge index.

    Returns (n_F, 3) int array: column i = global edge index of the edge opposite
    vertex i of the face (i.e. the (v_{i+1}, v_{i+2}) edge)."""
    F = np.asarray(F)
    ev0 = np.asarray(edges.edge_v0); ev1 = np.asarray(edges.edge_v1)
    key = {}
    for e, (a, b) in enumerate(zip(ev0, ev1)):
        key[(min(a, b), max(a, b))] = e
    out = np.zeros((len(F), 3), dtype=np.int64)
    for f, (a, b, c) in enumerate(F):
        opp = [(b, c), (c, a), (a, b)]          # edge opposite v0, v1, v2
        for i, (p, q) in enumerate(opp):
            out[f, i] = key[(min(p, q), max(p, q))]
    return jnp.asarray(out)


def second_fundamental_form(V, F, theta_edge, face_edges, phi_edge=None):
    """Per-face second fundamental form (n_F, 2, 2) in the edge basis.

    theta_edge: (n_edges,) director DOF.  face_edges: (n_F,3) from build_face_edges.
    phi_edge: (n_edges,) rest angle (default 0 = flat rest)."""
    v0 = V[F[:, 0]]; v1 = V[F[:, 1]]; v2 = V[F[:, 2]]
    e0 = v2 - v1; e1 = v0 - v2; e2 = v1 - v0
    cross = jnp.cross(e2, e0)
    twoA = jnp.linalg.norm(cross, axis=1)
    len0 = jnp.linalg.norm(e0, axis=1); len1 = jnp.linalg.norm(e1, axis=1); len2 = jnp.linalg.norm(e2, axis=1)
    h0 = twoA / len0; h1 = twoA / len1; h2 = twoA / len2

    th = theta_edge[face_edges]                  # (n_F, 3): θ for local edges 0,1,2
    if phi_edge is None:
        alpha = 0.5 * th
    else:
        alpha = 0.5 * th + phi_edge[face_edges]
    sa0 = jnp.sin(alpha[:, 0]); sa1 = jnp.sin(alpha[:, 1]); sa2 = jnp.sin(alpha[:, 2])

    n2_dot_e1 = +h2 * sa2
    n0_dot_e1 = -h0 * sa0
    n0_dot_e2 = -n0_dot_e1
    n1_dot_e2 = -h1 * sa1

    b11 = 2.0 * (n0_dot_e1 - n2_dot_e1)
    b12 = -2.0 * n0_dot_e1
    b22 = 2.0 * (n1_dot_e2 - n0_dot_e2)
    return jnp.stack([jnp.stack([b11, b12], -1), jnp.stack([b12, b22], -1)], -2)


def first_fundamental_form_edgebasis(V, F):
    v0 = V[F[:, 0]]; v1 = V[F[:, 1]]; v2 = V[F[:, 2]]
    e1 = v0 - v2; e2 = v1 - v0
    a11 = jnp.einsum("ni,ni->n", e1, e1); a12 = jnp.einsum("ni,ni->n", e1, e2); a22 = jnp.einsum("ni,ni->n", e2, e2)
    return jnp.stack([jnp.stack([a11, a12], -1), jnp.stack([a12, a22], -1)], -2)


# --------------------------------------------------------------------------
# DCS bilayer energy (reduced a_avg + b_r formulation, full-tensor bending)
# --------------------------------------------------------------------------
from .operators import (stretching_energy, bilayer_metrics_to_avg_and_b,
                        _inv_2x2, _det_2x2, _elastic_norm_sq)


def bending_energy_dcs(V, theta, F, face_edges, b_r, a_avg, Y, nu, h,
                       bend_prefac=None):
    """DCS bending energy: elastic norm of the shape-operator difference
    S = a_avg⁻¹·(secondFF(V,θ) − b_r), prefactor h³/48 (van Rees bending)."""
    b_cur = second_fundamental_form(V, F, theta, face_edges)
    S = jnp.einsum("nij,njk->nik", _inv_2x2(a_avg), (b_cur - b_r))
    alpha = Y * nu / (1.0 - nu * nu)
    beta = Y / (2.0 * (1.0 + nu))
    norm_sq = _elastic_norm_sq(S, alpha, beta)
    pref = (h ** 3 / 48.0) if bend_prefac is None else bend_prefac
    sqrt_det = jnp.sqrt(jnp.maximum(_det_2x2(a_avg), 0.0))
    return jnp.sum(pref * norm_sq * sqrt_det)


def total_energy_bilayer_dcs(V, theta, V_rest, F, a_bot, a_top, edges,
                             face_edges, Y, nu, h, bend_prefac=None):
    """[DEPRECATED — free-director form] With θ a free DOF the bending energy
    ‖secondFF(θ)−b_r‖² is satisfiable on a FLAT plate (secondFF depends on θ, not
    V's curvature) → no V↔θ coupling → minimization collapses to flat. The C++
    couples them via the two-layer through-thickness offset (a_layer = a_mid ±
    h·b); that coupling is NOT in this reduced form. Use the conforming form
    below, or implement the two-layer offset for the true free-director model."""
    a_avg, b_r = bilayer_metrics_to_avg_and_b(a_bot, a_top, h)
    E_s = stretching_energy(V, V_rest, F, a_avg, Y, nu, h)
    E_b = bending_energy_dcs(V, theta, F, face_edges, b_r, a_avg, Y, nu, h, bend_prefac)
    return E_s + E_b


def total_energy_bilayer_dcs_conforming(V, V_rest, F, a_bot, a_top, edges,
                                        face_edges, Y, nu, h, bend_prefac=None):
    """Conforming-director DCS bilayer energy: θ = the geometric dihedral of V
    (computed internally), so the full-TENSOR secondFF is a function of V only —
    no phantom DOF. Minimize over V (use solver.minimize_vertices).

    Validated: recovers the analytic Timoshenko cylinder to κ=1.00× (vs the
    vertex-only scalar hinge's 0.50×). On the localized compare/ strip it gives
    ~the same as B-op-lite — that residual is NOT the operator (see
    PHASE_B_HEAVY_RESULTS.md: the strip is near-buckling-hypersensitive and the
    turning metric is unreliable; the C++ turning itself goes 14°→712° under
    refinement while z-span stays ~10 mm)."""
    from .mesh import compute_triangle_info
    a_avg, b_r = bilayer_metrics_to_avg_and_b(a_bot, a_top, h)
    info = compute_triangle_info(V, F)
    theta = _dihedral_angles(V, edges, info.normal)
    E_s = stretching_energy(V, V_rest, F, a_avg, Y, nu, h)
    E_b = bending_energy_dcs(V, theta, F, face_edges, b_r, a_avg, Y, nu, h, bend_prefac)
    return E_s + E_b


def minimize_V_theta(energy_fn, V_init, theta_init, max_iter=4000,
                     gtol=1e-8, ftol=1e-14):
    """Minimize energy_fn(V, theta) over the augmented (vertices + edge
    directors) state via scipy L-BFGS-B with jax.grad. energy_fn must take
    (V, theta) and return a scalar."""
    from scipy.optimize import minimize as _scipy_min
    nV = V_init.shape[0]
    shapeV = V_init.shape
    nE = theta_init.shape[0]
    grad_fn = jax.jit(jax.grad(lambda V, th: energy_fn(V, th), argnums=(0, 1)))
    e_jit = jax.jit(energy_fn)

    def split(x):
        V = jnp.asarray(x[:nV * 3]).reshape(shapeV)
        th = jnp.asarray(x[nV * 3:])
        return V, th

    def f_and_g(x):
        V, th = split(x)
        E = float(e_jit(V, th))
        gV, gth = grad_fn(V, th)
        g = np.concatenate([np.asarray(gV).reshape(-1), np.asarray(gth)])
        return E, g

    x0 = np.concatenate([np.asarray(V_init).reshape(-1), np.asarray(theta_init)])
    res = _scipy_min(f_and_g, x0, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=max_iter, gtol=gtol, ftol=ftol))
    V, th = split(res.x)
    info = dict(fun=float(res.fun),
                gnorm=float(np.linalg.norm(res.jac)) if res.jac is not None else np.nan,
                nit=int(res.nit), success=bool(res.success))
    return np.asarray(V), np.asarray(th), info
