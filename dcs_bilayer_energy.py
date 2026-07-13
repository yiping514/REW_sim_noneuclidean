"""Faithful JAX port of the C++ two-layer DCS energy (PSM2025_mpg), pinned to source.

Per face, per layer L in {bottom, top}, t = h_total:
  prefac1 = 0.5*Y*nu/(1-nu^2) = alpha/2   (MaterialProperties.hpp getStVenantFactor1)
  prefac2 = 0.5*Y/(1+nu)      = beta       (getStVenantFactor2)
  area_L  = 0.5*sqrt(det(a_rest_L))        (EnergyHelper_Parametric.hpp:33)
  S = a_rest_L^{-1} a_cur - I              (stretching strain)
  B = a_rest_L^{-1} (secondFF - bform_rest)(bending strain; bform_rest=0 for flat rest)
  h_aa = t/8 ; h_bb = t^3/24 ; h_ab = (+1 bottom / -1 top) * t^2/8   (EnergyHelper:427-438)
  stretch_L = h_aa*(prefac1*tr(S)^2 + prefac2*tr(S^2))*area_L        (evaluateMaterialNorm:148)
  bend_L    = h_bb*(prefac1*tr(B)^2 + prefac2*tr(B^2))*area_L
  mixed_L   = h_ab*(prefac1*tr(S)*tr(B) + prefac2*tr(S*B))*area_L    (mixed norm:355)
E = sum_faces sum_{L in bot,top} (stretch + bend + mixed)            (CombinedOperator:153-208)

secondFF(V, theta) is dcs_bending.second_fundamental_form (validated vs analytic cylinder).
a_cur is dcs_bending.first_fundamental_form_edgebasis (same edge basis e1=v0-v2, e2=v1-v0).
a_bot/a_top/bform must be pre-mapped into that basis (M = [[0,-1],[1,-1]]).
"""
import jax.numpy as jnp
from psm_jax2.dcs_bending import (second_fundamental_form, first_fundamental_form_edgebasis)
from psm_jax2.operators import _inv_2x2, _det_2x2


def _tr(M):                      # tr(M)
    return M[..., 0, 0] + M[..., 1, 1]


def _tr_MM(M):                   # tr(M @ M), valid for non-symmetric 2x2
    return M[..., 0, 0] ** 2 + 2.0 * M[..., 0, 1] * M[..., 1, 0] + M[..., 1, 1] ** 2


def _tr_AB(A, B):                # tr(A @ B)
    return (A[..., 0, 0] * B[..., 0, 0] + A[..., 0, 1] * B[..., 1, 0]
            + A[..., 1, 0] * B[..., 0, 1] + A[..., 1, 1] * B[..., 1, 1])


def _layer(a_cur, sff, bform, a_rest, p1, p2, t, sign_ab):
    ainv = _inv_2x2(a_rest)
    eye = jnp.broadcast_to(jnp.eye(2, dtype=a_cur.dtype), a_cur.shape)
    S = jnp.einsum("nij,njk->nik", ainv, a_cur) - eye
    B = jnp.einsum("nij,njk->nik", ainv, sff - bform)
    area = 0.5 * jnp.sqrt(jnp.maximum(_det_2x2(a_rest), 0.0))
    h_aa = t / 8.0
    h_bb = t ** 3 / 24.0
    h_ab = sign_ab * t ** 2 / 8.0
    trS, trB = _tr(S), _tr(B)
    stretch = h_aa * (p1 * trS ** 2 + p2 * _tr_MM(S)) * area
    bend = h_bb * (p1 * trB ** 2 + p2 * _tr_MM(B)) * area
    mixed = h_ab * (p1 * trS * trB + p2 * _tr_AB(S, B)) * area
    return stretch, bend, mixed


def energy_components(V_cur, theta, F, face_edges, a_bot, a_top, bform, Y, nu, t):
    """Return the 6 C++ energy components (matching *_energies.dat keys) as scalars."""
    p1 = 0.5 * Y * nu / (1.0 - nu * nu)
    p2 = 0.5 * Y / (1.0 + nu)
    a_cur = first_fundamental_form_edgebasis(V_cur, F)
    sff = second_fundamental_form(V_cur, F, theta, face_edges)
    sb, bb, mb = _layer(a_cur, sff, bform, a_bot, p1, p2, t, +1.0)
    st, bt, mt = _layer(a_cur, sff, bform, a_top, p1, p2, t, -1.0)
    return dict(bottomstretching_aa=jnp.sum(sb), bottombending_bb=jnp.sum(bb),
                bottommixed_ab=jnp.sum(mb), topstretching_aa=jnp.sum(st),
                topbending_bb=jnp.sum(bt), topmixed_ab=jnp.sum(mt))


def total_energy(V_cur, theta, F, face_edges, a_bot, a_top, bform, Y, nu, t):
    c = energy_components(V_cur, theta, F, face_edges, a_bot, a_top, bform, Y, nu, t)
    return sum(c.values())


# ===========================================================================
# Faithful C++ director parameterization: alpha_i = 0.5*theta_geom(V) + sign_i*phi_i
# (CreateExtendedTriangleInfos.hpp:82-94,178-181,228-236; ExtendedTriangleInfo.hpp:84,242)
# phi (per edge) is the FREE director DOF; theta_geom is the geometric dihedral from V;
# sign_i = +1 if this face is edge_face_a of the edge else -1 (antisymmetric across an edge).
# ===========================================================================
import numpy as np
from psm_jax2.dcs_bending import build_face_edges


def build_geom_topology(F, edges):
    """Return (face_edges (n_F,3) global edge idx, signs (n_F,3) +-1)."""
    fe = np.asarray(build_face_edges(F, edges))
    fa = np.asarray(edges.edge_face_a)
    fidx = np.arange(np.asarray(F).shape[0])[:, None]
    signs = np.where(fa[fe] == fidx, 1.0, -1.0)
    return jnp.asarray(fe), jnp.asarray(signs)


def edge_dirs(F, edges):
    """Per-edge (va, vb) oriented as edge_face_a's CCW edge, so theta's signT is CONSISTENT
    with the sign_i array (both keyed on edge_face_a) -> physical, C++-matching secondFF."""
    Fnp = np.asarray(F); fa = np.asarray(edges.edge_face_a)
    ev0 = np.asarray(edges.edge_v0); ev1 = np.asarray(edges.edge_v1); Ffa = Fnp[fa]
    ccw = (((Ffa[:, 0] == ev0) & (Ffa[:, 1] == ev1)) | ((Ffa[:, 1] == ev0) & (Ffa[:, 2] == ev1))
           | ((Ffa[:, 2] == ev0) & (Ffa[:, 0] == ev1)))
    return jnp.asarray(np.where(ccw, ev0, ev1)), jnp.asarray(np.where(ccw, ev1, ev0))


def geometric_theta(V, F, edges, va, vb):
    """Per-edge signed geometric dihedral theta = 2*signT*atan2(|na-nb|,|na+nb|); 0 on boundary.
    evec (va->vb) is oriented as edge_face_a's CCW edge (see edge_dirs)."""
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = jnp.cross(v1 - v0, v2 - v1)                  # face normal ~ cross(e2,e0)
    fn = fn / (jnp.sqrt(jnp.sum(fn ** 2, axis=1, keepdims=True)) + 1e-30)
    fa = np.asarray(edges.edge_face_a); fb = np.asarray(edges.edge_face_b)
    inter = np.asarray(edges.is_interior)
    na = fn[jnp.asarray(fa)]
    nb = fn[jnp.asarray(np.maximum(fb, 0))]
    evec = V[vb] - V[va]                              # face_a CCW edge direction
    signT = jnp.sign(jnp.sum(jnp.cross(na, nb) * evec, axis=1) + 1e-300)
    nd = jnp.sqrt(jnp.sum((na - nb) ** 2, axis=1) + 1e-24)   # safe norms (differentiable at flat)
    ns = jnp.sqrt(jnp.sum((na + nb) ** 2, axis=1) + 1e-24)
    theta = 2.0 * signT * jnp.arctan2(nd, ns)
    theta = jnp.where(jnp.asarray(inter), theta, 0.0)
    return _THETA_SIGN * theta


def total_energy_VPhi(V, phi, F, edges, fe, signs, va, vb, a_bot, a_top, bform, Y, nu, t):
    """Augmented two-layer DCS energy E(V, phi): theta_geom is computed FROM V (so grad flows
    through it), then alpha = 0.5*theta_geom(V) + sign*phi. Minimize over concat(V.ravel(), phi).
    va, vb = edge_dirs(F, edges) (face_a-consistent edge orientation)."""
    theta_geom = geometric_theta(V, F, edges, va, vb)
    c = components_phi(V, phi, F, theta_geom, fe, signs, a_bot, a_top, bform, Y, nu, t)
    return sum(c.values())


_THETA_SIGN = +1.0  # with edge_dirs (face_a-consistent evec), +1 reproduces the C++ per-face
                    # secondFF to 0.8% (fit_phi_test.py). (-1 was a band-aid for the old inconsistent evec.)


def _secondff_from_alpha(V, F, alpha):
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e0, e1, e2 = v2 - v1, v0 - v2, v1 - v0
    twoA = jnp.linalg.norm(jnp.cross(e2, e0), axis=1)
    h0 = twoA / jnp.linalg.norm(e0, axis=1)
    h1 = twoA / jnp.linalg.norm(e1, axis=1)
    h2 = twoA / jnp.linalg.norm(e2, axis=1)
    sa0, sa1, sa2 = jnp.sin(alpha[:, 0]), jnp.sin(alpha[:, 1]), jnp.sin(alpha[:, 2])
    n2e1 = h2 * sa2; n0e1 = -h0 * sa0; n0e2 = -n0e1; n1e2 = -h1 * sa1
    b11 = 2.0 * (n0e1 - n2e1); b12 = -2.0 * n0e1; b22 = 2.0 * (n1e2 - n0e2)
    return jnp.stack([jnp.stack([b11, b12], -1), jnp.stack([b12, b22], -1)], -2)


def components_phi(V_cur, phi, F, theta_geom, fe, signs, a_bot, a_top, bform, Y, nu, t):
    """6 energy components with the faithful alpha = 0.5*theta_geom + sign*phi parameterization."""
    p1 = 0.5 * Y * nu / (1.0 - nu * nu)
    p2 = 0.5 * Y / (1.0 + nu)
    alpha = 0.5 * theta_geom[fe] + signs * phi[fe]
    a_cur = first_fundamental_form_edgebasis(V_cur, F)
    sff = _secondff_from_alpha(V_cur, F, alpha)
    sb, bb, mb = _layer(a_cur, sff, bform, a_bot, p1, p2, t, +1.0)
    st, bt, mt = _layer(a_cur, sff, bform, a_top, p1, p2, t, -1.0)
    return dict(bottomstretching_aa=jnp.sum(sb), bottombending_bb=jnp.sum(bb),
                bottommixed_ab=jnp.sum(mb), topstretching_aa=jnp.sum(st),
                topbending_bb=jnp.sum(bt), topmixed_ab=jnp.sum(mt))


def total_phi(V_cur, phi, F, theta_geom, fe, signs, a_bot, a_top, bform, Y, nu, t):
    return sum(components_phi(V_cur, phi, F, theta_geom, fe, signs, a_bot, a_top, bform, Y, nu, t).values())
