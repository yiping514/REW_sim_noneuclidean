"""English-wheel pass — JAX/jit/vmap implementation.

============================================================================
WHAT THIS FILE DOES
============================================================================

For each English-wheel pass we want to convert "the wheel rolled along this
toolpath under this pressure" into a per-face plastic deformation gradient
increment F_inc(face) — an instruction to the bilayer that says "after this
pass, every rest-tangent direction d̂ on this face has been stretched by
the factor (1 + s · d̂_pass(face)·d̂)".

The bilayer interpretation:
- The "sharp" side of the wheel concentrates contact stress and so
  experiences the larger plastic strain magnitude s_sharp.
- The "flat" side experiences a smaller magnitude s_flat = α_bilayer · s_sharp,
  with α_bilayer ∈ [0, 1].
- The asymmetry between layers IS the source of the bilayer rest curvature:
      b_r = (3 / 4h) (a_r1 - a_r2)
  (paper Eq. 4 / SI §S1.3).  More asymmetric → more curvature, hence the
  plate bends.

Per-pass model (Phase 4 design, Gemini-corrected):

       F_inc_layer(face) = I + s_layer(face) · (d̂_rest ⊗ d̂_rest)
                                          ↑ rank-1 outer product
                                          (3 × 3 in 3-D space)

where the per-face strain magnitude is

                              p          contact_a
       s_layer(face) = β · -------- · ------------- · w(d_F)
                            Y_eff      h_thickness

       β            : empirical Hertzian + true-strain prefactor
       p            : contact pressure
       Y_eff        : per-face effective yield stress (depends on hardening)
       contact_a    : along-rolling Hertzian half-length
       h_thickness  : plate thickness
       w(d_F)       : Gaussian smearing weight = exp(-d_F² / 2σ²)
                      where d_F = closest distance from face center to the
                      pass toolpath (in the CURRENT, not rest, configuration)

The per-face rolling direction d̂_rest is computed via the
**current-config-then-pullback** procedure (Gemini correction in Phase 4):
  1. Find the path segment closest to the face centroid in the *current*
     (deformed) mesh.
  2. Project that segment direction onto the current tangent plane.
  3. Pull back to the rest tangent plane via the elastic deformation
     gradient F_el of that face: d̂_rest ∝ F_el⁻¹ · d̂_cur.

The pull-back matters once the plate is no longer flat: the *physical*
direction of the wheel travel (in current 3-D space) maps to a *different*
direction in the parametric (rest) tangent plane, and the bilayer growth
metric is defined in the rest parameterization.

============================================================================
JAX SPECIFICS
============================================================================

- All array operations are pure-functional (no in-place mutation).  This
  is required for autodiff: jax.grad turns the energy/loss function inside
  out, and any side-effecting state would break that.
- The closest-segment-per-face search is `vmap`'d, replacing the Python
  per-face loop in the numpy reference (`python_bindings/english_wheel.py`).
  Resulting kernel is a single GPU-friendly broadcast.
- The whole kernel is `jit`-compatible because the only Python-side branch
  is `if pass_.sharp_is_bottom` — and that's a Python bool, NOT a tracer,
  so jit handles it at trace time.
- `make_pass(pressure=...)` does NOT cast to native float, so `pressure`
  may itself be a JAX tracer.  This is what allows `jax.grad(loss)(pressure)`
  to work — the inverse-design demos in 6.J and 7.C exploit this.

============================================================================
HOW THIS FILE IS USED
============================================================================

Typical autoregressive multi-pass forming loop:

    state = init_plastic_state(V_rest, F)
    V_cur = V_rest
    for path in paths:
        pass_ = make_pass(path, pressure, Y0, contact_a, sigma, h, ...)
        check_sigma_vs_edge(pass_, mean_edge)              # optional safety
        F_b, F_t, s_b, s_t, d_b, d_t = compute_pass_kernel(
            pass_, state, V_cur, hardening='iso', H_iso=...)
        state = update_state_from_pass(state, F_b, F_t, s_b, s_t, d_b, d_t)
        a_bot, a_top = per_layer_metrics(state)
        # ... pass a_bot, a_top to the elastic equilibration step

For inverse-design w.r.t. pass parameters, wrap this in a closure over
`pressure` (or contact_a, etc.), call `equilibrate_jaxopt(...)` to get
V_eq, define your loss, then `jax.grad(loss)(pressure)` works end-to-end.

============================================================================
"""
from __future__ import annotations
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np

from .plasticity import PlasticState, effective_yield


# ----------------------------------------------------------------------------
# EnglishWheelPass — the parameter bundle for one pass
# ----------------------------------------------------------------------------
class EnglishWheelPass(NamedTuple):
    """Single English-wheel pass parameters (immutable JAX-friendly bundle).

    All scalar fields may be Python floats OR JAX tracers — the latter is
    what enables autodiff w.r.t. pass parameters (e.g. `jax.grad(loss)(pressure)`
    in the inverse-design demo).

    Field meanings (paper / Phase 4 design, see findings.md §§4.1-4.5):
        path:            (n_seg+1, 3) array of toolpath waypoints in 3-D
                         world coordinates.  The pass is a piecewise-linear
                         path; each consecutive pair (path[i], path[i+1]) is
                         one segment.
        pressure:        contact pressure between wheel and sheet [Pa].
        Y0:              baseline yield stress (used as denominator in the
                         strain-magnitude formula; modified per-face by
                         hardening into Y_eff).
        contact_a:       Hertzian-like half-length of the contact patch
                         along the rolling direction [m].
        contact_b:       Gaussian half-width σ across the rolling direction
                         [m].  Must satisfy σ ≥ 2 ⟨edge⟩ to avoid mesh
                         aliasing (Phase 4.9 study).
        h:               plate thickness [m].
        beta:            Hertzian + true-strain bundled prefactor.  This is
                         the empirical knob you tune to match measured
                         single-pass deflection in lab data.  Default = 1.0
                         is unphysical for steel (gives 100% strain at
                         realistic pressures); typical calibrated values
                         are 0.01–0.05.
        alpha_bilayer:   ratio of flat-layer plastic strain magnitude to
                         sharp-layer.  ∈ [0, 1]; default 0.3.
        sharp_is_bottom: Python bool selecting which layer of the bilayer
                         is the "sharp" side (more curvature on tool side).
                         Default True.  Plain Python bool, NOT a tracer.
    """
    path: jax.Array            # (n_segments+1, 3) toolpath waypoints
    pressure: float            # contact pressure p [Pa]
    Y0: float                  # baseline yield stress [Pa]
    contact_a: float           # along-rolling half-length [m]
    contact_b: float           # across-rolling half-width = σ [m]
    h: float                   # plate thickness [m]
    beta: float = 1.0          # bundled prefactor (Hertzian + true-strain)
    alpha_bilayer: float = 0.3 # flat-layer / sharp-layer ratio in [0, 1]
    sharp_is_bottom: bool = True


def make_pass(path_xyz, pressure, Y0, contact_a, contact_b, thickness_h,
              beta=1.0, alpha_bilayer=0.3, sharp_is_bottom=True) -> EnglishWheelPass:
    """Build an EnglishWheelPass NamedTuple from raw arguments.

    IMPORTANT: scalar parameters are NOT cast to Python floats.  This is
    deliberate — it lets you use a JAX tracer (e.g. inside jax.grad) for
    pressure or any other scalar.  Casting via float() would break that
    (it raises ConcretizationTypeError on a tracer).

    Only `sharp_is_bottom` IS cast to a Python bool, since it controls a
    branch that needs to be statically known at jit-trace time.
    """
    path = jnp.asarray(path_xyz, dtype=jnp.float64)
    if path.ndim != 2 or path.shape[1] != 3 or path.shape[0] < 2:
        raise ValueError("path_xyz must be (npts, 3) with at least 2 points")
    return EnglishWheelPass(
        path=path,
        pressure=pressure, Y0=Y0,
        contact_a=contact_a, contact_b=contact_b,
        h=thickness_h, beta=beta,
        alpha_bilayer=alpha_bilayer,
        sharp_is_bottom=bool(sharp_is_bottom))


def check_sigma_vs_edge(pass_: EnglishWheelPass, mean_edge_len: float) -> None:
    """Pre-flight: refuse to apply a pass if σ < 2 × mean edge length.

    Why: the σ parameter controls the across-rolling Gaussian envelope of the
    pass's plastic-strain field.  If σ is smaller than ~2 mesh-edge lengths,
    the field changes faster than the mesh can resolve and the resulting
    forward map is *aliased* (mesh-resolution-dependent and non-convex).
    The Phase 4.9 localization study established 2 × ⟨edge⟩ as the empirical
    floor — see findings.md §4.9.

    Either refine the mesh, OR pick a wider σ (= larger contact_b).
    """
    if pass_.contact_b < 2.0 * mean_edge_len:
        raise RuntimeError(
            f"σ/edge violation: σ={pass_.contact_b:.4f} < 2·⟨edge⟩={2*mean_edge_len:.4f}. "
            f"Refusing to apply pass — refine mesh or widen contact patch.")


# ----------------------------------------------------------------------------
# Closest-segment search — vmap'd over faces
# ----------------------------------------------------------------------------
@jax.jit
def _closest_point_on_segments(x, segments_p0, segments_v):
    """For ONE face center x and ALL path segments, return the closest segment
    (its distance, the projection parameter t ∈ [0, 1], and its unit direction).

    Args:
      x:           (3,) face centroid in current 3-D config
      segments_p0: (n_seg, 3) start point of each segment of the toolpath
      segments_v:  (n_seg, 3) segment displacement vector p1 - p0

    Returns:
      dist:    () scalar — Euclidean distance from x to the closest point
                on any segment
      t:       () scalar — projection parameter on the closest segment,
                clipped to [0, 1] so the closest point is always on the
                actual segment (not its infinite line extension).
                t=0 means at p0, t=1 at p1.
      d_unit:  (3,) unit direction of the closest segment

    This function is vmap'd over face centers (axis 0 of `x`) below, so
    `_closest_for_each_face(face_centers, p0, v)` returns these quantities
    for every face in one fused JAX kernel — replaces a Python per-face
    loop and is GPU-friendly.
    """
    # Per-segment squared-length, with a tiny floor to avoid /0 on degenerate segments
    L2 = jnp.sum(segments_v ** 2, axis=1) + 1e-30                  # (n_seg,)

    # Vector from each segment start to x
    rel = x[None, :] - segments_p0                                  # (n_seg, 3)

    # Projection parameter:  t = (x - p0) · v / (v·v),  clipped to [0,1]
    # so the closest point stays on the segment, not its line extension.
    t = jnp.einsum("si,si->s", rel, segments_v) / L2                # (n_seg,)
    t = jnp.clip(t, 0.0, 1.0)

    # Closest point ON each segment, and its distance to x.
    closest_pts = segments_p0 + t[:, None] * segments_v             # (n_seg, 3)
    dists = jnp.linalg.norm(x[None, :] - closest_pts, axis=1)       # (n_seg,)

    # Pick the segment whose closest point is nearest.
    k = jnp.argmin(dists)                                           # () integer
    seg_len = jnp.sqrt(L2[k])
    return dists[k], t[k], segments_v[k] / seg_len


# Vectorize over face centroids (axis 0 of x).  The path segments stay
# shared across all faces.
_closest_for_each_face = jax.vmap(_closest_point_on_segments,
                                   in_axes=(0, None, None))


# ----------------------------------------------------------------------------
# The main pass kernel — converts (pass parameters, current mesh) into
# per-face plastic deformation-gradient increments
# ----------------------------------------------------------------------------
def compute_pass_kernel(pass_: EnglishWheelPass,
                         state: PlasticState,
                         current_vertices: jax.Array,
                         hardening: str = "none",
                         H_iso: float = 0.0):
    """Compute per-face per-layer plastic-deformation-gradient increments
    for one English-wheel pass on a (potentially deformed) mesh.

    Returns six arrays, all of shape (n_F, ...):
        F_inc_bot, F_inc_top: (n_F, 3, 3)  — per-face per-layer F_inc =
                              I + s · d̂⊗d̂  (rank-1 update; d̂ in rest frame)
        s_bot, s_top:         (n_F,)        — scalar plastic-strain magnitudes
                              for bottom/top layers (signed; |s| is the
                              equivalent plastic strain increment).
        d_hat_bot, d_hat_top: (n_F, 3)     — per-face unit pass direction
                              in the REST tangent plane (used by
                              update_state_from_pass to evolve α and ε̄^p).

    Algorithm (Phase 4 design, Gemini-corrected):

      Step 1.  For every face, find the path segment closest to the face
               centroid in the *current* (deformed) configuration.  This is
               the  vmap'd `_closest_point_on_segments` call.  Returns the
               distance d_F and the segment unit direction d_seg_3D.

      Step 2.  Mask out faces beyond 3σ — they get s = 0 (out of contact
               envelope).

      Step 3.  Project d_seg onto the current tangent plane of each face
               (the wheel rolls along the surface, not into it).

      Step 4.  Pull the now-tangent direction back from current to rest
               via the elastic deformation gradient
                   F_el = [e1_cur | e2_cur | n_cur] @ [e1_rest | e2_rest | n_rest]⁻¹
               which maps rest→current tangent vectors.  We invert it to get
               the rest-frame direction d̂_rest = F_el⁻¹ · d̂_cur, then
               project to the rest tangent plane to clean up.

      Step 5.  Compute the strain magnitude per layer:
                   s_sharp(face) = β · p / Y_eff · contact_a/h · w(d_F)
                   s_flat(face)  = α_bilayer · s_sharp(face)
               where w(d_F) = exp(-d_F²/2σ²) is the Gaussian smearing
               weight, and Y_eff is per-face per-direction (depending on
               the hardening switch).

      Step 6.  Build the rank-1 deformation-gradient increment:
                   F_inc_layer(face) = I_3 + s_layer · (d̂_rest ⊗ d̂_rest)
               in 3-D space.  When applied to a rest tangent vector v,
               F_inc · v = v + s · (d̂·v) d̂  (stretches v in the d̂
               direction by factor 1+s, leaves perpendicular directions
               unchanged).

    The hardening switch enters via Y_eff (effective yield stress per face
    and per direction) — see `plasticity.effective_yield` for the four
    modes.
    """
    F = state.faces; V_rest = state.rest_vertices; V_cur = current_vertices

    # ----- Per-face geometry on both current and rest configurations -----
    # Centroid (used by the closest-segment search)
    cur_centers = V_cur[F].mean(axis=1)                              # (n_F, 3)

    # Two of the three edges per face (used as a 2-D basis of the tangent plane).
    # Following the convention in `mesh.py`, e1 = v0-v2, e2 = v1-v0 — but here
    # for the local frame we just want any two non-collinear in-plane vectors,
    # so we use v1-v0 and v2-v0.  The choice doesn't affect the physics; the
    # final F_el (3-D linear map) is independent of basis.
    cur_e1 = V_cur[F[:, 1]] - V_cur[F[:, 0]]                          # (n_F, 3)
    cur_e2 = V_cur[F[:, 2]] - V_cur[F[:, 0]]
    rest_e1 = V_rest[F[:, 1]] - V_rest[F[:, 0]]
    rest_e2 = V_rest[F[:, 2]] - V_rest[F[:, 0]]

    # Outward face normals via the cross-product, normalized.  +1e-30 floor
    # protects against zero-area faces (shouldn't happen, but safe).
    cur_n = jnp.cross(cur_e1, cur_e2)
    cur_n = cur_n / (jnp.linalg.norm(cur_n, axis=1, keepdims=True) + 1e-30)
    rest_n = jnp.cross(rest_e1, rest_e2)
    rest_n = rest_n / (jnp.linalg.norm(rest_n, axis=1, keepdims=True) + 1e-30)

    # ----- Step 1-2: closest segment per face (in current config) -----
    segs_p0 = pass_.path[:-1]                                        # (n_seg, 3)
    segs_v = pass_.path[1:] - pass_.path[:-1]                        # (n_seg, 3)
    d_F, _, d_seg = _closest_for_each_face(cur_centers, segs_p0, segs_v)
    sigma = pass_.contact_b
    in_range = d_F < 3.0 * sigma                                     # (n_F,) bool

    # ----- Step 3: project segment direction onto current tangent plane -----
    # d_cur = d_seg − (d_seg · n) n   then normalize.
    d_cur_3d = d_seg - jnp.einsum("ni,ni->n", d_seg, cur_n)[:, None] * cur_n
    norm = jnp.linalg.norm(d_cur_3d, axis=1, keepdims=True) + 1e-30
    d_cur_3d = d_cur_3d / norm

    # ----- Step 4: pull back from current to rest via F_el = C @ R⁻¹ -----
    # R has rest tangent edges + rest normal as its 3 columns; same for C.
    # F_el · (rest vector) = (current vector).
    R = jnp.stack([rest_e1, rest_e2, rest_n], axis=-1)               # (n_F, 3, 3) cols
    C = jnp.stack([cur_e1, cur_e2, cur_n], axis=-1)
    R_inv = jnp.linalg.inv(R)
    F_el = jnp.einsum("nij,njk->nik", C, R_inv)                      # (n_F, 3, 3)

    # d̂_rest_3D ∝ F_el⁻¹ · d̂_cur_3D
    F_el_inv = jnp.linalg.inv(F_el)
    d_rest_3d = jnp.einsum("nij,nj->ni", F_el_inv, d_cur_3d)
    # Re-project to rest tangent plane to clean numerical drift, then unit.
    d_rest_3d = d_rest_3d - jnp.einsum("ni,ni->n", d_rest_3d, rest_n)[:, None] * rest_n
    norm_r = jnp.linalg.norm(d_rest_3d, axis=1, keepdims=True) + 1e-30
    d_rest_3d = d_rest_3d / norm_r

    # ----- Step 5: per-face strain magnitudes -----
    # Gaussian smearing weight, masked to faces within 3σ of any segment.
    w = jnp.exp(-d_F ** 2 / (2.0 * sigma ** 2))                      # (n_F,)
    w = jnp.where(in_range, w, 0.0)

    # Effective yield stress per face per direction (depends on hardening
    # mode).  In 'none' mode this returns Y0 uniformly; in 'iso' it adds
    # H_iso · ε̄^p; in 'kin' it adds d̂^T α d̂; in 'both' both.
    Y_eff_bot = effective_yield(state, pass_.Y0, d_rest_3d,
                                hardening=hardening, H_iso=H_iso, layer="bot")
    Y_eff_top = effective_yield(state, pass_.Y0, d_rest_3d,
                                hardening=hardening, H_iso=H_iso, layer="top")

    # Per-face base magnitude s_sharp = β · p / Y_eff · (contact_a / h)
    # then ×w to localize to the contact zone.
    base_sharp_bot = pass_.beta * pass_.pressure * (pass_.contact_a / pass_.h) / Y_eff_bot
    base_sharp_top = pass_.beta * pass_.pressure * (pass_.contact_a / pass_.h) / Y_eff_top

    # Sharp/flat asymmetry:  s_flat = α_bilayer · s_sharp.
    # `sharp_is_bottom` is a Python bool — the if-branch is resolved at jit
    # trace time, so this still jit-compiles cleanly.
    if pass_.sharp_is_bottom:
        s_bot = base_sharp_bot * w
        s_top = pass_.alpha_bilayer * base_sharp_top * w
    else:
        s_bot = pass_.alpha_bilayer * base_sharp_bot * w
        s_top = base_sharp_top * w

    # ----- Step 6: rank-1 deformation-gradient increment per face per layer -----
    # F_inc = I + s · d̂⊗d̂   (3×3, symmetric).  When applied to a rest
    # tangent vector v:  F_inc · v = v + s · (d̂·v) · d̂.  So in-plane
    # vectors aligned with d̂ are stretched by (1 + s); perpendicular
    # in-plane vectors are unchanged.  This is a uniaxial plastic stretch
    # along the rolling direction.
    ddT = jnp.einsum("ni,nj->nij", d_rest_3d, d_rest_3d)              # (n_F, 3, 3)
    eye3 = jnp.broadcast_to(jnp.eye(3), ddT.shape)
    F_inc_bot = eye3 + s_bot[:, None, None] * ddT
    F_inc_top = eye3 + s_top[:, None, None] * ddT

    # NOTE: we return d_rest_3d twice (one for each layer's d_hat) because
    # in the current model, the bottom and top layers share the same pass
    # direction.  Physically, this is right for a wheel rolling tangent to
    # the surface — both layers see the same direction.  We return them
    # separately so a future model with layer-dependent directions can
    # plug in without changing the function signature.
    return F_inc_bot, F_inc_top, s_bot, s_top, d_rest_3d, d_rest_3d
