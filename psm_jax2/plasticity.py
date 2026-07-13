"""Per-face plastic state — bookkeeping for cumulative plastic deformation.

============================================================================
WHAT THIS FILE DOES
============================================================================

The English-wheel pipeline is autoregressive: pass N's effect depends on
the cumulative plastic state from passes 1 to N-1.  This file holds that
state and provides the functions to evolve it.

State, per face, per layer (bottom and top):

    F_p   ∈ ℝ^(3×3)   plastic deformation gradient.
                       Composes multiplicatively across passes:
                         F_p_new = F_inc(this pass) · F_p_old
                       Defines the rest first fundamental form via
                         a_r_layer[i,j] = (F_p · e_i^rest) · (F_p · e_j^rest)
                       in 3-D Euclidean dot product.  This is the same
                       primitive as `GrowthHelper::computeAbarsOrthoGrowth`
                       on the C++ side.
                       (Why 3×3 rather than 2×2:  the rest edge basis
                       (e_1^rest, e_2^rest) of a triangle is NOT in general
                       orthonormal, so a 2×2 F · F^⊤ formulation gives the
                       wrong metric.  Using 3-D F + 3-D dot products is
                       basis-independent and matches C++ exactly.  This was
                       a subtle bug in the numpy reference — refactored to
                       3-D F per the lessons saved in memory.)

    ε̄^p ∈ ℝ          equivalent plastic strain (scalar).  Accumulates
                       |s| from every pass:
                         ε̄^p_new = ε̄^p_old + |s|
                       Drives ISOTROPIC hardening:
                         Y_iso(face) = Y0 + H_iso · ε̄^p(face)

    α    ∈ ℝ^(3×3)   back-stress tensor, symmetric.  Drives KINEMATIC
                       hardening (Armstrong-Frederick).  Used as a
                       direction-aware yield modifier:
                         Y_kin(face, d̂) = d̂^⊤ · α(face) · d̂
                       Per-pass evolution:
                         Δα = (2/3)·c_kin·|s|·(d̂⊗d̂)  −  γ_kin·α·|s|
                              └─ build-up under load ─┘   └─ saturation ─┘

============================================================================
HARDENING SWITCH (chosen at sim setup, applied per pass)
============================================================================

  'none'  : Y_eff = Y0                                (rate-independent)
  'iso'   : Y_eff = Y0 + H_iso · ε̄^p                  (work hardening)
  'kin'   : Y_eff(d̂) = Y0 + d̂^⊤ α d̂                  (Bauschinger-like)
  'both'  : Y_eff(d̂) = Y0 + H_iso · ε̄^p + d̂^⊤ α d̂

The strain-magnitude formula in `english_wheel.compute_pass_kernel` reads:

      s_face = β · (p / Y_eff(face, d̂)) · (a / h) · w(distance)

So a face that's been work-hardened (higher Y_eff) experiences SMALLER
plastic strain under the same applied pressure — the exact physical
intent of strain hardening.

============================================================================
JAX SPECIFICS
============================================================================

PlasticState is a NamedTuple, so:
- it's immutable (every "update" returns a new instance via `._replace`);
- it's a JAX pytree, so jax.jit / vmap / pmap traverse it correctly.

All evolution functions are PURE-FUNCTIONAL — no in-place mutation.  This
matters because:
- jax.grad rewires the program; side effects break that.
- The state must be Pytree-compatible to pass through jaxopt.LBFGS as an
  external parameter (see `solver.equilibrate_jaxopt`).

The plasticity evolution is INTENTIONALLY OUTSIDE the autodiff path:
plasticity is a "rate-independent event flow" between elastic
equilibrations.  When you take jax.grad of an end-to-end loss w.r.t. pass
parameters, the gradient flows through:
  (a) the pass kernel → F_inc, s, d̂  (smooth in pressure, contact_a, ...)
  (b) the F_p update  (smooth, multiplicative composition)
  (c) the metric extraction  (smooth, dot products)
  (d) the elastic equilibrium  (smooth via implicit-function theorem)
  (e) the user loss  (smooth)
The "non-differentiability" of plasticity is the eventual yield-condition
flag (whether a face yields at all), but we don't model that explicitly —
we use the smoothed Gaussian-weighted formula directly.  So in practice
the whole pipeline is differentiable.

============================================================================
"""
from __future__ import annotations
from typing import NamedTuple
import jax
import jax.numpy as jnp


# ----------------------------------------------------------------------------
# PlasticState — the carrier of all plastic-deformation history
# ----------------------------------------------------------------------------
class PlasticState(NamedTuple):
    """Per-face per-layer plastic state.

    Stored as a NamedTuple → it's an immutable JAX pytree.  Updates return
    a NEW instance via `._replace`.

    Field semantics (all are jnp.ndarrays unless noted):
      n_faces:        int — convenience, equals faces.shape[0]
      rest_vertices:  (n_pts, 3) — flat-rest vertex positions [m]
      faces:          (n_F, 3) int — face → 3 vertex indices
      F_bot, F_top:   (n_F, 3, 3) — cumulative plastic deformation gradients,
                                     bottom and top layers separately
      eps_bot, eps_top: (n_F,) — cumulative equivalent plastic strain
                                  per layer (≥ 0, monotonically increasing)
      alpha_bot, alpha_top: (n_F, 3, 3) — back-stress tensor per layer
                                          (symmetric); zero in pristine state
    """
    n_faces: int
    rest_vertices: jax.Array
    faces: jax.Array
    F_bot: jax.Array
    F_top: jax.Array
    eps_bot: jax.Array
    eps_top: jax.Array
    alpha_bot: jax.Array
    alpha_top: jax.Array


def init_plastic_state(rest_vertices, faces) -> PlasticState:
    """Pristine state: F=I (no plastic deformation yet), ε̄^p=0, α=0,
    on every face for both layers.  Cast inputs to jnp arrays.
    """
    rest_vertices = jnp.asarray(rest_vertices, dtype=jnp.float64)
    faces = jnp.asarray(faces, dtype=jnp.int32)
    n_F = int(faces.shape[0])
    eye = jnp.broadcast_to(jnp.eye(3), (n_F, 3, 3))
    zeros33 = jnp.zeros((n_F, 3, 3))
    zeros = jnp.zeros((n_F,))
    return PlasticState(
        n_faces=n_F, rest_vertices=rest_vertices, faces=faces,
        F_bot=eye, F_top=eye,
        eps_bot=zeros, eps_top=zeros,
        alpha_bot=zeros33, alpha_top=zeros33,
    )


# ----------------------------------------------------------------------------
# Per-layer rest first fundamental forms — feeds the bilayer elastic energy
# ----------------------------------------------------------------------------
def per_layer_metrics(state: PlasticState) -> tuple[jax.Array, jax.Array]:
    """Compute per-face rest first fundamental forms (a_r1, a_r2) in the
    face-local (e1, e2) basis from the current plastic deformation gradients.

    Definition:
        a_layer[i, j] = (F_p · e_i^rest) · (F_p · e_j^rest)   (3-D dot product)

    Why this formula:
        The first fundamental form is the metric induced by the layer's
        rest deformation.  The plastic deformation gradient F_p maps rest
        tangent vectors to the deformed (target) tangent vectors.  So the
        deformed metric in the *original rest basis* is just the matrix of
        all pairwise dot products of the deformed basis vectors.

    Why we use 3-D rather than 2-D:
        e_1^rest and e_2^rest (the triangle's edges in 3-D space) are NOT
        orthonormal, so the convenient formula a = F^⊤ F is wrong here.
        The 3-D dot-product formulation is basis-independent.

    Returns (a_bot, a_top), each (n_F, 2, 2) symmetric.  These get fed to
    bending_energy_dihedral / total_energy_bilayer.
    """
    F = state.faces
    V = state.rest_vertices
    # Two of the three rest edges per face.  Convention here matches the
    # local-basis convention used in `mesh.py:first_fundamental_form`:
    #    e_1 = v0 - v2,  e_2 = v1 - v0   (so e_1 + e_2 + (v2-v1) = 0)
    rest_e1 = V[F[:, 0]] - V[F[:, 2]]   # (n_F, 3)
    rest_e2 = V[F[:, 1]] - V[F[:, 0]]

    def _metric(F_p):
        # Map each rest edge through the plastic deformation gradient.
        ge1 = jnp.einsum("nij,nj->ni", F_p, rest_e1)   # (n_F, 3) — F_p · e_1
        ge2 = jnp.einsum("nij,nj->ni", F_p, rest_e2)   # (n_F, 3) — F_p · e_2
        # Three independent dot products fill the 2×2 symmetric metric.
        a11 = jnp.einsum("ni,ni->n", ge1, ge1)
        a12 = jnp.einsum("ni,ni->n", ge1, ge2)
        a22 = jnp.einsum("ni,ni->n", ge2, ge2)
        # Pack into (n_F, 2, 2).  jnp.stack is the JAX-friendly construction.
        return jnp.stack([
            jnp.stack([a11, a12], axis=-1),
            jnp.stack([a12, a22], axis=-1),
        ], axis=-2)
    return _metric(state.F_bot), _metric(state.F_top)


# ----------------------------------------------------------------------------
# Effective yield — the hardening switch
# ----------------------------------------------------------------------------
def effective_yield(state: PlasticState,
                    Y0: float,
                    d_hat: jax.Array,
                    hardening: str = "none",
                    H_iso: float = 0.0,
                    layer: str = "bot") -> jax.Array:
    """Compute the per-face effective yield stress for a probe direction d̂.

    Used by the pass kernel to scale the strain-magnitude formula:
        s = β · p / Y_eff(face, d̂) · (a/h) · w
    Hardened faces (high Y_eff) get smaller s for the same applied
    pressure — the physical signature of strain hardening.

    Args:
      state:     current PlasticState
      Y0:        baseline (virgin) yield stress [Pa]
      d_hat:     (n_F, 3) per-face unit direction (used by 'kin' / 'both' modes
                 only; ignored by 'none' / 'iso')
      hardening: 'none' | 'iso' | 'kin' | 'both'
      H_iso:     isotropic hardening modulus [Pa]; ignored unless hardening
                 includes 'iso'
      layer:     'bot' or 'top' — selects which layer's state arrays

    Returns:
      (n_F,) per-face effective yield stress [Pa]
    """
    eps = state.eps_bot if layer == "bot" else state.eps_top
    alpha = state.alpha_bot if layer == "bot" else state.alpha_top

    # Start with uniform Y0 across all faces.
    Y_eff = jnp.full_like(eps, Y0)

    # Isotropic contribution: every face's Y_eff bumps by H_iso · ε̄^p(face).
    # This is direction-INdependent — strain hardening saturates the
    # whole face equally regardless of which way we now want to load.
    if hardening in ("iso", "both"):
        Y_eff = Y_eff + H_iso * eps

    # Kinematic contribution: d̂^⊤ α d̂ per face — direction-DEPENDENT.
    # If the face was previously hardened along, say, x̂ (so α[0,0] is large),
    # then loading it again along x̂ gets boosted Y_eff (more resistance);
    # loading along ŷ (perpendicular) gets only mild Y_eff bump.  Captures
    # Bauschinger-style direction-aware reloading without a full stress-
    # space rewrite.
    if hardening in ("kin", "both"):
        kin_term = jnp.einsum("ni,nij,nj->n", d_hat, alpha, d_hat)
        Y_eff = Y_eff + kin_term

    return Y_eff


# ----------------------------------------------------------------------------
# update_state_from_pass — evolve F_p, ε̄^p, α after one pass
# ----------------------------------------------------------------------------
def update_state_from_pass(state: PlasticState,
                           F_inc_bot: jax.Array,
                           F_inc_top: jax.Array,
                           s_bot: jax.Array,
                           s_top: jax.Array,
                           d_hat_bot: jax.Array,
                           d_hat_top: jax.Array,
                           c_kin: float = 0.0,
                           gamma_kin: float = 0.0) -> PlasticState:
    """Evolve the plastic state for ONE pass.  Pure-functional.

    Args:
      state:           the PlasticState BEFORE this pass
      F_inc_{bot,top}: (n_F, 3, 3) plastic deformation-gradient increments
                       for this pass per layer (typically from compute_pass_kernel)
      s_{bot,top}:     (n_F,) per-face scalar plastic-strain magnitudes
                       (same arrays that compute_pass_kernel returned)
      d_hat_{bot,top}: (n_F, 3) per-face unit pass directions (rest frame)
      c_kin, gamma_kin: Armstrong-Frederick parameters.  Default = 0,
                        which makes the α update a no-op (so the state's
                        α stays whatever it was — useful when running
                        without kinematic hardening).

    Returns:
      A NEW PlasticState with F_p, ε̄^p, α updated.

    Update rules:

      Multiplicative composition of F_p:
          F_p_new = F_inc · F_p_old
      (paper / Lee 1969 multiplicative plasticity).  This means each pass'
      effect is applied "on top of" the cumulative deformation so far.
      Because F_p is full 3×3, this composes correctly even when passes
      come from different rolling directions.

      Equivalent-plastic-strain accumulation:
          ε̄^p_new = ε̄^p_old + |s|
      The absolute value accounts for sign reversibility (a "negative"
      pass still adds positive plastic work).

      Armstrong-Frederick back-stress:
          Δα = (2/3)·c_kin·|s|·(d̂ ⊗ d̂)  −  γ_kin · α · |s|
              └─ direction-locked build-up ─┘   └─ saturation/recall ─┘
      The first term grows α in the current loading direction; the second
      decays α toward zero (relative to the current α).  Net effect:
      α saturates at c_kin/γ_kin·(2/3) along sustained loading directions,
      and "forgets" prior directions when load reverses.
    """
    # F_p update: multiplicative composition per face per layer.
    # Note the index ordering: F_inc · F_p (F_inc on the LEFT) — applies
    # this pass's increment "after" the existing cumulative deformation.
    F_bot_new = jnp.einsum("nij,njk->nik", F_inc_bot, state.F_bot)
    F_top_new = jnp.einsum("nij,njk->nik", F_inc_top, state.F_top)

    # ε̄^p update: accumulate magnitudes
    abs_s_bot = jnp.abs(s_bot); abs_s_top = jnp.abs(s_top)
    eps_bot_new = state.eps_bot + abs_s_bot
    eps_top_new = state.eps_top + abs_s_top

    # α update (Armstrong-Frederick, vectorized per face).
    # The (n,3,3) outer-product d̂⊗d̂ is built once per layer.  The
    # broadcasts via [:, None, None] make |s| pickle out into a per-face
    # scalar coefficient for each (n_F, 3, 3) slice.
    ddT_bot = jnp.einsum("ni,nj->nij", d_hat_bot, d_hat_bot)  # (n_F, 3, 3)
    ddT_top = jnp.einsum("ni,nj->nij", d_hat_top, d_hat_top)
    alpha_bot_new = (state.alpha_bot
                     + (2.0/3.0) * c_kin * abs_s_bot[:, None, None] * ddT_bot
                     - gamma_kin * abs_s_bot[:, None, None] * state.alpha_bot)
    alpha_top_new = (state.alpha_top
                     + (2.0/3.0) * c_kin * abs_s_top[:, None, None] * ddT_top
                     - gamma_kin * abs_s_top[:, None, None] * state.alpha_top)

    # Return a new immutable state with the updated arrays.
    return state._replace(
        F_bot=F_bot_new, F_top=F_top_new,
        eps_bot=eps_bot_new, eps_top=eps_top_new,
        alpha_bot=alpha_bot_new, alpha_top=alpha_top_new,
    )


# ----------------------------------------------------------------------------
# Persistence — save/load the full state to npz for resumable runs
# ----------------------------------------------------------------------------
def save_state(state: PlasticState, path: str) -> None:
    """Persist full state to npz (vertex/face topology + plastic arrays).

    Use this between sessions to resume an in-progress multi-pass forming
    sim, or to "load a partially-formed sheet" as the starting state for
    a new toolpath.
    """
    import numpy as np
    np.savez(path,
             rest_vertices=np.asarray(state.rest_vertices),
             faces=np.asarray(state.faces),
             F_bot=np.asarray(state.F_bot), F_top=np.asarray(state.F_top),
             eps_bot=np.asarray(state.eps_bot), eps_top=np.asarray(state.eps_top),
             alpha_bot=np.asarray(state.alpha_bot),
             alpha_top=np.asarray(state.alpha_top))


def load_state(path: str) -> PlasticState:
    """Restore a PlasticState from an npz file written by save_state.

    Returns a new PlasticState with all arrays cast to jnp.  If you saved
    the state on one machine and load it on another, you can keep going.
    """
    import numpy as np
    d = np.load(path)
    return PlasticState(
        n_faces=int(d["faces"].shape[0]),
        rest_vertices=jnp.asarray(d["rest_vertices"]),
        faces=jnp.asarray(d["faces"]),
        F_bot=jnp.asarray(d["F_bot"]),
        F_top=jnp.asarray(d["F_top"]),
        eps_bot=jnp.asarray(d["eps_bot"]),
        eps_top=jnp.asarray(d["eps_top"]),
        alpha_bot=jnp.asarray(d["alpha_bot"]),
        alpha_top=jnp.asarray(d["alpha_top"]),
    )
