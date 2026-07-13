"""Mesh data structures and per-face geometry primitives, in JAX.

============================================================================
WHAT THIS FILE DOES
============================================================================

The shell midsurface lives on a triangle mesh.  Vertex positions V are
(n_pts, 3); face connectivity F is (n_faces, 3) of int indices into V.
This module computes the per-face geometric quantities that the energy
operators (operators.py) need:

  - per-face edge vectors e0, e1, e2  (3-D, in current/rest config)
  - per-face outward normal           (3-D, unit length)
  - per-face area                     (scalar)
  - per-face first fundamental form   (2×2 symmetric — the metric of the
                                       triangle in its own (e_1, e_2) basis)

All ops are pure JAX (vmap-friendly, jit-compatible), so they fit cleanly
inside autodiff transforms.

============================================================================
CONVENTIONS
============================================================================

Vertex order in a face is CCW.  For a flat plate at z=0, this means the
right-hand-rule outward normal points in +ẑ.

Per-face local edge vectors:
      e0 = v2 - v1       (the edge OPPOSITE vertex 0 → "edge 0")
      e1 = v0 - v2       (the edge OPPOSITE vertex 1 → "edge 1")
      e2 = v1 - v0       (the edge OPPOSITE vertex 2 → "edge 2")
This matches the libshell C++ convention.  Note e0 + e1 + e2 = 0 (a cyclic
sum of triangle edges).

The first fundamental form uses (e1, e2) as the in-plane basis:
      a_11 = e1·e1     a_12 = e1·e2
      a_21 = e2·e1     a_22 = e2·e2
For a flat unit-edge equilateral triangle this would be the standard 2-D
identity-like metric, but in our discretization the rest edges aren't
necessarily equilateral, so a_r is a per-face dense 2×2.

Triangle area:  A = 0.5 · ‖cross(e1, −e2)‖
(e1 = v0−v2 and −e2 = v0−v1, so their cross is twice the signed area
times the outward normal direction — modulus gives 2A.)
"""
from __future__ import annotations
from typing import NamedTuple
import jax
import jax.numpy as jnp


class TriangleInfo(NamedTuple):
    """Per-face geometric quantities, computed from current vertex positions.

    All fields are arrays of length n_faces, except as noted. The leading
    axis is always the face axis so vmap works naturally.
    """
    e0: jax.Array   # (n_faces, 3)  v2 - v1
    e1: jax.Array   # (n_faces, 3)  v0 - v2
    e2: jax.Array   # (n_faces, 3)  v1 - v0
    normal: jax.Array  # (n_faces, 3)  unit outward normal
    area: jax.Array    # (n_faces,)    signed twice-area is ‖e1 × -e2‖, area = half


def compute_triangle_info(V: jax.Array, F: jax.Array) -> TriangleInfo:
    """Compute per-face geometry from vertex positions and connectivity.

    Args:
        V: (n_pts, 3) float64 vertex positions.
        F: (n_faces, 3) int32 face → vertex indices.

    Returns:
        TriangleInfo with per-face edges, unit normal, and area.
    """
    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    e0 = v2 - v1
    e1 = v0 - v2
    e2 = v1 - v0
    cross = jnp.cross(-e2, e1)  # = (v0-v1) × (v2-v0); points along outward normal
    twice_area = jnp.linalg.norm(cross, axis=1)
    safe_norm = jnp.where(twice_area > 0, twice_area, 1.0)
    normal = cross / safe_norm[:, None]
    area = 0.5 * twice_area
    return TriangleInfo(e0=e0, e1=e1, e2=e2, normal=normal, area=area)


def first_fundamental_form(info: TriangleInfo) -> jax.Array:
    """Per-face first fundamental form a in the (e1, e2) basis.

    a_ij = e_i · e_j  (3D Euclidean dot product) — same primitive as
    GrowthHelper::computeAbarsOrthoGrowth on the C++ side, and the same
    formula used in `english_wheel.py`'s `PlasticState.per_layer_metrics`.

    Returns:
        a: (n_faces, 2, 2) symmetric metric tensors.
    """
    e1, e2 = info.e1, info.e2
    a11 = jnp.einsum("ni,ni->n", e1, e1)
    a12 = jnp.einsum("ni,ni->n", e1, e2)
    a22 = jnp.einsum("ni,ni->n", e2, e2)
    # Stack as (n, 2, 2)
    a = jnp.stack([
        jnp.stack([a11, a12], axis=-1),
        jnp.stack([a12, a22], axis=-1),
    ], axis=-2)
    return a


# JIT-compiled convenience wrapper.
_compute_triangle_info_jit = jax.jit(compute_triangle_info)
_first_fundamental_form_jit = jax.jit(first_fundamental_form)


def triangle_info_jit(V: jax.Array, F: jax.Array) -> TriangleInfo:
    """JIT-compiled compute_triangle_info. Use this in hot paths."""
    return _compute_triangle_info_jit(V, F)


def first_fundamental_form_jit(info: TriangleInfo) -> jax.Array:
    return _first_fundamental_form_jit(info)
