#!/usr/bin/env python3
"""STEP 2 — a real L-BFGS fully inside lax.while_loop (no per-iteration host
control), so the on-device per-iter floor (confirmed by ondevice_floor.py) is
combined with L-BFGS convergence speed → the total-time win.

Design (advisor refinements folded in):
  * two-loop recursion over a rolled (m,n) history; rho=0 in empty slots makes
    them automatic no-ops (no masking).
  * backtracking Armijo line search: ENERGY-ONLY at trial points, value_and_grad
    only at the accepted step (Armijo needs f, not g, at trials).
  * curvature guard is RELATIVE (skip the (s,y) update when y·s <= eps*||s||*||y||)
    — an absolute floor misfires across scales, especially in fp32.
  * stopping (||g|| < gtol or k >= maxiter) is an on-device while_loop condition.
The whole minimize is ONE jitted call; per-iter = wall / nit (block_until_ready).

Validate fp64 first (algorithm correctness, energy vs scipy at the well-conditioned
nx=32), THEN fp32 (measure per-iter speed + how much converged gnorm/energy degrades).
"""
from __future__ import annotations
import argparse, json, os, platform, sys, time, functools


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--nx", type=int, default=32)
    p.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    p.add_argument("--maxiter", type=int, default=3000)
    p.add_argument("--m", type=int, default=10, help="L-BFGS history size")
    p.add_argument("--gtol", type=float, default=1e-4)
    p.add_argument("--passes", type=int, default=1)
    p.add_argument("--plate", type=float, default=0.1)
    p.add_argument("--compare-scipy", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--json", default="")
    return p.parse_args()


def build_lbfgs(E, vg, m, c1=1e-4, max_ls=45, curv_eps=1e-8):
    """Return a jitted minimize(x0, maxiter, gtol) -> (x, f, gnorm, nit)."""
    import jax, jax.numpy as jnp
    from jax import lax

    def two_loop(g, S, Y, rho):
        q = g
        alphas = [None] * m
        for i in range(m - 1, -1, -1):                 # newest -> oldest
            ai = rho[i] * jnp.dot(S[i], q)
            q = q - ai * Y[i]
            alphas[i] = ai
        yy = jnp.dot(Y[m - 1], Y[m - 1])
        gamma = jnp.where(yy > 0, jnp.dot(S[m - 1], Y[m - 1]) / yy, jnp.asarray(1.0, g.dtype))
        r = gamma * q
        for i in range(0, m):                          # oldest -> newest
            bi = rho[i] * jnp.dot(Y[i], r)
            r = r + S[i] * (alphas[i] - bi)
        return -r

    def minimize(x0, maxiter, gtol):
        n = x0.shape[0]
        dtype = x0.dtype
        f0, g0 = vg(x0)
        S = jnp.zeros((m, n), dtype); Y = jnp.zeros((m, n), dtype)
        rho = jnp.zeros((m,), dtype)
        gtol = jnp.asarray(gtol, dtype); c1c = jnp.asarray(c1, dtype)

        def cond(st):
            x, g, f, S, Y, rho, k, gn = st
            return (k < maxiter) & (gn > gtol)

        def body(st):
            x, g, f, S, Y, rho, k, gn = st
            d = two_loop(g, S, Y, rho)
            dg = jnp.dot(g, d)
            # safeguard: if not a descent direction, fall back to steepest descent
            d = jnp.where(dg < 0, d, -g)
            dg = jnp.where(dg < 0, dg, -jnp.dot(g, g))
            # backtracking Armijo (energy-only at trials)
            t0 = jnp.asarray(1.0, dtype)
            f_t0 = E(x + t0 * d)
            def ls_cond(c):
                t, ft, j = c
                # keep backtracking while Armijo fails OR the trial energy is
                # non-finite (a huge first steepest-descent step overflows fp32) —
                # do NOT exit on non-finite, that accepts the bad step.
                armijo_fail = ft > f + c1c * t * dg
                return (armijo_fail | ~jnp.isfinite(ft)) & (j < max_ls)
            def ls_body(c):
                t, ft, j = c
                t2 = 0.5 * t
                return (t2, E(x + t2 * d), j + 1)
            t, ft, _ = lax.while_loop(ls_cond, ls_body, (t0, f_t0, 0))
            x_new = x + t * d
            f_new, g_new = vg(x_new)
            s = x_new - x; y = g_new - g
            ys = jnp.dot(y, s)
            sn = jnp.sqrt(jnp.dot(s, s)); yn = jnp.sqrt(jnp.dot(y, y))
            accept = ys > curv_eps * sn * yn
            S2 = jnp.concatenate([S[1:], s[None]], 0)
            Y2 = jnp.concatenate([Y[1:], y[None]], 0)
            rho2 = jnp.concatenate([rho[1:], (1.0 / ys)[None]])
            S = jnp.where(accept, S2, S); Y = jnp.where(accept, Y2, Y)
            rho = jnp.where(accept, rho2, rho)
            return (x_new, g_new, f_new, S, Y, rho, k + 1, jnp.sqrt(jnp.dot(g_new, g_new)))

        gn0 = jnp.sqrt(jnp.dot(g0, g0))
        st0 = (x0, g0, f0, S, Y, rho, jnp.asarray(0), gn0)
        x, g, f, S, Y, rho, k, gn = lax.while_loop(cond, body, st0)
        return x, f, gn, k

    return jax.jit(minimize, static_argnums=())


def build_lbfgs_param(E, vg, m, c1=1e-4, max_ls=45, curv_eps=1e-8):
    """Same L-BFGS, but E(x, params) and vg(x, params) take an extra `params`
    pytree (e.g. (a_bot, a_top)). minimize(x0, params, maxiter, gtol) threads
    params as a traced argument, so the whole thing compiles ONCE for a given
    shape and is reused across passes with different metric values — no per-pass
    recompile (which would otherwise dominate the on-device solve)."""
    import jax, jax.numpy as jnp
    from jax import lax

    def two_loop(g, S, Y, rho):
        q = g; alphas = [None] * m
        for i in range(m - 1, -1, -1):
            ai = rho[i] * jnp.dot(S[i], q); q = q - ai * Y[i]; alphas[i] = ai
        yy = jnp.dot(Y[m - 1], Y[m - 1])
        gamma = jnp.where(yy > 0, jnp.dot(S[m - 1], Y[m - 1]) / yy, jnp.asarray(1.0, g.dtype))
        r = gamma * q
        for i in range(0, m):
            bi = rho[i] * jnp.dot(Y[i], r); r = r + S[i] * (alphas[i] - bi)
        return -r

    def minimize(x0, params, maxiter, gtol):
        n = x0.shape[0]; dtype = x0.dtype
        f0, g0 = vg(x0, params)
        S = jnp.zeros((m, n), dtype); Y = jnp.zeros((m, n), dtype); rho = jnp.zeros((m,), dtype)
        gtol = jnp.asarray(gtol, dtype); c1c = jnp.asarray(c1, dtype)

        def cond(st):
            x, g, f, S, Y, rho, k, gn = st
            return (k < maxiter) & (gn > gtol)

        def body(st):
            x, g, f, S, Y, rho, k, gn = st
            d = two_loop(g, S, Y, rho)
            dg = jnp.dot(g, d)
            d = jnp.where(dg < 0, d, -g)
            dg = jnp.where(dg < 0, dg, -jnp.dot(g, g))
            t0 = jnp.asarray(1.0, dtype); f_t0 = E(x + t0 * d, params)
            def ls_cond(c):
                t, ft, j = c
                return ((ft > f + c1c * t * dg) | ~jnp.isfinite(ft)) & (j < max_ls)
            def ls_body(c):
                t, ft, j = c; t2 = 0.5 * t
                return (t2, E(x + t2 * d, params), j + 1)
            t, ft, _ = lax.while_loop(ls_cond, ls_body, (t0, f_t0, 0))
            x_new = x + t * d
            f_new, g_new = vg(x_new, params)
            s = x_new - x; y = g_new - g; ys = jnp.dot(y, s)
            sn = jnp.sqrt(jnp.dot(s, s)); yn = jnp.sqrt(jnp.dot(y, y))
            accept = ys > curv_eps * sn * yn
            S2 = jnp.concatenate([S[1:], s[None]], 0); Y2 = jnp.concatenate([Y[1:], y[None]], 0)
            rho2 = jnp.concatenate([rho[1:], (1.0 / ys)[None]])
            S = jnp.where(accept, S2, S); Y = jnp.where(accept, Y2, Y); rho = jnp.where(accept, rho2, rho)
            return (x_new, g_new, f_new, S, Y, rho, k + 1, jnp.sqrt(jnp.dot(g_new, g_new)))

        gn0 = jnp.sqrt(jnp.dot(g0, g0))
        st0 = (x0, g0, f0, S, Y, rho, jnp.asarray(0), gn0)
        x, g, f, S, Y, rho, k, gn = lax.while_loop(cond, body, st0)
        return x, f, gn, k

    return jax.jit(minimize)


def main():
    a = parse()
    os.environ.setdefault("JAX_ENABLE_X64", "1" if a.dtype == "float64" else "0")
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", "PSM2025"))
    import numpy as np, jax, jax.numpy as jnp
    from psm_jax2.geometry import procedural_rectangle
    from psm_jax2.operators import build_edge_topology
    from psm_jax2.plasticity import init_plastic_state, update_state_from_pass, per_layer_metrics
    from psm_jax2.english_wheel import make_pass, compute_pass_kernel
    from psm_jax2.bending_fix import total_energy_bilayer_lifted

    dt = jnp.float64 if a.dtype == "float64" else jnp.float32
    L = a.plate
    Y_el, nu, h = 2.0e11, 0.3, 0.001
    Y0, pressure, H_iso = 370e6, 200e6, 800e6
    beta, alpha_bilayer = 0.02, 0.3
    V0, F = procedural_rectangle(L, L, a.nx, a.nx, center=True)
    V_rest = jnp.asarray(np.asarray(V0), dtype=dt); Fj = jnp.asarray(F)
    n_pts = int(V_rest.shape[0])
    e_lens = np.linalg.norm(V0[F[:, 1]] - V0[F[:, 0]], axis=1)
    sigma = max(0.010, 4.0 * float(np.mean(e_lens)))
    edges = build_edge_topology(V_rest, Fj)
    st = init_plastic_state(V_rest, Fj)
    path = jnp.asarray([[-0.4 * L, 0.0, 0.0], [0.4 * L, 0.0, 0.0]], dtype=dt)
    p_ = make_pass(path, pressure=pressure, Y0=Y0, contact_a=2 * h, contact_b=sigma,
                   thickness_h=h, beta=beta, alpha_bilayer=alpha_bilayer, sharp_is_bottom=True)
    k = compute_pass_kernel(p_, st, V_rest, hardening="iso", H_iso=H_iso)
    a_bot, a_top = per_layer_metrics(update_state_from_pass(st, *k))

    seed = np.asarray(V0).copy(); seed[:, 2] += 0.01 * L * (1 - (np.asarray(V0)[:, 0] / (L / 2)) ** 2)
    x0 = jnp.asarray(seed.reshape(-1), dtype=dt)

    def E(xflat):
        return total_energy_bilayer_lifted(xflat.reshape(n_pts, 3), V_rest, Fj, a_bot, a_top,
                                           edges, Y=Y_el, nu=nu, h=h)
    vg = jax.value_and_grad(E)

    minimize = build_lbfgs(E, vg, a.m)
    dev = str(jax.devices()[0])
    # warmup (compile)
    xw, fw, gw, kw = minimize(x0, 5, jnp.asarray(0.0, dt)); jax.block_until_ready(xw)
    t = time.time()
    xf, ff, gf, nit = minimize(x0, a.maxiter, jnp.asarray(a.gtol, dt))
    jax.block_until_ready(xf)
    wall = time.time() - t
    nit = int(nit); ff = float(ff); gf = float(gf)
    Vf = np.asarray(xf).reshape(n_pts, 3); dz = (Vf[:, 2].max() - Vf[:, 2].min()) * 1000
    per_it = 1000.0 * wall / max(nit, 1)
    print(f"  LBFGS  {dev} {a.dtype} nx={a.nx}: nit={nit} | E={ff:.6e} | ‖g‖={gf:.3e} | "
          f"Dz={dz:.3f} mm | {wall:.3f}s total = {per_it:.3f} ms/it")

    out = dict(host=platform.node(), device=dev, dtype=a.dtype, nx=a.nx, n_pts=n_pts,
               maxiter=a.maxiter, m=a.m, gtol=a.gtol, nit=nit, energy=ff, gnorm=gf,
               dz_mm=dz, total_s=wall, ms_per_iter=per_it, tag=a.tag, optimizer="lbfgs-while_loop")

    if a.compare_scipy:
        from psm_jax2.solver import minimize_vertices
        t = time.time()
        Vs, info = minimize_vertices(lambda V: E(V.reshape(-1)), jnp.asarray(seed, dt),
                                     max_iter=20000, gtol=1e-7, ftol=1e-16)
        ts = time.time() - t
        Es = float(info["fun"]); Vsn = np.asarray(Vs)
        dzs = (Vsn[:, 2].max() - Vsn[:, 2].min()) * 1000
        rel = abs(ff - Es) / (abs(Es) + 1e-30)
        print(f"  scipy  (ref)        : nit={info['nit']} | E={Es:.6e} | "
              f"Dz={dzs:.3f} mm | {ts:.3f}s   ->  LBFGS energy rel.diff = {rel:.2e}")
        out.update(scipy_energy=Es, scipy_dz_mm=dzs, scipy_nit=info["nit"],
                   scipy_total_s=ts, energy_rel_diff=rel)

    if a.json:
        json.dump(out, open(a.json, "w"), indent=2, default=float)
        print(f"  [wrote {a.json}]")


if __name__ == "__main__":
    main()
