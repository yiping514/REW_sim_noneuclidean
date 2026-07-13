"""GOAL-2 — non-flat / incremental multi-pass English-wheel forming on the VALIDATED energy.

The plasticity bookkeeping (psm_jax2.plasticity: per-layer cumulative F_p, multiplicative composition,
per_layer_metrics -> the two SPD rest metrics) and the toolpath->plastic-increment map
(psm_jax2.english_wheel: rank-1 F_inc with current-config contact + rest-frame pullback for non-flat
passes + bilayer asymmetry + iso/kin hardening) already exist and are faithful. The ONLY change here:
equilibrate each pass with the VALIDATED two-layer DCS energy (dcs_bilayer_energy.total_energy_VPhi)
+ the augmented (V, phi) L-BFGS -- NOT the old under-bending lifted operator. per_layer_metrics emits
a_bot/a_top in the e1=v0-v2, e2=v1-v0 edge basis, which is exactly what the validated energy consumes,
so they feed in directly (no remap).

Each pass: toolpath -> F_inc (on the CURRENT deformed mesh) -> compose plastic state -> new rest metrics
-> re-equilibrate (V, phi) WARM-STARTED from the previous pass's shape = the non-flat start + springback.
Carries (V, phi, plastic state) across passes. Guard rails: per-layer SPD + the inverse-theorem
curvature bound max|kappa|*h < 3/2 (reported per pass).
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
for c in [os.path.join(ROOT, "PSM2025"), ROOT]:
    if os.path.isdir(os.path.join(c, "psm_jax2")): sys.path.insert(0, c); break
sys.path.insert(0, os.path.join(ROOT, "compare")); sys.path.insert(0, HERE)
os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax, jax.numpy as jnp
from psm_jax2.geometry import procedural_rectangle
from psm_jax2.operators import build_edge_topology
from psm_jax2.plasticity import init_plastic_state, update_state_from_pass, per_layer_metrics
from psm_jax2.english_wheel import make_pass, compute_pass_kernel, check_sigma_vs_edge
from ondevice_lbfgs import build_lbfgs_param
import dcs_bilayer_energy as dbe


def planar_amp(P):
    cP = P - P.mean(0); n = np.linalg.svd(cP, full_matrices=False)[2][2]
    return np.sqrt(((cP @ n) ** 2).mean()) * 1e3


def inv2(a):                                   # batched 2x2 inverse
    det = a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
    adj = np.stack([np.stack([a[..., 1, 1], -a[..., 0, 1]], -1),
                    np.stack([-a[..., 1, 0], a[..., 0, 0]], -1)], -2)
    return adj / det[..., None, None]


def curvature_diag(a_bot, a_top, h):
    """Rest curvature kappa = eig(a_avg^-1 b_r), b_r = 3(a_bot-a_top)/(4h). Returns max|kappa|*h, min det."""
    ab = np.asarray(a_bot); at = np.asarray(a_top)
    a_avg = 0.5 * (ab + at); b_r = 3.0 * (ab - at) / (4.0 * h)
    Sh = np.einsum("nij,njk->nik", inv2(a_avg), b_r)             # shape operator
    tr = Sh[:, 0, 0] + Sh[:, 1, 1]; det = Sh[:, 0, 0] * Sh[:, 1, 1] - Sh[:, 0, 1] * Sh[:, 1, 0]
    disc = np.sqrt(np.maximum(tr ** 2 - 4 * det, 0.0))
    k1 = 0.5 * (tr + disc); k2 = 0.5 * (tr - disc)
    kmax = np.maximum(np.abs(k1), np.abs(k2)).max()
    detb = ab[:, 0, 0] * ab[:, 1, 1] - ab[:, 0, 1] ** 2
    dett = at[:, 0, 0] * at[:, 1, 1] - at[:, 0, 1] ** 2
    return float(kmax * h), float(min(detb.min(), dett.min()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=float, default=0.1); ap.add_argument("--nx", type=int, default=40)
    ap.add_argument("--npasses", type=int, default=6)
    ap.add_argument("--pressure", type=float, default=200e6); ap.add_argument("--Y0", type=float, default=370e6)
    ap.add_argument("--beta", type=float, default=0.02); ap.add_argument("--alpha_bilayer", type=float, default=0.3)
    ap.add_argument("--Hiso", type=float, default=800e6); ap.add_argument("--h", type=float, default=1e-3)
    ap.add_argument("--sigma_mult", type=float, default=4.0)
    ap.add_argument("--npath", type=int, default=41, help="waypoints per pass (surface-following, fixes chord effect)")
    ap.add_argument("--maxiter", type=int, default=20000); ap.add_argument("--reltol", type=float, default=1e-4)
    ap.add_argument("--imp0", type=float, default=2e-5, help="curl imperfection (m) to break the flat instability on pass 1")
    ap.add_argument("--crossing", action="store_true", help="alternate pass direction (x then y) for overlap")
    ap.add_argument("--out", default=os.path.join(HERE, "multipass_out"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L = a.L; Y, nu, t = 1.0, 0.3, a.h
    V0np, Fnp = procedural_rectangle(L, L, a.nx, a.nx, center=True)
    V0 = np.asarray(V0np); F = np.asarray(Fnp); Fj = jnp.asarray(F)
    nV = V0.shape[0]; edges = build_edge_topology(jnp.asarray(V0), Fj)
    nE = int(np.asarray(edges.edge_v0).shape[0])
    fe, signs = dbe.build_geom_topology(F, edges); va, vb = dbe.edge_dirs(Fj, edges)
    bform = jnp.zeros((F.shape[0], 2, 2))
    mean_edge = float(np.linalg.norm(V0[F[:, 1]] - V0[F[:, 0]], axis=1).mean())
    sigma = a.sigma_mult * mean_edge
    print(f"jax {jax.devices()[0]}  plate {L}x{L} nx={a.nx} nV={nV} nE={nE}  mean_edge={mean_edge:.4f} "
          f"sigma={sigma:.4f}  {a.npasses} passes")

    def E(x, params):
        a_bot, a_top = params
        V = x[:3 * nV].reshape(nV, 3); ph = x[3 * nV:]
        return dbe.total_energy_VPhi(V, ph, Fj, edges, fe, signs, va, vb, a_bot, a_top, bform, Y, nu, t)
    vg = jax.value_and_grad(E)
    minimize = build_lbfgs_param(E, vg, 10)

    state = init_plastic_state(jnp.asarray(V0), Fj)
    x = jnp.asarray(np.concatenate([V0.reshape(-1), np.zeros(nE)]))
    minimize(x, per_layer_metrics(state), 5, jnp.asarray(0.0))  # compile once (pristine F=I params)
    rows = []; t0 = time.time()
    for i in range(a.npasses):
        # toolpath: parallel passes across the sheet (alternate x/y if --crossing).
        # Discretize into many waypoints, each z-projected onto the CURRENT surface, so the path
        # FOLLOWS the deforming sheet (a 2-point chord would tunnel/hover as the sheet curves ->
        # inflated face-to-path distance -> under-deposited strain on curved regions; agy chord-effect).
        frac = (i + 0.5) / a.npasses; coord = (frac - 0.5) * 0.5 * L
        Vc = np.asarray(x)[:3 * nV].reshape(nV, 3)
        ts = np.linspace(-0.4 * L, 0.4 * L, a.npath)
        if a.crossing and i % 2 == 1:
            xy = np.stack([np.full(a.npath, coord), ts], axis=1)
        else:
            xy = np.stack([ts, np.full(a.npath, coord)], axis=1)
        d2 = (xy[:, None, 0] - Vc[None, :, 0]) ** 2 + (xy[:, None, 1] - Vc[None, :, 1]) ** 2
        zs = Vc[np.argmin(d2, axis=1), 2]                   # nearest-vertex surface height per waypoint
        path = np.column_stack([xy, zs])
        pass_ = make_pass(path, a.pressure, a.Y0, contact_a=2 * a.h, contact_b=sigma,
                          thickness_h=a.h, beta=a.beta, alpha_bilayer=a.alpha_bilayer)
        check_sigma_vs_edge(pass_, mean_edge)
        Fb, Ft, sb, st, db, dt = compute_pass_kernel(pass_, state, jnp.asarray(Vc),
                                                     hardening="iso", H_iso=a.Hiso)
        state = update_state_from_pass(state, Fb, Ft, sb, st, db, dt)
        a_bot, a_top = per_layer_metrics(state)
        kmax_h, mindet = curvature_diag(a_bot, a_top, a.h)
        # break the flat instability: if near-flat, seed a tiny curl imperfection along the pass
        # (stretch) direction so the bending eigenstrain can engage (the physical wheel pushes the
        # sheet out-of-plane). Only pass 1 triggers this; later passes warm-start from the bent shape.
        Vc2 = np.asarray(x)[:3 * nV].reshape(nV, 3)
        if planar_amp(Vc2) < 5e-3:
            xb = Vc2.copy()
            ax = 1 if (a.crossing and i % 2 == 1) else 0   # curl in the stretch/pass direction
            xb[:, 2] += a.imp0 * np.sin(np.pi * (xb[:, ax] + L / 2) / L)
            x = jnp.asarray(np.concatenate([xb.reshape(-1), np.asarray(x)[3 * nV:]]))
        # equilibrate (warm from previous shape) -> springback
        g0 = float(jnp.linalg.norm(vg(x, (a_bot, a_top))[1]))
        tp = time.time()
        x, f, gn, nit = minimize(x, (a_bot, a_top), a.maxiter, jnp.asarray(a.reltol * g0))
        jax.block_until_ready(x); wp_ = time.time() - tp
        Vf = np.asarray(x)[:3 * nV].reshape(nV, 3)
        smax = float(np.maximum(np.asarray(sb), np.asarray(st)).max())
        amp = planar_amp(Vf); zspan = (Vf[:, 2].max() - Vf[:, 2].min()) * 1e3
        spd = "OK" if mindet > 0 else "VIOLATED"; cb = "OK" if kmax_h < 1.5 else "VIOLATED(>1.5)"
        print(f"  pass {i+1}/{a.npasses}: s_max={smax:.4f} | {int(nit)} it {wp_:.1f}s gnorm {g0:.1e}->{float(gn):.1e}"
              f" | amp={amp:.3f}mm zspan={zspan:.3f}mm | SPD {spd} (min det {mindet:.1e}), kappa*h={kmax_h:.3f} {cb}")
        np.save(os.path.join(a.out, f"shape_pass{i+1}.npy"), Vf)
        rows.append(dict(pass_=i + 1, s_max=smax, nit=int(nit), wall=round(wp_, 1), amp_mm=amp,
                         zspan_mm=zspan, kappa_h=kmax_h, min_det=mindet,
                         eps_max=float(np.asarray(state.eps_bot).max())))
    np.save(os.path.join(a.out, "faces.npy"), F); np.save(os.path.join(a.out, "V_rest.npy"), V0)
    json.dump(rows, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print(f"\n=> {a.npasses} passes in {time.time()-t0:.1f}s. final amp={rows[-1]['amp_mm']:.3f}mm, "
          f"max accumulated eps={rows[-1]['eps_max']:.3f}. shapes+summary in {a.out}")


if __name__ == "__main__":
    main()
