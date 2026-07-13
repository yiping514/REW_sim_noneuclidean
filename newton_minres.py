"""S1 — matrix-free Newton-MINRES + amplitude continuation for the two-layer DCS forming solve.

S0 verdict: the bottleneck is the thin-shell kappa~1/t^2 conditioning, which L-BFGS handles terribly
(48k-122k iters) but MINRES solves the Newton inner system in ~40 mesh-independent iters (the gradient
RHS lives in range(H); soft phi-modes carry little weight). So: Newton with a matrix-free MINRES inner
solve (HVP via autodiff), globalized by Armijo line search + descent safeguard, and made robust from
flat by AMPLITUDE CONTINUATION -- ramp the growth eigenstrain s: 0->1 (at s=0 flat is the exact min;
each increment is warm-started from the previous solution). The continuation loop IS goal-2's
load-stepping structure. No preconditioner (per the probe). scipy.minres here for full diagnostics
(inner-iter counts); on-device GMRES is the speed port once validated.

Reports: outer Newton iters, total HVPs (matvecs), wall, Procrustes vs C++ Xc -- vs L-BFGS's 48k/122k.
"""
import argparse, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
for c in [os.path.join(ROOT, "PSM2025"), ROOT]:
    if os.path.isdir(os.path.join(c, "psm_jax2")): sys.path.insert(0, c); break
sys.path.insert(0, os.path.join(ROOT, "compare")); sys.path.insert(0, HERE)
os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax, jax.numpy as jnp
from functools import partial
from scipy.sparse.linalg import LinearOperator, minres
import _cpp_io as io
from psm_jax2.operators import build_edge_topology
from psm_jax2.dcs_bending import first_fundamental_form_edgebasis
import dcs_bilayer_energy as dbe

M = np.array([[0., -1.], [1., -1.]]); to = lambda a: np.einsum("ki,nkl,lj->nij", M, a, M)
Y, NU, T = 1.0, 0.33, 5e-4


def load(data, tag):
    p = lambda s: os.path.join(data, f"{tag}_{s}.dat")
    V = io.read_vertices(p("init_vertices")); F = io.read_faces(p("init_topo_faces"))
    a_bot = jnp.asarray(to(io.read_perface_2x2(p("init_aform_bot"))))
    a_top = jnp.asarray(to(io.read_perface_2x2(p("init_aform_top"))))
    bform = jnp.asarray(to(io.read_perface_2x2(p("init_bform"))))
    Xc = io.read_vertices(p("final_Xc"))
    cpp = {q.split()[0]: float(q.split()[-1]) for q in open(p("energies")) if len(q.split()) >= 2}
    Eref = abs(cpp.get("bottomstretching_aa", 0.0) + cpp.get("topstretching_aa", 0.0)) or 1.0
    Fj = jnp.asarray(F); edges = build_edge_topology(jnp.asarray(V), Fj)
    fe, signs = dbe.build_geom_topology(F, edges); va, vb = dbe.edge_dirs(Fj, edges)
    nV = V.shape[0]; nE = int(np.asarray(edges.edge_v0).shape[0])
    a_flat = first_fundamental_form_edgebasis(jnp.asarray(V), Fj)   # flat-mesh metric; s=0 rest target
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    sqrtA = np.sqrt(0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())
    return dict(V=V, F=F, Fj=Fj, edges=edges, fe=fe, signs=signs, va=va, vb=vb, a_bot=a_bot,
                a_top=a_top, bform=bform, a_flat=a_flat, Xc=Xc, Eref=Eref, nV=nV, nE=nE, sqrtA=sqrtA, tag=tag)


def planar_amp(P):
    cP = P - P.mean(0); n = np.linalg.svd(cP, full_matrices=False)[2][2]; return np.sqrt(((cP @ n) ** 2).mean()) * 1e3


def procrustes(A, B):
    Ac = A - A.mean(0); U, S, Vt = np.linalg.svd(Ac.T @ (B - B.mean(0))); best = None
    for dd in ([1, 1, 1.], [1, 1, -1.]):
        R = Vt.T @ np.diag(dd) @ U.T; r = np.sqrt(((Ac @ R.T + B.mean(0) - B) ** 2).sum(1).mean())
        best = r if best is None or r < best else best
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", default="bilayer_zigzag")
    ap.add_argument("--nsteps", type=int, default=12, help="amplitude continuation steps 0->1")
    ap.add_argument("--newton", type=int, default=8, help="max Newton iters per amplitude step")
    ap.add_argument("--inner", type=int, default=200, help="max MINRES iters per Newton step")
    ap.add_argument("--innertol", type=float, default=1e-2, help="inexact-Newton inner rtol")
    ap.add_argument("--gtol", type=float, default=1e-3, help="Newton stop ||g||(normalized) at final amplitude")
    ap.add_argument("--imp", type=float, default=1e-3, help="tiny imperfection along (Xc-flat) to seed")
    ap.add_argument("--lbfgs_warm", type=int, default=0, help="if >0: L-BFGS K iters to reach the buckled basin, then Newton polish")
    a = ap.parse_args()
    d = load(a.data, a.tag); nV, nE = d["nV"], d["nE"]; n = 3 * nV + nE
    print(f"jax device={jax.devices()[0]}  {os.path.basename(a.data)} nDOF={n}  C++ amp={planar_amp(d['Xc']):.3f}mm")

    Eref = d["Eref"]
    @partial(jax.jit, static_argnums=())
    def E(x, ab, at):
        V = x[:3 * nV].reshape(nV, 3); ph = x[3 * nV:]
        return dbe.total_energy_VPhi(V, ph, d["Fj"], d["edges"], d["fe"], d["signs"], d["va"], d["vb"],
                                     ab, at, d["bform"], Y, NU, T) / Eref
    gradx = jax.jit(jax.grad(E, argnums=0))
    @jax.jit
    def hvp(x, v, ab, at):
        return jax.jvp(lambda xx: gradx(xx, ab, at), (x,), (v,))[1]

    a_flat = d["a_flat"]; a_bot_full = d["a_bot"]; a_top_full = d["a_top"]
    # seed: flat + tiny imperfection along the buckled direction (so the dihedral / Hessian is defined)
    imp = np.asarray(d["Xc"]) - np.asarray(d["V"])
    seed = np.asarray(d["V"]) + a.imp * imp
    x = jnp.asarray(np.concatenate([seed.reshape(-1), np.zeros(nE)]))
    mv_count = [0]

    def newton_at(s, x, gtol, maxnewton):
        ab = (1.0 - s) * a_flat + s * a_bot_full       # ramp the eigenstrain (membrane + bending)
        at = (1.0 - s) * a_flat + s * a_top_full
        x_cur = [x]
        def mv(v):
            mv_count[0] += 1
            return np.asarray(hvp(x_cur[0], jnp.asarray(v, jnp.float64), ab, at))
        A = LinearOperator((n, n), matvec=mv, dtype=np.float64)
        g0n = None; nit = 0
        for it in range(maxnewton):
            g = np.asarray(gradx(x_cur[0], ab, at)); gn = float(np.linalg.norm(g))
            if g0n is None: g0n = gn
            if gn < gtol: break
            dx, info = minres(A, -g, rtol=a.innertol, maxiter=a.inner)
            gd = float(np.dot(g, dx))
            if gd >= 0:                                # not a descent direction -> steepest descent
                dx = -g; gd = -float(np.dot(g, g))
            f0 = float(E(x_cur[0], ab, at)); t = 1.0           # Armijo backtracking line search
            for _ in range(40):
                if float(E(x_cur[0] + t * jnp.asarray(dx), ab, at)) <= f0 + 1e-4 * t * gd: break
                t *= 0.5
            x_cur[0] = x_cur[0] + t * jnp.asarray(dx); nit += 1
        gfin = float(np.linalg.norm(np.asarray(gradx(x_cur[0], ab, at))))
        return x_cur[0], nit, (g0n or 0.0), gfin

    t0 = time.time()
    if a.lbfgs_warm > 0:                                # HYBRID: L-BFGS to the basin, then Newton polish
        from ondevice_lbfgs import build_lbfgs
        Efull = lambda xx: E(xx, a_bot_full, a_top_full)
        mn = build_lbfgs(Efull, jax.value_and_grad(Efull), 10)
        xw = jnp.asarray(np.concatenate([seed.reshape(-1), np.zeros(nE)]))
        mn(xw, 5, jnp.asarray(0.0)); tw0 = time.time()
        x, fw, gw, kw = mn(xw, a.lbfgs_warm, jnp.asarray(0.0)); jax.block_until_ready(x)
        Vw = np.asarray(x)[:3 * nV].reshape(nV, 3)
        print(f"  L-BFGS warm {int(kw)} it ({time.time()-tw0:.1f}s): ||g||={float(gw):.2e} "
              f"amp={planar_amp(Vw):.3f}mm Procrustes={procrustes(Vw, d['Xc'])/d['sqrtA']*100:.3f}%")
        svals = [1.0]                                   # Newton polish at full amplitude only
    else:
        svals = np.linspace(0.0, 1.0, a.nsteps + 1)[1:]
    for i, s in enumerate(svals):
        final = (i == len(svals) - 1)
        gtol = a.gtol if final else 1e-2
        mxn = a.newton * 3 if final else a.newton
        x, nit, g0n, gfn = newton_at(float(s), x, gtol, mxn)
        Vf = np.asarray(x)[:3 * nV].reshape(nV, 3)
        print(f"  s={s:.3f}: {nit:2d} Newton it, ||g|| {g0n:.2e}->{gfn:.2e}, cum_HVP={mv_count[0]:5d}, amp={planar_amp(Vf):.3f}mm")
    jax.block_until_ready(x); wall = time.time() - t0
    Vf = np.asarray(x)[:3 * nV].reshape(nV, 3)
    pr = procrustes(Vf, d["Xc"]) / d["sqrtA"] * 100
    print(f"\n=> Newton-MINRES+continuation: {wall:.1f}s  total_HVP={mv_count[0]}  "
          f"amp_ratio={planar_amp(Vf)/planar_amp(d['Xc']):.3f}  Procrustes={pr:.3f}%")
    print(f"   (vs L-BFGS: 3213 mesh 48k it/31s, 12625 mesh 122k it/224s; C++ HLBFGS 151s big mesh)")


if __name__ == "__main__":
    main()
