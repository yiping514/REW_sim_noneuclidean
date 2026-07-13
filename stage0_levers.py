"""Stage 0 lever measurement — ITERATIONS-TO-ENERGY-CONVERGENCE from flat, per lever, per mesh.

Why energy, not gnorm: the from-flat solve reaches the C++ shape (Procrustes 0.06%) while gnorm is
still ~1e-2 and plateaued (flat near-buckling landscape) -> gnorm never hits a tight gtol, so every
lever would falsely run to the iteration cap. The ENERGY decreases monotonically to the C++ value;
"iterations until E is within 0.3% of the C++ energy" is a clean, shift-free convergence measure.

The decisive S0 readout: does iters-to-converge stop scaling with DOF under a lever?
  baseline   : Armijo L-BFGS, seed = flat + tiny random z-bump, phi=0              (today's solver)
  imperf     : seed = flat + frac*(Xc - flat)  (the true buckled direction; oracle imperfection)
  blockprec  : V/phi diagonal block rescale (phiscale = sqrt(V/phi diag ratio) from the spectrum)
  imperf+blockprec : both.
Run on the server GPU. A lever "wins" only if iters stop growing with DOF (mesh-independent).
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
for c in [os.path.join(ROOT, "PSM2025"), ROOT]:
    if os.path.isdir(os.path.join(c, "psm_jax2")): sys.path.insert(0, c); break
sys.path.insert(0, os.path.join(ROOT, "compare")); sys.path.insert(0, HERE)
os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax, jax.numpy as jnp
from jax import lax
import _cpp_io as io
from psm_jax2.operators import build_edge_topology
import dcs_bilayer_energy as dbe

M = np.array([[0., -1.], [1., -1.]]); to = lambda a: np.einsum("ki,nkl,lj->nij", M, a, M)
Y, NU, T = 1.0, 0.33, 5e-4


def build_lbfgs_hist(E, vg, m, c1=1e-4, max_ls=45, curv_eps=1e-8):
    """Faithful copy of compare/ondevice_lbfgs.build_lbfgs, but stops at ENERGY convergence
    (f <= target) and returns the iteration k_hit at which it first crossed. -1 if never."""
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

    def minimize(x0, maxiter, target):
        n = x0.shape[0]; dtype = x0.dtype
        f0, g0 = vg(x0)
        S = jnp.zeros((m, n), dtype); Y = jnp.zeros((m, n), dtype); rho = jnp.zeros((m,), dtype)
        target = jnp.asarray(target, dtype); c1c = jnp.asarray(c1, dtype)

        def cond(st):
            x, g, f, S, Y, rho, k, gn, khit = st
            return (k < maxiter) & (khit < 0)             # stop at energy convergence or cap

        def body(st):
            x, g, f, S, Y, rho, k, gn, khit = st
            d = two_loop(g, S, Y, rho); dg = jnp.dot(g, d)
            d = jnp.where(dg < 0, d, -g); dg = jnp.where(dg < 0, dg, -jnp.dot(g, g))
            t0 = jnp.asarray(1.0, dtype); f_t0 = E(x + t0 * d)
            def ls_cond(c):
                t, ft, j = c
                return ((ft > f + c1c * t * dg) | ~jnp.isfinite(ft)) & (j < max_ls)
            def ls_body(c):
                t, ft, j = c; t2 = 0.5 * t
                return (t2, E(x + t2 * d), j + 1)
            t, ft, _ = lax.while_loop(ls_cond, ls_body, (t0, f_t0, 0))
            x_new = x + t * d; f_new, g_new = vg(x_new)
            s = x_new - x; y = g_new - g; ys = jnp.dot(y, s)
            sn = jnp.sqrt(jnp.dot(s, s)); yn = jnp.sqrt(jnp.dot(y, y))
            accept = ys > curv_eps * sn * yn
            S2 = jnp.concatenate([S[1:], s[None]], 0); Y2 = jnp.concatenate([Y[1:], y[None]], 0)
            rho2 = jnp.concatenate([rho[1:], (1.0 / ys)[None]])
            S = jnp.where(accept, S2, S); Y = jnp.where(accept, Y2, Y); rho = jnp.where(accept, rho2, rho)
            khit = jnp.where((khit < 0) & (f_new <= target), k + 1, khit)
            return (x_new, g_new, f_new, S, Y, rho, k + 1, jnp.sqrt(jnp.dot(g_new, g_new)), khit)

        gn0 = jnp.sqrt(jnp.dot(g0, g0))
        st0 = (x0, g0, f0, S, Y, rho, jnp.asarray(0), gn0, jnp.asarray(-1))
        x, g, f, S, Y, rho, k, gn, khit = lax.while_loop(cond, body, st0)
        return x, f, gn, k, khit
    return jax.jit(minimize, static_argnums=())


def load(data, tag):
    p = lambda s: os.path.join(data, f"{tag}_{s}.dat")
    V = io.read_vertices(p("init_vertices")); F = io.read_faces(p("init_topo_faces"))
    a_bot = jnp.asarray(to(io.read_perface_2x2(p("init_aform_bot"))))
    a_top = jnp.asarray(to(io.read_perface_2x2(p("init_aform_top"))))
    bform = jnp.asarray(to(io.read_perface_2x2(p("init_bform"))))
    Xc = io.read_vertices(p("final_Xc")) if os.path.exists(p("final_Xc")) else None
    cpp = {q.split()[0]: float(q.split()[-1]) for q in open(p("energies")) if len(q.split()) >= 2}
    Fj = jnp.asarray(F); edges = build_edge_topology(jnp.asarray(V), Fj)
    fe, signs = dbe.build_geom_topology(F, edges); va, vb = dbe.edge_dirs(Fj, edges)
    Eref = abs(cpp.get("bottomstretching_aa", 0.0) + cpp.get("topstretching_aa", 0.0)) or 1.0
    _comps6 = ["bottomstretching_aa", "bottombending_bb", "bottommixed_ab",
               "topstretching_aa", "topbending_bb", "topmixed_ab"]
    E_cpp_norm = sum(cpp.get(k, 0.0) for k in _comps6) / Eref
    nV = V.shape[0]; nE = int(np.asarray(edges.edge_v0).shape[0])
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    sqrtA = np.sqrt(0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())
    return dict(V=V, F=F, Fj=Fj, edges=edges, fe=fe, signs=signs, va=va, vb=vb, a_bot=a_bot,
                a_top=a_top, bform=bform, Xc=Xc, Eref=Eref, E_cpp_norm=E_cpp_norm,
                nV=nV, nE=nE, sqrtA=sqrtA, data=data, tag=tag)


def planar_amp(P):
    cP = P - P.mean(0); n = np.linalg.svd(cP, full_matrices=False)[2][2]; return np.sqrt(((cP @ n) ** 2).mean()) * 1e3


def procrustes(A, B):
    if B is None: return float("nan")
    Ac = A - A.mean(0); U, S, Vt = np.linalg.svd(Ac.T @ (B - B.mean(0))); best = None
    for dd in ([1, 1, 1.], [1, 1, -1.]):
        R = Vt.T @ np.diag(dd) @ U.T; r = np.sqrt(((Ac @ R.T + B.mean(0) - B) ** 2).sum(1).mean())
        best = r if best is None or r < best else best
    return best


def make_min(d, phiscale):
    nV = d["nV"]
    def E(x):
        V = x[:3 * nV].reshape(nV, 3); ph = phiscale * x[3 * nV:]
        return dbe.total_energy_VPhi(V, ph, d["Fj"], d["edges"], d["fe"], d["signs"], d["va"], d["vb"],
                                     d["a_bot"], d["a_top"], d["bform"], Y, NU, T) / d["Eref"]
    return build_lbfgs_hist(E, jax.value_and_grad(E), 10), E


def seed_bump(d, scale=5e-4):
    rng = np.random.default_rng(0); s = d["V"].copy(); s[:, 2] += scale * rng.standard_normal(d["nV"]); return s


def seed_mode(d, frac=0.03):
    f = os.path.join(d["data"], f"{d['tag']}_imperf_V.npy")
    if not os.path.exists(f): return None
    return d["V"].copy() + frac * np.load(f)            # small step along the TRUE buckled direction


def run(minimize, Efn, x0, d, maxiter, target, label):
    x0 = jnp.asarray(x0)
    minimize(x0, 5, jnp.asarray(target))                # compile
    t0 = time.time(); xf, ff, gf, nit, khit = minimize(x0, maxiter, jnp.asarray(target)); jax.block_until_ready(xf)
    wall = time.time() - t0; nV = d["nV"]; Vf = np.asarray(xf)[:3 * nV].reshape(nV, 3)
    amp = planar_amp(Vf); ampc = planar_amp(d["Xc"]); pr = procrustes(Vf, d["Xc"]) / d["sqrtA"] * 100
    khit = int(khit); conv = khit > 0
    iters = khit if conv else int(nit)
    flag = "" if conv else "  [DID NOT reach C++ energy]"
    print(f"  [{label:18s}] iters={iters:7d}{'' if conv else '+'} wall={wall:6.1f}s "
          f"E/E0={float(ff):.4f} amp_ratio={amp/ampc:.3f} Procrustes={pr:.3f}%{flag}")
    return dict(label=label, mesh=os.path.basename(d["data"]), nDOF=3 * nV + d["nE"],
                iters=iters, converged=conv, wall=round(wall, 1),
                E_over_E0=float(ff), amp_ratio=float(amp / ampc), procrustes_pct=float(pr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--tag", default="bilayer_zigzag")
    ap.add_argument("--maxiter", type=int, default=200000)
    ap.add_argument("--etol", type=float, default=0.003, help="converge when E within etol of C++ E")
    ap.add_argument("--levers", nargs="+", default=["baseline", "imperf", "blockprec", "imperf+blockprec"])
    a = ap.parse_args()
    print(f"jax device={jax.devices()[0]}")
    try:
        sp = json.load(open(os.path.join(HERE, "stage0_spectrum_results.json")))
    except Exception:
        sp = []
    allres = []
    for data in a.data:
        d = load(data, a.tag); key = os.path.basename(data)
        ratio = next((r["Vphi_diag_ratio"] for r in sp if r.get("data") == key), 1.0)
        phiscale = float(np.sqrt(max(ratio, 1e-12)))
        target = d["E_cpp_norm"] * (1.0 + a.etol)
        Eflat0 = float(make_min(d, 1.0)[1](jnp.asarray(np.concatenate([d["V"].reshape(-1), np.zeros(d["nE"])]))))
        print(f"\n##### {key} nV={d['nV']} nDOF={3*d['nV']+d['nE']}  C++ amp={planar_amp(d['Xc']):.3f}mm  "
              f"E_flat/E0={Eflat0:.3f} -> E_cpp/E0={d['E_cpp_norm']:.4f} (target {target:.4f})  "
              f"phiscale={phiscale:.3g} #####")
        for lev in a.levers:
            ps = phiscale if "blockprec" in lev else 1.0
            seed = seed_mode(d) if "imperf" in lev else seed_bump(d)
            if seed is None:
                print(f"  [{lev}] SKIP (no imperfection file)"); continue
            mn, Ef = make_min(d, ps)
            x0 = np.concatenate([seed.reshape(-1), np.zeros(d["nE"])])
            allres.append(run(mn, Ef, x0, d, a.maxiter, target, lev))
    json.dump(allres, open(os.path.join(HERE, "stage0_levers_results.json"), "w"), indent=2)
    print("\n===== ITERATIONS-to-C++ vs DOF, per lever (decisive) =====")
    by = {}
    for r in allres: by.setdefault(r["label"], []).append(r)
    for lev, rs in by.items():
        rs = sorted(rs, key=lambda r: r["nDOF"])
        line = " -> ".join(f"{r['iters']}{'' if r['converged'] else '+'}@{r['nDOF']}" for r in rs)
        if len(rs) >= 2 and rs[0]["iters"] > 0:
            itr = rs[-1]["iters"] / max(rs[0]["iters"], 1); dofr = rs[-1]["nDOF"] / rs[0]["nDOF"]
            p = np.log(max(itr, 1e-9)) / np.log(dofr)
            tag = "MESH-INDEPENDENT" if itr < 1.5 else f"scales iters~DOF^{p:.2f}"
            print(f"  {lev:18s}: {line}   [{tag}]")
        else:
            print(f"  {lev:18s}: {line}")
    print("\nsaved -> stage0_levers_results.json")


if __name__ == "__main__":
    main()
