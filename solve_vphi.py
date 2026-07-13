"""P2 augmented (V, phi) solver on the validated two-layer DCS energy.

WARM-START GATE (the decisive accuracy test): seed V = C++ shape Xc, phi = 0, minimize
E(V, phi) jointly. If the faithful energy's minimum reproduces the C++ shape (planar
amplitude ratio ~1.0, NOT the lifted operator's 0.63x), the rewrite hits the accuracy goal.
Also a FROM-FLAT run (seed flat+bump) to test prediction. Uses the on-device L-BFGS.
"""
import argparse, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
for c in [os.path.join(ROOT, "PSM2025"), ROOT]:
    if os.path.isdir(os.path.join(c, "psm_jax2")): sys.path.insert(0, c); break
sys.path.insert(0, os.path.join(ROOT, "compare")); sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "cpp_run_zz"))
    ap.add_argument("--tag", default="bilayer_zigzag")
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--maxiter", type=int, default=40000)
    ap.add_argument("--gtol", type=float, default=1e-9)
    ap.add_argument("--mode", default="both", choices=["warm", "flat", "both"])
    ap.add_argument("--phiscale", type=float, default=1.0, help="optimize phi/phiscale (precondition V vs phi)")
    a = ap.parse_args()
    os.environ.setdefault("JAX_ENABLE_X64", "1" if a.dtype == "float64" else "0")
    import jax, jax.numpy as jnp
    import _cpp_io as io
    from psm_jax2.operators import build_edge_topology
    from ondevice_lbfgs import build_lbfgs
    import dcs_bilayer_energy as dbe
    dt = jnp.float64 if a.dtype == "float64" else jnp.float32
    p = lambda s: os.path.join(a.data, f"{a.tag}_{s}.dat")
    M = np.array([[0., -1.], [1., -1.]]); to = lambda x: np.einsum("ki,nkl,lj->nij", M, x, M)

    V = io.read_vertices(p("init_vertices")); F = io.read_faces(p("init_topo_faces"))
    a_bot = jnp.asarray(to(io.read_perface_2x2(p("init_aform_bot"))), dt)
    a_top = jnp.asarray(to(io.read_perface_2x2(p("init_aform_top"))), dt)
    bform = jnp.asarray(to(io.read_perface_2x2(p("init_bform"))), dt)
    if os.path.exists(p("final_Xc")):
        Xc = io.read_vertices(p("final_Xc"))
    else:                                            # compare/*_exp dumps Xc in the .vtp
        Xc, _ = io.read_deformed_vtp(os.path.join(a.data, f"{a.tag}_final.vtp"))
    cpp = {q.split()[0]: float(q.split()[-1]) for q in open(p("energies")) if len(q.split()) >= 2}

    Fj = jnp.asarray(F); edges = build_edge_topology(jnp.asarray(V), Fj)
    fe, signs = dbe.build_geom_topology(F, edges)
    va, vb = dbe.edge_dirs(Fj, edges)
    signs = signs.astype(dt)
    nV = V.shape[0]; nE = int(np.asarray(edges.edge_v0).shape[0])
    Eref = abs(cpp["bottomstretching_aa"] + cpp["topstretching_aa"])
    dev = str(jax.devices()[0])
    print(f"[{a.tag}] nV={nV} nF={F.shape[0]} nE={nE} dev={dev} dtype={a.dtype} Eref={Eref:.3e}")

    def unflat(x): return x[:3 * nV].reshape(nV, 3), x[3 * nV:]

    def Eflat(x):
        Vv, ph = unflat(x)
        return dbe.total_energy_VPhi(Vv, a.phiscale * ph, Fj, edges, fe, signs, va, vb, a_bot, a_top, bform, 1.0, 0.33, 5e-4) / Eref
    vg = jax.value_and_grad(Eflat)
    minimize = build_lbfgs(Eflat, vg, 10)

    def planar_amp(P):
        cP = P - P.mean(0); n = np.linalg.svd(cP, full_matrices=False)[2][2]; d = cP @ n
        return np.sqrt((d ** 2).mean()) * 1e3, (d.max() - d.min()) * 1e3

    def procrustes(A, B):
        Ac, Bc = A - A.mean(0), B - B.mean(0); U, S, Vt = np.linalg.svd(Ac.T @ Bc)
        best = None
        for dd in ([1, 1, 1.], [1, 1, -1.]):
            R = Vt.T @ np.diag(dd) @ U.T; A2 = Ac @ R.T + B.mean(0)
            r = np.sqrt(((A2 - B) ** 2).sum(1).mean())
            if best is None or r < best: best = r
        return best
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    sqrtA = np.sqrt(0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())
    amp_cpp, p2p_cpp = planar_amp(Xc)
    print(f"[target] C++ Xc planar amp = {amp_cpp:.3f} mm (p2p {p2p_cpp:.3f})")

    def run(x0, label):
        x0 = jnp.asarray(x0, dt)
        minimize(x0, 5, jnp.asarray(0.0, dt))  # compile
        t0 = time.time()
        xf, ff, gf, nit = minimize(x0, a.maxiter, jnp.asarray(a.gtol, dt)); jax.block_until_ready(xf)
        wall = time.time() - t0
        Vf, phf = unflat(np.asarray(xf)); phf = a.phiscale * phf
        amp, p2p = planar_amp(Vf); proc = procrustes(Vf, Xc)
        print(f"\n[{label}] E/E0={float(ff):.5f} gnorm={float(gf):.2e} nit={int(nit)} wall={wall:.1f}s")
        print(f"  planar amp {amp:.3f} mm  ratio vs C++ {amp/amp_cpp:.3f}  (p2p ratio {p2p/p2p_cpp:.3f})")
        print(f"  Procrustes RMS/sqrtA = {proc/sqrtA*100:.2f}%   phi rms = {np.sqrt(np.mean(phf**2)):.4f} rad")
        return amp / amp_cpp

    if a.mode in ("warm", "both"):
        run(np.concatenate([Xc.reshape(-1), np.zeros(nE)]), "WARM (seed V=Xc, phi=0)")
    if a.mode in ("flat", "both"):
        rng = np.random.default_rng(0)
        seed = V.copy(); seed[:, 2] += 5e-4 * rng.standard_normal(nV)
        run(np.concatenate([seed.reshape(-1), np.zeros(nE)]), "FROM-FLAT (seed flat+bump, phi=0)")


if __name__ == "__main__":
    main()
