"""phi-ELIMINATION DE-RISK GATE: are the soft (near-null) Hessian modes phi-DOMINANT?

The plan: static condensation of the edge-director DOFs phi (Schur complement S = H_VV - H_Vphi H_phiphi^-1
H_phiV on the vertex DOFs V) to get (a) a well-conditioned V-only forward solve and (b) a well-posed V-only
adjoint for scalable toolpath inverse design. This WORKS iff the soft near-null modes (the kappa~1/t^2 culprits,
eigenvalue ~1e-9) live in the phi block: condensing phi then removes them from the spectrum. If instead the
soft modes carry large V-mass, condensation only PARTIALLY helps and the V-problem stays soft -> report before
building. This is the 1-hour gate.

Metric per soft eigenvector v: phi-mass = ||v_phi||^2 / ||v||^2  (v_phi = the last nE entries, the directors).
Linearize H at a RELAXED stationary point near the C++ solution Xc (flat is a coordinate singularity; an
un-relaxed (Xc, phi=0) is non-stationary in phi). Softest modes via shifted Lanczos sig*I - H (eigsh LA).
"""
import argparse, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
for c in [os.path.join(ROOT, "PSM2025"), ROOT]:
    if os.path.isdir(os.path.join(c, "psm_jax2")): sys.path.insert(0, c); break
sys.path.insert(0, os.path.join(ROOT, "compare")); sys.path.insert(0, HERE)
os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax, jax.numpy as jnp
from scipy.sparse.linalg import LinearOperator, eigsh
import _cpp_io as io
from psm_jax2.operators import build_edge_topology
from ondevice_lbfgs import build_lbfgs
import dcs_bilayer_energy as dbe

M = np.array([[0., -1.], [1., -1.]]); to = lambda a: np.einsum("ki,nkl,lj->nij", M, a, M)
Y, NU, T = 1.0, 0.33, 5e-4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--tag", default="bilayer_zigzag")
    ap.add_argument("--k", type=int, default=20, help="how many softest modes to examine")
    ap.add_argument("--warm", type=int, default=6000, help="L-BFGS steps to relax (Xc,0) to stationary")
    a = ap.parse_args()
    p = lambda s: os.path.join(a.data, f"{a.tag}_{s}.dat")
    V = io.read_vertices(p("init_vertices")); F = io.read_faces(p("init_topo_faces"))
    a_bot = jnp.asarray(to(io.read_perface_2x2(p("init_aform_bot"))))
    a_top = jnp.asarray(to(io.read_perface_2x2(p("init_aform_top"))))
    bform = jnp.asarray(to(io.read_perface_2x2(p("init_bform"))))
    Xc = io.read_vertices(p("final_Xc"))
    cpp = {q.split()[0]: float(q.split()[-1]) for q in open(p("energies")) if len(q.split()) >= 2}
    Eref = abs(cpp.get("bottomstretching_aa", 0.) + cpp.get("topstretching_aa", 0.)) or 1.0
    Fj = jnp.asarray(F); edges = build_edge_topology(jnp.asarray(V), Fj)
    fe, signs = dbe.build_geom_topology(F, edges); va, vb = dbe.edge_dirs(Fj, edges)
    nV = V.shape[0]; nE = int(np.asarray(edges.edge_v0).shape[0]); n = 3 * nV + nE
    print(f"jax {jax.devices()[0]} {os.path.basename(a.data)} nV={nV} nE={nE} nDOF={n} (V={3*nV}, phi={nE})")

    def E(x):
        Vv = x[:3 * nV].reshape(nV, 3); ph = x[3 * nV:]
        return dbe.total_energy_VPhi(Vv, ph, Fj, edges, fe, signs, va, vb, a_bot, a_top, bform, Y, NU, T) / Eref
    grad = jax.jit(jax.grad(E))
    x0 = jnp.asarray(np.concatenate([np.asarray(Xc).reshape(-1), np.zeros(nE)]))
    mn = build_lbfgs(E, jax.value_and_grad(E), 10); mn(x0, 5, jnp.asarray(0.0))
    xs, fs, gs, ks = mn(x0, a.warm, jnp.asarray(0.0)); jax.block_until_ready(xs)
    print(f"relaxed (Xc,0)->stationary in {int(ks)} it, ||g||={float(gs):.2e}")

    @jax.jit
    def hvp(v): return jax.jvp(grad, (xs,), (v,))[1]
    nmv = [0]
    def mv(v):
        nmv[0] += 1; return np.asarray(hvp(jnp.asarray(v, jnp.float64)))
    A = LinearOperator((n, n), matvec=mv, dtype=np.float64)
    lam_max = float(eigsh(A, k=1, which="LA", tol=1e-4, return_eigenvectors=False)[0])
    sig = abs(lam_max) * 1.02
    Ash = LinearOperator((n, n), matvec=lambda v: sig * v - mv(v), dtype=np.float64)
    mu, Vv = eigsh(Ash, k=a.k, which="LA", tol=1e-5)            # largest of sigI-A = smallest of A
    lam = sig - mu; order = np.argsort(lam); lam = lam[order]; Vv = Vv[:, order]

    print(f"\nlam_max={lam_max:.3e}  (kappa ~ lam_max/lam_min). softest {a.k} modes:")
    print("  idx   lambda          phi_mass   V_mass")
    pm = []
    for j in range(a.k):
        v = Vv[:, j]; vph = v[3 * nV:]; phim = float(vph @ vph) / float(v @ v); pm.append(phim)
        print(f"  {j:3d}  {lam[j]:.4e}    {phim:.4f}    {1 - phim:.4f}")
    pm = np.array(pm)
    print(f"\nsoftest-{a.k}: mean phi-mass {pm.mean():.3f}, min {pm.min():.3f}, max {pm.max():.3f}")
    genuinely_soft = lam < 1e-3 * abs(lam_max)
    if genuinely_soft.any():
        print(f"GENUINELY SOFT (lambda < 1e-3*lam_max): {int(genuinely_soft.sum())} modes, "
              f"phi-mass mean {pm[genuinely_soft].mean():.3f} min {pm[genuinely_soft].min():.3f}")
    print("\nVERDICT GUIDE: phi-mass >0.9 on the soft modes => condensation removes them, V-problem clean "
          "(BUILD). 0.7-0.9 => mostly helps. <0.7 => significant V-leakage, condensation only partial (REPORT).")


if __name__ == "__main__":
    main()
