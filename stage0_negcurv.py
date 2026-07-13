"""Advisor's decisive test: is plain Newton refusing to buckle because of NEGATIVE CURVATURE?

At an under-buckled state x* (L-BFGS warm to amp~1.37mm), compute the most-negative eigenpair (lam_min,
v_min) of H(x*). If moving along the sign of v_min that LOWERS energy also RAISES the buckling amplitude,
then the buckling direction IS a negative-curvature mode -- and plain Newton (d_i = -g_i/lam_i) steps the
WRONG way along it. The fix is then eigenvalue-modified Newton (flip the few negative modes), ~a day, not
arc-length. If instead no negative mode lowers-E-and-raises-amp, the picture is different.
"""
import argparse, os, sys, time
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


def planar_amp(P):
    cP = P - P.mean(0); n = np.linalg.svd(cP, full_matrices=False)[2][2]; return np.sqrt(((cP @ n) ** 2).mean()) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--tag", default="bilayer_zigzag")
    ap.add_argument("--warm", type=int, default=8000); ap.add_argument("--imp", type=float, default=1e-3)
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
    print(f"jax {jax.devices()[0]} {os.path.basename(a.data)} nDOF={n} C++ amp={planar_amp(Xc):.3f}mm")

    def E(x):
        Vv = x[:3 * nV].reshape(nV, 3); ph = x[3 * nV:]
        return dbe.total_energy_VPhi(Vv, ph, Fj, edges, fe, signs, va, vb, a_bot, a_top, bform, Y, NU, T) / Eref
    grad = jax.jit(jax.grad(E))
    # warm to an under-buckled state
    seed = np.asarray(V) + a.imp * (np.asarray(Xc) - np.asarray(V))
    x0 = jnp.asarray(np.concatenate([seed.reshape(-1), np.zeros(nE)]))
    mn = build_lbfgs(E, jax.value_and_grad(E), 10); mn(x0, 5, jnp.asarray(0.0))
    xs, fs, gs, ks = mn(x0, a.warm, jnp.asarray(0.0)); jax.block_until_ready(xs)
    xstar = np.asarray(xs); amp0 = planar_amp(xstar[:3 * nV].reshape(nV, 3))
    print(f"warm {int(ks)} it: ||g||={float(gs):.2e} amp={amp0:.3f}mm (target {planar_amp(Xc):.2f})")

    @jax.jit
    def hvp(v): return jax.jvp(grad, (xs,), (v,))[1]
    nmv = [0]
    def mv(v):
        nmv[0] += 1; return np.asarray(hvp(jnp.asarray(v, jnp.float64)))
    A = LinearOperator((n, n), matvec=mv, dtype=np.float64)
    lam_max = float(eigsh(A, k=1, which="LA", tol=1e-4, return_eigenvectors=False)[0])
    sig = abs(lam_max) * 1.02
    Ash = LinearOperator((n, n), matvec=lambda v: sig * v - mv(v), dtype=np.float64)
    mu, Vv = eigsh(Ash, k=6, which="LA", tol=1e-4)               # largest of sig I - A = smallest of A
    lam = sig - mu; order = np.argsort(lam); lam = lam[order]; Vv = Vv[:, order]
    print(f"H(x*) lambda_max={lam_max:.3e}  most-negative 6: {['%.3e'%l for l in lam[:6]]}")
    g = np.asarray(grad(xs))
    for j in range(min(3, Vv.shape[1])):
        if lam[j] >= 0: continue
        v = Vv[:, j]; v = v / np.linalg.norm(v)
        # pick sign that lowers E (downhill along the negative-curvature mode)
        scan = []
        for alpha in [-0.05, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.05]:
            xa = xstar + alpha * v
            Ea = float(E(jnp.asarray(xa))); ampa = planar_amp(xa[:3 * nV].reshape(nV, 3))
            scan.append((alpha, Ea, ampa))
        E0 = float(E(xs))
        best = min(scan, key=lambda t: t[1])
        print(f"  mode {j} lam={lam[j]:.3e}: along v_min, best E {best[1]:.4f} (E0 {E0:.4f}) at alpha={best[0]} "
              f"-> amp {best[2]:.3f}mm (amp0 {amp0:.3f})  {'LOWERS-E & RAISES-AMP' if best[1]<E0 and best[2]>amp0 else 'no'}")
    print("=> if a negative mode LOWERS-E & RAISES-AMP: eigenvalue-modified Newton (flip negatives) is the fix.")


if __name__ == "__main__":
    main()
