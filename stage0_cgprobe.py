"""Stage 0 CG probe (advisor's decisive test before building any preconditioner).

The inner-CG cost a Newton step pays = iterations of plain CG to solve H(Xc) x = b. This captures
eigenvalue CLUSTERING (which kappa misses): if the soft phi-modes deflate, CG is cheap (~50-300) and
unpreconditioned Newton-CG is viable; if O(nE) soft modes are smeared across decades, CG pays ~sqrt(kappa)
(~1000+) and a phi-aware preconditioner is needed. H(Xc) is SPD on the range but has 6 rigid null modes,
so project b off the rigid space (translations + rotations of V; phi-part of rigid modes = 0).
"""
import argparse, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
for c in [os.path.join(ROOT, "PSM2025"), ROOT]:
    if os.path.isdir(os.path.join(c, "psm_jax2")): sys.path.insert(0, c); break
sys.path.insert(0, os.path.join(ROOT, "compare")); sys.path.insert(0, HERE)
os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax, jax.numpy as jnp
from scipy.sparse.linalg import LinearOperator, cg, minres
import _cpp_io as io
from ondevice_lbfgs import build_lbfgs
from psm_jax2.operators import build_edge_topology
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
    Fj = jnp.asarray(F); edges = build_edge_topology(jnp.asarray(V), Fj)
    fe, signs = dbe.build_geom_topology(F, edges); va, vb = dbe.edge_dirs(Fj, edges)
    nV = V.shape[0]; nE = int(np.asarray(edges.edge_v0).shape[0])
    return dict(V=V, F=F, Fj=Fj, edges=edges, fe=fe, signs=signs, va=va, vb=vb,
                a_bot=a_bot, a_top=a_top, bform=bform, Xc=Xc, nV=nV, nE=nE)


def rigid_basis(V, nE):
    """6 rigid modes (3 translations + 3 rotations of V; phi-part = 0), orthonormal columns."""
    nV = V.shape[0]; c = V.mean(0); R = V - c; n = 3 * nV + nE
    cols = []
    for k in range(3):
        t = np.zeros((nV, 3)); t[:, k] = 1.0; cols.append(t)
    for ax in np.eye(3):
        cols.append(np.cross(ax[None, :], R))         # infinitesimal rotation
    B = np.zeros((n, 6))
    for j, cc in enumerate(cols):
        B[:3 * nV, j] = cc.reshape(-1)
    Q, _ = np.linalg.qr(B)                             # orthonormalize
    return Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--tag", default="bilayer_zigzag")
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--maxiter", type=int, default=3000)
    ap.add_argument("--relax", type=int, default=8000, help="L-BFGS iters to reach a ~stationary point first")
    ap.add_argument("--nb", type=int, default=1)
    a = ap.parse_args()
    print(f"jax device={jax.devices()[0]}")
    for data in a.data:
        d = load(data, a.tag); nV, nE = d["nV"], d["nE"]; n = 3 * nV + nE
        def E(x):
            Vv = x[:3 * nV].reshape(nV, 3); ph = x[3 * nV:]
            return dbe.total_energy_VPhi(Vv, ph, d["Fj"], d["edges"], d["fe"], d["signs"], d["va"],
                                         d["vb"], d["a_bot"], d["a_top"], d["bform"], Y, NU, T)
        vg = jax.value_and_grad(E); grad = jax.jit(jax.grad(E))
        x0 = jnp.asarray(np.concatenate([np.asarray(d["Xc"]).reshape(-1), np.zeros(nE)]))
        # (Xc, phi=0) is NOT stationary (phi* != 0) -> H there is indefinite. Relax briefly first.
        mn = build_lbfgs(E, vg, 10); g0 = float(jnp.linalg.norm(grad(x0)))
        xr, fr, gr, kr = mn(x0, a.relax, jnp.asarray(0.0)); jax.block_until_ready(xr); x_ref = xr
        print(f"\n##### {os.path.basename(data)} nDOF={n} #####  relaxed {int(kr)} it: ||g|| {g0:.2e}->{float(gr):.2e}")
        @jax.jit
        def hvp(v): return jax.jvp(grad, (x_ref,), (v,))[1]
        nmv = [0]
        def mv(v):
            nmv[0] += 1; return np.asarray(hvp(jnp.asarray(v, jnp.float64)))
        A = LinearOperator((n, n), matvec=mv, dtype=np.float64)
        Q = rigid_basis(np.asarray(d["V"]), nE); proj = lambda v: v - Q @ (Q.T @ v)
        rng = np.random.default_rng(0)
        for ib in range(a.nb):
            # b = H @ r is GUARANTEED in range(H) (the Newton RHS = gradient is too; a random b is
            # mostly in the ~1e-9 near-null phi-space and is ill-posed). Solving H x = H r recovers r
            # (mod null) and the iter count reflects the TRUE range-conditioning incl. soft modes.
            r = proj(rng.standard_normal(n)); b = np.array(mv(r)); b = b / (np.linalg.norm(b) + 1e-300)
            for name, solver in [("MINRES", minres), ("CG", cg)]:
                it = [0]
                def cb(xk): it[0] += 1
                t0 = time.time(); xk, info = solver(A, b, rtol=a.rtol, maxiter=a.maxiter, callback=cb)
                res = np.linalg.norm(proj(b - A @ xk)); wall = time.time() - t0
                st = "conv" if info == 0 else (f"max{a.maxiter}" if info > 0 else "brk")
                print(f"  b#{ib} {name:6s}: iters={it[0]:5d}  res={res:.1e}  {st}  {wall:.1f}s")
    print("\n=> ~50-300: unpreconditioned Newton-CG VIABLE (no phi-precond needed).")
    print("=> ~1000+: need a phi-aware preconditioner; re-check soft-mode phi-purity (eigenvectors).")


if __name__ == "__main__":
    main()
