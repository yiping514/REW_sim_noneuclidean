"""Stage 0 — flat-state stiffness spectrum of the validated two-layer DCS energy.

The foundational diagnostic for the 10x-hard re-architecture. Builds the EXACT Hessian
K0 = d^2 E / d(V,phi)^2 at the flat rest config (V=init_vertices, phi=0) via autodiff
(dense; the local meshes are small enough), then reads off:

  * is flat an equilibrium?           -> ||grad E(flat)||
  * is flat unstable (buckling)?      -> # negative eigenvalues + most-negative magnitude
  * the elliptic conditioning         -> kappa = lambda_max / smallest-|nonrigid| ; how it
                                         SCALES with mesh size (run on 2+ sizes) => the O(h^-4)
                                         signature that says "diagonal won't fix it, need an
                                         operator/multigrid preconditioner".
  * the cheap fixed-scaling disparity -> V-block vs phi-block diagonal magnitudes (what a
                                         diagonal/Jacobi preconditioner CAN fix).
  * the buckling mode                 -> lowest non-rigid eigenvector, saved as a V-perturbation
                                         for mode-aligned imperfection injection (replaces the
                                         random z-bump).

Run on cpp_run_zz (small) and cpp_run_zz_full (larger) to get the scaling.
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
for c in [os.path.join(ROOT, "PSM2025"), ROOT]:
    if os.path.isdir(os.path.join(c, "psm_jax2")): sys.path.insert(0, c); break
sys.path.insert(0, os.path.join(ROOT, "compare")); sys.path.insert(0, HERE)
os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax, jax.numpy as jnp
import _cpp_io as io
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
    Xc = io.read_vertices(p("final_Xc")) if os.path.exists(p("final_Xc")) else None
    Fj = jnp.asarray(F); edges = build_edge_topology(jnp.asarray(V), Fj)
    fe, signs = dbe.build_geom_topology(F, edges); va, vb = dbe.edge_dirs(Fj, edges)
    nV = V.shape[0]; nE = int(np.asarray(edges.edge_v0).shape[0])
    return dict(V=V, F=F, Fj=Fj, edges=edges, fe=fe, signs=signs, va=va, vb=vb,
                a_bot=a_bot, a_top=a_top, bform=bform, Xc=Xc, nV=nV, nE=nE)


def make_E(d):
    nV = d["nV"]
    def E(x):
        V = x[:3 * nV].reshape(nV, 3); ph = x[3 * nV:]
        return dbe.total_energy_VPhi(V, ph, d["Fj"], d["edges"], d["fe"], d["signs"],
                                     d["va"], d["vb"], d["a_bot"], d["a_top"], d["bform"], Y, NU, T)
    return E


def analyze(data, tag, k_neg=16, n_hutch=24):
    """Matrix-free: exact Hessian-vector products via autodiff (no assembly -> scales to 74k DOF).

    CRITICAL: linearize at the SMOOTH C++ solution Xc, NOT at flat. The flat state is a coordinate
    singularity for the dihedral angle (|na-nb|->0 with the 1e-24 floor blows up the 2nd derivative
    ~1e35), so K0(flat) is numerical garbage and ARPACK never converges (confirmed). The stiffness
    at the bent solution is finite, ~SPD, and IS the asymptotic conditioning that bounds late-stage
    convergence. kappa = lambda_max / smallest-non-rigid; its SCALING with mesh is the O(h^-4) test."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    d = load(data, tag); nV, nE = d["nV"], d["nE"]; n = 3 * nV + nE
    if d["Xc"] is None:
        raise RuntimeError(f"need {tag}_final_Xc.dat in {data} (linearize at the smooth solution)")
    E = make_E(d); grad = jax.jit(jax.grad(E))
    x_flat = jnp.asarray(np.concatenate([np.asarray(d["V"]).reshape(-1), np.zeros(nE)]))
    e_flat = float(E(x_flat)); gnorm = float(np.linalg.norm(np.asarray(grad(x_flat))))  # critical-point check
    x_ref = jnp.asarray(np.concatenate([np.asarray(d["Xc"]).reshape(-1), np.zeros(nE)]))

    @jax.jit
    def hvp(v):                                          # exact H @ v at the bent solution Xc
        return jax.jvp(grad, (x_ref,), (v,))[1]
    nmv = [0]
    def mv(v):
        nmv[0] += 1
        return np.asarray(hvp(jnp.asarray(v, jnp.float64)))
    A = LinearOperator((n, n), matvec=mv, dtype=np.float64)

    t0 = time.time()
    lam_max = float(eigsh(A, k=1, which="LA", tol=1e-5, return_eigenvectors=False)[0])
    # spectral shift: (sigma I - A) is SPD; its LARGEST eigs (fast Lanczos) = A's SMALLEST.
    sigma = abs(lam_max) * 1.02   # JUST above lmax: keeps good relative spread for small eigs
    Ashift = LinearOperator((n, n), matvec=lambda v: sigma * v - mv(v), dtype=np.float64)
    mu = eigsh(Ashift, k=k_neg, which="LA", tol=1e-5, maxiter=1000, return_eigenvectors=False)
    w_sa = np.sort(sigma - mu)                           # ascending eigenvalues of A
    tmv = time.time() - t0
    rtol = 1e-7 * abs(lam_max)                           # rigid-body modes ~0 -> exclude
    n_neg = int((w_sa < -rtol).sum())
    nonrigid = np.abs(w_sa)[np.abs(w_sa) > rtol]
    lam_min_nr = float(nonrigid.min()) if nonrigid.size else float("nan")
    kappa = abs(lam_max) / lam_min_nr
    # imperfection seed = the TRUE buckled direction (Xc - flat), saved RAW (the harness scales it).
    # Oracle upper-bound for the imperfection lever; the from-flat lowest mode (computed at a
    # slightly-bent reference to dodge the singularity) is an S1 refinement.
    impV = np.asarray(d["Xc"]) - np.asarray(d["V"])
    np.save(os.path.join(data, f"{tag}_imperf_V.npy"), impV)
    # Hutchinson diagonal at Xc for the V vs phi scale disparity (what diagonal precond fixes)
    rng = np.random.default_rng(0); dacc = np.zeros(n)
    for _ in range(n_hutch):
        z = rng.integers(0, 2, n).astype(np.float64) * 2 - 1     # Rademacher +-1
        dacc += z * np.asarray(hvp(jnp.asarray(z)))
    diag = dacc / n_hutch; dV = np.abs(diag[:3 * nV]); dP = np.abs(diag[3 * nV:])
    res = dict(tag=tag, data=os.path.basename(data), nV=nV, nE=nE, nDOF=n,
               E_flat=e_flat, grad_norm_flat=gnorm, eig_solve_s=round(tmv, 1), n_matvec=nmv[0],
               lam_max=lam_max, lam_min_nonrigid=lam_min_nr, condition_number=kappa,
               n_negative_modes=n_neg, smallest_nonrigid=[float(x) for x in nonrigid[:6]],
               diagV_median=float(np.median(dV)), diagPhi_median=float(np.median(dP)),
               Vphi_diag_ratio=float(np.median(dV) / (np.median(dP) + 1e-300)))
    np.save(os.path.join(data, f"{tag}_eigvals_SA.npy"), w_sa)
    return res


def report(r):
    crit = ("~0 => flat is a CRITICAL point (saddle); from-flat starts on the unstable branch"
            if r["grad_norm_flat"] < 1e-4 else "nonzero => growth pushes it off flat")
    nr = ["%.3e" % x for x in r["smallest_nonrigid"]]
    print(f"\n===== {r['data']}/{r['tag']}  nV={r['nV']} nE={r['nE']} nDOF={r['nDOF']} "
          f"(eig at Xc: {r['eig_solve_s']}s, {r['n_matvec']} matvecs) =====")
    print(f"  flat: E={r['E_flat']:.3e}  ||grad E(flat)||={r['grad_norm_flat']:.3e}  ({crit})")
    print(f"  stiffness at Xc: lambda_max={r['lam_max']:.4e}  smallest-non-rigid={r['lam_min_nonrigid']:.4e}"
          f"  ({r['n_negative_modes']} negative)")
    print(f"    CONDITION NUMBER kappa = {r['condition_number']:.4e}    smallest non-rigid: {nr}")
    print(f"  V vs phi diagonal scale: V-median={r['diagV_median']:.3e}  phi-median={r['diagPhi_median']:.3e}"
          f"   V/phi ratio={r['Vphi_diag_ratio']:.3e}  (the fixed disparity Jacobi CAN fix)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=[os.path.join(HERE, "cpp_run_zz"),
                                                  os.path.join(HERE, "cpp_run_zz_full")])
    ap.add_argument("--tag", default="bilayer_zigzag")
    a = ap.parse_args()
    print(f"jax device={jax.devices()[0]}  x64={jax.config.read('jax_enable_x64')}")
    results = []
    for data in a.data:
        if not os.path.isdir(data):
            print(f"  (skip missing {data})"); continue
        r = analyze(data, a.tag); report(r); results.append(r)
    if len(results) >= 2:
        print("\n===== SCALING (elliptic diagnosis) =====")
        for i in range(1, len(results)):
            a0, a1 = results[i - 1], results[i]
            dof_r = a1["nDOF"] / a0["nDOF"]; kap_r = a1["condition_number"] / a0["condition_number"]
            p = np.log(kap_r) / np.log(dof_r) if dof_r > 1 else float("nan")
            print(f"  {a0['data']}(nDOF={a0['nDOF']}) -> {a1['data']}(nDOF={a1['nDOF']}): "
                  f"DOF x{dof_r:.2f}, kappa x{kap_r:.2f}  => kappa ~ DOF^{p:.2f}  "
                  f"(p~1-2 => O(h^-2..-4) elliptic; iters~sqrt(kappa); diagonal precond CANNOT flatten this)")
    with open(os.path.join(HERE, "stage0_spectrum_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved -> stage0_spectrum_results.json ; buckling modes + eigvals in each data dir")


if __name__ == "__main__":
    main()
