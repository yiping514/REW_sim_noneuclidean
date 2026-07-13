"""P1 Gate 1/2 with the FAITHFUL director parameterization alpha = 0.5*theta_geom(V)+sign*phi.

Gate 1: at the C++ shape Xc, does the energy match energies.dat (all 6 components, constant
ratio = Young E)?  Gate 2: is the equilibrium director phi_c ~ 0 (conforming suffices, CHEAP)
or large (free directors needed, EXPENSIVE)?  phi_c = argmin_phi E(Xc, phi).
"""
import argparse, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
for cand in [os.path.join(ROOT, "PSM2025"), ROOT]:
    if os.path.isdir(os.path.join(cand, "psm_jax2")):
        sys.path.insert(0, cand); break
sys.path.insert(0, os.path.join(ROOT, "compare"))
sys.path.insert(0, HERE)
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax, jax.numpy as jnp
import _cpp_io as io
from psm_jax2.operators import build_edge_topology
import dcs_bilayer_energy as dbe

M = np.array([[0.0, -1.0], [1.0, -1.0]])
to_jax = lambda a: np.einsum("ki,nkl,lj->nij", M, a, M)
KEYS = ["bottomstretching_aa", "bottombending_bb", "bottommixed_ab",
        "topstretching_aa", "topbending_bb", "topmixed_ab"]


def read_energies(path):
    out = {}
    for ln in open(path):
        p = ln.split()
        if len(p) >= 2:
            try:
                out[p[0]] = float(p[-1])
            except ValueError:
                pass
    return out


def parse_htotal(folder):
    log = os.path.join(folder, "argumentparser.log")
    if os.path.exists(log):
        m = re.search(r"h_total\s+([0-9.eE+-]+)", open(log).read())
        if m:
            return float(m.group(1))
    return 5e-4


def run(case, tag, nu=0.33):
    folder = os.path.join(ROOT, "compare", f"{case}_exp")
    c = io.load_case(folder, tag); V, F = c["V"], c["F"]
    a_bot = jnp.asarray(to_jax(c["a_bot"])); a_top = jnp.asarray(to_jax(c["a_top"]))
    bform = jnp.asarray(to_jax(c["b_form"]))
    Xc, _ = io.read_deformed_vtp(os.path.join(folder, f"{tag}_final.vtp"))
    Xcj, Fj = jnp.asarray(Xc), jnp.asarray(F)
    t = parse_htotal(folder); cpp = read_energies(os.path.join(folder, f"{tag}_energies.dat"))

    edges = build_edge_topology(jnp.asarray(V), Fj)
    fe, signs = dbe.build_geom_topology(F, edges)
    theta_geom = dbe.geometric_theta(Xcj, Fj, edges)
    n_edges = theta_geom.shape[0]
    print(f"\n===== {case}  (n_pts={V.shape[0]}, n_edges={n_edges}, h_total={t:g}, nu={nu}) =====")
    print(f"  theta_geom: rms={float(jnp.sqrt(jnp.mean(theta_geom**2))):.4f} rad, "
          f"max|.|={float(jnp.abs(theta_geom).max()):.4f}")

    def report(phi, label):
        comp = dbe.components_phi(Xcj, phi, Fj, theta_geom, fe, signs, a_bot, a_top, bform, 1.0, nu, t)
        ratios = []
        print(f"  --- {label} ---")
        for k in KEYS:
            mine = float(comp[k]); cval = cpp.get(k, np.nan)
            r = cval / mine if mine != 0 else np.nan; ratios.append(r)
            print(f"    {k:22s} mine={mine:12.4e}  cpp={cval:12.4e}  cpp/mine={r:9.4f}")
        ratios = np.array(ratios)
        cv = np.nanstd(ratios) / abs(np.nanmean(ratios))
        print(f"    => implied E mean {np.nanmean(ratios):.5f}, CV {cv*100:.3f}%  "
              f"{'<== FAITHFUL (constant ratio = E)' if cv < 0.01 else '<== disagree'}")
        return cv

    report(jnp.zeros(n_edges), "phi = 0  (conforming)")

    ref = float(cpp["bottomstretching_aa"] + cpp["topstretching_aa"])
    E = lambda phi: dbe.total_phi(Xcj, phi, Fj, theta_geom, fe, signs, a_bot, a_top, bform, 1.0, nu, t) / ref
    e_j = jax.jit(E); g_j = jax.jit(jax.grad(E))
    from scipy.optimize import minimize
    fg = lambda x: (float(e_j(jnp.asarray(x))), np.asarray(g_j(jnp.asarray(x)), float))
    res = minimize(fg, np.zeros(n_edges), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=20000, gtol=1e-11, ftol=1e-18))
    phi_c = jnp.asarray(res.x)
    print(f"  phi_c = argmin: E_norm -> {res.fun:.5f} in {res.nit} it, ||g||={np.linalg.norm(res.jac):.2e}")
    print(f"  Gate 2: |phi_c| rms={float(jnp.sqrt(jnp.mean(phi_c**2))):.4f} rad vs "
          f"0.5*theta_geom rms={float(jnp.sqrt(jnp.mean((0.5*theta_geom)**2))):.4f} -> "
          f"{'CONFORMING OK (cheap)' if float(jnp.sqrt(jnp.mean(phi_c**2))) < 0.1*float(jnp.sqrt(jnp.mean((0.5*theta_geom)**2))) else 'FREE DIRECTORS MATTER (expensive)'}")
    report(phi_c, "phi = phi_c (free-director equilibrium)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--case", default="strip")
    a = ap.parse_args()
    for case, tag in [("strip", "bilayer_patch"), ("zigzag", "bilayer_zigzag")]:
        if a.case in (case, "both"):
            run(case, tag)
