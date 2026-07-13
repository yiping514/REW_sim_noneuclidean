"""Gate 1 validation at the TRUE C++ equilibrium (Xc, phi_c) dumped from the patched
bilayer_growth. If my energy is faithful AND the edge ordering/conventions match:
  (1) the 6 components match energies.dat to a constant ratio (= Young E), and
  (2) ||dE/dphi(phi_c)|| ~ 0 (phi_c is also my energy's phi-critical-point)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
for cand in [os.path.join(ROOT, "PSM2025"), ROOT]:
    if os.path.isdir(os.path.join(cand, "psm_jax2")):
        sys.path.insert(0, cand); break
sys.path.insert(0, os.path.join(ROOT, "compare")); sys.path.insert(0, HERE)
os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax, jax.numpy as jnp
import _cpp_io as io
from psm_jax2.operators import build_edge_topology
import dcs_bilayer_energy as dbe

D = os.path.join(HERE, "cpp_run_zz"); tag = "bilayer_zigzag"
M = np.array([[0.0, -1.0], [1.0, -1.0]]); to_jax = lambda a: np.einsum("ki,nkl,lj->nij", M, a, M)
KEYS = ["bottomstretching_aa", "bottombending_bb", "bottommixed_ab",
        "topstretching_aa", "topbending_bb", "topmixed_ab"]
p = lambda s: os.path.join(D, f"{tag}_{s}.dat")

V = io.read_vertices(p("init_vertices")); F = io.read_faces(p("init_topo_faces"))
a_bot = jnp.asarray(to_jax(io.read_perface_2x2(p("init_aform_bot"))))
a_top = jnp.asarray(to_jax(io.read_perface_2x2(p("init_aform_top"))))
bform = jnp.asarray(to_jax(io.read_perface_2x2(p("init_bform"))))
Xc = io.read_vertices(p("final_Xc")); phi_c = io.read_edgedirs(p("final_phi"))
cpp = {}
for ln in open(p("energies")):
    q = ln.split()
    if len(q) >= 2:
        cpp[q[0]] = float(q[-1])

Xcj, Fj = jnp.asarray(Xc), jnp.asarray(F)
edges = build_edge_topology(jnp.asarray(V), Fj)
fe, signs = dbe.build_geom_topology(F, edges)
theta_geom = dbe.geometric_theta(Xcj, Fj, edges)
n_my = theta_geom.shape[0]
print(f"n_pts={V.shape[0]} n_faces={F.shape[0]}  my n_edges={n_my}  C++ len(phi_c)={phi_c.shape[0]}  "
      f"{'MATCH' if n_my == phi_c.shape[0] else 'MISMATCH!!'}")
print(f"phi_c: rms={np.sqrt(np.mean(phi_c**2)):.4f} max|.|={np.abs(phi_c).max():.4f}")

phij = jnp.asarray(phi_c)
comp = dbe.components_phi(Xcj, phij, Fj, theta_geom, fe, signs, a_bot, a_top, bform, 1.0, 0.33, 5e-4)
print("\n  component              mine(E=1)        cpp           cpp/mine")
ratios = []
for k in KEYS:
    mine = float(comp[k]); cv = cpp[k]; r = cv / mine if mine else np.nan; ratios.append(r)
    print(f"  {k:22s} {mine:13.4e} {cv:13.4e} {r:10.4f}")
ratios = np.array(ratios)
print(f"  => implied E mean {np.nanmean(ratios):.5f}, CV {np.nanstd(ratios)/abs(np.nanmean(ratios))*100:.3f}%  "
      f"{'<== GATE 1 PASS (faithful)' if np.nanstd(ratios)/abs(np.nanmean(ratios)) < 0.01 else '<== mismatch'}")

ref = float(cpp["bottomstretching_aa"] + cpp["topstretching_aa"])
E = lambda ph: dbe.total_phi(Xcj, ph, Fj, theta_geom, fe, signs, a_bot, a_top, bform, 1.0, 0.33, 5e-4) / ref
g = np.asarray(jax.grad(E)(phij))
print(f"  ||dE/dphi(phi_c)||/sqrt(nE) = {np.linalg.norm(g)/np.sqrt(n_my):.3e}  "
      f"({'~0 => phi_c is also MY equilibrium' if np.linalg.norm(g)/np.sqrt(n_my) < 1e-3 else 'nonzero => ordering/convention/energy off'})")
