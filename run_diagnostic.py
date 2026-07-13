import os
import sys
import numpy as np

# Ensure path includes local directories
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "compare"))
sys.path.insert(0, os.path.join(REPO, "PSM2025"))

import jax
import jax.numpy as jnp
import _cpp_io as io
from psm_jax2.operators import build_edge_topology
from psm_jax2.dcs_bending import build_face_edges
from psm_fast.dcs_bilayer import (
    evaluate_two_layer_dcs_energy,
    to_jax_basis,
    first_fundamental_form_edgebasis,
    second_fundamental_form,
    _inv_2x2,
    _det_2x2,
    _trace_2x2,
    _trace_sq_2x2,
    _trace_prod_2x2
)

def run_diagnostic():
    # 1. Load zigzag case
    folder = os.path.join(REPO, "compare", "zigzag_exp")
    tag = "bilayer_zigzag"
    
    print(f"Loading reference data for {tag} from {folder}...")
    c = io.load_case(folder, tag)
    V_rest = c["V"]
    F = c["F"]
    a_bot_cpp = c["a_bot"]
    a_top_cpp = c["a_top"]
    
    # Load deformed shape
    Xc, _ = io.read_deformed_vtp(os.path.join(folder, f"{tag}_final.vtp"))
    
    # Material properties
    Y = 1.0
    nu = 0.33
    h = 0.0005
    
    # 2. Build topology
    Vj = jnp.asarray(V_rest)
    Fj = jnp.asarray(F)
    edges = build_edge_topology(Vj, Fj)
    face_edges = build_face_edges(F, edges)
    edge_face_a = edges.edge_face_a
    
    print(f"Mesh has {V_rest.shape[0]} vertices, {F.shape[0]} faces, {len(edges.is_interior)} edges.")
    
    # 3. Define component energy function in JAX to print individual components
    a_bot = to_jax_basis(jnp.asarray(a_bot_cpp))
    a_top = to_jax_basis(jnp.asarray(a_top_cpp))
    Xcj = jnp.asarray(Xc)
    
    alpha_lame = Y * nu / (1.0 - nu * nu)
    beta_lame = Y / (2.0 * (1.0 + nu))
    
    a_cur = first_fundamental_form_edgebasis(Xcj, Fj)
    
    from psm_jax2.mesh import compute_triangle_info
    from psm_jax2.operators import _dihedral_angles
    info = compute_triangle_info(Xcj, Fj)
    theta_edge = _dihedral_angles(Xcj, edges, info.normal)
    
    def compute_components(phi):
        b_cur = second_fundamental_form(Xcj, Fj, theta_edge, phi, face_edges, edge_face_a)
        
        def layer_components(a_rest, h_aa, h_bb, h_ab):
            a_rest_inv = _inv_2x2(a_rest)
            S = jnp.einsum("nij,njk->nik", a_rest_inv, a_cur) - jnp.eye(2)
            B = jnp.einsum("nij,njk->nik", a_rest_inv, b_cur)
            
            trS = _trace_2x2(S)
            trS2 = _trace_sq_2x2(S)
            trB = _trace_2x2(B)
            trB2 = _trace_sq_2x2(B)
            trSB = _trace_prod_2x2(S, B)
            
            area = 0.5 * jnp.sqrt(jnp.maximum(_det_2x2(a_rest), 0.0))
            
            E_s = jnp.sum(h_aa * (0.5 * alpha_lame * trS * trS + beta_lame * trS2) * area)
            E_b = jnp.sum(h_bb * (0.5 * alpha_lame * trB * trB + beta_lame * trB2) * area)
            E_m = jnp.sum(h_ab * (0.5 * alpha_lame * trS * trB + beta_lame * trSB) * area)
            
            return E_s, E_b, E_m

        Es_b, Eb_b, Em_b = layer_components(a_bot, h / 8.0, h ** 3 / 24.0, h ** 2 / 8.0)
        Es_t, Eb_t, Em_t = layer_components(a_top, h / 8.0, h ** 3 / 24.0, -h ** 2 / 8.0)
        
        return {
            "bottomstretching_aa": Es_b,
            "bottombending_bb": Eb_b,
            "bottommixed_ab": Em_b,
            "topstretching_aa": Es_t,
            "topbending_bb": Eb_t,
            "topmixed_ab": Em_t,
        }

    # 4. Minimize energy with respect to phi only, keeping V fixed at Xc
    print("Finding optimal edge directors phi* for fixed C++ deformed vertices...")
    def loss(phi):
        comps = compute_components(phi)
        return sum(comps.values())
    
    # Set initial guess for phi (0 = conforming configuration)
    phi_init = jnp.zeros(len(edges.is_interior))
    
    # Run L-BFGS to optimize phi
    from scipy.optimize import minimize
    val_and_grad = jax.jit(jax.value_and_grad(loss))
    
    def f_and_g(x):
        v, g = val_and_grad(jnp.asarray(x))
        return float(v), np.asarray(g, dtype=np.float64)
    
    res = minimize(f_and_g, np.asarray(phi_init), jac=True, method="L-BFGS-B", options={"maxiter": 2000, "gtol": 1e-12})
    phi_opt = jnp.asarray(res.x)
    print(f"Optimization completed in {res.nit} iterations. Success: {res.success}, gnorm: {np.linalg.norm(res.jac):.2e}")
    print(f"Max absolute value of phi*: {jnp.max(jnp.abs(phi_opt)):.6e}")
    
    # 5. Compute components and compare
    jax_comps = compute_components(phi_opt)
    
    # Print stats of S and B
    a_rest_inv = _inv_2x2(a_bot)
    S = jnp.einsum("nij,njk->nik", a_rest_inv, a_cur) - jnp.eye(2)
    b_cur = second_fundamental_form(Xcj, Fj, theta_edge, phi_opt, face_edges, edge_face_a)
    B = jnp.einsum("nij,njk->nik", a_rest_inv, b_cur)
    
    trS = _trace_2x2(S)
    trB = _trace_2x2(B)
    trSB = _trace_prod_2x2(S, B)
    
    print("\nStats of S and B:")
    print(f"Mean |trS|:  {jnp.mean(jnp.abs(trS)):.6e}")
    print(f"Mean |trB|:  {jnp.mean(jnp.abs(trB)):.6e}")
    print(f"Mean trSB:   {jnp.mean(trSB):.6e}")
    print(f"Mean |trSB|: {jnp.mean(jnp.abs(trSB)):.6e}")
    
    # Read C++ energies
    cpp_comps = {}
    with open(os.path.join(folder, f"{tag}_energies.dat"), "r") as f:
        for line in f:
            if line.strip():
                k, v = line.split()
                cpp_comps[k.strip()] = float(v)
                
    print("\n" + "="*60)
    print(f"{'Energy Component':<25} | {'JAX Energy':<15} | {'C++ Energy':<15} | {'Ratio':<10}")
    print("="*60)
    for k in cpp_comps:
        jval = float(jax_comps[k])
        cval = cpp_comps[k]
        ratio = jval / cval if abs(cval) > 1e-25 else 1.0
        print(f"{k:<25} | {jval:15.10e} | {cval:15.10e} | {ratio:.6f}x")
    print("="*60)
    
    total_jax = sum(jax_comps.values())
    total_cpp = sum(cpp_comps.values())
    print(f"{'Total Energy':<25} | {total_jax:15.10e} | {total_cpp:15.10e} | {total_jax/total_cpp:.6f}x")
    print("="*60)

    # 6. Compute gradients of total energy with respect to both V and phi at the equilibrium point
    full_energy_fn = lambda V, ph: evaluate_two_layer_dcs_energy(
        V, ph, Fj, face_edges, edge_face_a, edges, jnp.asarray(a_bot_cpp), jnp.asarray(a_top_cpp), Y, nu, h
    )
    
    grad_V, grad_ph = jax.jit(jax.grad(full_energy_fn, argnums=(0, 1)))(Xcj, phi_opt)
    grad_V_norm = np.linalg.norm(grad_V)
    grad_ph_norm = np.linalg.norm(grad_ph)
    print(f"Gradient norm w.r.t. Vertices (at deformed):  {grad_V_norm:.6e}")
    print(f"Gradient norm w.r.t. Directors (at deformed): {grad_ph_norm:.6e}")

    # Compute gradient at flat rest configuration
    flat_phi = jnp.zeros(len(edges.is_interior))
    grad_V_flat, grad_ph_flat = jax.jit(jax.grad(full_energy_fn, argnums=(0, 1)))(jnp.asarray(V_rest), flat_phi)
    print(f"Gradient norm w.r.t. Vertices (at flat):      {np.linalg.norm(grad_V_flat):.6e}")
    print(f"Gradient norm w.r.t. Directors (at flat):     {np.linalg.norm(grad_ph_flat):.6e}")

if __name__ == "__main__":
    run_diagnostic()
