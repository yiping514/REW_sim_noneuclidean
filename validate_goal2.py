"""validate_goal2.py — validation ladder for incremental multi-pass English-wheel forming.

Scope (PI-chosen 2026-06-04): PRIMARY + SELF-CONSISTENCY. No model changes (volume: measure-first).

  T1 convergence  : per-pass equilibrium is SHAPE-converged — loose-tol and tight-tol forming give the
                    same per-pass amplitude curve, and a cold-started pass agrees with the warm-started
                    one. (advisor's catch: a pass that stops on the gnorm plateau biases the whole
                    warm-start chain, and NOTHING else in the ladder would see it.)
  T2 curvature    : a free uniform pass equilibrates to the curvature its deposited strain prescribes.
                    kappa_sim (circle fit) vs kappa_rest = eig(a_avg^-1 b_r) (curvature_diag, exact from
                    the deposited metrics) and the closed form (3/2)*s*(1-alpha)/h (leading order; agy's
                    (3/4) is a factor of 2 low — advisor-corrected). Tests kernel->metric->energy->shape.
  T3 pullback+det : FRAME-INDIFFERENCE on a PRE-CURVED sheet (F_el != I) — rigidly rotating the curved
                    current config + toolpath must leave the REST-frame deposited strain unchanged (the
                    pullback d_rest = F_el^-1 d_cur is the genuinely new code; flat passes have F_el=I and
                    test none of it). PLUS det(F_p) drift across a multi-pass run = the measured
                    volume-conservation error (det(F_inc)=1+s != 1).
  T4 composition  : COAXIAL passes are path-INDEPENDENT given a matched total stretch (split one stretch
                    into N coaxial increments -> same a_bot/a_top); NON-COAXIAL passes are path-DEPENDENT
                    (order matters) — the defining property of multiplicative F_p = F_inc . F_p_old.
  T5 aliasing     : the SAME uniform pass at 0/30/45 deg to the triangle grid gives the SAME curvature
                    (isotropic physics; a large spread would flag mesh-aliasing / staircasing).

Emits validate_out/report.json + (with --viz) validate_out/validate_goal2.png. Honest GAP, stated in the
report: the ABSOLUTE per-pass deflection is set by the beta calibration knob (english_wheel.py) -> needs
lab data or a converged contact model. These tests establish everything DOWNSTREAM of the deposited strain.
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
for c in [os.path.join(ROOT, "PSM2025"), ROOT]:
    if os.path.isdir(os.path.join(c, "psm_jax2")): sys.path.insert(0, c); break
sys.path.insert(0, os.path.join(ROOT, "compare")); sys.path.insert(0, HERE)
os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax, jax.numpy as jnp
from psm_jax2.geometry import procedural_rectangle
from psm_jax2.operators import build_edge_topology
from psm_jax2.plasticity import init_plastic_state, update_state_from_pass, per_layer_metrics
from psm_jax2.english_wheel import make_pass, compute_pass_kernel
from ondevice_lbfgs import build_lbfgs_param
import dcs_bilayer_energy as dbe


# ------------------------------- geometry / fit helpers -------------------------------
def inv2(a):
    det = a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
    adj = np.stack([np.stack([a[..., 1, 1], -a[..., 0, 1]], -1),
                    np.stack([-a[..., 1, 0], a[..., 0, 0]], -1)], -2)
    return adj / det[..., None, None]


def curvature_diag(a_bot, a_top, h):
    """Exact rest curvature: kappa = eig(a_avg^-1 b_r), b_r = 3(a_bot-a_top)/(4h). Returns (kmax, kmin, kmax*h)."""
    ab = np.asarray(a_bot); at = np.asarray(a_top)
    a_avg = 0.5 * (ab + at); b_r = 3.0 * (ab - at) / (4.0 * h)
    Sh = np.einsum("nij,njk->nik", inv2(a_avg), b_r)
    tr = Sh[:, 0, 0] + Sh[:, 1, 1]; det = Sh[:, 0, 0] * Sh[:, 1, 1] - Sh[:, 0, 1] * Sh[:, 1, 0]
    disc = np.sqrt(np.maximum(tr ** 2 - 4 * det, 0.0))
    k1 = 0.5 * (tr + disc); k2 = 0.5 * (tr - disc)
    kabs = np.maximum(np.abs(k1), np.abs(k2))
    kmin = np.minimum(np.abs(k1), np.abs(k2))
    return float(np.median(kabs)), float(np.median(kmin)), float((kabs * h).max())


def circle_kappa(u, z):
    """Kasa algebraic circle fit to (u,z) -> |kappa| = 1/R. Robust for a cylindrical arc."""
    u = np.asarray(u); z = np.asarray(z)
    A = np.column_stack([2 * u, 2 * z, np.ones_like(u)]); d = u ** 2 + z ** 2
    sol, *_ = np.linalg.lstsq(A, d, rcond=None)
    a, b, c = sol; R2 = c + a ** 2 + b ** 2
    if R2 <= 0: return 0.0
    return 1.0 / np.sqrt(R2)


def planar_amp(P):
    cP = P - P.mean(0); n = np.linalg.svd(cP, full_matrices=False)[2][2]
    return np.sqrt(((cP @ n) ** 2).mean()) * 1e3


# ------------------------------- shared problem setup -------------------------------
class Prob:
    def __init__(self, L, nx, h):
        self.L, self.nx, self.h = L, nx, h
        V0np, Fnp = procedural_rectangle(L, L, nx, nx, center=True)
        self.V0 = np.asarray(V0np); self.F = np.asarray(Fnp); self.Fj = jnp.asarray(self.F)
        self.nV = self.V0.shape[0]
        self.edges = build_edge_topology(jnp.asarray(self.V0), self.Fj)
        self.nE = int(np.asarray(self.edges.edge_v0).shape[0])
        self.fe, self.signs = dbe.build_geom_topology(self.F, self.edges)
        self.va, self.vb = dbe.edge_dirs(self.Fj, self.edges)
        self.bform = jnp.zeros((self.F.shape[0], 2, 2))
        self.mean_edge = float(np.linalg.norm(self.V0[self.F[:, 1]] - self.V0[self.F[:, 0]], axis=1).mean())
        self.Y, self.nu, self.t = 1.0, 0.3, h

        nV, Fj, edges, fe, signs, va, vb, bform = (self.nV, self.Fj, self.edges, self.fe,
                                                    self.signs, self.va, self.vb, self.bform)
        Y, nu, t = self.Y, self.nu, self.t

        def E(x, params):
            a_bot, a_top = params
            V = x[:3 * nV].reshape(nV, 3); ph = x[3 * nV:]
            return dbe.total_energy_VPhi(V, ph, Fj, edges, fe, signs, va, vb, a_bot, a_top, bform, Y, nu, t)
        self.E = E
        self.vg = jax.value_and_grad(E)
        self.minimize = build_lbfgs_param(E, self.vg, 10)
        # compile once with pristine params
        st0 = init_plastic_state(jnp.asarray(self.V0), self.Fj)
        x0 = jnp.asarray(np.concatenate([self.V0.reshape(-1), np.zeros(self.nE)]))
        self.minimize(x0, per_layer_metrics(st0), 5, jnp.asarray(0.0))

    def pristine(self):
        return init_plastic_state(jnp.asarray(self.V0), self.Fj)

    def equilibrate(self, x0, a_bot, a_top, reltol, maxiter):
        g0 = float(jnp.linalg.norm(self.vg(x0, (a_bot, a_top))[1]))
        x, f, gn, nit = self.minimize(x0, (a_bot, a_top), maxiter, jnp.asarray(reltol * g0))
        jax.block_until_ready(x)
        return x, int(nit), float(gn), g0

    def uniform_pass(self, state, V_cur, p, theta_deg, beta, alpha, Y0, contact_a, sigma=None, path_half=0.7):
        """Deposit strain along direction theta via a single straight path. sigma=None -> huge (uniform field,
        path_half=0.7 spans the sheet); sigma=4*mean_edge + small path_half -> a SHORT INTERIOR band whose
        length+envelope is the SAME at every angle (no square-sheet length confound), so any cross-angle
        spread is pure mesh staircasing — the real forming regime, agy's aliasing concern."""
        th = np.radians(theta_deg); d = np.array([np.cos(th), np.sin(th), 0.0])
        c = np.asarray(V_cur).mean(0)
        path = np.stack([c - path_half * self.L * d, c + path_half * self.L * d])
        sig = 5.0 * self.L if sigma is None else sigma            # w = exp(-dF^2/2sigma^2)
        pass_ = make_pass(path, p, Y0, contact_a, sig, self.h, beta=beta, alpha_bilayer=alpha)
        Fb, Ft, sb, st, db, dt = compute_pass_kernel(pass_, state, jnp.asarray(V_cur), hardening="none")
        st2 = update_state_from_pass(state, Fb, Ft, sb, st, db, dt)
        return st2, float(np.asarray(sb).mean()), np.asarray(db), d


# ------------------------------- T2 : strain -> curvature -------------------------------
def test_curvature(P, p, beta, alpha, Y0, contact_a, reltol, maxiter):
    st = P.pristine()
    st2, s_dep, dirs, d = P.uniform_pass(st, P.V0, p, 0.0, beta, alpha, Y0, contact_a)
    a_bot, a_top = per_layer_metrics(st2)
    k_rest, _, kh = curvature_diag(a_bot, a_top, P.h)
    k_closed = 1.5 * s_dep * (1.0 - alpha) / P.h
    # seed a gentle cylinder (correct shape, 30% of analytic magnitude) so we test the equilibrium
    # curvature WITHOUT predetermining its size, and without the slow buckle-from-flat.
    u = (P.V0 - P.V0.mean(0)) @ d
    seed = P.V0.copy(); seed[:, 2] += 0.5 * (0.3 * k_rest) * (u - u.mean()) ** 2
    x0 = jnp.asarray(np.concatenate([seed.reshape(-1), np.zeros(P.nE)]))
    x, nit, gn, g0 = P.equilibrate(x0, a_bot, a_top, reltol, maxiter)
    Vf = np.asarray(x)[:3 * P.nV].reshape(P.nV, 3)
    uu = (Vf - Vf.mean(0)) @ d; zz = Vf[:, 2]
    k_sim = circle_kappa(uu, zz)
    rel = abs(k_sim - k_rest) / (abs(k_rest) + 1e-30)
    return dict(test="T2_curvature", s_dep=s_dep, kappa_rest=k_rest, kappa_closed=k_closed,
                kappa_sim=k_sim, kappa_h=kh, rel_err_vs_rest=rel, nit=nit, gnorm=gn,
                passed=bool(rel < 0.10 and kh < 1.5),
                note="kappa_sim vs exact rest curvature; closed-form is leading-order sanity")


# ------------------------------- T3 : pullback frame-indifference + det(F_p) drift ---------------
def bend_to_cylinder(V0, R, axis="y"):
    """Isometric bend of a flat plate into a cylinder of radius R (F_el != I, a rotation per face)."""
    V = V0.copy()
    if axis == "y":
        x = V0[:, 0]; V[:, 0] = R * np.sin(x / R); V[:, 2] = R * (1.0 - np.cos(x / R))
    else:
        y = V0[:, 1]; V[:, 1] = R * np.sin(y / R); V[:, 2] = R * (1.0 - np.cos(y / R))
    return V


def test_pullback(P, p, beta, alpha, Y0, contact_a, maxiter=20000):
    st = P.pristine()
    Vc = bend_to_cylinder(P.V0, R=0.06, axis="y")             # pre-curved current config (F_el != I)
    # deposit a pass on the curved config, and on a RIGIDLY ROTATED copy of it (+ rotated toolpath)
    th = np.radians(37.0)
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
    Rx = np.array([[1, 0, 0], [0, np.cos(0.5), -np.sin(0.5)], [0, np.sin(0.5), np.cos(0.5)]])
    Rrot = Rx @ Rz

    def deposit(Vcur, rot):
        d0 = np.array([1.0, 0.0, 0.0])
        c = Vcur.mean(0)
        path = np.stack([c - 0.7 * P.L * d0, c + 0.7 * P.L * d0])
        if rot is not None:
            Vcur = Vcur @ rot.T; path = path @ rot.T
        sigma_big = 5.0 * P.L
        pass_ = make_pass(path, p, Y0, contact_a, sigma_big, P.h, beta=beta, alpha_bilayer=alpha)
        Fb, Ft, sb, st2_, db, dt = compute_pass_kernel(pass_, st, jnp.asarray(Vcur), hardening="none")
        st3 = update_state_from_pass(st, Fb, Ft, sb, st2_, db, dt)
        ab, at = per_layer_metrics(st3)
        return np.asarray(ab), np.asarray(at)

    ab0, at0 = deposit(Vc, None)
    ab1, at1 = deposit(Vc, Rrot)
    # rest-frame deposited metric must be invariant under a rigid rotation of the current config. NOTE: this
    # is algebraically Q-invariant for ANY F_el (Q cancels in F_el^-1 d_cur), and the cylinder is isometric
    # (F_el = pure rotation) -> it confirms no world-frame leak but does NOT exercise stretch. See stretch test.
    den = np.linalg.norm(ab0, axis=(1, 2)).max() + 1e-30
    frame_err = float(np.linalg.norm(ab0 - ab1, axis=(1, 2)).max() / den)

    # STRETCH handling: a genuinely stretched current config (F_el = diag(lam,1,1), non-unit singular values),
    # roll along the current 45-deg diagonal; the kernel's rest-frame direction must equal the analytic
    # F_el^-1 d_cur (the stretch rotates the direction in the rest frame). This tests the part the isometric
    # cylinder + rigid-rotation test cannot reach.
    lam = 1.25
    Vs = P.V0.copy(); Vs[:, 0] *= lam
    d_world = np.array([np.cos(np.radians(45)), np.sin(np.radians(45)), 0.0])
    cs = Vs.mean(0); pths = np.stack([cs - 0.7 * P.L * d_world, cs + 0.7 * P.L * d_world])
    ps = make_pass(pths, p, Y0, contact_a, 5.0 * P.L, P.h, beta=beta, alpha_bilayer=alpha)
    _, _, _, _, dbs, _ = compute_pass_kernel(ps, st, jnp.asarray(Vs), hardening="none")
    d_rest = np.asarray(dbs).mean(0); d_rest = d_rest / (np.linalg.norm(d_rest) + 1e-30)
    d_an = np.linalg.solve(np.diag([lam, 1.0, 1.0]), d_world); d_an /= np.linalg.norm(d_an)
    stretch_ang_err = float(np.degrees(np.arccos(np.clip(abs(float(d_rest @ d_an)), 0.0, 1.0))))

    # det(F_p) volume drift across a real multi-pass run (measure-first; no fix applied)
    dets = forming_det_drift(P, npasses=6, p=p, beta=beta, alpha=alpha, Y0=Y0, contact_a=contact_a, maxiter=maxiter)
    return dict(test="T3_pullback_det", frame_indiff_rel_err=frame_err, stretch_pullback_ang_err_deg=stretch_ang_err,
                det_Fp_max=dets["det_max"], det_Fp_mean=dets["det_mean"],
                det_Fp_per_pass_max=dets["per_pass_max"], eps_max=dets["eps_max"],
                passed=bool(frame_err < 1e-6 and stretch_ang_err < 0.5),
                note=("pullback: rotation-invariance (frame_indiff) AND stretch-handling (analytic F_el^-1 d_cur "
                      "on a stretched config); det(F_p) drift = measured volume error (ideal=1.0, =Prod(1+s))"))


def forming_det_drift(P, npasses, p, beta, alpha, Y0, contact_a, maxiter=20000):
    """Run a parallel-pass surface-following forming loop and record det(F_p) drift per pass (no equilibration
    needed to read det — but we DO equilibrate so the current config is realistic for later passes)."""
    st = P.pristine()
    x = jnp.asarray(np.concatenate([P.V0.reshape(-1), np.zeros(P.nE)]))
    sigma = 4.0 * P.mean_edge
    per_pass = []; det_max = 0.0; det_all = []
    for i in range(npasses):
        frac = (i + 0.5) / npasses; coord = (frac - 0.5) * 0.5 * P.L
        Vc = np.asarray(x)[:3 * P.nV].reshape(P.nV, 3)
        ts = np.linspace(-0.4 * P.L, 0.4 * P.L, 41)
        xy = np.stack([ts, np.full(41, coord)], axis=1)
        d2 = (xy[:, None, 0] - Vc[None, :, 0]) ** 2 + (xy[:, None, 1] - Vc[None, :, 1]) ** 2
        zs = Vc[np.argmin(d2, axis=1), 2]; path = np.column_stack([xy, zs])
        pass_ = make_pass(path, p, Y0, contact_a=2 * P.h, contact_b=sigma, thickness_h=P.h,
                          beta=beta, alpha_bilayer=alpha)
        Fb, Ft, sb, stp, db, dt = compute_pass_kernel(pass_, st, jnp.asarray(Vc), hardening="iso", H_iso=800e6)
        st = update_state_from_pass(st, Fb, Ft, sb, stp, db, dt)
        a_bot, a_top = per_layer_metrics(st)
        dF = np.linalg.det(np.asarray(st.F_bot))                 # (nF,) det of cumulative plastic gradient
        per_pass.append(float(dF.max())); det_max = max(det_max, float(dF.max())); det_all.append(dF)
        if planar_amp(Vc) < 5e-3:
            xb = Vc.copy(); xb[:, 2] += 2e-5 * np.sin(np.pi * (xb[:, 0] + P.L / 2) / P.L)
            x = jnp.asarray(np.concatenate([xb.reshape(-1), np.asarray(x)[3 * P.nV:]]))
        g0 = float(jnp.linalg.norm(P.vg(x, (a_bot, a_top))[1]))
        x, f, gn, nit = P.minimize(x, (a_bot, a_top), maxiter, jnp.asarray(1e-4 * g0)); jax.block_until_ready(x)
    det_all = np.concatenate(det_all)
    return dict(det_max=det_max, det_mean=float(det_all.mean()), per_pass_max=per_pass,
                eps_max=float(np.asarray(st.eps_bot).max()))


# ------------------------------- T4 : multiplicative composition -------------------------------
def test_composition(P, alpha, Y0):
    """Coaxial path-independence (matched total stretch) + non-coaxial path-dependence. Built directly on
    the plastic increments + state, so it isolates the multiplicative bookkeeping from the elastic solve."""
    st0 = P.pristine(); nF = P.F.shape[0]

    def coaxial_inc(s, d):                                       # F_inc = I + s d⊗d, as the kernel builds it
        ddT = np.einsum("i,j->ij", d, d); Fi = np.eye(3) + s * ddT
        Fb = jnp.broadcast_to(jnp.asarray(Fi), (nF, 3, 3)); zeros = jnp.zeros((nF,))
        dh = jnp.broadcast_to(jnp.asarray(d), (nF, 3))
        return Fb, zeros, dh

    d1 = np.array([1.0, 0.0, 0.0]); d2 = np.array([np.cos(np.radians(50)), np.sin(np.radians(50)), 0.0])
    S = 0.06                                                     # total stretch factor along d1
    # one pass of total stretch S
    Fb, z, dh = coaxial_inc(S, d1)
    stA = update_state_from_pass(st0, Fb, Fb, z, z, dh, dh)
    aA = np.asarray(per_layer_metrics(stA)[0])
    # N coaxial passes whose product matches: each (1+s)=(1+S)^(1/N)
    N = 5; s_each = (1.0 + S) ** (1.0 / N) - 1.0
    stB = st0
    for _ in range(N):
        Fb, z, dh = coaxial_inc(s_each, d1)
        stB = update_state_from_pass(stB, Fb, Fb, z, z, dh, dh)
    aB = np.asarray(per_layer_metrics(stB)[0])
    coax_rel = float(np.linalg.norm(aA - aB, axis=(1, 2)).max() / (np.linalg.norm(aA, axis=(1, 2)).max() + 1e-30))
    # non-coaxial order: (d1 then d2) vs (d2 then d1) must DIFFER (path-dependent). The non-commutator of
    # two rank-1 plastic stretches scales ~ s1*s2*(d1.d2), so it is small but must sit FAR above the
    # coaxial machine-precision floor — that gap (not an absolute size) is the physical signature.
    sX = 0.1
    F1, z1, h1 = coaxial_inc(sX, d1); F2, z2, h2 = coaxial_inc(sX, d2)
    st12 = update_state_from_pass(update_state_from_pass(st0, F1, F1, z1, z1, h1, h1), F2, F2, z2, z2, h2, h2)
    st21 = update_state_from_pass(update_state_from_pass(st0, F2, F2, z2, z2, h2, h2), F1, F1, z1, z1, h1, h1)
    a12 = np.asarray(per_layer_metrics(st12)[0]); a21 = np.asarray(per_layer_metrics(st21)[0])
    noncoax_diff = float(np.linalg.norm(a12 - a21, axis=(1, 2)).max() / (np.linalg.norm(a12, axis=(1, 2)).max() + 1e-30))
    return dict(test="T4_composition", coaxial_rel_err=coax_rel, noncoaxial_rel_diff=noncoax_diff,
                passed=bool(coax_rel < 1e-9 and noncoax_diff > 1e3 * (coax_rel + 1e-30) and noncoax_diff > 1e-6),
                note="coaxial split with matched total stretch -> identical metric (machine precision); "
                     "non-coaxial order -> differs by >>coaxial floor (path-dependent multiplicative F_p)")


# ------------------------------- T5 : rotation-invariance (mesh aliasing) -------------------------------
def test_aliasing(P, p, beta, alpha, Y0, contact_a, reltol, maxiter):
    """Two regimes. UNIFORM field (sigma=5L): tests the energy discretization is rotation-isotropic for a
    uniform metric (a milder property). LOCALIZED band (sigma=4*mean_edge): the real forming regime, where a
    Gaussian band EDGE can staircase across diagonal triangles — agy's actual aliasing concern. For the
    localized case we report the equilibration-free deposit bending content (directly sees staircasing) AND
    the equilibrated fold amplitude (the shape outcome), across 0/30/45 deg."""
    e1 = P.V0[P.F[:, 1]] - P.V0[P.F[:, 0]]; e2 = P.V0[P.F[:, 2]] - P.V0[P.F[:, 0]]
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)

    def deposit(th, sigma, path_half=0.7):
        st2, s_dep, dirs, d = P.uniform_pass(P.pristine(), P.V0, p, th, beta, alpha, Y0, contact_a,
                                             sigma=sigma, path_half=path_half)
        ab, at = per_layer_metrics(st2)
        b_r = 3.0 * (np.asarray(ab) - np.asarray(at)) / (4.0 * P.h)
        bend = float((np.linalg.norm(b_r, axis=(1, 2)) * area).sum())     # integrated |b_r| dA (deposit-level)
        return ab, at, d, bend

    ku = {}                                                               # uniform field: equilibrated curvature
    for th in [0.0, 30.0, 45.0]:
        ab, at, d, _ = deposit(th, None)
        k_rest, _, _ = curvature_diag(ab, at, P.h)
        u = (P.V0 - P.V0.mean(0)) @ d
        seed = P.V0.copy(); seed[:, 2] += 0.5 * (0.3 * k_rest) * (u - u.mean()) ** 2
        x, *_ = P.equilibrate(jnp.asarray(np.concatenate([seed.reshape(-1), np.zeros(P.nE)])), ab, at, reltol, maxiter)
        Vf = np.asarray(x)[:3 * P.nV].reshape(P.nV, 3)
        ku[th] = circle_kappa((Vf - Vf.mean(0)) @ d, Vf[:, 2])
    ksu = np.array(list(ku.values())); spread_u = float((ksu.max() - ksu.min()) / (ksu.mean() + 1e-30))

    # LOCALIZED SHORT INTERIOR band (length 0.2L + 4*mean_edge envelope, fully inside the sheet at every angle
    # -> identical deposit geometry, so cross-angle spread = pure mesh staircasing, NOT a band-length artifact).
    bend_by = {}; amp_by = {}
    for th in [0.0, 30.0, 45.0]:
        ab, at, d, bend = deposit(th, 4.0 * P.mean_edge, path_half=0.1)
        bend_by[th] = bend
        u = (P.V0 - P.V0.mean(0)) @ d
        seed = P.V0.copy(); seed[:, 2] += 0.5 * 1.0 * (u - u.mean()) ** 2  # fixed gentle curl in d (same all angles)
        x, *_ = P.equilibrate(jnp.asarray(np.concatenate([seed.reshape(-1), np.zeros(P.nE)])), ab, at, reltol, maxiter)
        amp_by[th] = planar_amp(np.asarray(x)[:3 * P.nV].reshape(P.nV, 3))
    bb = np.array(list(bend_by.values())); spread_b = float((bb.max() - bb.min()) / (bb.mean() + 1e-30))
    aa = np.array(list(amp_by.values())); spread_a = float((aa.max() - aa.min()) / (aa.mean() + 1e-30))
    return dict(test="T5_aliasing",
                kappa_by_angle_uniform={str(k): float(v) for k, v in ku.items()}, rel_spread_uniform=spread_u,
                bend_content_by_angle_loc={str(k): float(v) for k, v in bend_by.items()}, rel_spread_deposit_loc=spread_b,
                amp_by_angle_loc={str(k): float(v) for k, v in amp_by.items()}, rel_spread_amp_loc=spread_a,
                passed=bool(spread_u < 0.10 and spread_b < 0.10),
                note="uniform-field isotropy (energy, clean) + SHORT-INTERIOR localized band staircase test: "
                     "deposit content spread is the clean aliasing metric (gated); fold amp is secondary "
                     "(noisier for a localized band). large deposit spread = real mesh aliasing.")


# ------------------------------- T1 : per-pass convergence integrity -------------------------------
def forming_amps(P, npasses, p, beta, alpha, Y0, reltol, maxiter, return_state_x=False):
    st = P.pristine()
    x = jnp.asarray(np.concatenate([P.V0.reshape(-1), np.zeros(P.nE)]))
    sigma = 4.0 * P.mean_edge; amps = []
    for i in range(npasses):
        frac = (i + 0.5) / npasses; coord = (frac - 0.5) * 0.5 * P.L
        Vc = np.asarray(x)[:3 * P.nV].reshape(P.nV, 3)
        ts = np.linspace(-0.4 * P.L, 0.4 * P.L, 41)
        xy = np.stack([ts, np.full(41, coord)], axis=1)
        d2 = (xy[:, None, 0] - Vc[None, :, 0]) ** 2 + (xy[:, None, 1] - Vc[None, :, 1]) ** 2
        zs = Vc[np.argmin(d2, axis=1), 2]; path = np.column_stack([xy, zs])
        pass_ = make_pass(path, p, Y0, contact_a=2 * P.h, contact_b=sigma, thickness_h=P.h,
                          beta=beta, alpha_bilayer=alpha)
        Fb, Ft, sb, stp, db, dt = compute_pass_kernel(pass_, st, jnp.asarray(Vc), hardening="iso", H_iso=800e6)
        st = update_state_from_pass(st, Fb, Ft, sb, stp, db, dt)
        a_bot, a_top = per_layer_metrics(st)
        if planar_amp(Vc) < 5e-3:
            xb = Vc.copy(); xb[:, 2] += 2e-5 * np.sin(np.pi * (xb[:, 0] + P.L / 2) / P.L)
            x = jnp.asarray(np.concatenate([xb.reshape(-1), np.asarray(x)[3 * P.nV:]]))
        g0 = float(jnp.linalg.norm(P.vg(x, (a_bot, a_top))[1]))
        x, f, gn, nit = P.minimize(x, (a_bot, a_top), maxiter, jnp.asarray(reltol * g0)); jax.block_until_ready(x)
        amps.append(planar_amp(np.asarray(x)[:3 * P.nV].reshape(P.nV, 3)))
    if return_state_x:
        return amps, st, x
    return amps


def test_convergence(P, p, beta, alpha, Y0, npasses, ml=20000, mt=120000):
    amp_loose = forming_amps(P, npasses, p, beta, alpha, Y0, reltol=1e-4, maxiter=ml)
    amp_tight = forming_amps(P, npasses, p, beta, alpha, Y0, reltol=1e-6, maxiter=mt)
    rel = [abs(a - b) / (abs(b) + 1e-30) for a, b in zip(amp_loose, amp_tight)]
    max_rel = float(max(rel))
    # cold-start agreement on the LAST pass: build state through npasses-1 (tight), then equilibrate the
    # final pass both warm (from the bent shape) and cold (flat + imperfection) -> same amplitude?
    cold_warm_rel = None
    if npasses >= 2:
        _, st_pre, x_pre = forming_amps(P, npasses - 1, p, beta, alpha, Y0, 1e-6, mt, return_state_x=True)
        Vc = np.asarray(x_pre)[:3 * P.nV].reshape(P.nV, 3)
        sigma = 4.0 * P.mean_edge; coord = (npasses - 0.5) / npasses; coord = (coord - 0.5) * 0.5 * P.L
        ts = np.linspace(-0.4 * P.L, 0.4 * P.L, 41); xy = np.stack([ts, np.full(41, coord)], axis=1)
        d2 = (xy[:, None, 0] - Vc[None, :, 0]) ** 2 + (xy[:, None, 1] - Vc[None, :, 1]) ** 2
        zs = Vc[np.argmin(d2, axis=1), 2]; path = np.column_stack([xy, zs])
        pass_ = make_pass(path, p, Y0, contact_a=2 * P.h, contact_b=sigma, thickness_h=P.h, beta=beta, alpha_bilayer=alpha)
        Fb, Ft, sb, stp, db, dt = compute_pass_kernel(pass_, st_pre, jnp.asarray(Vc), hardening="iso", H_iso=800e6)
        st_f = update_state_from_pass(st_pre, Fb, Ft, sb, stp, db, dt)
        a_bot, a_top = per_layer_metrics(st_f)
        xw, *_ = P.equilibrate(x_pre, a_bot, a_top, 1e-6, mt)
        cold = P.V0.copy(); cold[:, 2] += 1e-4 * np.sin(np.pi * (cold[:, 0] + P.L / 2) / P.L)
        xc0 = jnp.asarray(np.concatenate([cold.reshape(-1), np.zeros(P.nE)]))
        xc, *_ = P.equilibrate(xc0, a_bot, a_top, 1e-6, mt)
        aw = planar_amp(np.asarray(xw)[:3 * P.nV].reshape(P.nV, 3))
        ac = planar_amp(np.asarray(xc)[:3 * P.nV].reshape(P.nV, 3))
        cold_warm_rel = float(abs(aw - ac) / (abs(aw) + 1e-30))
    return dict(test="T1_convergence", amp_loose=amp_loose, amp_tight=amp_tight,
                max_rel_loose_vs_tight=max_rel, cold_warm_rel=cold_warm_rel,
                passed=bool(max_rel < 0.02 and (cold_warm_rel is None or cold_warm_rel < 0.05)),
                note="loose vs tight per-pass amplitude (warm-start chain bias) + cold/warm agreement on last pass")


# ------------------------------- driver -------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=float, default=0.1); ap.add_argument("--nx", type=int, default=32)
    ap.add_argument("--h", type=float, default=1e-3)
    ap.add_argument("--p", type=float, default=46e6); ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.3); ap.add_argument("--Y0", type=float, default=370e6)
    ap.add_argument("--reltol", type=float, default=1e-5); ap.add_argument("--maxiter", type=int, default=60000)
    ap.add_argument("--conv_passes", type=int, default=3)
    ap.add_argument("--tests", default="T1,T2,T3,T4,T5")
    ap.add_argument("--quick", action="store_true", help="tiny mesh + few iters smoke test")
    ap.add_argument("--out", default=os.path.join(HERE, "validate_out"))
    a = ap.parse_args()
    if a.quick:
        a.nx = 8; a.maxiter = 400; a.reltol = 1e-3; a.conv_passes = 2
    os.makedirs(a.out, exist_ok=True)
    contact_a = 2 * a.h
    t0 = time.time()
    P = Prob(a.L, a.nx, a.h)
    print(f"jax {jax.devices()[0]}  plate {a.L} nx={a.nx} nV={P.nV} nE={P.nE} mean_edge={P.mean_edge:.4f}  "
          f"p={a.p:.2e} beta={a.beta} alpha={a.alpha}")
    sel = set(s.strip() for s in a.tests.split(","))
    ml = a.maxiter if a.quick else 20000          # loose forming cap (reltol=1e-4 usually stops earlier)
    mt = a.maxiter if a.quick else 120000         # tight forming cap (max-effort, exposes plateau bias)
    results = []
    if "T1" in sel:
        print("== T1 convergence =="); r = test_convergence(P, a.p, a.beta, a.alpha, a.Y0, a.conv_passes, ml=ml, mt=mt); results.append(r); print("  ", r)
    if "T2" in sel:
        print("== T2 curvature =="); r = test_curvature(P, a.p, a.beta, a.alpha, a.Y0, contact_a, a.reltol, a.maxiter); results.append(r); print("  ", r)
    if "T3" in sel:
        print("== T3 pullback + det(F_p) =="); r = test_pullback(P, a.p, a.beta, a.alpha, a.Y0, contact_a, maxiter=ml); results.append(r); print("  ", r)
    if "T4" in sel:
        print("== T4 composition =="); r = test_composition(P, a.alpha, a.Y0); results.append(r); print("  ", r)
    if "T5" in sel:
        print("== T5 aliasing =="); r = test_aliasing(P, a.p, a.beta, a.alpha, a.Y0, contact_a, a.reltol, a.maxiter); results.append(r); print("  ", r)
    report = dict(config=dict(L=a.L, nx=a.nx, h=a.h, p=a.p, beta=a.beta, alpha=a.alpha, Y0=a.Y0,
                              reltol=a.reltol, maxiter=a.maxiter, conv_passes=a.conv_passes,
                              nV=P.nV, nE=P.nE, mean_edge=P.mean_edge),
                  gap="absolute per-pass deflection = beta calibration knob -> needs lab data or converged contact model",
                  results=results, wall_s=round(time.time() - t0, 1))
    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=2)
    npass = sum(1 for r in results if r["passed"]); print(f"\n=> {npass}/{len(results)} passed. report in {a.out}/report.json ({report['wall_s']}s)")


if __name__ == "__main__":
    main()
