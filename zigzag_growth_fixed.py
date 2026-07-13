"""Native zigzag growth field — JAX/numpy port of the C++ ZigZagGrowth.hpp + GrowthHelper::computeAbarsOrthoGrowth.

Takes the zigzag toolpath params (N, lv, alpha, w, rotation, offsets, per-strip gtop/gbot/ortho) and a flat
mesh (V, F) and returns the per-layer rest first-fundamental-forms (a_bot, a_top) — exactly what the C++
`-sim bilayer_growth -growth_type zigzag` produces as `init_aform_bot/top`. So psm_fast can reproduce the
C++/dataset growth natively, with no C++ run.

Faithful transcription of ~/psm_mpg/PSM2025/src/libshell/ZigZagGrowth.hpp (buildZigZagStrips + apply) and
GrowthHelper.hpp::computeAbarsOrthoGrowth, plus the bilayer wiring in Sim_Bilayer_Growth.cpp:
  rate_p = rate*(1+ortho), rate_o = rate*(1-ortho); a_layer from computeAbarsOrthoGrowth(angle, rate_p, rate_o).

Output a-forms are in the C++ TriangleInfo edge basis (e1 = v2-v1, e2 = v0-v2) — the same basis the .dat
loaders read, so `to_psm_basis()` (the M transform) feeds them to dcs_bilayer_energy exactly like loading
from .dat. Validated face-by-face against the C++ init_aform (see validate_zigzag_port.py).
"""
import numpy as np

# basis map: C++ a-form (e1=v2-v1, e2=v0-v2) -> psm energy basis (e1=v0-v2, e2=v1-v0); a_psm = Mᵀ a_cpp M
_M = np.array([[0.0, -1.0], [1.0, -1.0]])


def to_psm_basis(a_cpp):
    """a_cpp: (nF,2,2) in the C++ edge basis -> (nF,2,2) in the psm/dcs energy basis."""
    return np.einsum("ki,nkl,lj->nij", _M, np.asarray(a_cpp), _M)


def _aslist(x, N):
    if np.isscalar(x):
        return [float(x)] * N
    x = list(x)
    return (x + [x[-1] if x else 0.0] * N)[:N] if len(x) < N else x[:N]


def _norm_angle_pi(a):
    while a <= -np.pi: a += 2.0 * np.pi
    while a > np.pi: a -= 2.0 * np.pi
    if a < 0.0: a += np.pi
    return a


def build_zigzag_strips(N, lv_mm, alpha_deg, w_mm, gtop_list, gbot_list, ortho_list):
    """Centered zigzag polyline -> list of strips. Mirrors ZigZagGrowth.hpp::buildZigZagStrips."""
    if N < 2:
        raise ValueError("zigzag N must be >= 2")
    N_incl = N - 2
    Lv = lv_mm * 1e-3; a = np.radians(alpha_deg)
    p = Lv * np.tan(a)
    y_bot, y_top = -0.5 * Lv, 0.5 * Lv
    W = N_incl * p if N_incl > 0 else 0.0
    x_L, x_R = -0.5 * W, 0.5 * W
    pts = [np.array([x_L, y_bot]), np.array([x_L, y_top])]          # P0, P1 (left vertical)
    for j in range(1, N_incl + 1):                                  # inclined turning points
        x = x_L + j * p; y = y_bot if (j % 2 == 1) else y_top
        pts.append(np.array([x, y]))
    plast = pts[-1]; y_other = y_bot if abs(plast[1] - y_top) < 1e-15 else y_top
    pts.append(np.array([x_R, y_other]))                           # right vertical

    def mk(k, a2, b2):
        d = b2 - a2
        return dict(a=a2, b=b2, gtop=gtop_list[k], gbot=gbot_list[k], ortho=ortho_list[k],
                    angle=_norm_angle_pi(float(np.arctan2(d[1], d[0]))))
    strips = [mk(0, pts[0], pts[1])]
    for k in range(1, N_incl + 1):
        strips.append(mk(k, pts[k], pts[k + 1]))
    strips.append(mk(N - 1, pts[-2], pts[-1]))
    return strips


def _dist_pt_seg(P, a, b):                                          # P:(n,2) a,b:(2,)
    ab = b - a; ab2 = float(ab @ ab)
    if ab2 <= 1e-30:
        return np.linalg.norm(P - a, axis=1)
    t = np.clip((P - a) @ ab / ab2, 0.0, 1.0)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def _coord01(P, a, b):
    ab = b - a; ab2 = float(ab @ ab)
    if ab2 <= 1e-30:
        return np.full(len(P), 0.5)
    return np.clip((P - a) @ ab / ab2, 0.0, 1.0)


def _center_peak(s, end_ratio, power):
    endr = min(max(end_ratio, 0.0), 1.0); pw = max(power, 1e-12)
    return endr + (1.0 - endr) * np.sin(np.pi * s) ** pw


def zigzag_growth_fields(V, F, *, N, lv_mm, alpha_deg, w_mm, gtop, gbot=0.0, ortho=0.0,
                         offset_dx_mm=0.0, offset_dy_mm=0.0, rotation_deg=0.0,
                         profile_mode="uniform", top_end_ratio=1.0, top_profile_power=1.0):
    """Paint per-face (growthRate_t, growthRate_b, angle, ortho). Mirrors ZigZagGrowth.hpp::apply
    (centroid -> zigzag frame via -offset then -rotation; within w/2 of a strip; last strip wins)."""
    V = np.asarray(V); F = np.asarray(F)
    gtl, gbl, orl = _aslist(gtop, N), _aslist(gbot, N), _aslist(ortho, N)
    strips = build_zigzag_strips(N, lv_mm, alpha_deg, w_mm, gtl, gbl, orl)
    half_w = 0.5 * w_mm * 1e-3
    dx, dy = offset_dx_mm * 1e-3, offset_dy_mm * 1e-3
    rot = np.radians(rotation_deg)
    Rinv = np.array([[np.cos(-rot), -np.sin(-rot)], [np.sin(-rot), np.cos(-rot)]])
    nF = F.shape[0]
    cent = V[F][:, :, :2].mean(axis=1)                             # (nF,2) face centroids (xy)
    center = 0.5 * (V[:, :2].min(0) + V[:, :2].max(0))             # panel bbox center
    P = ((cent - center - np.array([dx, dy])) @ Rinv.T)            # -> zigzag frame
    rate_t = np.zeros(nF); rate_b = np.zeros(nF); ang = np.zeros(nF); orth = np.zeros(nF)
    for st in strips:                                              # last wins (overwrite in order)
        m = _dist_pt_seg(P, st["a"], st["b"]) <= half_w
        gt = np.full(nF, st["gtop"])
        if profile_mode == "center_peak":
            gt = gt * _center_peak(_coord01(P, st["a"], st["b"]), top_end_ratio, top_profile_power)
        rate_t = np.where(m, gt, rate_t)
        rate_b = np.where(m, st["gbot"], rate_b)
        ang = np.where(m, _norm_angle_pi(st["angle"] + rot), ang)   # FIX: zigzag-frame -> GLOBAL frame
        orth = np.where(m, st["ortho"], orth)
    # footprint sanity (C++ throws; we warn): zigzag bbox + half_w within the panel
    span = np.array([s for st in strips for s in (st["a"], st["b"])])
    lo = span.min(0) - half_w; hi = span.max(0) + half_w
    half_panel = 0.5 * (V[:, :2].max(0) - V[:, :2].min(0))
    if (np.array([dx, dy]) + lo < -half_panel - 1e-9).any() or (np.array([dx, dy]) + hi > half_panel + 1e-9).any():
        import warnings; warnings.warn("zigzag footprint may exceed the panel (C++ would error here).")
    return rate_t, rate_b, ang, orth


def _ortho_aform(V, F, angle, rate_p, rate_o):
    """computeAbarsOrthoGrowth generalized to non-flat references: the growth frame is
    built in each FACE'S TANGENT PLANE (global-frame direction projected onto the face),
    so at zero rate a_r == a_current exactly. Reduces to the original on flat meshes."""
    V = np.asarray(V); F = np.asarray(F)
    e1 = V[F[:, 2]] - V[F[:, 1]]; e2 = V[F[:, 0]] - V[F[:, 2]]
    gp = (1.0 + rate_p) ** 2; go = (1.0 + rate_o) ** 2
    n = np.cross(-e2 - e1, e1)
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-30)
    dp = np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=1)
    dp = dp - (dp * n).sum(1, keepdims=True) * n                  # project onto face plane
    dp /= (np.linalg.norm(dp, axis=1, keepdims=True) + 1e-30)
    do = np.cross(n, dp)                                          # in-plane orthogonal
    e1p = (e1 * dp).sum(1); e1o = (e1 * do).sum(1)
    e2p = (e2 * dp).sum(1); e2o = (e2 * do).sum(1)
    a11 = e1p * e1p * gp + e1o * e1o * go
    a12 = e1p * e2p * gp + e1o * e2o * go
    a22 = e2p * e2p * gp + e2o * e2o * go
    A = np.zeros((F.shape[0], 2, 2))
    A[:, 0, 0] = a11; A[:, 0, 1] = A[:, 1, 0] = a12; A[:, 1, 1] = a22
    return A


def zigzag_aforms(V, F, *, psm_basis=False, **kw):
    """Zigzag params -> (a_bot, a_top) per-face 2x2 rest metrics, matching the C++ init_aform_bot/top.
    psm_basis=False -> C++ edge basis (e1=v2-v1, e2=v0-v2), directly comparable to read_perface_2x2(.dat).
    psm_basis=True  -> mapped to the dcs_bilayer_energy basis (ready to pass as a_bot/a_top)."""
    rate_t, rate_b, ang, orth = zigzag_growth_fields(V, F, **kw)
    r1t, r2t = rate_t * (1.0 + orth), rate_t * (1.0 - orth)        # parallel, perpendicular (top)
    r1b, r2b = rate_b * (1.0 + orth), rate_b * (1.0 - orth)        # parallel, perpendicular (bot)
    a_bot = _ortho_aform(V, F, ang, r1b, r2b)
    a_top = _ortho_aform(V, F, ang, r1t, r2t)
    if psm_basis:
        return to_psm_basis(a_bot), to_psm_basis(a_top)
    return a_bot, a_top
