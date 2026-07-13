"""Validate the JAX/numpy zigzag port against the C++ init_aform: run zigzag_aforms on the C++ mesh with the
run's own params (parsed from argumentparser.log) and compare a_bot/a_top face-by-face to the C++ output."""
import argparse, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "compare"))   # _cpp_io if not vendored
import _cpp_io as io
from zigzag_growth import zigzag_aforms


def parse_log(path):
    s = open(path).read()
    def g(flag, default, cast=float):
        m = re.search(r"%s\s+(\S+)" % re.escape(flag), s)
        return cast(m.group(1)) if m else default
    return dict(N=g("-zigzag_N", 10, int), lv_mm=g("-zigzag_lv_mm", 140.0), alpha_deg=g("-zigzag_alpha_deg", 9.13),
                w_mm=g("-zigzag_w_mm", 10.0), gtop=g("-growth_top", 0.001), gbot=g("-growth_bot", -0.001),
                offset_dx_mm=g("-zigzag_offset_dx_mm", 0.0), offset_dy_mm=g("-zigzag_offset_dy_mm", 0.0),
                rotation_deg=g("-zigzag_rotation_deg", 0.0), profile_mode=g("-zigzag_profile_mode", "uniform", str),
                top_end_ratio=g("-zigzag_top_end_ratio", 1.0), top_profile_power=g("-zigzag_top_profile_power", 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--tag", default="bilayer_zigzag")
    a = ap.parse_args()
    p = lambda s: os.path.join(a.data, f"{a.tag}_{s}.dat")
    V = np.asarray(io.read_vertices(p("init_vertices"))); F = np.asarray(io.read_faces(p("init_topo_faces")))
    ab_cpp = np.asarray(io.read_perface_2x2(p("init_aform_bot")))
    at_cpp = np.asarray(io.read_perface_2x2(p("init_aform_top")))
    logp = os.path.join(a.data, "argumentparser.log")
    if not os.path.exists(logp):
        raise SystemExit(f"need {logp} for the exact params")
    kw = parse_log(logp)
    # the zigzag uses per-strip gtop/gbot lists; the run sets them via -zigzag_gtop_list. Parse those if present.
    s = open(logp).read()
    mg = re.search(r"-zigzag_gtop_list\s+([0-9eE.,+-]+)", s); mb = re.search(r"-zigzag_gbot_list\s+([0-9eE.,+-]+)", s)
    if mg: kw["gtop"] = [float(x) for x in mg.group(1).split(",")]
    if mb: kw["gbot"] = [float(x) for x in mb.group(1).split(",")]
    print(f"params: {kw}")
    print(f"mesh nV={len(V)} nF={len(F)}")

    ab, at = zigzag_aforms(V, F, **kw)                            # C++ basis -> directly comparable

    for name, mine, cpp in [("a_bot", ab, ab_cpp), ("a_top", at, at_cpp)]:
        diff = np.abs(mine - cpp)
        scale = np.abs(cpp).max() + 1e-30
        # coverage match: faces where C++ deviates from a flat-rest metric (i.e. got growth)
        # flat metric = aform at growth 0; compare growth masks via off-from-bot or just elementwise
        print(f"{name}: max|diff|={diff.max():.3e}  rel={diff.max()/scale:.3e}  "
              f"mean|diff|={diff.mean():.3e}  (C++ |a| max {np.abs(cpp).max():.3e})")
    # growth-coverage check (faces where a_top != a_bot => the bilayer-active band)
    band_cpp = (np.abs(at_cpp - ab_cpp).reshape(len(F), -1).max(1) > 1e-12)
    band_mine = (np.abs(at - ab).reshape(len(F), -1).max(1) > 1e-12)
    inter = (band_cpp & band_mine).sum(); union = (band_cpp | band_mine).sum()
    print(f"active-band faces: C++ {band_cpp.sum()}, mine {band_mine.sum()}, IoU {inter/max(union,1):.4f}")
    ok = np.abs(ab - ab_cpp).max() / scale < 1e-6 and np.abs(at - at_cpp).max() / scale < 1e-6
    print("=> PORT FAITHFUL" if ok else "=> MISMATCH (debug)")


if __name__ == "__main__":
    main()
