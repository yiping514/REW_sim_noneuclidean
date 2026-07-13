"""Loaders for the C++ PSM `bilayer_growth` init/final dumps in compare/.

The newer C++ `shell` (the build that has the `bilayer_growth` sim, not the
local source tree) dumps, next to each run:

  <tag>_init_vertices.dat    Eigen matrix  V x 3   double, col-major,
                             16-byte header [rows,cols] int64
  <tag>_init_topo_faces.dat  Eigen matrix  F x 3   int32,  col-major, 16-byte hdr
  <tag>_init_edgedirs.dat    Eigen matrix  E x 1   double,            16-byte hdr
  <tag>_init_aform_top.dat   per-face 2x2  F x(2x2)double, 24-byte header
  <tag>_init_aform_bot.dat       "
  <tag>_init_bform.dat       per-face 2x2 (second fundamental form, rest)

The a-form / b-form files store F 2x2 matrices preceded by a 24-byte header
of three int64 [F, 2, 2]; each matrix is 4 contiguous doubles (row-major 2x2,
but it is symmetric so layout is moot).

The deformed (equilibrium) shape is NOT in <tag>_final.vtp (that file is the
flat rest mesh carrying data arrays); it is in <tag>_final_deformed.stl and
<tag>_final_warped.ply.
"""
import struct
import numpy as np


def _read_eigen_matrix(path, dtype):
    """Read an Eigen matrix dumped as [int64 rows][int64 cols][col-major data]."""
    with open(path, "rb") as f:
        b = f.read()
    rows, cols = struct.unpack("<qq", b[:16])
    n = rows * cols
    arr = np.frombuffer(b[16:16 + n * np.dtype(dtype).itemsize], dtype=dtype)
    # Eigen default storage is column-major:
    return arr.reshape(cols, rows).T.copy()


def read_vertices(path):
    """(V,3) float64 vertex positions."""
    return _read_eigen_matrix(path, np.float64)


def read_faces(path):
    """(F,3) int32 face connectivity."""
    return _read_eigen_matrix(path, np.int32).astype(np.int64)


def read_edgedirs(path):
    """(E,) float64 scalar edge directors."""
    return _read_eigen_matrix(path, np.float64).ravel()


def read_perface_2x2(path):
    """(F,2,2) float64 per-face symmetric tensor (a-form or b-form).

    24-byte header [F,2,2] int64, then F*4 doubles.
    """
    with open(path, "rb") as f:
        b = f.read()
    F, r, c = struct.unpack("<qqq", b[:24])
    assert (r, c) == (2, 2), f"unexpected matrix shape {(r, c)} in {path}"
    data = np.frombuffer(b[24:24 + F * 4 * 8], dtype=np.float64)
    return data.reshape(F, 2, 2).copy()


def read_stl_vertices_faces(path):
    """Read a binary STL -> (Vu, Fu) with welded (deduplicated) vertices.

    Returns unique vertex array and triangle indices into it. Used to get the
    C++ deformed shape from <tag>_final_deformed.stl.
    """
    with open(path, "rb") as f:
        f.read(80)
        (ntri,) = struct.unpack("<I", f.read(4))
        tris = np.empty((ntri, 3, 3), dtype=np.float64)
        for i in range(ntri):
            f.read(12)  # normal
            v = struct.unpack("<9f", f.read(36))
            tris[i] = np.array(v, dtype=np.float64).reshape(3, 3)
            f.read(2)  # attribute byte count
    flat = tris.reshape(-1, 3)
    # weld with rounding to ~1e-7 m (STL is float32 ~1e-6 rel)
    key = np.round(flat / 1e-7).astype(np.int64)
    _, inv, idx = np.unique(key, axis=0, return_inverse=True, return_index=True)
    Vu = flat[np.sort(np.unique(idx))]
    # rebuild mapping consistent with sorted-unique ordering
    order = {tuple(k): n for n, k in enumerate(np.unique(key, axis=0))}
    remap = np.array([order[tuple(k)] for k in key], dtype=np.int64)
    Vu = np.zeros((len(order), 3))
    cnt = np.zeros(len(order))
    for p, r in zip(flat, remap):
        Vu[r] += p
        cnt[r] += 1
    Vu /= cnt[:, None]
    Fu = remap.reshape(ntri, 3)
    return Vu, Fu


def read_ply_vertices(path):
    """Read vertex xyz from an ASCII or binary_little_endian PLY -> (N,3)."""
    with open(path, "rb") as f:
        raw = f.read()
    header_end = raw.find(b"end_header\n") + len(b"end_header\n")
    header = raw[:header_end].decode("ascii", "replace")
    fmt = None
    nverts = 0
    props = []
    in_vertex = False
    for line in header.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element":
            in_vertex = (t[1] == "vertex")
            if in_vertex:
                nverts = int(t[2])
        elif t[0] == "property" and in_vertex:
            props.append((t[1], t[2]))
    names = [p[1] for p in props]
    xi, yi, zi = names.index("x"), names.index("y"), names.index("z")
    if fmt == "ascii":
        body = raw[header_end:].decode("ascii", "replace").split()
        vals = np.array(body[: nverts * len(props)], dtype=np.float64).reshape(nverts, len(props))
        return vals[:, [xi, yi, zi]]
    # binary_little_endian
    typemap = {"float": "f", "float32": "f", "double": "d", "float64": "d",
               "uchar": "B", "uint8": "B", "int": "i", "int32": "i",
               "uint": "I", "uint32": "I", "short": "h", "ushort": "H"}
    fmtstr = "<" + "".join(typemap[p[0]] for p in props)
    sz = struct.calcsize(fmtstr)
    out = np.empty((nverts, 3))
    off = header_end
    for k in range(nverts):
        rec = struct.unpack_from(fmtstr, raw, off)
        out[k] = (rec[xi], rec[yi], rec[zi])
        off += sz
    return out


def read_deformed_vtp(path):
    """Return (X_current, U) per-vertex from a C++ <tag>_final.vtp point-data.

    Works for both strip and zigzag (the .vtp points themselves are the flat
    rest mesh; the deformed shape is in the 'X_current' point-data array, in
    vertex order matching the dumped V_rest).
    """
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    r = vtk.vtkXMLPolyDataReader()
    r.SetFileName(path)
    r.Update()
    pd = r.GetOutput().GetPointData()
    names = {pd.GetArrayName(i): i for i in range(pd.GetNumberOfArrays())}
    Xc = vtk_to_numpy(pd.GetArray(names["X_current"])).astype(np.float64)
    U = vtk_to_numpy(pd.GetArray(names["U"])).astype(np.float64)
    return Xc, U


def load_case(folder, tag):
    """Load init mesh + rest metrics for a compare/ case.

    Returns dict with V, F, a_bot, a_top, b_form, edgedirs.
    """
    import os
    p = lambda s: os.path.join(folder, f"{tag}_init_{s}.dat")
    return dict(
        V=read_vertices(p("vertices")),
        F=read_faces(p("topo_faces")),
        a_bot=read_perface_2x2(p("aform_bot")),
        a_top=read_perface_2x2(p("aform_top")),
        b_form=read_perface_2x2(p("bform")),
        edgedirs=read_edgedirs(p("edgedirs")),
    )
