#!/usr/bin/env python3
"""E1a: the check of rule B6 (read only; PNG figures and one CSV are all it writes).

Rule B6 flags 135 of 177 aligned pairs as moved. Until this check is read, B6
decides nothing (``SUSPENDED`` in nnunet-c/lib/real_pairs.py). Two parts:

``--part corners`` (headers only, no voxel is read). For every pair with a
tilted or oblique series (B5e by the header: the angle between the slice axis
and the normal of the in-plane axes, or between that normal and the nearest
scanner axis, above 0.5 degree), the world positions of the 8 corner voxels of
each series, twice:

  * from nibabel: affine @ (i, j, k);
  * from the image object the registration uses, built by the registration's
    own functions (real_pairs_alignment.py: block_grid, lattice_grid,
    common_grid, sitk_image): the fixed image for the thick series (its own
    slices on an orthogonal lattice), the moving image for the thin series (the
    1 mm grid of the pair). The corner voxel is found in the object at the index
    the registration's resampling gives it, and SimpleITK is asked for the
    physical point of that index.

  Printed beside it: the shear of each affine (the angle between the slice axis
  and the slice normal, and by how many mm it shifts the last slice against the
  first inside the slice plane), from nibabel and from the object, and whether
  the corner voxel of slice k lies in slice k of the object.
  What this part cannot show: that the VOXELS are put where the geometry says.
  That is the self-test of real_pairs_alignment.py (a 12 degree gantry tilt in
  the affine is measured as not moved; the same voxels with the tilt left out of
  the affine as moved).

``--part overlays`` (reads the voxels of the named pairs). For each pair one
PNG: the thin series in the world grid of the thick series with the affines as
stored, on one axial, one sagittal and one coronal plane of the thick series
through the middle of what the two series share. Every sample of the thin
series is the mean over the thickness of the thick slice, by linear
interpolation, in memory. Columns: thick, thin, both (magenta = thick, green =
thin, so that grey or white is agreement), and both again with the transform
of B6 applied to the thin series where B6 computed one. Printed per plane: how
much of it the thin series covers and the correlation of the HU values, as
stored and with the transform of B6.

No NIfTI is written, nothing is written under the read-only data roots, and no
result is overwritten. Output: ``nnunet-c/real_pairs/b6_check/`` (git ignores
the folder).

    python3 nnunet-c/diagnostics/real_pairs_b6_check.py --part corners
    python3 nnunet-c/diagnostics/real_pairs_b6_check.py --part overlays
    python3 nnunet-c/diagnostics/real_pairs_b6_check.py --part overlays --pairs TT0006 TT0007
    python3 nnunet-c/diagnostics/real_pairs_b6_check.py --self-test
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import math
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import real_pairs as rp  # noqa: E402

import real_pairs_alignment as alignment  # noqa: E402

OUT_DIR = rp.OUT_DIR / "b6_check"
CORNERS_CSV = "corners.csv"
OVERLAY_PAIRS = ("TT0006", "TT0007", "TT0110", "TT0015", "TT0088", "TT0009", "TT0119")   # named 2026-12-22
AGREE_MM = 1e-3                  # corner positions agree when they are closer than this
AGREE_SLICE = 1e-3               # ... and the corner voxel of slice k lies within this of slice k of the object
SHEAR_DEG = 0.01                 # an affine "has a shear" when its slice axis leaves the slice normal by more
WINDOW_HU = (-200.0, 400.0)      # grey window of the figures
BODY_HU = -500.0                 # the correlation uses the samples where either series is above this
SUB_STEP_MM = 0.5                # thin samples across the thickness of a thick slice: this far apart, or closer
SUB_MAX = 16                     # ... but not more than this many
COARSE = (4, 4, 1)               # strides of the thick grid when the shared region is looked for
MIN_SAMPLES = 100                # a correlation over fewer samples is not printed
PLANES = {0: "sagittal", 1: "coronal", 2: "axial"}      # by the world axis the plane is fixed along
CORNER_COLUMNS = ("role", "pair_ids", "path", "shape", "voxel_sizes", "oblique_deg", "shear_deg", "normal",
                  "object", "object_shape", "max_corner_diff_mm", "max_slice_dev", "shear_shift_nibabel_mm",
                  "shear_shift_object_mm", "agrees")


# ── part a: corner voxels ────────────────────────────────────────────
def header_of(path: str) -> Dict:
    """Shape, affine and geometry of a NIfTI header (no voxel is read)."""
    import nibabel as nib
    import numpy as np

    img = nib.load(path)
    shape = tuple(int(n) for n in img.shape)
    if len(shape) < 3 or any(n > 1 for n in shape[3:]):
        raise alignment.Skip(f"not one 3-D volume (shape {'x'.join(map(str, shape))})")
    A = np.asarray(img.affine, dtype=float)
    return {"affine": A, "shape": shape[:3], "geometry": rp.geometry(A, shape[:3])}


def is_b5e(h: Dict) -> bool:
    g = h["geometry"]
    return rp.gt(g["tilt_deg"], rp.ANGLE_REPORT_DEG) or rp.gt(g["oblique_deg"], rp.ANGLE_REPORT_DEG)


def thick_object(h: Dict):
    """Affine and shape of the fixed image: ``align`` block-means the thick series
    in its slice planes and puts it on the lattice of its own slices."""
    g = h["geometry"]
    _, n, Aa = alignment.block_grid(h["affine"], h["shape"], g["voxel_sizes"], rp.REG_GRID_MM,
                                    keep_axis=g["slice_axis"])
    return alignment.lattice_grid(Aa, n, g)


def thin_object(h_thick: Dict, h_thin: Dict):
    """Affine and shape of the moving image: the 1 mm grid, parallel to the world
    axes, of the box both series cover. Raises alignment.Skip without one."""
    ga, gb = h_thick["geometry"], h_thin["geometry"]
    _, na, Aa = alignment.block_grid(h_thick["affine"], h_thick["shape"], ga["voxel_sizes"], rp.REG_GRID_MM,
                                     keep_axis=ga["slice_axis"])
    _, nb, Ab = alignment.block_grid(h_thin["affine"], h_thin["shape"], gb["voxel_sizes"], rp.REG_THIN_GRID_MM)
    origin, n = alignment.common_grid([alignment.world_bbox(Aa, na), alignment.world_bbox(Ab, nb)])
    return alignment.grid_affine(origin), tuple(int(v) for v in n)


def shear_shift_mm(h: Dict) -> float:
    """By how many mm the affine shifts the last slice against the first inside
    the slice plane (0 for an orthogonal grid, a rotated one included)."""
    import numpy as np

    g = h["geometry"]
    k = g["slice_axis"]
    step = h["affine"][:3, k] * (h["shape"][k] - 1)
    normal = np.asarray(g["normal"], dtype=float)
    return float(np.linalg.norm(step - (step @ normal) * normal))


def corner_check(h: Dict, obj_affine, obj_shape, keeps_slices: bool, make_image: Optional[Callable] = None) -> Dict:
    """The 8 corner voxels of the series: nibabel's world position against the
    physical point SimpleITK gives for the same voxel in the registration's
    image object. ``keeps_slices``: the object is the lattice of the series' own
    slices (axis 2), so the corner voxel of slice k must lie in its slice k."""
    import numpy as np

    make_image = make_image or alignment.sitk_image
    A = h["affine"]
    k = h["geometry"]["slice_axis"]
    im = make_image(np.zeros(tuple(int(v) for v in obj_shape), dtype=np.uint8), obj_affine, np.uint8)
    to_obj = np.linalg.inv(np.asarray(obj_affine, dtype=float))
    spacing = np.linalg.norm(np.asarray(obj_affine, dtype=float)[:3, :3], axis=0)
    worst = dev = 0.0
    at: Dict[Tuple[int, int, int], "np.ndarray"] = {}
    for i in (0, h["shape"][0] - 1):
        for j in (0, h["shape"][1] - 1):
            for m in (0, h["shape"][2] - 1):
                p = (A @ np.array([i, j, m, 1.0]))[:3]                     # nibabel
                c = (to_obj @ np.append(p, 1.0))[:3]                       # where the resampling puts the voxel
                q = np.array(im.TransformContinuousIndexToPhysicalPoint(tuple(float(v) for v in c)))
                worst = max(worst, float(np.linalg.norm(q - p)))
                at[(i, j, m)] = c
                if keeps_slices:
                    dev = max(dev, abs(float(c[2]) - (i, j, m)[k]))
    out = {"max_corner_diff_mm": worst, "max_slice_dev": dev if keeps_slices else None,
           "shear_shift_object_mm": None}
    if keeps_slices:
        first, last = [0, 0, 0], [0, 0, 0]
        last[k] = h["shape"][k] - 1
        d = (at[tuple(last)] - at[tuple(first)])[:2] * spacing[:2]
        out["shear_shift_object_mm"] = float(np.linalg.norm(d))
    out["agrees"] = worst <= AGREE_MM and (not keeps_slices or dev <= AGREE_SLICE)
    return out


def corner_rows(pairs: Sequence[Dict], header: Callable[[str], Dict] = header_of,
                make_image: Optional[Callable] = None) -> Tuple[List[Dict], List[str]]:
    """One row per distinct thick series and one per (pair, thin series), for the
    pairs with a tilted or oblique series. Also the pairs that could not be read."""
    import numpy as np

    rows: List[Dict] = []
    unread: List[str] = []
    seen_thick: Dict[str, Dict] = {}
    memo: Dict[str, object] = {}

    def get(path):
        if path not in memo:
            try:
                memo[path] = header(path)
            except Exception as e:  # noqa: BLE001
                memo[path] = f"{type(e).__name__}: {e}"
        return memo[path]

    def base(role, pid, path, h):
        g = h["geometry"]
        return OrderedDict(role=role, pair_ids=pid, path=path, shape="x".join(map(str, h["shape"])),
                           voxel_sizes=" ".join(f"{v:.3f}" for v in g["voxel_sizes"]),
                           oblique_deg=g["oblique_deg"], shear_deg=g["tilt_deg"],
                           normal=" ".join(f"{v:+.4f}" for v in g["normal"]),
                           object="", object_shape="", max_corner_diff_mm=None, max_slice_dev=None,
                           shear_shift_nibabel_mm=shear_shift_mm(h), shear_shift_object_mm=None, agrees="")

    for p in pairs:
        ht, hn = get(p["thick_path"]), get(p["thin_path"])
        if isinstance(ht, str) or isinstance(hn, str):
            unread.append(f"{p['pair_id']}: " + "; ".join(
                f"{r} {x}" for r, x in (("thick", ht), ("thin", hn)) if isinstance(x, str)))
            continue
        if not (is_b5e(ht) or is_b5e(hn)):
            continue
        if p["thick_path"] in seen_thick:
            seen_thick[p["thick_path"]]["pair_ids"] += f", {p['pair_id']}"
        else:
            row = base("thick", p["pair_id"], p["thick_path"], ht)
            L, shape = thick_object(ht)
            row.update(object="fixed image: the lattice of its own slices", object_shape="x".join(map(str, shape)))
            row.update(corner_check(ht, L, shape, True, make_image))
            row["agrees"] = rp.YES if row["agrees"] else rp.NO
            row["_b5e"] = is_b5e(ht)
            seen_thick[p["thick_path"]] = row
            rows.append(row)
        row = base("thin", p["pair_id"], p["thin_path"], hn)
        try:
            G, shape = thin_object(ht, hn)
        except alignment.Skip as e:
            row.update(object=f"none: {e}", agrees="")
        else:
            row.update(object=f"moving image: the {rp.REG_THIN_GRID_MM:g} mm grid of the pair",
                       object_shape="x".join(map(str, shape)))
            row.update(corner_check(hn, G, shape, False, make_image))
            row["agrees"] = rp.YES if row["agrees"] else rp.NO
        row["_b5e"] = is_b5e(hn)
        rows.append(row)
    assert all(np.isfinite(r["shear_shift_nibabel_mm"]) for r in rows)
    return rows, unread


def num(v, fmt="{:.2e}") -> str:
    return "-" if v is None or v == "" else fmt.format(v)


def corners_report(rows: Sequence[Dict], unread: Sequence[str]) -> int:
    thick = [r for r in rows if r["role"] == "thick"]
    thin = [r for r in rows if r["role"] == "thin"]
    n_pairs = len(thin)
    print(f"Pairs with a tilted or oblique series (B5e by the header, above {rp.ANGLE_REPORT_DEG} degree): "
          f"{n_pairs}; their distinct thick series: {len(thick)}")

    def tab(sel):
        return rp.table(
            ["role", "pair(s)", "shape", "oblique deg", "shear deg", "slice normal (RAS)", "object", "object shape",
             "corners: max |object - nibabel| mm", "slice k in slice k", "shear shift mm: nibabel", "object", "agrees"],
            [[r["role"], r["pair_ids"], r["shape"], f"{r['oblique_deg']:.2f}", f"{r['shear_deg']:.3f}", r["normal"],
              r["object"], r["object_shape"] or "-", num(r["max_corner_diff_mm"]), num(r["max_slice_dev"]),
              f"{r['shear_shift_nibabel_mm']:.3f}", num(r["shear_shift_object_mm"], "{:.3f}"), r["agrees"] or "-"]
             for r in sel])

    sel = [r for r in thick if r["_b5e"]]
    print(f"\nThick series that are tilted or oblique: {len(sel)}")
    print(tab(sel) if sel else "  none")
    sel = [r for r in thin if r["_b5e"]]
    print(f"\nThin series that are tilted or oblique: {len(sel)} (one row per pair)")
    print(tab(sel) if sel else "  none")
    rest = [r for r in rows if not r["_b5e"]]
    done = [r for r in rest if r["max_corner_diff_mm"] is not None]
    print(f"\nThe other series of these pairs (not tilted, not oblique): {len(rest)}; with an image object: {len(done)}"
          + (f", corners: max |object - nibabel| {max(r['max_corner_diff_mm'] for r in done):.2e} mm" if done else "")
          + f"; without one (no common coverage): {len(rest) - len(done)}")

    checked = [r for r in rows if r["max_corner_diff_mm"] is not None]
    bad = [r for r in checked if r["agrees"] != rp.YES]
    sheared = [r for r in rows if r["_b5e"] and r["shear_deg"] > SHEAR_DEG]
    b5e = [r for r in rows if r["_b5e"]]
    print("\nSummary:")
    print(f"  image objects checked: {len(checked)}; corner voxels at the position nibabel gives (within "
          f"{AGREE_MM:g} mm, and slice k in slice k within {AGREE_SLICE:g}): {len(checked) - len(bad)}")
    if checked:
        print(f"  largest difference of a corner voxel: {max(r['max_corner_diff_mm'] for r in checked):.2e} mm")
    print(f"  tilted or oblique series: {len(b5e)}; of them with a shear in the stored affine (slice axis "
          f"more than {SHEAR_DEG} degree off the slice normal): {len(sheared)}")
    if b5e:
        print(f"  their obliquity (slice normal against the nearest scanner axis): "
              f"{min(r['oblique_deg'] for r in b5e):.2f} to {max(r['oblique_deg'] for r in b5e):.2f} degree; "
              f"their largest shear shift between the first and the last slice: "
              f"{max(r['shear_shift_nibabel_mm'] for r in b5e):.3f} mm")
    for u in unread:
        print(f"  NOT READ: {u}")
    for r in bad:
        print(f"  DIFFERENT: {r['role']} of {r['pair_ids']}: corners {num(r['max_corner_diff_mm'])} mm, "
              f"slice {num(r['max_slice_dev'])}")
    if bad or unread:
        print("CORNERS: STOP")
        return 2
    print("CORNERS: the registration's image objects hold every corner voxel where nibabel puts it")
    return 0


def corners_csv(rows: Sequence[Dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CORNER_COLUMNS, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


# ── part b: overlays ─────────────────────────────────────────────────
def plane_name(affine, axis: int) -> str:
    """The plane with array axis ``axis`` held fixed, named by the world axis
    that array axis runs along."""
    import numpy as np

    return PLANES[int(np.argmax(np.abs(np.asarray(affine, dtype=float)[:3, axis])))]


def shared_indices(thick: Dict, thin: Dict) -> Tuple[List[int], str]:
    """One index per array axis of the thick series: the middle of the thick
    voxels (on a coarse grid) whose centres lie inside the thin series; without
    any, the thick voxel nearest to the centre of the thin series."""
    import numpy as np

    n = thick["raw"].shape
    M = np.linalg.inv(thin["affine"]) @ thick["affine"]
    ax = [np.arange(0, n[d], COARSE[d], dtype=float) for d in range(3)]
    ii, jj, kk = np.meshgrid(*ax, indexing="ij", sparse=True)
    inside = np.ones(tuple(len(a) for a in ax), dtype=bool)
    for d in range(3):
        c = M[d, 0] * ii + M[d, 1] * jj + M[d, 2] * kk + M[d, 3]
        inside &= (c >= -0.5) & (c <= thin["raw"].shape[d] - 0.5)
    if inside.any():
        out = []
        for d in range(3):
            hit = ax[d][inside.any(axis=tuple(e for e in range(3) if e != d))]
            out.append(int(round((hit.min() + hit.max()) / 2.0)))
        return out, "the middle of the thick voxels inside the thin series"
    centre = thin["affine"] @ np.append((np.array(thin["raw"].shape) - 1) / 2.0, 1.0)
    c = (np.linalg.inv(thick["affine"]) @ centre)[:3]
    return ([int(min(max(round(float(c[d])), 0), n[d] - 1)) for d in range(3)],
            "NO thick voxel centre lies inside the thin series: the thick voxel nearest to the centre of the thin series")


def thick_plane(thick: Dict, axis: int, index: int):
    """HU of the thick series on the plane ``axis`` = ``index`` (the two other array axes, ascending)."""
    import numpy as np

    x = np.take(thick["raw"], index, axis=axis).astype(np.float32) * np.float32(thick["slope"]) \
        + np.float32(thick["inter"])
    return np.clip(x, *alignment.HU_CLAMP)


def thin_on_plane(thick: Dict, thin: Dict, axis: int, index: int, transform: Optional[Tuple] = None):
    """The thin series at the voxel centres of that plane of the thick series,
    each sample the mean over the thickness of the thick slice (linear
    interpolation), and the mask of the samples the thin series covers.

    ``transform`` (R, t, centre) is B6's: x_thick = R (x_thin - centre) + centre
    + t; with it the thin series is sampled where B6 says the point lies."""
    import numpy as np
    from scipy import ndimage

    n = thick["raw"].shape
    k = thick["geometry"]["slice_axis"]
    r0, r1 = [d for d in range(3) if d != axis]
    ii, jj = np.meshgrid(np.arange(n[r0], dtype=np.float64), np.arange(n[r1], dtype=np.float64), indexing="ij")
    idx = np.zeros((3,) + ii.shape)
    idx[axis], idx[r0], idx[r1] = float(index), ii, jj
    A, B = thick["affine"], np.linalg.inv(thin["affine"])
    n_sub = int(min(SUB_MAX, max(1, math.ceil(thick["geometry"]["slice_spacing_mm"] / SUB_STEP_MM))))
    offsets = [(m + 0.5) / n_sub - 0.5 for m in range(n_sub)]
    acc = np.zeros(ii.shape, dtype=np.float32)
    inside = np.ones(ii.shape, dtype=bool)
    for o in offsets + [-0.5, 0.5]:                        # the two ends only decide 'covered'
        at = idx.copy()
        at[k] += o
        w = np.tensordot(A[:3, :3], at, axes=1) + A[:3, 3][:, None, None]
        if transform is not None:
            R, t, c = (np.asarray(v, dtype=float) for v in transform)
            w = np.tensordot(R.T, w - (c + t)[:, None, None], axes=1) + c[:, None, None]
        q = np.tensordot(B[:3, :3], w, axes=1) + B[:3, 3][:, None, None]
        for d in range(3):
            inside &= (q[d] >= -0.5) & (q[d] <= thin["raw"].shape[d] - 0.5)
        if o in (-0.5, 0.5):
            continue
        v = ndimage.map_coordinates(thin["raw"], q, order=1, mode="nearest", output=np.float32)
        acc += np.clip(v * np.float32(thin["slope"]) + np.float32(thin["inter"]), *alignment.HU_CLAMP)
    return acc / np.float32(n_sub), inside


def correlation(a, b, inside) -> Tuple[Optional[float], int]:
    """Pearson correlation of the HU values where the thin series covers the
    plane and either series is above BODY_HU; None over too few samples."""
    import numpy as np

    m = inside & ((a > BODY_HU) | (b > BODY_HU))
    n = int(m.sum())
    if n < MIN_SAMPLES:
        return None, n
    x, y = a[m].astype(np.float64), b[m].astype(np.float64)
    sx, sy = x.std(), y.std()
    if sx <= 0 or sy <= 0:
        return None, n
    return float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy)), n


def b6_transform(rec: Optional[Dict]) -> Optional[Tuple]:
    if not rec or rec.get("status") != "ok":
        return None
    return rec["reg_matrix"], [rec["reg_tx"], rec["reg_ty"], rec["reg_tz"]], rec["reg_centre"]


def overlay_planes(thick: Dict, thin: Dict, rec: Optional[Dict] = None) -> Tuple[List[Dict], str]:
    """The three planes of one pair, with their numbers."""
    import nibabel as nib

    indices, how = shared_indices(thick, thin)
    tr = b6_transform(rec)
    codes = nib.aff2axcodes(thick["affine"])
    vox = thick["geometry"]["voxel_sizes"]
    k = thick["geometry"]["slice_axis"]
    planes = []
    for axis in [k] + [d for d in range(3) if d != k]:
        r0, r1 = [d for d in range(3) if d != axis]
        a = thick_plane(thick, axis, indices[axis])
        b, inside = thin_on_plane(thick, thin, axis, indices[axis])
        cor, n = correlation(a, b, inside)
        P = {"name": plane_name(thick["affine"], axis), "axis": axis, "index": indices[axis],
             "thick": a, "thin": b, "inside": inside, "covered": float(inside.mean()), "corr": cor, "n": n,
             "extent": (0.0, a.shape[0] * vox[r0], 0.0, a.shape[1] * vox[r1]),
             "xlabel": f"array axis {r0} (towards {codes[r0]}), mm", "ylabel": f"array axis {r1} (towards {codes[r1]}), mm",
             "thin_b6": None, "inside_b6": None, "corr_b6": None, "covered_b6": None}
        if tr is not None:
            b2, in2 = thin_on_plane(thick, thin, axis, indices[axis], tr)
            P.update(thin_b6=b2, inside_b6=in2, corr_b6=correlation(a, b2, in2)[0], covered_b6=float(in2.mean()))
        planes.append(P)
    return planes, how


def b6_line(rec: Optional[Dict]) -> str:
    if not rec:
        return "B6: no alignment record"
    if rec.get("status") != "ok":
        return f"B6: not computed ({rec.get('error') or 'no reason recorded'})"
    return (f"B6: translation {rec['reg_translation_mm']:.2f} mm ({rec['reg_tx']:+.2f}, {rec['reg_ty']:+.2f}, "
            f"{rec['reg_tz']:+.2f}), rotation {rec['reg_rotation_deg']:.2f} deg ({rec['reg_rx_deg']:+.2f}, "
            f"{rec['reg_ry_deg']:+.2f}, {rec['reg_rz_deg']:+.2f}), "
            f"its correlation {-rec['reg_metric_identity']:.3f} -> {-rec['reg_metric_final']:.3f}; "
            f"{'MOVED' if rp.moved(rec['reg_translation_mm'], rec['reg_rotation_deg']) else 'not moved'}")


def figure(path: Path, title: str, planes: Sequence[Dict]) -> None:
    """One PNG: a row per plane; thick, thin as stored, both as stored, both with B6's transform."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lo, hi = WINDOW_HU

    def grey(x):
        return np.clip((x - lo) / (hi - lo), 0.0, 1.0)

    def both(a, b, inside):
        ga, gb = grey(a), grey(b)
        rgb = np.stack([ga, gb, ga], axis=-1)                               # magenta = thick, green = thin
        out = np.stack([0.35 * ga, 0.35 * ga, 0.35 * ga + 0.25], axis=-1)   # not covered by thin: dim blue
        return np.where(inside[..., None], rgb, out)

    def show(ax, img, P, head):
        ax.imshow(np.swapaxes(img, 0, 1), origin="lower", extent=P["extent"], aspect="equal",
                  cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        ax.set_title(head, fontsize=9)
        ax.set_xlabel(P["xlabel"], fontsize=7)
        ax.set_ylabel(P["ylabel"], fontsize=7)
        ax.tick_params(labelsize=6)

    def c(v):
        return "n/a" if v is None else f"{v:.3f}"

    fig, axes = plt.subplots(len(planes), 4, figsize=(19, 5.2 * len(planes)), squeeze=False)
    for row, P in zip(axes, planes):
        where = f"{P['name']}: array axis {P['axis']} = {P['index']}"
        show(row[0], grey(P["thick"]), P, f"thick, {where}")
        thin = np.where(P["inside"], grey(P["thin"]), 0.0)
        show(row[1], np.stack([thin, thin, np.where(P["inside"], thin, 0.3)], axis=-1), P,
             f"thin in the thick grid, as stored (covers {100 * P['covered']:.0f} %)")
        show(row[2], both(P["thick"], P["thin"], P["inside"]), P,
             f"as stored: magenta thick, green thin; correlation {c(P['corr'])}")
        if P["thin_b6"] is None:
            row[3].axis("off")
            row[3].set_title("B6 computed no transform for this pair", fontsize=9)
        else:
            show(row[3], both(P["thick"], P["thin_b6"], P["inside_b6"]), P,
                 f"with the transform of B6; correlation {c(P['corr_b6'])}")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(str(path), dpi=110)
    plt.close(fig)


def overlay_report(pid: str, p: Dict, thick: Dict, thin: Dict, rec: Optional[Dict], planes, how: str) -> str:
    def geo(v):
        g = v["geometry"]
        return (f"{'x'.join(map(str, v['raw'].shape))} voxels of "
                f"{' x '.join(f'{s:.2f}' for s in g['voxel_sizes'])} mm, oblique {g['oblique_deg']:.2f} deg, "
                f"shear {g['tilt_deg']:.2f} deg")

    def c(v):
        return "n/a" if v is None else f"{v:.3f}"

    lines = [f"{pid}  bin {p.get('_bin') or rp.bin_of(p.get('_thick_slice')) or '-'}",
             f"  thick: {geo(thick)}", f"  thin:  {geo(thin)}", f"  {b6_line(rec)}",
             f"  planes through: {how}"]
    lines.append(rp.table(
        ["plane", "thick array axis = index", "thin covers", "samples", "correlation as stored",
         "with the transform of B6", "thin covers then"],
        [[P["name"], f"{P['axis']} = {P['index']}", f"{100 * P['covered']:.0f} %", P["n"], c(P["corr"]),
          c(P["corr_b6"]) if P["thin_b6"] is not None else "-",
          f"{100 * P['covered_b6']:.0f} %" if P["covered_b6"] is not None else "-"] for P in planes], indent="  "))
    return "\n".join(lines)


def figure_title(pid: str, thick: Dict, thin: Dict, rec: Optional[Dict]) -> str:
    return (f"{pid}: the thin series in the world grid of the thick series, affines as stored. thick "
            f"{' x '.join(f'{s:.2f}' for s in thick['geometry']['voxel_sizes'])} mm, thin "
            f"{' x '.join(f'{s:.2f}' for s in thin['geometry']['voxel_sizes'])} mm; window {WINDOW_HU[0]:g} to "
            f"{WINDOW_HU[1]:g} HU\n{b6_line(rec)}")


# ── the two parts on the pair list ───────────────────────────────────
def read_checked_pairs(csv_path: Path) -> List[Dict]:
    pairs = rp.read_pairs(csv_path)
    text, ok = rp.check_csv(pairs, with_d5=False)
    if not ok:
        print(text)
        raise ss.Stop("the pair list does not reproduce the counts of the task text; "
                      "run nnunet-c/diagnostics/real_pairs_csv_check.py and tell me before going on")
    return pairs


def run_corners(csv_path: Path, out_dir: Path) -> int:
    try:
        import SimpleITK  # noqa: F401
    except ImportError:
        raise ss.Stop("SimpleITK is not installed here. Run this where the alignment ran "
                      "(nnunetv2 itself needs SimpleITK).")
    pairs = read_checked_pairs(csv_path)
    out = rp.refuse_overwrite(out_dir / CORNERS_CSV)
    print(f"[b6-check] part corners; pair list {csv_path} (sha256 {ss.sha256_file(csv_path)[:16]}), "
          f"code {ss.git_head()}")
    print(f"[b6-check] headers only; world: {alignment.WORLD}\n")
    rows, unread = corner_rows(pairs)
    code = corners_report(rows, unread)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(corners_csv(rows))
    print(f"[b6-check] wrote {out} ({len(rows)} rows)")
    return code


def run_overlays(csv_path: Path, out_dir: Path, only: Sequence[str], align_dir: Path) -> int:
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        raise ss.Stop("matplotlib is not installed here. Run this where nnunetv2 is installed "
                      "(nnunetv2 itself needs matplotlib).")
    pairs = read_checked_pairs(csv_path)
    by_id = {p["pair_id"]: p for p in pairs}
    missing = [x for x in only if x not in by_id]
    if missing:
        raise ss.Stop(f"not in the pair list: {missing}")
    outs = {pid: rp.refuse_overwrite(out_dir / f"{rp.safe_name(pid)}.png") for pid in only}
    print(f"[b6-check] part overlays; pair list {csv_path} (sha256 {ss.sha256_file(csv_path)[:16]}), "
          f"code {ss.git_head()}")
    print(f"[b6-check] pairs: {', '.join(only)}; world: {alignment.WORLD}; the correlation is Pearson's, over the "
          f"samples the thin series covers where either series is above {BODY_HU:g} HU\n")
    out_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for pid in only:
        p = by_id[pid]
        f = alignment.record_path(pid, align_dir)
        rec = ss.load_json(f) if f.is_file() else None
        if rec and (rec.get("thick_path"), rec.get("thin_path")) != (p["thick_path"], p["thin_path"]):
            rec = None
        try:
            thick, thin = alignment.load_volume(p["thick_path"]), alignment.load_volume(p["thin_path"])
            planes, how = overlay_planes(thick, thin, rec)
            print(overlay_report(pid, p, thick, thin, rec, planes, how))
            figure(outs[pid], figure_title(pid, thick, thin, rec), planes)
            print(f"  wrote {outs[pid]}\n")
            del thick, thin, planes
        except Exception as e:  # noqa: BLE001
            failed.append(pid)
            print(f"{pid}  NOT DONE: {type(e).__name__}: {e}\n")
    if failed:
        print(f"OVERLAYS: STOP: not done for {', '.join(failed)}")
        return 2
    print(f"OVERLAYS: {len(only)} figure(s) written to {out_dir}")
    return 0


# ── self-test ────────────────────────────────────────────────────────
def self_test() -> int:
    import numpy as np

    # ── part a ────────────────────────────────────────────────────────
    try:
        import SimpleITK as sitk
    except ImportError:
        raise ss.Stop("the self-test of the corner check needs SimpleITK (as the alignment's self-test does)")
    vox, shape, centre = (0.45, 0.45, 5.0), (64, 60, 9), (3.0, -2.0, 7.0)

    def hdr(A, shp):
        return {"affine": A, "shape": tuple(shp), "geometry": rp.geometry(A, shp)}

    plain = hdr(alignment._affine(vox, shape, centre), shape)
    rotated = hdr(alignment._affine(vox, shape, centre, rot=alignment._rot(0, 16.0)), shape)
    tilted = hdr(alignment._affine(vox, shape, centre, tilt_deg=12.0), shape)
    thin = hdr(alignment._affine((0.5, 0.5, 0.5), (120, 120, 100), centre, rot=alignment._rot(1, 3.0)), (120, 120, 100))
    assert not is_b5e(plain) and is_b5e(rotated) and is_b5e(tilted) and is_b5e(thin)
    shift = (shape[2] - 1) * vox[2] * math.sin(math.radians(12.0))
    assert shear_shift_mm(plain) < 1e-9 and shear_shift_mm(rotated) < 1e-9
    assert abs(shear_shift_mm(tilted) - shift) < 1e-9, (shear_shift_mm(tilted), shift)
    assert abs(rotated["geometry"]["oblique_deg"] - 16.0) < 1e-4 and rotated["geometry"]["tilt_deg"] < 1e-4
    assert abs(tilted["geometry"]["tilt_deg"] - 12.0) < 1e-4
    for name, h in (("orthogonal", plain), ("rotated by 16 degree", rotated), ("gantry tilt of 12 degree", tilted)):
        L, shp = thick_object(h)
        r = corner_check(h, L, shp, True)
        assert r["agrees"] and r["max_corner_diff_mm"] < 1e-6 and r["max_slice_dev"] < 1e-6, (name, r)
        assert abs(r["shear_shift_object_mm"] - shear_shift_mm(h)) < 1e-6, (name, r)
    G, shp = thin_object(plain, thin)
    r = corner_check(thin, G, shp, False)
    assert r["agrees"] and r["max_corner_diff_mm"] < 1e-6 and r["max_slice_dev"] is None, r
    print("[self-test] corner voxels of an orthogonal, a rotated and a sheared (gantry tilt) grid lie in the "
          "registration's image objects where nibabel puts them; the shear is the same in both: OK")

    # the check fails for what it tests: a direction matrix in the wrong order, an origin that is off
    def wrong_order(a, affine, dtype):
        im = alignment.sitk_image(a, affine, dtype)
        d = np.array(im.GetDirection()).reshape(3, 3).T
        im.SetDirection(tuple(float(v) for v in d.ravel()))
        return im

    # (a rotation about x alone gives a symmetric direction matrix for an LAS grid: turn about z as well)
    turned = hdr(alignment._affine(vox, shape, centre, rot=alignment._rot(2, 20.0) @ alignment._rot(0, 16.0)), shape)
    L, shp = thick_object(turned)
    assert corner_check(turned, L, shp, True)["agrees"]
    r = corner_check(turned, L, shp, True, make_image=wrong_order)
    assert not r["agrees"] and r["max_corner_diff_mm"] > 1.0, r
    assert corner_check(plain, *thick_object(plain), True, make_image=wrong_order)["agrees"]   # no rotation: no difference

    def shifted(a, affine, dtype):
        im = alignment.sitk_image(a, affine, dtype)
        im.SetOrigin(tuple(v + 0.01 for v in im.GetOrigin()))
        return im

    assert not corner_check(plain, *thick_object(plain), True, make_image=shifted)["agrees"]
    print("[self-test] an image object with its direction matrix in the wrong order, or 0.01 mm off, is "
          "reported as DIFFERENT: OK")

    pairs = [{"pair_id": "a", "thick_path": "T1", "thin_path": "N1"},
             {"pair_id": "b", "thick_path": "T1", "thin_path": "N2"},
             {"pair_id": "c", "thick_path": "T2", "thin_path": "N1"},
             {"pair_id": "d", "thick_path": "T3", "thin_path": "N3"},
             {"pair_id": "e", "thick_path": "T2", "thin_path": "GONE"},
             {"pair_id": "f", "thick_path": "T2", "thin_path": "N2"}]     # only the thin series is oblique
    far = hdr(alignment._affine((0.5, 0.5, 0.5), (120, 120, 100), (900.0, 0.0, 0.0)), (120, 120, 100))
    straight = hdr(alignment._affine((0.5, 0.5, 0.5), (120, 120, 100), centre), (120, 120, 100))
    heads = {"T1": tilted, "T2": plain, "T3": rotated, "N1": straight, "N2": thin, "N3": far}

    def header(path):
        if path not in heads:
            raise FileNotFoundError(path)
        return heads[path]

    rows, unread = corner_rows(pairs, header)
    got = [(r["role"], r["pair_ids"], r["agrees"], r["_b5e"]) for r in rows]
    assert got == [("thick", "a, b", "yes", True), ("thin", "a", "yes", False), ("thin", "b", "yes", True),
                   ("thick", "d", "yes", True), ("thin", "d", "", False),
                   ("thick", "f", "yes", False), ("thin", "f", "yes", True)], got  # c: nothing tilted or oblique
    assert rows[4]["object"].startswith("none: no common coverage") and len(unread) == 1 and "GONE" in unread[0]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = corners_report(rows, unread)
    text = buf.getvalue()
    assert code == 2 and "NOT READ: e" in text and "CORNERS: STOP" in text
    with contextlib.redirect_stdout(buf):
        code = corners_report(rows, [])
    assert code == 0 and "image objects checked: 6; corner voxels at the position nibabel gives" in buf.getvalue()
    assert "tilted or oblique series: 4; of them with a shear in the stored affine" in buf.getvalue()
    assert "degree off the slice normal): 1" in buf.getvalue()
    assert "Thick series that are tilted or oblique: 2\n" in buf.getvalue()         # not the thick series of f
    assert "(not tilted, not oblique): 3; with an image object: 2" in buf.getvalue()
    head = corners_csv(rows).splitlines()[0].split(",")
    assert head == list(CORNER_COLUMNS) and len(corners_csv(rows).splitlines()) == 8
    print("[self-test] one row per distinct thick series and per pair's thin series, for the pairs with a tilted "
          "or oblique series; a pair without common coverage has no moving image; an unread file stops: OK")

    # ── part b ────────────────────────────────────────────────────────
    t_shape, t_vox = (128, 140, 36), (1.5, 1.5, 5.0)
    n_shape, n_vox = (180, 200, 170), (1.0, 1.0, 1.0)
    A_thick, A_thin = alignment._affine(t_vox, t_shape, (0, 0, 0)), alignment._affine(n_vox, n_shape, (0, 0, 0))
    thin_v = alignment.sample_series(A_thin, n_shape, 1.0)
    still = alignment.sample_series(A_thick, t_shape, 5.0)
    M = np.eye(4)
    M[:3, :3] = alignment._rot(0, 4.0)
    M[:3, 3] = (1.5, -2.0, 6.0)
    moved = alignment.sample_series(A_thick, t_shape, 5.0, motion=M)
    assert [plane_name(A_thick, d) for d in range(3)] == ["sagittal", "coronal", "axial"]
    idx, how = shared_indices(still, thin_v)
    assert how.startswith("the middle") and all(abs(idx[d] - (t_shape[d] - 1) / 2) <= COARSE[d] for d in range(3)), idx
    planes, _ = overlay_planes(still, thin_v)
    assert [P["name"] for P in planes] == ["axial", "sagittal", "coronal"]
    assert all(P["corr"] > 0.93 and 0.5 < P["covered"] < 1.0 and P["thin_b6"] is None for P in planes), \
        [(P["name"], P["corr"], P["covered"]) for P in planes]
    c = np.array([10.0, -5.0, 3.0])
    R, tau = M[:3, :3], M[:3, 3]
    t = tau - c + R @ c                                   # x_thick = M x_thin = R (x_thin - c) + c + t
    rec = {"status": "ok", "reg_matrix": R.tolist(), "reg_tx": t[0], "reg_ty": t[1], "reg_tz": t[2],
           "reg_centre": c.tolist(), "reg_translation_mm": float(np.linalg.norm(t)), "reg_rotation_deg": 4.0,
           "reg_rx_deg": 4.0, "reg_ry_deg": 0.0, "reg_rz_deg": 0.0, "reg_metric_identity": -0.6,
           "reg_metric_final": -0.99}
    planes_m, _ = overlay_planes(moved, thin_v, rec)
    for P, Q in zip(planes_m, planes):
        assert P["corr"] < Q["corr"] - 0.05, (P["name"], P["corr"], Q["corr"])       # as stored: visibly worse
        assert P["corr_b6"] > Q["corr"] - 0.03, (P["name"], P["corr_b6"], Q["corr"])  # with the true transform: restored
    wrong = dict(rec, reg_matrix=R.T.tolist())
    print("            correlation still / moved as stored / moved with the transform: " + "; ".join(
        f"{Q['name']} {Q['corr']:.3f} / {P['corr']:.3f} / {P['corr_b6']:.3f}" for P, Q in zip(planes_m, planes)))
    worse = overlay_planes(moved, thin_v, wrong)[0]
    assert any(W["corr_b6"] < P["corr_b6"] - 0.05 for W, P in zip(worse, planes_m))   # the inverse rotation is not it
    assert "MOVED" in b6_line(rec) and b6_line(None) == "B6: no alignment record"
    assert b6_line({"status": "skipped", "error": "no common coverage"}) == "B6: not computed (no common coverage)"
    print("[self-test] thin in the grid of the thick series: a pair without motion correlates above 0.93 on its "
          "three planes; a moved one clearly less as stored, and as the still one again with the true transform "
          "in B6's convention: OK")

    away = alignment.make_volume(thin_v["raw"], alignment._affine(n_vox, n_shape, (0, 0, 600.0)))
    idx, how = shared_indices(still, away)
    assert how.startswith("NO thick voxel centre") and idx[2] == t_shape[2] - 1, (idx, how)
    planes_a, _ = overlay_planes(still, away)
    assert all(P["covered"] == 0.0 and P["corr"] is None for P in planes_a)
    report = overlay_report("p", {"_thick_slice": 5.0}, moved, thin_v, rec, planes_m, "x")
    assert "correlation as stored" in report and "axial" in report and "MOVED" in report
    print("[self-test] a thin series that does not reach the thick one: planes nearest to it, covered 0 %, "
          "no correlation: OK")

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("[self-test] matplotlib is not installed here: the figure itself was NOT tested")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            for name, pl in (("moved.png", planes_m), ("away.png", planes_a)):
                f = Path(tmp) / name
                figure(f, figure_title("p", moved, thin_v, rec), pl)
                data = f.read_bytes()
                assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 20000, (name, len(data))
            assert sorted(x.name for x in Path(tmp).iterdir()) == ["away.png", "moved.png"]   # PNG only
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    rp.refuse_overwrite(Path(tmp) / "moved.png")
            except ss.Stop:
                pass
            else:
                raise AssertionError("an existing figure must not be overwritten")
        print("[self-test] the figure is one PNG per pair, and an existing one is not overwritten: OK")
    del sitk
    print("SELF-TEST PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("corners", "overlays"), help="which part to run")
    ap.add_argument("--csv", default=str(rp.PAIR_CSV), help="the pair list (default: %(default)s)")
    ap.add_argument("--out-dir", default=str(OUT_DIR), help="default: %(default)s")
    ap.add_argument("--alignment-dir", default=str(rp.ALIGN_DIR),
                    help="the records of real_pairs_alignment.py (default: %(default)s)")
    ap.add_argument("--pairs", nargs="+", default=list(OVERLAY_PAIRS),
                    help="overlays: the pair ids (default: %(default)s)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.part == "corners":
        return run_corners(Path(args.csv), Path(args.out_dir))
    if args.part == "overlays":
        return run_overlays(Path(args.csv), Path(args.out_dir), args.pairs, Path(args.alignment_dir))
    ap.error("name --part corners or --part overlays (or --self-test)")
    return 2


if __name__ == "__main__":
    sys.exit(main())
