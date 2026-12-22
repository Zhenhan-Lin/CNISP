#!/usr/bin/env python3
"""E1a, part A: header and sidecar of every series of the pair list (read only).

One row per distinct ``thick_path`` and per distinct ``thin_path``:

  * from the NIfTI header (no voxel is read): shape, voxel sizes, affine,
    orientation codes, the slice spacing measured from the affine (distance
    between neighbouring slice centres), the slice count, the extent in mm, and
    the angle between the slice axis and the normal of the in-plane axes (a gantry
    tilt or an oblique reformat when it is not 0);
  * from the JSON sidecar beside the NIfTI (``<name>.json``), when there is one:
    SeriesDescription, ImageType, ConvolutionKernel, SliceThickness,
    SpacingBetweenSlices, SeriesNumber, AcquisitionNumber, AcquisitionTime,
    ContrastBolusAgent, GantryDetectorTilt, Manufacturer, ManufacturersModelName;
  * every series whose measured slice spacing differs from the CSV's *_slice_mm
    by more than 0.05 mm.

Written: ``nnunet-c/real_pairs/series_inventory.csv`` (git ignores the folder).
Nothing is written anywhere else, and no image is written at all. The exit code
is 2 when a path cannot be read or a header disagrees with the CSV.

    python3 nnunet-c/diagnostics/real_pairs_inventory.py
    python3 nnunet-c/diagnostics/real_pairs_inventory.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import real_pairs as rp  # noqa: E402

HEADER_COLUMNS = (
    "ndim", "shape", "dtype", "scl_slope", "scl_inter", "voxel_sizes", "affine", "affine_from",
    "qform_code", "sform_code", "qform_sform_max_abs_diff", "orientation",
    "slice_axis", "slice_axis_rule", "slice_count", "slice_spacing_mm", "slice_spacing_perp_mm",
    "inplane_mm", "inplane_max_mm", "extent_mm", "extent_slice_mm",
    "tilt_deg", "oblique_deg", "inplane_skew_deg",
)
SERIES_COLUMNS = (
    ("role", "path", "n_pairs", "pair_ids", "patient", "session",
     "csv_label", "csv_slice_mm", "csv_inplane_mm", "csv_coverage", "csv_thin_plane",
     "csv_thin_qa_table", "csv_inconsistent",
     "exists", "readable", "error", "realpath")
    + HEADER_COLUMNS
    + ("slice_diff_mm", "slice_disagrees", "inplane_diff_mm", "inplane_disagrees",
       "sidecar", "sidecar_error", "json_files_in_folder")
    + rp.SIDECAR_FIELDS
    + ("thickness_minus_spacing_mm",)
)
NUMERIC_COLUMNS = (
    "n_pairs", "ndim", "slice_axis", "slice_count", "slice_spacing_mm", "slice_spacing_perp_mm",
    "inplane_max_mm", "extent_slice_mm", "tilt_deg", "oblique_deg", "inplane_skew_deg",
    "slice_diff_mm", "inplane_diff_mm", "qform_sform_max_abs_diff", "thickness_minus_spacing_mm",
)
QS_REPORT = 1e-3            # qform and sform that differ by more than this are reported


def _num(v, digits: int = 6) -> str:
    return "" if v is None else f"{float(v):.{digits}g}"


def _nums(vs, digits: int = 6) -> str:
    return " ".join(_num(v, digits) for v in vs)


def describe_image(img) -> Dict:
    """The header columns of a nibabel image. Reads no voxel. Raises ValueError
    for a file that is not one scalar 3-D volume."""
    import nibabel as nib
    import numpy as np

    hdr = img.header
    shape = tuple(int(x) for x in img.shape)
    out: Dict = {"ndim": len(shape), "shape": "x".join(str(n) for n in shape),
                 "dtype": str(hdr.get_data_dtype())}
    slope, inter = rp.stored_scaling(img)
    out["scl_slope"], out["scl_inter"] = _num(slope), _num(inter)
    q, qcode = hdr.get_qform(coded=True)
    s, scode = hdr.get_sform(coded=True)
    out["qform_code"], out["sform_code"] = int(qcode), int(scode)
    out["affine_from"] = "sform" if int(scode) > 0 else "qform" if int(qcode) > 0 else "pixdim only"
    out["qform_sform_max_abs_diff"] = (_num(np.max(np.abs(np.asarray(q) - np.asarray(s))))
                                       if q is not None and s is not None else "")
    aff = np.asarray(img.affine, dtype=float)
    out["affine"] = json.dumps([[float(f"{v:.9g}") for v in row] for row in aff[:3]])
    if hdr.get_data_dtype().fields is not None:
        raise ValueError(f"not a scalar volume (dtype {hdr.get_data_dtype()})")
    if len(shape) < 3 or any(n > 1 for n in shape[3:]) or min(shape[:3]) < 1:
        raise ValueError(f"not one 3-D volume (shape {out['shape']})")
    g = rp.geometry(aff, shape[:3])
    try:
        out["orientation"] = "".join(nib.aff2axcodes(aff))
    except Exception as e:  # noqa: BLE001
        out["orientation"] = f"? ({type(e).__name__})"
    out.update({
        "voxel_sizes": _nums(g["voxel_sizes"]),
        "slice_axis": g["slice_axis"], "slice_axis_rule": g["slice_axis_rule"],
        "slice_count": g["slice_count"],
        "slice_spacing_mm": _num(g["slice_spacing_mm"]),
        "slice_spacing_perp_mm": _num(g["slice_spacing_perp_mm"]),
        "inplane_mm": _nums(g["inplane_mm"]), "inplane_max_mm": _num(max(g["inplane_mm"])),
        "extent_mm": _nums(g["extent_mm"], 5), "extent_slice_mm": _num(g["extent_slice_mm"], 5),
        "tilt_deg": _num(g["tilt_deg"], 4), "oblique_deg": _num(g["oblique_deg"], 4),
        "inplane_skew_deg": _num(g["inplane_skew_deg"], 4),
    })
    return out


def sidecar_columns(d: Optional[Dict]) -> Dict:
    """The sidecar columns from the sidecar's content (None: there is no sidecar)."""
    out = {"sidecar": rp.YES if d is not None else rp.NO}
    for f in rp.SIDECAR_FIELDS:
        v = (d or {}).get(f)
        if isinstance(v, (list, tuple)):
            v = "\\".join(str(x) for x in v)
        out[f] = "" if v is None else str(v)
    return out


def sidecar_path(nifti_path: str) -> str:
    return os.path.join(os.path.dirname(nifti_path), rp.strip_nii(os.path.basename(nifti_path)) + ".json")


def compare_with_csv(row: Dict, csv_slice: Optional[float], csv_inplane: Optional[float]) -> None:
    """A3: the header against the CSV's *_slice_mm (and *_inplane_mm)."""
    spacing, inplane = rp.fnum(row.get("slice_spacing_mm")), rp.fnum(row.get("inplane_max_mm"))
    row["slice_diff_mm"] = row["slice_disagrees"] = row["inplane_diff_mm"] = row["inplane_disagrees"] = ""
    if spacing is not None and csv_slice is not None:
        row["slice_diff_mm"] = _num(spacing - csv_slice, 4)
        row["slice_disagrees"] = rp.YES if rp.gt(abs(spacing - csv_slice), rp.SLICE_TOL_MM) else rp.NO
    if inplane is not None and csv_inplane is not None:
        row["inplane_diff_mm"] = _num(inplane - csv_inplane, 4)
        row["inplane_disagrees"] = rp.YES if rp.gt(abs(inplane - csv_inplane), rp.SLICE_TOL_MM) else rp.NO
    thick = rp.fnum(row.get("SliceThickness"))
    row["thickness_minus_spacing_mm"] = _num(thick - spacing, 4) if thick is not None and spacing is not None else ""


def read_series(s: Dict) -> Dict:
    """One inventory row for one series row of ``rp.series_rows``. Never raises."""
    path = s["path"]
    row: Dict = {c: "" for c in SERIES_COLUMNS}
    row.update({
        "role": s["role"], "path": path, "n_pairs": len(s["pair_ids"]),
        "pair_ids": ";".join(s["pair_ids"]), "patient": ";".join(s["patients"]),
        "session": ";".join(s["sessions"]),
        "csv_label": s["csv_label"], "csv_slice_mm": s["csv_slice_mm"],
        "csv_inplane_mm": s["csv_inplane_mm"], "csv_coverage": s["csv_coverage"],
        "csv_thin_plane": s["csv_thin_plane"], "csv_thin_qa_table": s["csv_thin_qa_table"],
        "csv_inconsistent": "/".join(s["csv_inconsistent"]),
        "exists": rp.NO, "readable": rp.NO,
    })
    row.update(sidecar_columns(None))
    if not os.path.exists(path):
        row["error"] = "path does not exist"
        return row
    row["exists"] = rp.YES
    row["realpath"] = os.path.realpath(path)
    try:
        import nibabel as nib
        row.update(describe_image(nib.load(path)))
        row["readable"] = rp.YES
    except Exception as e:  # noqa: BLE001
        row["error"] = f"{type(e).__name__}: {e}"
    try:
        folder = os.path.dirname(path)
        row["json_files_in_folder"] = sum(n.endswith(".json") for n in os.listdir(folder))
        sp = sidecar_path(path)
        if os.path.isfile(sp):
            with open(sp) as f:
                d = json.load(f)
            if not isinstance(d, dict):
                raise ValueError("the sidecar is not a JSON object")
            row.update(sidecar_columns(d))
            row["_keys"] = sorted(d)
    except Exception as e:  # noqa: BLE001
        row["sidecar"] = "unreadable"
        row["sidecar_error"] = f"{type(e).__name__}: {e}"
    compare_with_csv(row, s["_slice"], s["_inplane"])
    return row


def to_csv_text(rows: Sequence[Dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(SERIES_COLUMNS), extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def load_inventory(path=rp.SERIES_CSV, text: Optional[str] = None) -> Dict:
    """``{(role, path): row}`` with the numeric columns as numbers (None when empty)."""
    if text is None:
        p = Path(path)
        if not p.is_file():
            raise ss.Stop(f"no series inventory at {p}. Run\n"
                          f"      python3 nnunet-c/diagnostics/real_pairs_inventory.py")
        text = p.read_text()
    out = {}
    for r in csv.DictReader(io.StringIO(text)):
        for c in NUMERIC_COLUMNS:
            r[c] = rp.fnum(r.get(c))
        if r["slice_count"] is not None:
            r["slice_count"] = int(r["slice_count"])
        out[(r["role"], r["path"])] = r
    return out


def report(rows: Sequence[Dict]) -> List[str]:
    """Print the summary; return the STOP items."""
    stops: List[str] = []
    for role in rp.ROLES:
        rr = [r for r in rows if r["role"] == role]
        print(f"[series] {role}: {len(rr)} distinct paths, {sum(r['exists'] == rp.YES for r in rr)} exist, "
              f"{sum(r['readable'] == rp.YES for r in rr)} read as one 3-D volume, "
              f"{sum(r['sidecar'] == rp.YES for r in rr)} with a sidecar")

    bad = [r for r in rows if r["readable"] != rp.YES]
    print(f"\nS1. Paths that do not exist or cannot be read: {len(bad)}")
    if bad:
        print(rp.table(["role", "pairs", "error", "path"],
                       [[r["role"], r["pair_ids"], r["error"], r["path"]] for r in bad]))
        stops.append(f"{len(bad)} series cannot be read")

    dis = [r for r in rows if r["slice_disagrees"] == rp.YES]
    print(f"\nA3 / S2. Series whose measured slice spacing differs from the CSV's *_slice_mm by more "
          f"than {rp.SLICE_TOL_MM} mm: {len(dis)}")
    if dis:
        print(rp.table(
            ["role", "pairs", "CSV mm", "measured mm", "diff", "slices", "SliceThickness",
             "SpacingBetweenSlices", "tilt deg", "bin CSV -> header"],
            [[r["role"], r["pair_ids"], r["csv_slice_mm"], r["slice_spacing_mm"], r["slice_diff_mm"],
              r["slice_count"], r["SliceThickness"], r["SpacingBetweenSlices"], r["tilt_deg"],
              (f"{rp.bin_of(rp.fnum(r['csv_slice_mm']))} -> {rp.bin_of(rp.fnum(r['slice_spacing_mm']))}"
               if r["role"] == "thick" else "")] for r in dis]))
        stops.append(f"{len(dis)} series: the slice spacing of the header disagrees with the CSV")

    dis = [r for r in rows if r["inplane_disagrees"] == rp.YES]
    print(f"\nS3. Series whose in-plane voxel differs from the CSV's *_inplane_mm by more than "
          f"{rp.SLICE_TOL_MM} mm: {len(dis)}")
    if dis:
        print(rp.table(["role", "pairs", "CSV", "header mm", "diff"],
                       [[r["role"], r["pair_ids"], r["csv_inplane_mm"], r["inplane_mm"], r["inplane_diff_mm"]]
                        for r in dis]))
        stops.append(f"{len(dis)} series: the in-plane voxel of the header disagrees with the CSV")
    blank = [r for r in rows if r["readable"] == rp.YES and r["inplane_disagrees"] == ""]
    if blank:
        print(f"  note: *_inplane_mm of the CSV holds no number for {len(blank)} series (not compared)")

    ok = [r for r in rows if r["readable"] == rp.YES]
    print("\nGeometry of the series that could be read:")
    for title, key in (("slice axis found by", "slice_axis_rule"), ("slice axis (array axis)", "slice_axis"),
                       ("orientation codes", "orientation"), ("affine taken from", "affine_from")):
        c = Counter((r["role"], str(r[key])) for r in ok)
        print(f"  {title}: " + ", ".join(f"{role} {v} x{n}" for (role, v), n in sorted(c.items())))
    for title, key in (("angle between the slice axis and the normal of the in-plane axes", "tilt_deg"),
                       ("angle between that normal and the nearest scanner axis", "oblique_deg")):
        big = [r for r in ok if rp.gt(rp.fnum(r[key]) or 0.0, rp.ANGLE_REPORT_DEG)]
        print(f"  {title} above {rp.ANGLE_REPORT_DEG} degree: {len(big)} series")
        if big:
            print(rp.table(["role", "pairs", "tilt deg", "oblique deg", "GantryDetectorTilt", "SeriesDescription",
                            "description (path)", "series number"],
                           [[r["role"], r["pair_ids"], r["tilt_deg"], r["oblique_deg"], r["GantryDetectorTilt"],
                             r["SeriesDescription"], rp.path_description(r["path"]) or "-", r["csv_label"]]
                            for r in big], indent="    "))
    qs = [r for r in ok if (rp.fnum(r["qform_sform_max_abs_diff"]) or 0.0) > QS_REPORT]
    print(f"  qform and sform differ by more than {QS_REPORT}: {len(qs)} series (nibabel reads the sform, "
          f"SimpleITK-based readers may read the qform)")
    if qs:
        print(rp.table(["role", "pairs", "max abs diff", "tilt deg"],
                       [[r["role"], r["pair_ids"], r["qform_sform_max_abs_diff"], r["tilt_deg"]] for r in qs],
                       indent="    "))
    over = Counter(("overlapping slices" if v > rp.SLICE_TOL_MM else "gaps between slices"
                    if v < -rp.SLICE_TOL_MM else "thickness = spacing", r["role"])
                   for r in ok for v in [rp.fnum(r["thickness_minus_spacing_mm"])] if v is not None)
    print("  SliceThickness (sidecar) against the measured spacing: "
          + (", ".join(f"{role} {k} x{n}" for (k, role), n in sorted(over.items())) or "no sidecar gives SliceThickness"))

    with_side = [r for r in rows if r["sidecar"] == rp.YES]
    print(f"\nSidecars: {len(with_side)} of {len(rows)} series have <name>.json beside the NIfTI; "
          f"{sum(r['sidecar'] == 'unreadable' for r in rows)} unreadable")
    none = [r for r in rows if r["sidecar"] == rp.NO and r["exists"] == rp.YES]
    if none:
        c = Counter(int(r["json_files_in_folder"] or 0) > 0 for r in none)
        print(f"  no sidecar: {len(none)} series ({c.get(True, 0)} of them have other .json files in the folder)")
    if with_side:
        print("  fields found (sidecars that have a value): "
              + ", ".join(f"{f} {sum(bool(r[f]) for r in with_side)}" for f in rp.SIDECAR_FIELDS))
        keys = Counter(k for r in with_side for k in r.get("_keys", []))
        missing = [f for f in rp.SIDECAR_FIELDS if not keys.get(f)]
        if missing:
            print(f"  fields no sidecar has: {missing}")
            print("  keys the sidecars do have: " + ", ".join(f"{k} {n}" for k, n in sorted(keys.items())))
    return stops


def run(csv_path: Path, out_path: Path) -> int:
    pairs = rp.read_pairs(csv_path)
    text, ok = rp.check_csv(pairs, with_d5=False)
    rp.refuse_overwrite(out_path)
    print(f"[series] pair list {csv_path} (sha256 {ss.sha256_file(csv_path)[:16]}), code {ss.git_head()}")
    if not ok:
        print(text)
        raise ss.Stop("the pair list does not reproduce the counts of the task text; "
                      "run nnunet-c/diagnostics/real_pairs_csv_check.py and tell me before going on")
    series = rp.series_rows(pairs)
    rows = []
    for i, s in enumerate(series, start=1):
        rows.append(read_series(s))
        if i % 50 == 0 or i == len(series):
            print(f"[series] {i} of {len(series)} read", flush=True)
    print()
    stops = report(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(to_csv_text(rows))
    print(f"\n[series] wrote {out_path} ({len(rows)} rows)")
    if stops:
        for s_ in stops:
            print(f"STOP: {s_}")
        print("SERIES INVENTORY: written, with STOP items")
        return 2
    print("SERIES INVENTORY: written, every path was read and every header agrees with the CSV")
    return 0


# ── self-test (no file is written or read) ───────────────────────────
def self_test() -> int:
    import math
    import warnings

    import nibabel as nib
    import numpy as np

    def image(vox, shape=(8, 8, 6), rot=None, shear_deg=0.0, flips=(-1, 1, 1), origin=(100.0, -90.0, -40.0)):
        """A dcm2niix-like affine: array axes along scanner axes (flipped as given),
        optionally rotated (3x3) or with the gantry tilted about x by shear_deg."""
        A = np.diag([flips[0] * vox[0], flips[1] * vox[1], flips[2] * vox[2]]).astype(float)
        if shear_deg:
            t = math.radians(shear_deg)
            A[:, 1] = vox[1] * np.array([0.0, math.cos(t), math.sin(t)])     # rows tilt, table moves along z
        if rot is not None:
            A = rot @ A
        aff = np.eye(4)
        aff[:3, :3], aff[:3, 3] = A, origin
        return nib.Nifti1Image(np.zeros(shape, dtype=np.int16), aff)

    def rot_x(deg):
        t = math.radians(deg)
        return np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])

    d = describe_image(image((0.45, 0.45, 5.0), shape=(512, 512, 30)))
    assert d["slice_axis"] == 2 and d["slice_axis_rule"] == "largest voxel" and d["slice_count"] == 30
    assert float(d["slice_spacing_mm"]) == 5.0 and float(d["tilt_deg"]) == 0.0 and float(d["oblique_deg"]) == 0.0
    assert d["orientation"] == "LAS" and float(d["extent_slice_mm"]) == 150.0 and d["shape"] == "512x512x30"
    assert float(d["inplane_max_mm"]) == 0.45 and d["affine_from"] == "sform"
    print("[self-test] axial 0.45 x 0.45 x 5 mm, 30 slices: spacing 5 mm, extent 150 mm, LAS, no tilt: OK")

    d = describe_image(image((0.6, 0.6, 0.625)))
    assert d["slice_axis"] == 2 and d["slice_axis_rule"] == "third array axis" and float(d["slice_spacing_mm"]) == 0.625
    d = describe_image(image((5.0, 0.45, 0.45), shape=(6, 8, 8)))
    assert d["slice_axis"] == 0 and d["slice_count"] == 6 and float(d["slice_spacing_mm"]) == 5.0
    print("[self-test] near-isotropic voxels -> third array axis; a 5 mm first axis -> slice axis 0: OK")

    d = describe_image(image((0.45, 0.45, 5.0), shear_deg=12.0))
    assert abs(float(d["tilt_deg"]) - 12.0) < 1e-3 and abs(float(d["oblique_deg"]) - 12.0) < 1e-3, d
    assert float(d["slice_spacing_mm"]) == 5.0                       # centre to centre, along the table
    assert abs(float(d["slice_spacing_perp_mm"]) - 5.0 * math.cos(math.radians(12.0))) < 1e-5
    d = describe_image(image((0.45, 0.45, 5.0), rot=rot_x(8.0)))
    assert abs(float(d["tilt_deg"])) < 1e-3 and abs(float(d["oblique_deg"]) - 8.0) < 1e-3, d
    print("[self-test] gantry tilt 12 deg (sheared affine): tilt 12, spacing 5 between centres, "
          "4.89 between planes; a grid rotated by 8 deg: tilt 0, oblique 8: OK")

    img = image((0.45, 0.45, 5.0), shear_deg=12.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        img.header.set_qform(img.affine, code=1, strip_shears=True)   # a qform cannot hold the shear
    d = describe_image(img)
    assert float(d["qform_sform_max_abs_diff"]) > QS_REPORT and d["affine_from"] == "sform", d
    print(f"[self-test] a sheared sform beside a qform without the shear is reported "
          f"(max abs difference {d['qform_sform_max_abs_diff']}): OK")

    stored = np.arange(4 * 4 * 3, dtype=np.int16).reshape(4, 4, 3)
    d = describe_image(rp.as_loaded_nifti(stored, np.diag([0.5, 0.5, 5.0, 1.0]), 1.0, -1024.0))
    assert (d["scl_slope"], d["scl_inter"], d["dtype"], d["shape"]) == ("1", "-1024", "int16", "4x4x3"), d
    d = describe_image(rp.as_loaded_nifti(stored, np.eye(4), float("nan"), float("nan")))
    assert (d["scl_slope"], d["scl_inter"]) == ("1", "0"), d
    print("[self-test] a file as nibabel loads it (the header's scl fields are NaN by then): scl_slope 1 and "
          "scl_inter -1024 are read from the array proxy; no scaling reads as 1 and 0: OK")

    for bad, word in ((nib.Nifti1Image(np.zeros((4, 4, 3, 2), np.int16), np.eye(4)), "not one 3-D volume"),
                      (nib.Nifti1Image(np.zeros((4, 4), np.int16), np.eye(4)), "not one 3-D volume")):
        try:
            describe_image(bad)
        except ValueError as e:
            assert word in str(e), e
        else:
            raise AssertionError("no error")
    describe_image(nib.Nifti1Image(np.zeros((4, 4, 3, 1), np.int16), np.eye(4)))
    try:
        rp.geometry(np.zeros((4, 4)), (4, 4, 3))
    except ValueError:
        pass
    else:
        raise AssertionError("no error for a zero affine")
    print("[self-test] a 4-D file, a 2-D file and a zero affine are errors; a trailing axis of length 1 is not: OK")

    s = sidecar_columns({"SeriesDescription": "AX 5MM", "ImageType": ["DERIVED", "SECONDARY", "MIP"],
                         "SliceThickness": 5, "AcquisitionNumber": 2})
    assert s["sidecar"] == rp.YES and s["ImageType"] == "DERIVED\\SECONDARY\\MIP" and s["ContrastBolusAgent"] == ""
    assert rp.imagetype_terms(s["ImageType"], rp.B1_IMAGETYPE_TERMS) == ["MIP"]
    assert rp.imagetype_terms(["ORIGINAL", "PRIMARY", "VOLUME_RENDERING"], rp.B1_IMAGETYPE_TERMS) == ["VOLUME RENDERING"]
    assert rp.imagetype_terms(["ORIGINAL", "PRIMARY", "AXIAL"], rp.B1_IMAGETYPE_TERMS) == []
    assert sidecar_columns(None)["sidecar"] == rp.NO
    assert sidecar_path("/a/b/x_CT_1.nii.gz") == "/a/b/x_CT_1.json"
    print("[self-test] sidecar fields (a list is joined with '\\'), ImageType terms, sidecar name: OK")

    for spacing, csv_mm, want in ((5.04, 5.0, rp.NO), (5.06, 5.0, rp.YES), (0.63, 0.625, rp.NO), (2.5, 5.0, rp.YES)):
        row = {"slice_spacing_mm": str(spacing), "inplane_max_mm": "0.49", "SliceThickness": "5"}
        compare_with_csv(row, csv_mm, 0.43)
        assert row["slice_disagrees"] == want, (spacing, csv_mm, row)
    assert row["inplane_disagrees"] == rp.YES and float(row["thickness_minus_spacing_mm"]) == 2.5
    row = {"slice_spacing_mm": "5", "inplane_max_mm": "0.45"}
    compare_with_csv(row, 5.0, None)
    assert row["slice_disagrees"] == rp.NO and row["inplane_disagrees"] == ""
    print("[self-test] A3: 5.04 vs 5.00 mm agrees, 5.06 vs 5.00 and 2.5 vs 5.0 disagree: OK")

    ser = {"role": "thick", "path": "/nonexistent/e1a/x.nii.gz", "pair_ids": ["p1", "p2"], "patients": ["100"],
           "sessions": ["100_2030"], "csv_label": "AX", "csv_slice_mm": "5", "csv_inplane_mm": "0.45",
           "csv_coverage": "", "csv_thin_plane": "", "csv_thin_qa_table": "", "csv_inconsistent": [],
           "_slice": 5.0, "_inplane": 0.45}
    row = read_series(ser)
    assert row["exists"] == rp.NO and row["readable"] == rp.NO and row["error"] == "path does not exist"
    good = dict(row)
    good.update(describe_image(image((0.45, 0.45, 5.0), shape=(512, 512, 30))))
    good.update(readable=rp.YES, exists=rp.YES, role="thin", path="/x/y.nii.gz")
    back = load_inventory(text=to_csv_text([row, good]))
    assert set(back) == {("thick", "/nonexistent/e1a/x.nii.gz"), ("thin", "/x/y.nii.gz")}
    g = back[("thin", "/x/y.nii.gz")]
    assert g["slice_count"] == 30 and g["slice_spacing_mm"] == 5.0 and g["tilt_deg"] == 0.0 and g["n_pairs"] == 2
    assert back[("thick", "/nonexistent/e1a/x.nii.gz")]["slice_spacing_mm"] is None
    print("[self-test] a path that does not exist is a row with its error; the CSV text reads back "
          "with numbers as numbers: OK")
    print("SELF-TEST PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(rp.PAIR_CSV), help="the pair list (default: %(default)s)")
    ap.add_argument("--out", default=str(rp.SERIES_CSV), help="default: %(default)s")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return run(Path(args.csv), Path(args.out))


if __name__ == "__main__":
    sys.exit(main())
