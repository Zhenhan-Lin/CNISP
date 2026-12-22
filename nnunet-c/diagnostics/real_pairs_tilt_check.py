#!/usr/bin/env python3
"""E1a: how the tilted thick series are stacked (read only; PNG figures and one CSV are all it writes).

The check of rule B6 (real_pairs_b6_check.py) found that every tilted series of
the pair list is stored as a rotated orthogonal grid (no shear in the affine),
and that a tilted thick series does not coincide with its axial thin series in
world coordinates. A CT acquired with a tilted gantry has tilted slices that
advance along the table axis: its grid is sheared. This check asks the DICOM
files which of the two the series are. Rule B6 stays suspended and its
thresholds are not touched.

``--part dicom`` (headers only, no voxel is read). For every distinct thick
series that is tilted or oblique by its NIfTI header (above 0.5 degree), the
files beside its NIFTI folder (every other folder of the series folder) are
read with pydicom (``stop_before_pixels``, the geometry tags only):
ImageOrientationPatient, and ImagePositionPatient of the first and the last
slice along the slice normal. The rule, printed with the result:

  * ``table axis``: the x and the y of the two positions differ by at most
    0.1 mm while the slice normal is tilted - the slices advance along z;
  * ``slice normal``: the line between the two positions leaves the slice
    normal by at most 0.1 mm - the stack is orthogonal;
  * ``not tilted in the DICOM``: the slice normal is within 0.5 degree of z;
  * ``neither``; ``not determined`` (fewer than two slices with a position, a
    multi-frame file); ``no DICOM``.

  Beside it: where the stored NIfTI affine puts the centre of its last slice
  against where the DICOM puts it (first slices laid on each other), whether
  the NIfTI has the voxel array of the DICOM (slices, rows, columns), and, per
  bin, how many pairs have a tilted thick series.

``--part overlays`` (reads voxels). Only for the pairs whose thick series is
tilted and has no DICOM that settles it (or the pairs named with ``--pairs``).
One PNG per pair: the thin series in the grid of the thick series on an axial,
a sagittal and a coronal plane - with the affines as stored, and with the
geometry of the thick series corrected IN MEMORY: its slice axis along the
table axis, slice 0 where it is stored. Without DICOM the step is not known,
so both are shown: the stored slice spacing along the table, and the stored
spacing kept between the slice planes (spacing / cos tilt along the table).
With DICOM (only when the pair is named) the step is the DICOM's. Printed per
plane: the thin series' coverage and the correlation under each geometry.

No NIfTI is changed or written, nothing is written under the read-only data
roots, and no result is overwritten. Output: ``nnunet-c/real_pairs/tilt_check/``
(git ignores the folder).

    python3 nnunet-c/diagnostics/real_pairs_tilt_check.py --part dicom
    python3 nnunet-c/diagnostics/real_pairs_tilt_check.py --part overlays
    python3 nnunet-c/diagnostics/real_pairs_tilt_check.py --part overlays --pairs TT0015 TT0088
    python3 nnunet-c/diagnostics/real_pairs_tilt_check.py --self-test
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import os
import sys
import tempfile
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import real_pairs as rp  # noqa: E402

import real_pairs_alignment as alignment  # noqa: E402
import real_pairs_b6_check as b6  # noqa: E402

OUT_DIR = rp.OUT_DIR / "tilt_check"
DICOM_CSV = "dicom.csv"
ALONG_MM = 0.1                   # "the two positions differ only along z": x and y differ by at most this
TILT_DEG = rp.ANGLE_REPORT_DEG   # a slice normal further than this from z is tilted
NIFTI_FOLDER = "NIFTI"           # the folder of a series that holds its NIfTI file
MAX_FILES = 5000                 # more files than this beside one NIFTI folder are not read (said in the output)
ARCHIVES = (".zip", ".tar", ".tgz", ".tar.gz", ".7z")
TAGS = ("SeriesInstanceUID", "ImageOrientationPatient", "ImagePositionPatient", "InstanceNumber", "Rows",
        "Columns", "PixelSpacing", "GantryDetectorTilt", "NumberOfFrames")      # no other tag is read
V_TABLE, V_NORMAL, V_FLAT = "table axis", "slice normal", "not tilted in the DICOM"
V_NEITHER, V_UNDET, V_NONE = "neither", "not determined", "no DICOM"
VERDICTS = (V_TABLE, V_NORMAL, V_FLAT, V_NEITHER, V_UNDET, V_NONE)
RULE = (f"'{V_TABLE}': ImagePositionPatient of the first and the last slice differ by at most {ALONG_MM:g} mm in x "
        f"and in y, and the slice normal of ImageOrientationPatient is more than {TILT_DEG:g} degree from z; "
        f"'{V_NORMAL}': the line between the two positions leaves the slice normal by at most {ALONG_MM:g} mm; "
        f"'{V_FLAT}': the slice normal is within {TILT_DEG:g} degree of z")
CSV_COLUMNS = ("pair_ids", "bin", "thick_path", "nifti_slices", "nifti_oblique_deg", "nifti_shear_deg", "folders",
               "dicom_files", "dicom_slices", "gantry_detector_tilt", "dicom_normal_tilt_deg", "first_to_last_x_mm",
               "first_to_last_y_mm", "first_to_last_z_mm", "off_the_normal_mm", "verdict", "note",
               "first_slice_centre_diff_mm", "last_slice_error_mm", "normal_angle_deg", "same_voxel_array")


# ── the DICOM files of a series ──────────────────────────────────────
def read_tags(path: str) -> Optional[Dict]:
    """The geometry tags of one DICOM file (no pixel is read); None when the file is not DICOM."""
    try:
        import pydicom
        from pydicom.errors import InvalidDicomError
    except ImportError:
        raise ss.Stop("pydicom is not installed here, and there are files beside the NIFTI folders to read. "
                      "Installing it (pip install pydicom, in the environment you run this in) is your decision; "
                      "tell me if it is not to be installed.")
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=list(TAGS))
    except InvalidDicomError:
        return None

    def floats(name, n):
        v = getattr(ds, name, None)
        try:
            out = [float(x) for x in v]
        except (TypeError, ValueError):
            return None
        return out if len(out) == n else None

    def number(name, kind=float):
        v = getattr(ds, name, None)
        try:
            return kind(v)
        except (TypeError, ValueError):
            return None

    return {"uid": str(getattr(ds, "SeriesInstanceUID", "")), "iop": floats("ImageOrientationPatient", 6),
            "ipp": floats("ImagePositionPatient", 3), "instance": number("InstanceNumber", int),
            "rows": number("Rows", int), "cols": number("Columns", int), "spacing": floats("PixelSpacing", 2),
            "gantry": number("GantryDetectorTilt"), "frames": number("NumberOfFrames", int)}


def series_files(nifti_path: str) -> Dict:
    """The files beside the NIFTI folder of a series: every file of the series
    folder that is not inside the NIFTI folder. No file is opened."""
    nifti_dir = Path(nifti_path).parent
    out = {"series_dir": str(nifti_dir.parent), "folders": OrderedDict(), "files": [], "archives": 0, "note": ""}
    if nifti_dir.name != NIFTI_FOLDER:
        out["note"] = f"the NIfTI file is not in a folder named {NIFTI_FOLDER}: nothing beside it was searched"
        return out
    for root, dirs, files in os.walk(str(nifti_dir.parent)):
        dirs.sort()
        if Path(root) == nifti_dir:
            dirs[:] = []
            continue
        rel = Path(root).relative_to(nifti_dir.parent)
        top = rel.parts[0] if rel.parts else "(the series folder itself)"
        for f in sorted(files):
            out["folders"][top] = out["folders"].get(top, 0) + 1
            if f.lower().endswith(ARCHIVES):
                out["archives"] += 1
            else:
                out["files"].append(str(Path(root) / f))
    for d in sorted(p.name for p in nifti_dir.parent.iterdir() if p.is_dir() and p != nifti_dir):
        out["folders"].setdefault(d, 0)
    return out


def read_series(found: Dict, read: Callable[[str], Optional[Dict]] = read_tags) -> Dict:
    """The tags of the DICOM files among ``found['files']``."""
    files = found["files"]
    notes = [found["note"]] if found["note"] else []
    if len(files) > MAX_FILES:
        notes.append(f"{len(files)} files: only the first {MAX_FILES} (by name) were read")
        files = files[:MAX_FILES]
    slices, not_dicom, unread = [], 0, []
    for f in files:
        try:
            t = read(f)
        except ss.Stop:
            raise
        except Exception as e:  # noqa: BLE001
            unread.append(f"{f}: {type(e).__name__}: {e}")
            continue
        if t is None:
            not_dicom += 1
        else:
            slices.append(t)
    if found["archives"]:
        notes.append(f"{found['archives']} archive file(s) not opened")
    if not_dicom:
        notes.append(f"{not_dicom} file(s) are not DICOM")
    return {"slices": slices, "unread": unread, "notes": notes}


# ── pure logic ───────────────────────────────────────────────────────
def _unit(v):
    import numpy as np

    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _angle_deg(a, b) -> float:
    """The acute angle between two lines."""
    import numpy as np

    c = abs(float(np.dot(_unit(a), _unit(b))))
    return math.degrees(math.acos(min(1.0, c)))


def dicom_geometry(slices: Sequence[Dict]) -> Dict:
    """How the slices of a DICOM series are stacked, from ImageOrientationPatient
    and the ImagePositionPatient of the first and the last slice (LPS mm)."""
    import numpy as np

    out = {"verdict": V_NONE if not slices else V_UNDET, "note": "", "n_files": len(slices), "n_slices": 0}
    if not slices:
        return out
    if any((s.get("frames") or 1) > 1 for s in slices):
        out["note"] = "multi-frame DICOM: the positions of its frames are not read"
        return out
    groups: Dict[str, List[Dict]] = OrderedDict()
    for s in slices:
        if s.get("iop") and s.get("ipp"):
            groups.setdefault(s.get("uid") or "", []).append(s)
    if not groups:
        out["note"] = "no file with ImageOrientationPatient and ImagePositionPatient"
        return out
    group = max(groups.values(), key=len)
    notes = [f"{len(groups)} series in the folder: the largest is used"] if len(groups) > 1 else []
    iop = np.asarray(group[0]["iop"], dtype=float)
    if any(np.abs(np.asarray(s["iop"], dtype=float) - iop).max() > 1e-4 for s in group):
        notes.append("ImageOrientationPatient is not the same in every slice")
    row, col = _unit(iop[:3]), _unit(iop[3:])
    normal = _unit(np.cross(row, col))
    order = sorted(group, key=lambda s: float(np.dot(np.asarray(s["ipp"], dtype=float), normal)))
    first, last = order[0], order[-1]
    out.update(n_slices=len(group), row=row.tolist(), col=col.tolist(), normal=normal.tolist(),
               first_ipp=list(first["ipp"]), last_ipp=list(last["ipp"]), rows=first.get("rows"),
               cols=first.get("cols"), spacing=first.get("spacing"), gantry=first.get("gantry"),
               normal_tilt_deg=_angle_deg(normal, (0.0, 0.0, 1.0)))
    if len(group) < 2:
        out["note"] = "; ".join(notes + ["one slice with a position"])
        return out
    d = np.asarray(last["ipp"], dtype=float) - np.asarray(first["ipp"], dtype=float)
    off = float(np.linalg.norm(d - float(np.dot(d, normal)) * normal))
    out.update(travel=d.tolist(), off_normal_mm=off, lateral_mm=float(max(abs(d[0]), abs(d[1]))))
    if float(np.linalg.norm(d)) <= ALONG_MM:
        notes.append("the first and the last slice are at the same position")
    elif not rp.gt(out["normal_tilt_deg"], TILT_DEG):
        out["verdict"] = V_FLAT
    elif out["lateral_mm"] <= ALONG_MM:
        out["verdict"] = V_TABLE
    elif off <= ALONG_MM:
        out["verdict"] = V_NORMAL
    else:
        out["verdict"] = V_NEITHER
    out["note"] = "; ".join(notes)
    return out


LPS = (-1.0, -1.0, 1.0)          # RAS+ (NIfTI) <-> LPS+ (DICOM): x and y change sign


def nifti_against_dicom(h: Dict, dg: Dict) -> Dict:
    """Where the stored NIfTI affine puts its slices against the DICOM, and the
    affine with the slice axis of the DICOM (in memory; slice 0 stays where it
    is stored). The first slices are laid on each other by their centres."""
    import numpy as np

    if "travel" not in dg:
        return {}
    A = np.asarray(h["affine"], dtype=float)
    g = h["geometry"]
    k = g["slice_axis"]
    a, b = [i for i in range(3) if i != k]
    n = h["shape"]
    flip = np.asarray(LPS)
    idx = np.zeros(4)
    idx[a], idx[b], idx[3] = (n[a] - 1) / 2.0, (n[b] - 1) / 2.0, 1.0
    c0 = flip * (A @ idx)[:3]                                           # centre of NIfTI slice 0, LPS
    sp = dg.get("spacing") or [0.0, 0.0]
    half = (np.asarray(dg["row"]) * sp[1] * ((dg.get("cols") or 1) - 1) / 2.0
            + np.asarray(dg["col"]) * sp[0] * ((dg.get("rows") or 1) - 1) / 2.0)
    d_first, d_last = np.asarray(dg["first_ipp"]) + half, np.asarray(dg["last_ipp"]) + half
    forward = float(np.linalg.norm(c0 - d_first)) <= float(np.linalg.norm(c0 - d_last))
    start, travel = (d_first, np.asarray(dg["travel"])) if forward else (d_last, -np.asarray(dg["travel"]))
    step = travel / (dg["n_slices"] - 1)                                # DICOM, per slice, in the NIfTI's order
    stored = flip * A[:3, k]
    fixed = A.copy()
    fixed[:3, k] = flip * step
    return {"first_slice_centre_diff_mm": float(np.linalg.norm(c0 - start)),
            "last_slice_error_mm": float(np.linalg.norm((stored - step) * (n[k] - 1))),
            "normal_angle_deg": _angle_deg(flip * np.asarray(g["normal"]), dg["normal"]),
            "same_voxel_array": bool(n[k] == dg["n_slices"]
                                     and sorted((n[a], n[b])) == sorted((dg.get("rows") or 0, dg.get("cols") or 0))),
            "dicom_step_mm": float(np.linalg.norm(step)), "affine": fixed}


def assumed_geometries(h: Dict) -> List[Tuple[str, object]]:
    """Without DICOM: the stored affine with its slice axis turned onto the table
    axis (world z), slice 0 where it is stored. The step along the table is not
    known: the stored slice spacing, or the stored spacing kept between the planes."""
    import numpy as np

    A = np.asarray(h["affine"], dtype=float)
    k = h["geometry"]["slice_axis"]
    col = A[:3, k]
    s = float(np.linalg.norm(col))
    if abs(col[2]) < 1e-6 * s:
        return []
    z = np.array([0.0, 0.0, math.copysign(1.0, col[2])])
    cos = abs(float(col[2])) / s
    out = []
    for label, step in ((f"table axis, slices {s:.2f} mm apart along it", s),
                        (f"table axis, slice planes kept {s:.2f} mm apart ({s / cos:.2f} mm along it)", s / cos)):
        G = A.copy()
        G[:3, k] = z * step
        out.append((label, G))
    return out


def tilted(h: Dict) -> bool:
    return b6.is_b5e(h)


# ── part dicom ───────────────────────────────────────────────────────
def series_rows(pairs: Sequence[Dict], header: Callable[[str], Dict] = b6.header_of,
                files: Callable[[str], Dict] = series_files,
                read: Callable[[str], Optional[Dict]] = read_tags) -> Tuple[List[Dict], Dict[str, Dict], List[str]]:
    """One row per distinct tilted thick series; the header of every thick
    series that could be read; the pairs whose thick header could not."""
    heads: Dict[str, Dict] = {}
    unread: List[str] = []
    rows: "OrderedDict[str, Dict]" = OrderedDict()
    for p in pairs:
        path = p["thick_path"]
        if path not in heads:
            try:
                heads[path] = header(path)
            except Exception as e:  # noqa: BLE001
                heads[path] = f"{type(e).__name__}: {e}"
        h = heads[path]
        if isinstance(h, str):
            unread.append(f"{p['pair_id']}: thick {h}")
            continue
        if not tilted(h):
            continue
        if path in rows:
            rows[path]["pair_ids"] += f", {p['pair_id']}"
            continue
        g = h["geometry"]
        rows[path] = OrderedDict(pair_ids=p["pair_id"], bin=rp.bin_of(p.get("_thick_slice")), thick_path=path,
                                 nifti_slices=h["shape"][g["slice_axis"]], nifti_oblique_deg=g["oblique_deg"],
                                 nifti_shear_deg=g["tilt_deg"], _header=h, _found=files(path))
    for row in rows.values():                                         # the folders are listed before any file is read
        row["folders"] = "; ".join(f"{k} ({v})" for k, v in row["_found"]["folders"].items()) or "none"
    for row in rows.values():
        got = read_series(row["_found"], read)
        dg = dicom_geometry(got["slices"])
        cmp_ = nifti_against_dicom(row["_header"], dg)
        t = dg.get("travel") or [None, None, None]
        row.update(dicom_files=dg["n_files"], dicom_slices=dg["n_slices"], gantry_detector_tilt=dg.get("gantry"),
                   dicom_normal_tilt_deg=dg.get("normal_tilt_deg"), first_to_last_x_mm=t[0], first_to_last_y_mm=t[1],
                   first_to_last_z_mm=t[2], off_the_normal_mm=dg.get("off_normal_mm"), verdict=dg["verdict"],
                   note="; ".join(x for x in got["notes"] + [dg["note"]] if x),
                   first_slice_centre_diff_mm=cmp_.get("first_slice_centre_diff_mm"),
                   last_slice_error_mm=cmp_.get("last_slice_error_mm"), normal_angle_deg=cmp_.get("normal_angle_deg"),
                   same_voxel_array=("" if not cmp_ else rp.YES if cmp_["same_voxel_array"] else rp.NO),
                   _dicom=dg, _fixed=cmp_.get("affine"), _unread=got["unread"])
    return list(rows.values()), {k: v for k, v in heads.items() if not isinstance(v, str)}, unread


def _f(v, fmt="{:.2f}") -> str:
    return "-" if v is None or v == "" else fmt.format(v)


def bin_table(pairs: Sequence[Dict], heads: Dict[str, Dict], rows: Sequence[Dict]) -> str:
    verdict = {r["thick_path"]: r["verdict"] for r in rows}
    bins = list(rp.BINS) + sorted({rp.bin_of(p.get("_thick_slice")) for p in pairs} - set(rp.BINS))
    body = []
    for name in bins + ["all"]:
        inb = [p for p in pairs if name == "all" or rp.bin_of(p.get("_thick_slice")) == name]
        til = [p for p in inb if p["thick_path"] in verdict]
        n, m = rp.n_pairs_patients(inb)
        tn, tm = rp.n_pairs_patients(til)
        c = Counter(verdict[p["thick_path"]] for p in til)
        body.append([name or "(no thick_slice_mm)", n, m, tn, tm] + [c.get(v, 0) for v in VERDICTS]
                    + [sum(p["thick_path"] not in heads for p in inb)])
    return rp.table(["bin", "pairs", "patients", "pairs with a tilted thick series", "their patients"]
                    + [f"of them: {v}" for v in VERDICTS] + ["thick header not read"], body)


def folders_line(rows: Sequence[Dict]) -> str:
    folders = Counter(name for r in rows for name in r["_found"]["folders"])
    return ("Folders beside their NIFTI folder (series that have one): "
            + ("; ".join(f"{k}: {v}" for k, v in sorted(folders.items())) or "none"))


def dicom_report(pairs: Sequence[Dict], rows: Sequence[Dict], heads: Dict[str, Dict], unread: Sequence[str]) -> int:
    print(f"Thick series that are tilted or oblique by their NIfTI header (above {TILT_DEG:g} degree): {len(rows)} "
          f"distinct, of {len({p['pair_id'] for p in pairs if p['thick_path'] in {r['thick_path'] for r in rows}})} "
          f"pair(s)")
    print(folders_line(rows))
    print(f"\nRule: {RULE}\n")
    print(rp.table(
        ["pair(s)", "bin", "NIfTI slices", "NIfTI oblique deg", "folders beside NIFTI (files)", "DICOM slices",
         "GantryDetectorTilt", "DICOM normal off z, deg", "first to last slice: x mm", "y mm", "z mm",
         "off the slice normal mm", "verdict", "stored affine: last slice off by mm", "first slice centres apart mm",
         "normals apart deg", "same voxel array"],
        [[r["pair_ids"], r["bin"], r["nifti_slices"], f"{r['nifti_oblique_deg']:.2f}", r["folders"],
          r["dicom_slices"], _f(r["gantry_detector_tilt"]), _f(r["dicom_normal_tilt_deg"]),
          _f(r["first_to_last_x_mm"], "{:+.2f}"), _f(r["first_to_last_y_mm"], "{:+.2f}"),
          _f(r["first_to_last_z_mm"], "{:+.2f}"), _f(r["off_the_normal_mm"]), r["verdict"],
          _f(r["last_slice_error_mm"]), _f(r["first_slice_centre_diff_mm"]), _f(r["normal_angle_deg"]),
          r["same_voxel_array"] or "-"] for r in rows]) if rows else "  none")
    noted = [r for r in rows if r["note"]]
    if noted:
        print("\nNotes:")
        for r in noted:
            print(f"  {r['pair_ids']}: {r['note']}")

    print("\nPer bin (all pairs of the pair list; a pair is counted by its thick series):")
    print(bin_table(pairs, heads, rows))

    c = Counter(r["verdict"] for r in rows)
    print("\nSummary:")
    print("  " + "; ".join(f"{v}: {c.get(v, 0)}" for v in VERDICTS) + f" (of {len(rows)} series)")
    table = [r for r in rows if r["verdict"] == V_TABLE]
    if table:
        err = [r["last_slice_error_mm"] for r in table if r["last_slice_error_mm"] is not None]
        same = sum(r["same_voxel_array"] == rp.YES for r in table)
        sheared = sum(rp.gt(r["nifti_shear_deg"], b6.SHEAR_DEG) for r in table)
        print(f"  '{V_TABLE}': the slices advance along z, the grid is sheared. Of these {len(table)} series, "
              f"{sheared} have a shear in the stored NIfTI affine, and {same} have the voxel array of the DICOM "
              f"(slices, rows, columns).")
        if err:
            print(f"  ... the stored affine puts the centre of the last slice {min(err):.1f} to {max(err):.1f} mm "
                  f"from where the DICOM puts it (first slices laid on each other).")
    bad = [f"{r['pair_ids']}: {u}" for r in rows for u in r["_unread"]]
    for line in list(unread) + bad:
        print(f"  NOT READ: {line}")
    if unread or bad:
        print("TILT: STOP: a file could not be read")
        return 2
    print(f"TILT: {c.get(V_TABLE, 0)} of {len(rows)} tilted thick series advance along the table axis by their DICOM; "
          f"{c.get(V_NONE, 0) + c.get(V_UNDET, 0)} have no DICOM that says")
    return 0


def dicom_csv(rows: Sequence[Dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(CSV_COLUMNS), extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in CSV_COLUMNS})
    return buf.getvalue()


def run_dicom(csv_path: Path, out_dir: Path) -> int:
    pairs = b6.read_checked_pairs(csv_path)
    out = rp.refuse_overwrite(out_dir / DICOM_CSV)
    print(f"[tilt-check] part dicom; pair list {csv_path} (sha256 {ss.sha256_file(csv_path)[:16]}), "
          f"code {ss.git_head()}")
    print("[tilt-check] headers only: NIfTI headers, and of the DICOM files the tags "
          f"{', '.join(TAGS)}; DICOM positions are LPS+ mm\n")
    try:
        rows, heads, unread = series_rows(pairs)
    except ss.Stop:                                    # pydicom is missing: say what is there before stopping
        listed = series_rows(pairs, read=lambda f: None)[0]
        print(f"Tilted thick series: {len(listed)}; with files beside the NIFTI folder: "
              f"{sum(bool(r['_found']['files']) for r in listed)}")
        print(folders_line(listed))
        raise
    code = dicom_report(pairs, rows, heads, unread)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(dicom_csv(rows))
    print(f"[tilt-check] wrote {out} ({len(rows)} rows)")
    return code


# ── part overlays ────────────────────────────────────────────────────
def geometry_planes(thick: Dict, thin: Dict, geometries: Sequence[Tuple[str, object]]) -> Tuple[List[Dict], str]:
    """The three planes of the thick array, with the thin series sampled onto
    them under the stored affine and under each corrected geometry."""
    import nibabel as nib

    fixed = [dict(thick, affine=G) for _, G in geometries]
    indices, how = b6.shared_indices(fixed[0], thin) if fixed else b6.shared_indices(thick, thin)
    using = "the first corrected geometry"
    if how.startswith("NO") or not fixed:
        indices, how = b6.shared_indices(thick, thin)
        using = "the stored affine"
    codes = nib.aff2axcodes(thick["affine"])
    vox = thick["geometry"]["voxel_sizes"]
    k = thick["geometry"]["slice_axis"]
    planes = []
    for axis in [k] + [d for d in range(3) if d != k]:
        r0, r1 = [d for d in range(3) if d != axis]
        a = b6.thick_plane(thick, axis, indices[axis])
        P = {"name": b6.plane_name(thick["affine"], axis), "axis": axis, "index": indices[axis], "thick": a,
             "extent": (0.0, a.shape[0] * vox[r0], 0.0, a.shape[1] * vox[r1]),
             "xlabel": f"array axis {r0} (towards {codes[r0]}), mm",
             "ylabel": f"array axis {r1} (towards {codes[r1]}), mm", "views": []}
        for label, v in [("as stored", thick)] + [(lab, f) for (lab, _), f in zip(geometries, fixed)]:
            b, inside = b6.thin_on_plane(v, thin, axis, indices[axis])
            cor, n = b6.correlation(a, b, inside)
            P["views"].append({"label": label, "thin": b, "inside": inside, "covered": float(inside.mean()),
                               "corr": cor, "n": n})
        planes.append(P)
    return planes, f"{how} (under {using})"


def figure(path: Path, title: str, planes: Sequence[Dict]) -> None:
    """One PNG: a row per plane; the thick series, then both series under each geometry."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lo, hi = b6.WINDOW_HU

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
        ax.set_title(head, fontsize=8)
        ax.set_xlabel(P["xlabel"], fontsize=7)
        ax.set_ylabel(P["ylabel"], fontsize=7)
        ax.tick_params(labelsize=6)

    ncol = 1 + max(len(P["views"]) for P in planes)
    fig, axes = plt.subplots(len(planes), ncol, figsize=(4.8 * ncol, 5.2 * len(planes)), squeeze=False)
    for row, P in zip(axes, planes):
        show(row[0], grey(P["thick"]), P, f"thick, {P['name']}: array axis {P['axis']} = {P['index']}")
        for ax, V in zip(row[1:], P["views"]):
            c = "n/a" if V["corr"] is None else f"{V['corr']:.3f}"
            show(ax, both(P["thick"], V["thin"], V["inside"]), P,
                 f"{V['label']}\nmagenta thick, green thin; covers {100 * V['covered']:.0f} %; correlation {c}")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(str(path), dpi=110)
    plt.close(fig)


def planes_table(planes: Sequence[Dict]) -> str:
    labels = [V["label"] for V in planes[0]["views"]]
    head = ["plane", "thick array axis = index"]
    for lab in labels:
        head += [f"{lab}: thin covers", "correlation"]
    body = []
    for P in planes:
        row = [P["name"], f"{P['axis']} = {P['index']}"]
        for V in P["views"]:
            row += [f"{100 * V['covered']:.0f} %", "n/a" if V["corr"] is None else f"{V['corr']:.3f}"]
        body.append(row)
    return rp.table(head, body, indent="  ")


def mean_corr(planes: Sequence[Dict], view: int) -> Optional[float]:
    vals = [P["views"][view]["corr"] for P in planes if len(P["views"]) > view]
    return None if not vals or any(v is None for v in vals) else float(sum(vals) / len(vals))


def run_overlays(csv_path: Path, out_dir: Path, only: Sequence[str]) -> int:
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        raise ss.Stop("matplotlib is not installed here. Run this where nnunetv2 is installed "
                      "(nnunetv2 itself needs matplotlib).")
    pairs = b6.read_checked_pairs(csv_path)
    by_id = {p["pair_id"]: p for p in pairs}
    missing = [x for x in only if x not in by_id]
    if missing:
        raise ss.Stop(f"not in the pair list: {missing}")
    print(f"[tilt-check] part overlays; pair list {csv_path} (sha256 {ss.sha256_file(csv_path)[:16]}), "
          f"code {ss.git_head()}")
    rows, heads, unread = series_rows(pairs)
    by_path = {r["thick_path"]: r for r in rows}
    settled = (V_TABLE, V_NORMAL, V_FLAT, V_NEITHER)
    if only:
        chosen = list(only)
        flat = [x for x in chosen if by_id[x]["thick_path"] not in by_path]
        if flat:
            raise ss.Stop(f"the thick series of {flat} is not tilted by its NIfTI header (or could not be read): "
                          "there is no corrected geometry to show")
    else:
        chosen = [p["pair_id"] for p in pairs
                  if p["thick_path"] in by_path and by_path[p["thick_path"]]["verdict"] not in settled]
    skipped = [p["pair_id"] for p in pairs
               if p["thick_path"] in by_path and p["pair_id"] not in chosen]
    print(f"[tilt-check] pairs with a tilted thick series: {len(chosen) + len(skipped)}; shown here: {len(chosen)}"
          + (" (named)" if only else " (no DICOM settles the geometry of their thick series)")
          + f"; not shown: {len(skipped)}")
    print(f"[tilt-check] world: {alignment.WORLD}; the corrected geometry exists in memory only; the correlation "
          f"is Pearson's, over the samples the thin series covers where either series is above {b6.BODY_HU:g} HU\n")
    outs = {pid: rp.refuse_overwrite(out_dir / f"{rp.safe_name(pid)}.png") for pid in chosen}
    out_dir.mkdir(parents=True, exist_ok=True)
    failed, summary = [], []
    for pid in chosen:
        p, r = by_id[pid], by_path[by_id[pid]["thick_path"]]
        try:
            if r["_fixed"] is not None and r["verdict"] in settled:
                geometries = [(f"slice axis of the DICOM ({r['verdict']})", r["_fixed"])]
            else:
                geometries = assumed_geometries(r["_header"])
            thick, thin = alignment.load_volume(p["thick_path"]), alignment.load_volume(p["thin_path"])
            planes, how = geometry_planes(thick, thin, geometries)
            g = thick["geometry"]
            print(f"{pid}  bin {r['bin'] or '-'}; thick {'x'.join(map(str, thick['raw'].shape))} voxels of "
                  f"{' x '.join(f'{s:.2f}' for s in g['voxel_sizes'])} mm, oblique {g['oblique_deg']:.2f} deg; "
                  f"DICOM: {r['verdict']}")
            print(f"  planes through: {how}")
            print(planes_table(planes))
            figure(outs[pid], f"{pid}: the thin series in the grid of the thick series; thick oblique "
                              f"{g['oblique_deg']:.2f} deg, DICOM: {r['verdict']}; window {b6.WINDOW_HU[0]:g} to "
                              f"{b6.WINDOW_HU[1]:g} HU", planes)
            print(f"  wrote {outs[pid]}\n")
            summary.append([pid, r["bin"], f"{g['oblique_deg']:.2f}"]
                           + [_f(mean_corr(planes, v), "{:.3f}") for v in range(1 + len(geometries))]
                           + ["-"] * (2 - len(geometries)))
            del thick, thin, planes
        except Exception as e:  # noqa: BLE001
            failed.append(pid)
            print(f"{pid}  NOT DONE: {type(e).__name__}: {e}\n")
    if summary:
        print("Mean correlation over the three planes ('-': a plane without enough samples, or no such geometry):")
        print(rp.table(["pair", "bin", "oblique deg", "as stored", "corrected geometry 1", "corrected geometry 2"],
                       summary))
    for line in unread:
        print(f"  NOT READ: {line}")
    if failed or unread:
        print(f"TILT OVERLAYS: STOP: not done for {', '.join(failed) or 'the pairs listed as NOT READ'}")
        return 2
    print(f"TILT OVERLAYS: {len(chosen)} figure(s) written to {out_dir}")
    return 0


# ── self-test ────────────────────────────────────────────────────────
def _dicom_of(affine, shape, uid="1.2.3") -> List[Dict]:
    """The tags a scanner would write for the LAS grid ``affine`` (as dcm2niix reads it back)."""
    import numpy as np

    A = np.asarray(affine, dtype=float)
    flip = np.asarray(LPS)
    vox = np.linalg.norm(A[:3, :3], axis=0)
    row, col = flip * A[:3, 0] / vox[0], -flip * A[:3, 1] / vox[1]
    out = []
    for k in range(shape[2]):
        ipp = flip * (A @ np.array([0.0, shape[1] - 1.0, k, 1.0]))[:3]
        out.append({"uid": uid, "iop": [round(float(v), 6) for v in list(row) + list(col)],
                    "ipp": [round(float(v), 4) for v in ipp], "instance": k + 1, "rows": shape[1], "cols": shape[0],
                    "spacing": [float(vox[1]), float(vox[0])], "gantry": None, "frames": None})
    return out


def self_test() -> int:
    import numpy as np

    def hdr(A, shape):
        return {"affine": np.asarray(A, dtype=float), "shape": tuple(shape), "geometry": rp.geometry(A, shape)}

    def orthogonalised(A):
        """The same in-plane axes and slice 0, the slice axis along the slice normal: what the files hold."""
        g = rp.geometry(A, (4, 4, 4))
        out = np.array(A, dtype=float)
        out[:3, 2] = np.asarray(g["normal"]) * np.linalg.norm(out[:3, 2])
        return out

    shape, vox, centre = (64, 64, 30), (0.5, 0.5, 5.0), (3.0, -20.0, 40.0)
    gantry = alignment._affine(vox, shape, centre, tilt_deg=20.0)             # tilted slices that advance along z
    oblique = alignment._affine(vox, shape, centre, rot=alignment._rot(0, 20.0))    # a rotated orthogonal stack
    flat = alignment._affine(vox, shape, centre)

    # ── the rule ──
    g = dicom_geometry(_dicom_of(gantry, shape))
    assert g["verdict"] == V_TABLE and g["n_slices"] == 30 and abs(g["normal_tilt_deg"] - 20.0) < 1e-3, g
    assert g["lateral_mm"] < 1e-3 and abs(abs(g["travel"][2]) - 145.0) < 1e-3
    assert abs(g["off_normal_mm"] - 145.0 * math.sin(math.radians(20.0))) < 1e-2
    o = dicom_geometry(_dicom_of(oblique, shape))
    assert o["verdict"] == V_NORMAL and o["off_normal_mm"] < 1e-3 and o["lateral_mm"] > 40.0, o
    assert dicom_geometry(_dicom_of(flat, shape))["verdict"] == V_FLAT
    half = np.array(gantry)
    half[:3, 2] = 0.5 * (gantry[:3, 2] + oblique[:3, 2])
    assert dicom_geometry(_dicom_of(half, shape))["verdict"] == V_NEITHER
    assert dicom_geometry([])["verdict"] == V_NONE
    assert dicom_geometry(_dicom_of(gantry, shape)[:1])["verdict"] == V_UNDET
    assert dicom_geometry([dict(_dicom_of(gantry, shape)[0], frames=30)])["verdict"] == V_UNDET
    assert dicom_geometry([dict(s, ipp=None) for s in _dicom_of(gantry, shape)])["verdict"] == V_UNDET
    shuffled = _dicom_of(gantry, shape)[::-1] + _dicom_of(flat, (64, 64, 3), uid="9.9")     # a scout beside it
    s = dicom_geometry(shuffled)
    assert s["verdict"] == V_TABLE and s["n_slices"] == 30 and "2 series" in s["note"]
    edge = _dicom_of(gantry, shape)
    edge[-1] = dict(edge[-1], ipp=[edge[-1]["ipp"][0] + 0.2] + edge[-1]["ipp"][1:])           # 0.2 mm off in x
    assert dicom_geometry(edge)["verdict"] == V_NEITHER
    print(f"[self-test] {RULE}; otherwise 'neither'; one slice, a multi-frame file or no position: "
          "'not determined'; the order of the files does not matter and a second series beside it is left out: OK")

    # ── the stored affine against the DICOM ──
    stored = orthogonalised(gantry)
    assert rp.geometry(stored, shape)["tilt_deg"] < 1e-6 and abs(rp.geometry(stored, shape)["oblique_deg"] - 20.0) < 1e-4
    c = nifti_against_dicom(hdr(stored, shape), g)
    expect = 145.0 * 2.0 * math.sin(math.radians(10.0))                 # |n - z| over 29 steps of 5 mm
    assert c["first_slice_centre_diff_mm"] < 1e-3 and abs(c["last_slice_error_mm"] - expect) < 1e-2, c
    assert c["same_voxel_array"] and c["normal_angle_deg"] < 1e-3 and abs(c["dicom_step_mm"] - 5.0) < 1e-3
    assert np.abs(c["affine"] - gantry).max() < 1e-3                    # the corrected affine is the true one
    c = nifti_against_dicom(hdr(gantry, shape), g)
    assert c["last_slice_error_mm"] < 1e-2 and np.abs(c["affine"] - gantry).max() < 1e-3
    c = nifti_against_dicom(hdr(oblique, shape), o)
    assert c["last_slice_error_mm"] < 1e-2 and c["first_slice_centre_diff_mm"] < 1e-3
    back = nifti_against_dicom(hdr(stored, shape), dict(g, first_ipp=g["last_ipp"], last_ipp=g["first_ipp"],
                                                        travel=[-v for v in g["travel"]]))
    assert np.abs(back["affine"] - gantry).max() < 1e-3                 # the DICOM slices in the other order
    assert not nifti_against_dicom(hdr(stored, (64, 64, 28)), g)["same_voxel_array"]
    assert nifti_against_dicom(hdr(stored, shape), dicom_geometry([])) == {}
    print(f"[self-test] a gantry tilt of 20 degree stored without its shear: the last of 30 slices of 5 mm is put "
          f"{expect:.1f} mm from where the DICOM puts it, and the affine corrected in memory is the true one; a "
          "true affine and a rotated orthogonal stack are 0 mm off: OK")

    two = assumed_geometries(hdr(stored, shape))
    assert len(two) == 2 and np.abs(two[0][1] - gantry).max() < 1e-6
    assert abs(np.linalg.norm(two[1][1][:3, 2]) - 5.0 / math.cos(math.radians(20.0))) < 1e-6
    assert all(np.abs(G[:3, [0, 1, 3]] - stored[:3, [0, 1, 3]]).max() == 0 for _, G in two)
    print("[self-test] without DICOM: the slice axis is turned onto the table axis, with the stored spacing along "
          "it or between the slice planes; the in-plane axes and slice 0 stay where they are stored: OK")

    # ── the series folder, the table and the report ──
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def make(name, tags, extra=()):
            d = root / name
            (d / NIFTI_FOLDER).mkdir(parents=True)
            (d / NIFTI_FOLDER / "x.nii.gz").write_text("")
            (d / NIFTI_FOLDER / "x.json").write_text("{}")
            if tags is not None:
                (d / "DICOM").mkdir()
                for i, t in enumerate(tags):
                    (d / "DICOM" / f"{i:03d}.dcm").write_text(json.dumps(t))
            for rel in extra:
                (d / rel).parent.mkdir(parents=True, exist_ok=True)
                (d / rel).write_text("not dicom")
            return str(d / NIFTI_FOLDER / "x.nii.gz")

        def fake_read(path):
            try:
                return json.loads(Path(path).read_text())
            except ValueError:
                return None

        paths = {"g": make("1-x-g", _dicom_of(gantry, shape), extra=("DICOM/readme.txt", "SNAPSHOTS/a.zip")),
                 "o": make("2-x-o", _dicom_of(oblique, shape)),
                 "n": make("3-x-n", None, extra=("OTHER/note.txt",)),
                 "f": make("4-x-f", _dicom_of(flat, shape))}
        heads = {paths["g"]: hdr(stored, shape), paths["o"]: hdr(oblique, shape), paths["n"]: hdr(stored, shape),
                 paths["f"]: hdr(flat, shape)}
        found = series_files(paths["g"])
        assert list(found["folders"].items()) == [("DICOM", 31), ("SNAPSHOTS", 1)] and found["archives"] == 1
        assert len(found["files"]) == 31 and not any(NIFTI_FOLDER in Path(f).parts[-2:] for f in found["files"])
        loose = series_files(str(root / "1-x-g" / "DICOM" / "000.dcm"))
        assert loose["files"] == [] and "not in a folder named" in loose["note"]

        def header(path):
            if path not in heads:
                raise FileNotFoundError(path)
            return heads[path]

        pairs = [{"pair_id": "a", "patient": "1", "thick_path": paths["g"], "_thick_slice": 5.0},
                 {"pair_id": "b", "patient": "1", "thick_path": paths["g"], "_thick_slice": 5.0},
                 {"pair_id": "c", "patient": "2", "thick_path": paths["o"], "_thick_slice": 3.0},
                 {"pair_id": "d", "patient": "3", "thick_path": paths["n"], "_thick_slice": 5.0},
                 {"pair_id": "e", "patient": "4", "thick_path": paths["f"], "_thick_slice": 3.0},
                 {"pair_id": "x", "patient": "5", "thick_path": "GONE", "_thick_slice": 4.0}]
        rows, got_heads, unread = series_rows(pairs, header, read=fake_read)
        assert [(r["pair_ids"], r["verdict"], r["dicom_slices"]) for r in rows] == \
            [("a, b", V_TABLE, 30), ("c", V_NORMAL, 30), ("d", V_NONE, 0)], rows
        assert rows[0]["same_voxel_array"] == rp.YES and abs(rows[0]["last_slice_error_mm"] - expect) < 1e-2
        assert "1 file(s) are not DICOM" in rows[0]["note"] and "1 archive file(s) not opened" in rows[0]["note"]
        assert rows[2]["folders"] == "OTHER (1)" and rows[2]["_fixed"] is None and len(unread) == 1
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = dicom_report(pairs, rows, got_heads, unread)
        text = buf.getvalue()
        assert code == 2 and "NOT READ: x" in text and "TILT: STOP" in text
        with contextlib.redirect_stdout(buf):
            code = dicom_report(pairs[:-1], rows, got_heads, [])
        text = buf.getvalue()
        assert code == 0 and "TILT: 1 of 3 tilted thick series advance along the table axis" in text
        lines = {ln.split()[0]: ln.split() for ln in bin_table(pairs, got_heads, rows).splitlines()[2:]}
        assert lines["3"][:6] == ["3", "mm", "2", "2", "1", "1"] and lines["5"][:6] == ["5", "mm", "3", "2", "3", "2"]
        assert lines["all"][1:5] == ["6", "5", "4", "3"] and lines["all"][-1] == "1", lines
        assert lines["5"][6:12] == ["2", "0", "0", "0", "0", "1"] and lines["3"][6:12] == ["0", "1", "0", "0", "0", "0"]
        head = dicom_csv(rows).splitlines()[0].split(",")
        assert head == list(CSV_COLUMNS) and len(dicom_csv(rows).splitlines()) == 4
        print("[self-test] the files beside the NIFTI folder are listed without opening one, the NIFTI folder itself "
              "is left out, archives are not opened; one row per distinct tilted thick series; the per-bin table "
              "counts pairs and patients; an unread header stops: OK")

        try:
            import pydicom
        except ImportError:
            print("[self-test] pydicom is not installed here: reading real DICOM files was NOT tested")
        else:
            from pydicom.dataset import Dataset, FileMetaDataset
            from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

            d = root / "5-x-real"
            (d / NIFTI_FOLDER).mkdir(parents=True)
            (d / "DICOM").mkdir()
            (d / "DICOM" / "notes.txt").write_text("not dicom")
            for i, t in enumerate(_dicom_of(gantry, shape)):
                ds = Dataset()
                ds.file_meta = FileMetaDataset()
                ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
                ds.file_meta.MediaStorageSOPClassUID = CTImageStorage
                ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
                ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, ds.file_meta.MediaStorageSOPInstanceUID
                ds.SeriesInstanceUID, ds.InstanceNumber = "1.2.3", i + 1
                ds.ImageOrientationPatient, ds.ImagePositionPatient = t["iop"], t["ipp"]
                ds.Rows, ds.Columns, ds.PixelSpacing, ds.GantryDetectorTilt = t["rows"], t["cols"], t["spacing"], -20.0
                ds.PatientName = "NOT^READ"
                try:
                    ds.save_as(str(d / "DICOM" / f"{i:03d}"), enforce_file_format=True)      # pydicom 3
                except TypeError:
                    ds.is_little_endian, ds.is_implicit_VR = True, False
                    ds.save_as(str(d / "DICOM" / f"{i:03d}"), write_like_original=False)     # pydicom 2
            got = read_series(series_files(str(d / NIFTI_FOLDER / "x.nii.gz")))
            real = dicom_geometry(got["slices"])
            assert real["verdict"] == V_TABLE and real["n_slices"] == 30 and real["gantry"] == -20.0, real
            assert got["notes"] == ["1 file(s) are not DICOM"] and not got["unread"]
            assert set(got["slices"][0]) == {"uid", "iop", "ipp", "instance", "rows", "cols", "spacing", "gantry",
                                             "frames"}
            c = nifti_against_dicom(hdr(stored, shape), real)
            assert abs(c["last_slice_error_mm"] - expect) < 1e-2 and np.abs(c["affine"] - gantry).max() < 1e-3
            print(f"[self-test] real DICOM files written and read back with pydicom {pydicom.__version__} "
                  "(stop_before_pixels, the geometry tags only): the same verdict and the same corrected affine: OK")

    # ── part overlays ──
    t_shape, t_vox = (128, 140, 36), (1.5, 1.5, 5.0)
    n_shape, n_vox = (180, 200, 170), (1.0, 1.0, 1.0)
    truth = alignment._affine(t_vox, t_shape, (0, 0, 0), tilt_deg=16.0)
    A_thin = alignment._affine(n_vox, n_shape, (0, 0, 0))
    thin_v = alignment.sample_series(A_thin, n_shape, 1.0)
    scanned = alignment.sample_series(truth, t_shape, 5.0)
    kept = orthogonalised(truth)
    thick_v = alignment.make_volume(scanned["raw"], kept, 1.0, 0.0)          # the voxels of the scan, the shear lost
    planes, how = geometry_planes(thick_v, thin_v, assumed_geometries(hdr(kept, t_shape)))
    assert [P["name"] for P in planes] == ["axial", "sagittal", "coronal"] and "first corrected geometry" in how
    assert [len(P["views"]) for P in planes] == [3, 3, 3] and planes[0]["views"][0]["label"] == "as stored"
    m = [mean_corr(planes, v) for v in range(3)]
    print(f"[self-test] a 16 degree gantry tilt stored without its shear, no motion: mean correlation over the three "
          f"planes {m[0]:.3f} as stored, {m[1]:.3f} with the slice axis along the table at the stored spacing, "
          f"{m[2]:.3f} with the spacing kept between the planes")
    assert m[1] > 0.93 and m[1] > m[0] + 0.1 and m[1] > m[2], m
    assert all(P["views"][1]["corr"] > 0.9 for P in planes)
    whole = geometry_planes(alignment.make_volume(scanned["raw"], truth, 1.0, 0.0), thin_v, [])[0]
    assert abs(mean_corr(whole, 0) - m[1]) < 0.02                       # = the scan with its true affine
    assert "as stored: thin covers" in planes_table(planes) and "axial" in planes_table(planes)
    print("[self-test] the corrected geometry gives the correlation of the scan with its true affine: OK")
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("[self-test] matplotlib is not installed here: the figure itself was NOT tested")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "p.png"
            figure(png, "self-test", planes)
            assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and png.stat().st_size > 20000
            assert [f.name for f in Path(tmp).iterdir()] == ["p.png"]
        print("[self-test] the figure is one PNG, and nothing else is written: OK")
    print("SELF-TEST PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--part", choices=("dicom", "overlays"))
    ap.add_argument("--csv", type=Path, default=rp.PAIR_CSV)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--pairs", nargs="+", default=[], help="overlays: these pairs, whatever their DICOM says")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.part:
        ap.error("--part dicom, --part overlays, or --self-test")
    if not args.csv.is_file():
        raise ss.Stop(f"no pair list at {args.csv}")
    if args.part == "dicom":
        return run_dicom(args.csv, args.out_dir)
    return run_overlays(args.csv, args.out_dir, args.pairs)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ss.Stop as e:
        print(f"STOP: {e}", file=sys.stderr)
        sys.exit(2)
