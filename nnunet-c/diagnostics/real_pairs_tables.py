#!/usr/bin/env python3
"""E1a, parts B and D: every flag of every pair, and the tables for the choice (read only).

No selection is made here and nothing is dropped: every pair of the pair list
gets one row with every flag of part B, the numbers behind it, the overlaps of
part C, whether the rules of the task text leave it eligible, and the first
rule that made it ineligible.

Read (nothing else, and no image):

  * the pair list;
  * ``nnunet-c/real_pairs/series_inventory.csv``      (real_pairs_inventory.py, part A)
  * ``nnunet-c/real_pairs/alignment/<pair_id>.json``  (real_pairs_alignment.py, part B6)
  * ``nnunet-c/real_pairs/overlap.json``              (real_pairs_overlap.py, part C)

Written: ``nnunet-c/real_pairs/pairs_all.csv`` (git ignores the folder; an
existing file is not overwritten).

Printed: the rules; the counts of the task text, D5 included; the pairs each
rule marks; the tables of D4 (per bin the eligible pairs and patients, per
patient the eligible pairs in each bin, the pairs and patients each rule
removes in the order of application, per bin what each alternative would add
alone); the report flags of B5; the series whose header disagrees with the CSV;
every STOP; what could not be determined.

``eligible`` has three values: yes, no, and undetermined (no rule marks the
pair, but a rule could not be decided). An undetermined pair is never counted
as eligible.

Atlas cases: no file of the repository maps an atlas case to a PHOTON patient.
A training set that holds atlas cases therefore leaves rule C undetermined for
every patient who is not found in it by name. Only if you state that the atlas
subjects are not PHOTON patients (``--atlas-cases-are-not-photon``) are such
sets counted as fully mapped; the statement is printed and written to the CSV.

    python3 nnunet-c/diagnostics/real_pairs_tables.py
    python3 nnunet-c/diagnostics/real_pairs_tables.py --atlas-cases-are-not-photon
    python3 nnunet-c/diagnostics/real_pairs_tables.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import real_pairs as rp  # noqa: E402

import real_pairs_alignment as alignment  # noqa: E402
import real_pairs_inventory as inventory  # noqa: E402
import real_pairs_overlap as overlap  # noqa: E402

ATLAS_OPTION = "--atlas-cases-are-not-photon"
STATEMENT = f"atlas subjects stated not to be PHOTON patients ({ATLAS_OPTION})"
B5_COLUMNS = OrderedDict([
    ("B5a", "B5a_oblique_reformat"), ("B5b", "B5b_separate_acquisitions"), ("B5c", "B5c_contrast_differs"),
    ("B5d", "B5d_kernel_differs"), ("B5e", "B5e_tilt_or_oblique"), ("B5f", "B5f_thin_axial"),
    ("B5g", "B5g_thick_inplane_above_0p6mm"),
])
LIST_MAX = 12                    # pair ids printed per line of a grouped list


# ── inputs ───────────────────────────────────────────────────────────
def load_all(csv_path: Path, out_dir: Path) -> Tuple[List[Dict], Dict, Dict, Dict]:
    """The pair list and the three results of parts A, B6 and C; stops when one
    is missing or was made from another pair list."""
    pairs = rp.read_pairs(csv_path)
    inv = inventory.load_inventory(out_dir / rp.SERIES_CSV.name)
    missing = [f"{p['pair_id']} {role}" for p in pairs for role in rp.ROLES
               if (role, p[f"{role}_path"]) not in inv]
    if missing:
        raise ss.Stop(f"{out_dir / rp.SERIES_CSV.name} has no row for {len(missing)} series of this pair list "
                      f"(e.g. {missing[:5]}): it was made from another pair list. Move it away and run\n"
                      f"      python3 nnunet-c/diagnostics/real_pairs_inventory.py")
    al = alignment.load_records(pairs, out_dir / rp.ALIGN_DIR.name)
    ov = overlap.load_overlap(out_dir / rp.OVERLAP_JSON.name)
    sha = ss.sha256_file(csv_path)
    if ov.get("pair_csv_sha256") != sha:
        raise ss.Stop(f"{out_dir / rp.OVERLAP_JSON.name} was made from another pair list "
                      f"(sha256 {str(ov.get('pair_csv_sha256'))[:16]}, this one {sha[:16]}). Move the three "
                      f"overlap files away and run\n"
                      f"      python3 nnunet-c/diagnostics/real_pairs_overlap.py")
    return pairs, inv, al, ov


def build(pairs: Sequence[Dict], inv: Dict, al: Dict, ov: Dict, atlas_not_photon: bool) -> List[Dict]:
    """One record per pair (``rp.pair_record``), in the order of the pair list."""
    recs = []
    for p in pairs:
        rec = rp.pair_record(p, inv.get(("thick", p["thick_path"])), inv.get(("thin", p["thin_path"])),
                             al.get(p["pair_id"]), overlap.overlap_of_pair(ov, p, atlas_not_photon))
        a = al.get(p["pair_id"]) or {}
        rec["_borderline"] = bool(a.get("status") == "ok" and alignment.borderline(
            a["reg_translation_mm"], a["reg_rotation_deg"]))
        recs.append(rec)
    return recs


# ── pairs_all.csv ────────────────────────────────────────────────────
def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return rp.YES if v else rp.NO
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def csv_columns(rec: Dict) -> List[str]:
    cols: List[str] = []
    for k in rec:
        if k.startswith("_"):
            continue
        cols.append(k)
        if k == "B6_moved":
            cols.append("B6_borderline")
        if k == "C_test_subject":
            cols.append("C_statement")
        if k == "first_rule_reason":
            cols += [f"rule_{rid}" for rid in rp.RULE_ORDER]
    return cols + ["thick_path", "thin_path"]


def to_csv_text(pairs: Sequence[Dict], recs: Sequence[Dict], atlas_not_photon: bool) -> str:
    cols = csv_columns(recs[0])
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for p, r in zip(pairs, recs):
        row = dict(r)
        row["B6_borderline"] = (rp.YES if r["_borderline"] else rp.NO) if r["B6_moved"] in (rp.YES, rp.NO) else ""
        row["C_statement"] = STATEMENT if atlas_not_photon else ""
        for rid in rp.RULE_ORDER:
            row[f"rule_{rid}"] = r["_outcomes"][rid][0]
        row["thick_path"], row["thin_path"] = p["thick_path"], p["thin_path"]
        w.writerow([_cell(row.get(c)) for c in cols])
    return buf.getvalue()


# ── printed tables ───────────────────────────────────────────────────
def ids(pair_ids: Sequence[str]) -> str:
    pair_ids = list(pair_ids)
    more = f" ... {len(pair_ids) - LIST_MAX} more" if len(pair_ids) > LIST_MAX else ""
    return ", ".join(pair_ids[:LIST_MAX]) + more


def marked_table(recs: Sequence[Dict]) -> str:
    rows = []
    for rid in rp.RULE_ORDER:
        f = [r for r in recs if r["_outcomes"][rid][0] == rp.FAIL]
        u = [r for r in recs if r["_outcomes"][rid][0] == rp.UNKNOWN]
        rows.append([rid, rp.RULES[rid][0] + (", SUSPENDED" if rid in rp.SUSPENDED else ""),
                     len(f), len({r["patient"] for r in f}),
                     len(u), len({r["patient"] for r in u})])
    return rp.table(["rule", "kind", "pairs marked", "their patients", "pairs undetermined", "their patients"], rows)


def excluded_table(recs: Sequence[Dict]) -> str:
    rows = []
    for r in recs:
        for rid in ("B1", "B2", "B3", "B4"):
            o, why = r["_outcomes"][rid]
            if o != rp.PASS:
                rows.append([r["pair_id"], r["patient"], r["bin"], rid, o, why])
    return rp.table(["pair_id", "patient", "bin", "rule", "outcome", "evidence"], rows) if rows else "  none"


def beyond_labels(pairs: Sequence[Dict], recs: Sequence[Dict]) -> List[List[str]]:
    """Pairs B1 or B2 marks through the sidecar although the CSV (path, label) does not."""
    rows = []
    for p, r in zip(pairs, recs):
        cf = rp.csv_flags(p)
        for rid, col in (("B1", "B1_projection_or_rendering"), ("B2", "B2_valsalva_or_ctv")):
            if r[col] == rp.YES and not cf[rid]:
                rows.append([r["pair_id"], r["patient"], rid, r[f"{rid}_evidence"]])
    return rows


def moved_table(recs: Sequence[Dict]) -> str:
    rows = []
    for r in recs:
        if r["B6_moved"] == rp.YES or r["_borderline"]:
            c = r["bone_centroid_diff_mm"]
            rows.append([r["pair_id"], r["patient"], r["bin"],
                         "moved" if r["B6_moved"] == rp.YES else "not moved",
                         "yes" if r["_borderline"] else "",
                         f"{r['reg_translation_mm']:.2f}",
                         f"({r['reg_tx']:+.2f}, {r['reg_ty']:+.2f}, {r['reg_tz']:+.2f})",
                         f"{r['reg_rotation_deg']:.2f}",
                         f"({r['reg_rx_deg']:+.2f}, {r['reg_ry_deg']:+.2f}, {r['reg_rz_deg']:+.2f})",
                         "-" if c is None else f"{c:.2f}", r["first_rule"] or "-"])
    return rp.table(["pair_id", "patient", "bin", "flag", "borderline", "translation mm", "(x, y, z)",
                     "rotation deg", "(about x, y, z)", "bone centroids mm", "first rule"], rows) if rows else "  none"


def overlap_table(recs: Sequence[Dict], ov: Dict, atlas_not_photon: bool) -> str:
    rows = []
    for s in rp.OVERLAP_SETS:
        S = ov["sets"][s]
        atlas = (S.get("unmapped") or {}).get("atlas")
        status = S["status"]
        if status == overlap.OK and atlas:
            status = "ok (atlas cases stated not to be PHOTON)" if atlas_not_photon else "PARTIAL (atlas cases unmapped)"
        elif status != overlap.OK:
            status = status.upper()
        col = f"C_{s}"
        inn = [r for r in recs if r[col] not in ("none", "undetermined")]
        by = Counter(r[col] for r in inn)
        und = [r for r in recs if r[col] == "undetermined"]
        rows.append([s, status, len({r["patient"] for r in inn}), len(inn),
                     by["train"], by["val"], by["train+val"],
                     sum("thick" in rp.own_series_roles(r[f"{col}_series"]) for r in inn),
                     sum("thin" in rp.own_series_roles(r[f"{col}_series"]) for r in inn), len(und)])
    return rp.table(["set", "status", "patients in the set", "their pairs", "pairs: train", "pairs: val",
                     "pairs: train+val", "pairs whose thick series is in the set",
                     "pairs whose thin series is in the set", "pairs undetermined"], rows)


def b5_table(recs: Sequence[Dict]) -> str:
    rows = []
    for rid, col in B5_COLUMNS.items():
        yes = [r for r in recs if r[col] == rp.YES]
        und = [r for r in recs if str(r[col]).startswith("not determined")]
        rows.append([rid, col, len(yes), len({r["patient"] for r in yes}),
                     sum(r["eligible"] == rp.YES for r in yes), len(und)])
    return rp.table(["flag", "column of pairs_all.csv", "pairs", "their patients", "of them eligible",
                     "pairs not determined"], rows)


def header_disagreements(inv: Dict) -> Tuple[str, int]:
    rows = []
    for (role, _), r in inv.items():
        what = [w for w, col in (("slice spacing", "slice_disagrees"), ("in-plane voxel", "inplane_disagrees"))
                if r.get(col) == rp.YES]
        if not what:
            continue
        csv_mm, hdr = rp.fnum(r.get("csv_slice_mm")), r.get("slice_spacing_mm")
        bins = f"{rp.bin_of(csv_mm)} -> {rp.bin_of(hdr)}" if role == "thick" and "slice spacing" in what else ""
        rows.append([role, r.get("pair_ids", ""), " + ".join(what), r.get("csv_slice_mm", ""),
                     "" if hdr is None else f"{hdr:g}", r.get("csv_inplane_mm", ""), r.get("inplane_mm", ""),
                     "" if r.get("slice_count") is None else r["slice_count"], r.get("SliceThickness", ""),
                     r.get("SpacingBetweenSlices", ""), bins])
    if not rows:
        return "  none", 0
    return rp.table(["role", "pairs", "disagrees on", "CSV slice mm", "measured slice mm", "CSV in-plane",
                     "header in-plane mm", "slices", "SliceThickness", "SpacingBetweenSlices",
                     "bin CSV -> header"], rows), len(rows)


def stop_groups(recs: Sequence[Dict]) -> "OrderedDict[Tuple[str, str], List[str]]":
    """(S-code, text) -> pair ids. The numbers of a series are kept in the text
    of S2/S3/S4; S5 and S6 texts are the same for many pairs and group them."""
    groups: "OrderedDict[Tuple[str, str], List[str]]" = OrderedDict()
    for r in recs:
        for item in [x for x in str(r["stop"]).split(" | ") if x]:
            code = item.split(":", 1)[0].split(" ")[0]
            groups.setdefault((code, item), []).append(r["pair_id"])
    return OrderedDict(sorted(groups.items(), key=lambda kv: (kv[0][0], -len(kv[1]), kv[0][1])))


def undetermined_table(recs: Sequence[Dict]) -> str:
    groups: "OrderedDict[Tuple[str, str], List[Dict]]" = OrderedDict()
    for r in recs:
        if r["eligible"] == rp.UNKNOWN:
            groups.setdefault((r["first_rule"], r["first_rule_reason"]), []).append(r)
    rows = [[rid, len(rs), len({r["patient"] for r in rs}), why, ids(r["pair_id"] for r in rs)]
            for (rid, why), rs in groups.items()]
    return rp.table(["rule", "pairs", "patients", "why", "pair ids"], rows) if rows else "  none"


def report(pairs: Sequence[Dict], recs: Sequence[Dict], inv: Dict, ov: Dict, atlas_not_photon: bool) -> List[str]:
    """Print every table; return the STOP lines."""
    stops: List[str] = []

    print("B. Pairs marked by each rule, each rule alone (a pair can be marked by several):")
    print(marked_table(recs))
    print("\nB1 to B4, the pairs marked 'exclude':")
    print(excluded_table(recs))
    extra = beyond_labels(pairs, recs)
    print(f"\nB1/B2 beyond the CSV (marked through SeriesDescription or ImageType of a sidecar only): "
          f"{len(extra)} pair(s)")
    if extra:
        print(rp.table(["pair_id", "patient", "rule", "evidence"], extra))
    read = Counter(r["B1_imagetype_read_for"] for r in recs)
    print("  ImageType could be read for: " + ", ".join(f"{k} x{n}" for k, n in sorted(read.items())))

    print("\nB5. Report flags (they decide nothing):")
    print(b5_table(recs))

    done = [r for r in recs if r["B6_moved"] in (rp.YES, rp.NO)]
    mv = [r for r in done if r["B6_moved"] == rp.YES]
    bl = [r for r in done if r["_borderline"]]
    print(f"\nB6. Alignment: {len(done)} of {len(recs)} pairs aligned; moved {len(mv)} pairs of "
          f"{len({r['patient'] for r in mv})} patients")
    if "B6" in rp.SUSPENDED:
        print(f"  B6 is SUSPENDED: it {rp.SUSPENDED['B6']}. Its flags are reported and are in pairs_all.csv "
              f"(B6_moved, rule_B6); they do not enter 'eligible'.")
    nc = [r for r in recs if r["B6_moved"] not in (rp.YES, rp.NO)]
    if nc:
        why = Counter(r["_outcomes"]["B6"][1] for r in nc)
        print(f"  not computed: {len(nc)} pair(s) of {len({r['patient'] for r in nc})} patients ("
              + "; ".join(f"{k} x{n}" for k, n in why.most_common()) + f"): {ids([r['pair_id'] for r in nc])}")
    print(f"  borderline (reported only): translation within {alignment.ACCURACY_MM} mm of {rp.MOVED_MM} mm or "
          f"rotation within {alignment.ACCURACY_DEG} degree of {rp.MOVED_DEG} degree, the accuracy the self-test "
          f"shows on its phantoms: {len(bl)} pair(s), {sum(r['B6_moved'] == rp.YES for r in bl)} of them flagged moved")
    print("  moved or borderline pairs (numbers are thick minus thin, world mm; rotation about the centre of "
          "the common grid):")
    print(moved_table(recs))
    noted = Counter(n for r in recs for n in str(r["alignment_notes"]).split("; ") if n)
    for n, k in noted.most_common():
        print(f"  note on {k} pair(s): {n}")

    print("\nC. Overlap with training data (patients of the pair list, by pair):")
    print(overlap_table(recs, ov, atlas_not_photon))
    test = Counter(str(r["C_test_subject"]) for r in recs)
    print("  C4, the pair's patient among the 25 test subjects: " + ", ".join(f"{k} x{n}" for k, n in sorted(test.items())))
    for s in rp.OVERLAP_SETS + ("test",):
        S = ov["sets"][s]
        for w in S.get("why") or []:
            stops.append(f"S5 {s}: {w}")
        atlas = (S.get("unmapped") or {}).get("atlas")
        if atlas and S["status"] == overlap.OK:
            if atlas_not_photon:
                print(f"  {s}: {atlas['cases']} atlas cases ({atlas['scans']} scans) counted as not PHOTON: {STATEMENT}")
            else:
                stops.append(f"S5 {s}: {atlas['cases']} atlas cases ({atlas['scans']} scans) have no mapping to "
                             f"PHOTON patients ({ov.get('atlas_note', overlap.ATLAS_NOTE)}). If the atlas "
                             f"subjects are not PHOTON patients, run this with {ATLAS_OPTION}; if they are, "
                             f"tell me where the mapping is")

    print("\nD4a. Per bin: the eligible pairs and patients")
    print(rp.bin_table(recs))
    other = [r for r in recs if r["bin_by_header"] and r["bin_by_header"] != r["bin"]]
    if other:
        print(f"  the bin is the CSV's; the header puts {len(other)} pair(s) into another bin (S2): "
              + ", ".join(f"{r['pair_id']} ({r['bin']} -> {r['bin_by_header']})" for r in other))
    print("\nD4b. Per patient: the eligible pairs in each bin")
    print(rp.patient_table(recs) if any(r["eligible"] == rp.YES for r in recs) else "  no eligible pair")
    print("\nD4c. The pairs and patients each rule removes, in the order of application")
    print(rp.removal_table(recs))
    print("\nD4d. Per bin: the pairs and patients each of these would add, each one alone")
    print(rp.alternatives_table(recs))

    text, n = header_disagreements(inv)
    print(f"\nA3. Series whose header disagrees with the CSV (slice spacing or in-plane voxel by more than "
          f"{rp.SLICE_TOL_MM} mm): {n}")
    print(text)
    if n:
        stops.append(f"S2/S3: {n} series: the header disagrees with the CSV (table A3)")

    groups = stop_groups(recs)
    print(f"\nSTOP items per pair (column 'stop' of pairs_all.csv): {len(groups)} distinct")
    if groups:
        print(rp.table(["rule", "pairs", "what", "pair ids"],
                       [[code, len(v), text, ids(v)] for (code, text), v in groups.items()]))
    for code in sorted({c for c, _ in groups}):
        n_pairs = len({pid for (c, _), v in groups.items() if c == code for pid in v})
        if code not in ("S5",) and not (code in ("S2", "S3") and n):
            stops.append(f"{code}: {n_pairs} pair(s): {rp.STOP_RULES.get(code, '')}")

    und = [r for r in recs if r["eligible"] == rp.UNKNOWN]
    print(f"\nNot determined: {len(und)} pair(s) of {len({r['patient'] for r in und})} patient(s) are neither "
          f"eligible nor ineligible")
    print(undetermined_table(recs))
    return stops


# ── run ──────────────────────────────────────────────────────────────
def run(csv_path: Path, out_dir: Path, atlas_not_photon: bool, check_counts: bool = True) -> int:
    pairs, inv, al, ov = load_all(csv_path, out_dir)
    out_path = rp.refuse_overwrite(out_dir / rp.PAIRS_CSV.name)
    print(f"[tables] pair list {csv_path} (sha256 {ss.sha256_file(csv_path)[:16]}), code {ss.git_head()}")
    print(f"[tables] read: {out_dir / rp.SERIES_CSV.name} ({len(inv)} series), "
          f"{out_dir / rp.ALIGN_DIR.name}/ ({len(al)} records), {out_dir / rp.OVERLAP_JSON.name} "
          f"(code {ov.get('code', '?')}, stage-2 fold {ov.get('stage2_fold', '?')})")
    print(f"[tables] atlas cases: " + (
        f"STATED BY YOU: {STATEMENT}" if atlas_not_photon else
        "no statement: a training set with atlas cases leaves rule C undetermined for every patient "
        "not found in it by name"))
    print("[tables] no selection is made: every pair has a row, nothing is dropped\n")
    rp.print_rules()
    print()
    text, ok = rp.check_csv(pairs)
    print(text)
    if not ok and check_counts:
        raise ss.Stop("the pair list does not reproduce the counts of the task text (lines marked DIFFERENT): "
                      "nothing was written. Tell me before going on")
    print()
    recs = build(pairs, inv, al, ov, atlas_not_photon)
    stops = report(pairs, recs, inv, ov, atlas_not_photon)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(to_csv_text(pairs, recs, atlas_not_photon))
    print(f"\n[tables] wrote {out_path} ({len(recs)} rows, {len(csv_columns(recs[0]))} columns)")
    if stops:
        print()
        for line in stops:
            print(f"STOP: {line}")
        print("TABLES: written, with STOP items")
        return 2
    print("TABLES: written; every rule was decided for every pair")
    return 0


# ── self-test (synthetic results in a temporary folder) ──────────────
def _series_row(s: Dict, **over) -> Dict:
    """An inventory row as real_pairs_inventory.py writes it, for a series whose
    header agrees with the CSV."""
    row: Dict = {c: "" for c in inventory.SERIES_COLUMNS}
    row.update({
        "role": s["role"], "path": s["path"], "n_pairs": len(s["pair_ids"]), "pair_ids": ";".join(s["pair_ids"]),
        "patient": ";".join(s["patients"]), "session": ";".join(s["sessions"]), "csv_label": s["csv_label"],
        "csv_slice_mm": s["csv_slice_mm"], "csv_inplane_mm": s["csv_inplane_mm"],
        "exists": rp.YES, "readable": rp.YES, "ndim": 3, "slice_axis": 2, "slice_axis_rule": "largest voxel",
        "slice_count": 40 if s["role"] == "thick" else 300,
        "slice_spacing_mm": s["_slice"], "slice_spacing_perp_mm": s["_slice"],
        "inplane_mm": f"{s['_inplane']} {s['_inplane']}", "inplane_max_mm": s["_inplane"],
        "tilt_deg": 0, "oblique_deg": 0, "inplane_skew_deg": 0, "sidecar": rp.YES,
        "SeriesDescription": s["csv_label"], "ImageType": "ORIGINAL\\PRIMARY\\AXIAL", "ConvolutionKernel": "Hr40",
        "AcquisitionNumber": "2", "AcquisitionTime": "101500.5", "GantryDetectorTilt": "0",
    })
    row.update(over)
    inventory.compare_with_csv(row, s["_slice"], s["_inplane"])
    return row


def _align_record(p: Dict, t=(0.1, -0.2, 0.3), rot=(0.1, 0.0, -0.2)) -> Dict:
    import math
    return {"pair_id": p["pair_id"], "thick_path": p["thick_path"], "thin_path": p["thin_path"], "status": "ok",
            "bone_centroid_diff_mm": 0.8, "bone_centroid_dx": 0.1, "bone_centroid_dy": 0.2, "bone_centroid_dz": 0.76,
            "reg_translation_mm": math.sqrt(sum(v * v for v in t)), "reg_tx": t[0], "reg_ty": t[1], "reg_tz": t[2],
            "reg_rotation_deg": math.sqrt(sum(v * v for v in rot)), "reg_rx_deg": rot[0], "reg_ry_deg": rot[1],
            "reg_rz_deg": rot[2], "reg_max_displacement_mm": 0.9, "reg_metric_identity": -0.98,
            "reg_metric_final": -0.99, "common_extent_slice_mm": 150.0, "thick_slices_in_common": 30,
            "moved": False, "notes": []}


def self_test() -> int:
    suspended, rp.SUSPENDED = rp.SUSPENDED, OrderedDict()      # first with every rule applied, B6 too
    try:
        return _self_test(suspended)
    finally:
        rp.SUSPENDED = suspended


def _self_test(suspended) -> int:
    import contextlib
    import json
    import tempfile

    import real_pairs_csv_check as cc

    r = cc._row
    rows = cc.synthetic_rows() + [
        r("p13", "107", "107_20310101", 5.0, 0.6, "iso", thick_inplane="0.7"),   # eligible, 5 mm; B5g, B5d
        r("p14", "107", "107_20310101", 4.0, 0.6, "iso"),                        # eligible, 4-4.5 mm; no thin sidecar
        r("p15", "108", "108_20310202", 5.0, 0.6, "iso"),                        # moved
        r("p16", "109", "109_20310303", 3.0, 0.6, "iso"),                        # patient in Dataset835 (train) only
        r("p17", "110", "110_20310404", 5.0, 0.6, "iso"),                        # in 835 and stage 2, validation only
        r("p18", "111", "111_20310505", 5.0, 0.6, "iso"),                        # alignment not computed
        r("p19", "112", "112_20310606", 5.0, 0.6, "iso"),                        # ImageType of the sidecar: MIP
        r("p20", "113", "113_20310707", 5.0, 0.6, "iso"),                        # header: 3 mm slices
        r("p21", "114", "114_20310808", 5.0, 0.9, "axial"),                      # axial and in Dataset835
        r("p22", "115", "115_20310909", 5.0, 0.6, "iso"),                        # rotation 0.95 degree: borderline
    ]
    pairs = rp.parse_pairs(rows)
    by_id = {p["pair_id"]: p for p in pairs}

    # part A, as the inventory writes it
    over = {
        ("thick", "p12"): {"slice_count": 12},
        ("thick", "p02"): {"tilt_deg": 12.0, "GantryDetectorTilt": "12"},
        ("thin", "p13"): {"ConvolutionKernel": "Hr60"},
        ("thin", "p14"): {"sidecar": rp.NO, "SeriesDescription": "", "ImageType": "", "ConvolutionKernel": "",
                          "AcquisitionNumber": "", "AcquisitionTime": "", "GantryDetectorTilt": ""},
        ("thin", "p19"): {"ImageType": "DERIVED\\SECONDARY\\MIP"},
        ("thick", "p20"): {"slice_spacing_mm": 3.0, "slice_spacing_perp_mm": 3.0},
    }
    inv_rows = [_series_row(s, **over.get((s["role"], s["pair_ids"][0]), {})) for s in rp.series_rows(pairs)]
    inv_text = inventory.to_csv_text(inv_rows)

    # part B6
    al = {p["pair_id"]: _align_record(p) for p in pairs}
    al["p15"] = _align_record(by_id["p15"], t=(0.2, 0.1, 1.4))
    al["p22"] = _align_record(by_id["p22"], rot=(0.95, 0.0, 0.0))
    al["p18"] = {"pair_id": "p18", "thick_path": by_id["p18"]["thick_path"], "thin_path": by_id["p18"]["thin_path"],
                 "status": "error", "error": "no common coverage"}

    # part C, built with the functions of real_pairs_overlap.py
    G1 = overlap.pair_keys(pairs)
    assert G1["passed"]
    key = lambda pid, role: G1["keys"][(pid, role)]       # noqa: E731
    S835 = overlap.new_set("835", "C1")
    overlap.add_case(S835, key("p16", "thick")["key"], key("p16", "thick"), "train", dataset="D835", case="a")
    overlap.add_case(S835, "110_20290101_CT_3", rp.photon_ids("110_20290101_CT_3"), "val", dataset="D835", case="b")
    overlap.add_case(S835, "114_20290101_CT_3", rp.photon_ids("114_20290101_CT_3"), "train", dataset="D835", case="c")
    S2 = overlap.new_set("stage2", "C2")
    overlap.add_case(S2, "110_20290101_CT_3", rp.photon_ids("110_20290101_CT_3"), "val", dataset="D855", case="d")
    SC = overlap.new_set("cnisp", "C3")
    SC["unmapped"]["atlas"] = {"cases": 6, "scans": 3, "examples": ["atlas_orbit0001"]}
    ST = overlap.new_set("test", "C4")
    ST["unmapped"]["atlas"] = {"cases": 50, "scans": 25, "examples": []}
    for S in (S835, S2, SC):
        overlap.match_set(S, pairs, G1["keys"])

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "real_pairs"
        (out / rp.ALIGN_DIR.name).mkdir(parents=True)
        csv_path = out / rp.PAIR_CSV.name
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rp.CSV_COLUMNS))
            w.writeheader()
            w.writerows(rows)
        (out / rp.SERIES_CSV.name).write_text(inv_text)
        for pid, rec in al.items():
            alignment.record_path(pid, out / rp.ALIGN_DIR.name).write_text(json.dumps(rec))
        ov = overlap.to_json(G1, [S835, S2, SC, ST], {"pair_csv_sha256": ss.sha256_file(csv_path), "code": "x",
                                                      "stage2_fold": 0})
        (out / rp.OVERLAP_JSON.name).write_text(json.dumps(ov))

        def call(flag, check_counts=False):
            """(exit code, stdout); a STOP gives (None, its message)."""
            buf, err = io.StringIO(), io.StringIO()
            try:
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
                    code = run(csv_path, out, flag, check_counts=check_counts)
            except ss.Stop:
                return None, err.getvalue()
            return code, buf.getvalue()

        def stopped(needle, flag=True, **kw):
            code, msg = call(flag, **kw)
            assert code is None and needle in msg, (code, msg[-400:])
            assert not (out / rp.PAIRS_CSV.name).exists()
            return True

        # the counts of the task text are required; a synthetic list does not have them
        assert stopped("does not reproduce", check_counts=True)
        print("[self-test] a pair list that does not reproduce the counts of the task text stops the tables "
              "before anything is written: OK")

        # ── with the statement: every set is mapped ───────────────────
        code, text = call(True)
        assert code == 2, code                                 # p18 (S6) and p20 (S2) are STOP items
        table = list(csv.DictReader(io.StringIO((out / rp.PAIRS_CSV.name).read_text())))
        got = {t["pair_id"]: t for t in table}
        assert len(table) == 22 and [t["pair_id"] for t in table] == [p["pair_id"] for p in pairs]
        assert not any(c.startswith("_") for c in table[0]) and table[0]["thick_path"] == pairs[0]["thick_path"]
        want = {
            "p01": ("yes", "", "3 mm"), "p02": ("yes", "", "5 mm"), "p03": ("yes", "", "3 mm"),
            "p04": ("no", "ISO", "4-4.5 mm"), "p05": ("no", "ISO", "5 mm"), "p06": ("no", "ISO", "5 mm"),
            "p07": ("no", "B4", "> 6 mm"), "p08": ("no", "B1", "5 mm"), "p09": ("no", "B1", "5 mm"),
            "p10": ("no", "B2", "5 mm"), "p11": ("no", "B2", "5 mm"), "p12": ("no", "B3", "5 mm"),
            "p13": ("yes", "", "5 mm"), "p14": ("yes", "", "4-4.5 mm"), "p15": ("no", "B6", "5 mm"),
            "p16": ("no", "C", "3 mm"), "p17": ("no", "C", "5 mm"), "p18": ("undetermined", "B6", "5 mm"),
            "p19": ("no", "B1", "5 mm"), "p20": ("yes", "", "5 mm"), "p21": ("no", "ISO", "5 mm"),
            "p22": ("yes", "", "5 mm"),
        }
        have = {k: (t["eligible"], t["first_rule"], t["bin"]) for k, t in got.items()}
        assert have == want, {k: (have[k], want[k]) for k in want if have[k] != want[k]}
        assert got["p19"]["B1_evidence"] == "thin ImageType has MIP" and got["p08"]["rule_B1"] == "fail"
        assert got["p15"]["B6_moved"] == "yes" and got["p15"]["B6_borderline"] == "no"
        assert got["p22"]["B6_moved"] == "no" and got["p22"]["B6_borderline"] == "yes"
        assert got["p18"]["B6_moved"] == "not computed" and got["p18"]["B6_borderline"] == "" \
            and got["p18"]["stop"] == "S6: no common coverage" and got["p18"]["rule_B6"] == "undetermined"
        assert got["p16"]["C_835"] == "train" and got["p16"]["C_835_series"] == "thick series (train)"
        assert got["p17"]["C_835"] == "val" and got["p17"]["C_stage2"] == "val" and got["p17"]["C_cnisp"] == "none"
        assert got["p16"]["alt_only_overlap_835"] == "yes" and got["p17"]["alt_only_overlap_835"] == "no"
        assert got["p17"]["alt_only_validation_splits"] == "yes" and got["p16"]["alt_only_validation_splits"] == "no"
        assert got["p05"]["alt_axial_below_1mm"] == "yes" and got["p06"]["alt_ct_qa_1mm"] == "yes"
        assert got["p21"]["alt_axial_below_1mm"] == "no" and got["p21"]["rule_C"] == "fail"   # two rules mark it
        assert got["p20"]["bin_by_header"] == "3 mm" and got["p20"]["stop"].startswith("S2 thick: slice spacing 3.000")
        assert got["p13"]["B5d_kernel_differs"] == "yes" and got["p13"]["B5g_thick_inplane_above_0p6mm"] == "yes"
        assert got["p14"]["B5b_separate_acquisitions"] == "yes" and "sidecar missing: thin" in got["p14"]["B5b_evidence"]
        assert got["p14"]["B5c_contrast_differs"].startswith("not determined")
        assert got["p02"]["B5e_tilt_or_oblique"] == "yes" and got["p01"]["B5e_tilt_or_oblique"] == "no"
        assert got["p01"]["C_statement"] == STATEMENT and got["p01"]["C_test_subject"].startswith("no (")
        assert got["p01"]["reg_translation_mm"] == "0.374166"
        # D4, worked out by hand: 7 eligible pairs of 5 patients (100, 101, 107, 113, 115)
        lines = text.splitlines()

        def row(label, after):
            i = next(k for k, ln in enumerate(lines) if ln.startswith(after))
            return next(ln.split() for ln in lines[i:] if ln.strip().startswith(label))
        assert row("3 mm", "D4a")[2:] == ["3", "2", "2", "0", "0"], row("3 mm", "D4a")          # pairs 3: p01 p03 p16
        assert row("4-4.5 mm", "D4a")[2:] == ["2", "1", "1", "0", "0"], row("4-4.5 mm", "D4a")
        assert row("5 mm", "D4a")[2:] == ["16", "4", "4", "1", "1"], row("5 mm", "D4a")
        assert row("all bins", "D4a")[2:] == ["22", "7", "5", "1", "1"], row("all bins", "D4a")
        removal = {rid: row(rid, "D4c")[1:] for rid in rp.deciding_rules()}
        assert removal == {"B1": ["3", "1", "19", "15", "0"], "B2": ["2", "2", "17", "13", "0"],
                           "B3": ["1", "1", "16", "12", "0"], "B4": ["1", "1", "15", "11", "0"],
                           "ISO": ["4", "2", "11", "9", "0"], "B6": ["1", "1", "10", "8", "1"],
                           "C": ["2", "2", "8", "6", "0"]}, removal
        assert row("107", "D4b")[1:4] == ["0", "1", "1"] and row("100", "D4b")[1:4] == ["1", "0", "1"]
        i = lines.index("axial thin references below 1.0 mm:")
        assert lines[i + 5].split()[-5:] == ["1", "1", "1", "5", "5"], lines[i + 5]            # bin 5 mm: + p05
        i = lines.index("patients whose only overlap is with Dataset835:")
        assert lines[i + 3].split()[-5:] == ["1", "1", "1", "3", "3"], lines[i + 3]            # bin 3 mm: + p16
        assert "B1/B2 beyond the CSV (marked through SeriesDescription or ImageType of a sidecar only): 1 pair" in text
        assert "moved 1 pairs of 1 patients" in text and "2 pair(s), 0 of them flagged moved" not in text
        assert "A3. Series whose header disagrees with the CSV" in text and "5 mm -> 3 mm" in text
        assert "the header puts 1 pair(s) into another bin (S2): p20 (5 mm -> 3 mm)" in text
        assert ("of the 8 pairs left after the last rule: 7 eligible (5 patients) and 1 undetermined "
                "(1 patients;") in text
        assert "STOP: S6: 1 pair(s)" in text and "STOP: S2/S3: 1 series" in text and "atlas" not in \
            " ".join(ln for ln in lines if ln.startswith("STOP"))
        assert f"STATED BY YOU: {STATEMENT}" in text and "TABLES: written, with STOP items" in text
        print("[self-test] with the statement on atlas cases: flags, numbers, overlaps, eligibility and first "
              "rule of 22 synthetic pairs; the tables of D4 against counts worked out by hand; STOP list: OK")

        # ── the result is not overwritten ─────────────────────────────
        before = (out / rp.PAIRS_CSV.name).read_text()
        code, msg = call(False)
        assert code is None and "refusing to overwrite" in msg and (out / rp.PAIRS_CSV.name).read_text() == before
        (out / rp.PAIRS_CSV.name).unlink()

        # ── without the statement: atlas cases leave rule C undetermined ──
        code, text = call(False)
        assert code == 2
        got = {t["pair_id"]: t for t in csv.DictReader(io.StringIO((out / rp.PAIRS_CSV.name).read_text()))}
        und = sorted(k for k, t in got.items() if t["eligible"] == "undetermined")
        assert und == ["p01", "p02", "p03", "p13", "p14", "p18", "p20", "p22"], und
        assert not any(t["eligible"] == "yes" for t in got.values())
        assert got["p01"]["first_rule"] == "C" and "atlas" in got["p01"]["first_rule_reason"] \
            and got["p01"]["C_cnisp"] == "undetermined" and got["p01"]["C_835"] == "none"
        assert got["p16"]["eligible"] == "no" and got["p16"]["first_rule"] == "C"      # found by name: decided
        assert got["p16"]["alt_only_overlap_835"] == "no"                              # the CNISP pool is not known
        assert got["p01"]["C_statement"] == "" and got["p01"]["C_test_subject"].startswith("undetermined")
        assert f"run this with {ATLAS_OPTION}" in text and "STOP: S5 cnisp: 6 atlas cases (3 scans)" in text
        assert "Not determined: 8 pair(s) of 6 patient(s)" in text
        (out / rp.PAIRS_CSV.name).unlink()
        print("[self-test] without the statement: a patient found by name is decided, every other pair is "
              "'undetermined' (never eligible), and the STOP names the option: OK")

        # ── B6 suspended: computed and reported, decides nothing ──────
        rp.SUSPENDED = OrderedDict([("B6", "decides nothing (self-test)")])
        assert rp.deciding_rules() == ("B1", "B2", "B3", "B4", "ISO", "C")
        code, text = call(True)
        assert code == 2, code                                 # p20 (S2) is still a STOP item
        got = {t["pair_id"]: t for t in csv.DictReader(io.StringIO((out / rp.PAIRS_CSV.name).read_text()))}
        assert (got["p15"]["eligible"], got["p15"]["first_rule"], got["p15"]["B6_moved"], got["p15"]["rule_B6"]) \
            == ("yes", "", "yes", "fail"), got["p15"]
        assert (got["p18"]["eligible"], got["p18"]["B6_moved"], got["p18"]["rule_B6"], got["p18"]["stop"]) \
            == ("yes", "not computed", "undetermined", ""), got["p18"]
        assert sorted(k for k, t in got.items() if t["eligible"] == "yes") == \
            ["p01", "p02", "p03", "p13", "p14", "p15", "p18", "p20", "p22"]
        lines = text.splitlines()
        assert row("all bins", "D4a")[2:] == ["22", "9", "7", "0", "0"], row("all bins", "D4a")
        i = next(k for k, ln in enumerate(lines) if ln.startswith("D4c"))
        d4c = [ln.split()[0] for ln in lines[i + 3:i + 10] if ln.strip()]
        assert d4c == ["(all", "B1", "B2", "B3", "B4", "ISO", "C"], d4c
        assert "of the 9 pairs left after the last rule: 9 eligible (7 patients) and 0 undetermined" in text
        assert "B6 is not applied (SUSPENDED): of the 9 pairs left, it marks 1 and could not be computed for 1" in text
        assert "B6   [moved, SUSPENDED]" in text and "B6 is SUSPENDED: it decides nothing (self-test)" in text
        assert "not computed: 1 pair(s) of 1 patients (alignment not computed: no common coverage x1): p18" in text
        assert "STOP: S6" not in text and "moved 1 pairs of 1 patients" in text
        (out / rp.PAIRS_CSV.name).unlink()
        rp.SUSPENDED = suspended
        print("[self-test] a suspended rule (B6) is computed, reported and written, and decides nothing: a moved "
              "pair and one whose alignment was not computed are eligible, and S6 is no STOP: OK")

        # ── results of another pair list, or missing ──────────────────
        f18 = alignment.record_path("p18", out / rp.ALIGN_DIR.name)
        keep = f18.read_text()
        f18.unlink()
        assert stopped("no alignment record for 1 of 22 pairs")
        f18.write_text(json.dumps(dict(al["p18"], thin_path="/elsewhere.nii.gz")))
        assert stopped("is not the record of pair p18")
        f18.write_text(keep)
        (out / rp.OVERLAP_JSON.name).write_text(json.dumps(dict(ov, pair_csv_sha256="0" * 64)))
        assert stopped("was made from another pair list")
        (out / rp.OVERLAP_JSON.name).write_text(json.dumps(ov))
        (out / rp.SERIES_CSV.name).write_text(inventory.to_csv_text(inv_rows[:-1]))
        assert stopped("has no row for 1 series")
        (out / rp.SERIES_CSV.name).unlink()
        assert stopped("no series inventory")
        print("[self-test] a missing or stale result of part A, B6 or C stops the tables; nothing is "
              "written: OK")

    print("SELF-TEST PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(rp.PAIR_CSV), help="the pair list (default: %(default)s)")
    ap.add_argument("--out-dir", default=str(rp.OUT_DIR),
                    help="where the results of parts A, B6 and C are and pairs_all.csv is written "
                         "(default: %(default)s)")
    ap.add_argument(ATLAS_OPTION, action="store_true", dest="atlas_not_photon",
                    help="YOUR statement that the atlas subjects are not PHOTON patients: training sets with "
                         "atlas cases then count as fully mapped. Without it, rule C stays undetermined for "
                         "every patient not found by name in such a set")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return run(Path(args.csv), Path(args.out_dir), args.atlas_not_photon)


if __name__ == "__main__":
    sys.exit(main())
