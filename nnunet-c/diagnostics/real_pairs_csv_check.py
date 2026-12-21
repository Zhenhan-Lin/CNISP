#!/usr/bin/env python3
"""E1a, step 1: the pair list alone (read only, writes nothing).

Reads ``nnunet-c/real_pairs/PHOTON_same_session_thick_thin_CT_LOCAL.csv`` and
nothing else.

  * It reproduces the counts of the task text (199 pairs, 109 patients, ...), the
    description counts of B1 and B2 and the numbers of D5, prints "task text |
    found" for each, and STOPs when one differs.
  * It prints what the later steps rest on: the pairs each CSV rule marks, the
    value tables behind the bins and the thin reference, the distinct notes, the
    shape of the identifiers and of the paths, and whether the file names follow
    the naming the repository's parsers read (gate G1 of part C).

    python3 nnunet-c/diagnostics/real_pairs_csv_check.py
    python3 nnunet-c/diagnostics/real_pairs_csv_check.py --self-test
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import real_pairs as rp  # noqa: E402


def marked_pairs(pairs: Sequence[Dict]) -> str:
    """The pairs each CSV rule marks, with what marks them."""
    rows = []
    for p in pairs:
        f = rp.csv_flags(p)
        why = []
        for t in rp.B1_DESC_TERMS + rp.B2_DESC_TERMS:
            if f[f"desc_{t}"]:
                why.append(f"{'B1' if t in rp.B1_DESC_TERMS else 'B2'} '{t}' in {'+'.join(f[f'desc_{t}'])}")
        if f["B3"]:
            why.append("B3 note")
        if f["B4"]:
            why.append(f"B4 thick {p['_thick_slice']:g} mm")
        if why:
            rows.append([p["pair_id"], p["patient"], "; ".join(why),
                         rp.path_description(p["thick_path"]) or "-", p["thick_label"],
                         rp.path_description(p["thin_path"]) or "-", p["thin_label"]])
    return rp.table(["pair_id", "patient", "marked by", "thick description (path)", "thick_label",
                     "thin description (path)", "thin_label"], rows)


def description_table(pairs: Sequence[Dict]) -> str:
    """Every description the paths carry, with the number of distinct series."""
    seen: Dict[tuple, str] = {}
    for p in pairs:
        for role in rp.ROLES:
            seen[(role, p[f"{role}_path"])] = rp.path_description(p[f"{role}_path"]) or "(none: 'na')"
    count: Dict[str, Counter] = {}
    for (role, _), d in seen.items():
        count.setdefault(d, Counter())[role] += 1
    rows = [[d, c["thick"], c["thin"]] for d, c in sorted(count.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))]
    return rp.table(["description in the path", "thick series", "thin series"], rows)


def value_tables(pairs: Sequence[Dict]) -> str:
    thick = Counter((rp.bin_of(p["_thick_slice"]), p["_thick_slice"]) for p in pairs)
    order = {b: i for i, b in enumerate(rp.BINS + (rp.BIN_NONE,))}
    t1 = rp.table(["bin", "thick_slice_mm", "pairs"],
                  [[b, f"{v:g}", n] for (b, v), n in sorted(thick.items(), key=lambda kv: (order[kv[0][0]], kv[0][1]))])
    thin = Counter((p["_plane"], p["_qa"], p["_thin_slice"]) for p in pairs)
    rows = []
    for (plane, qa, v), n in sorted(thin.items()):
        f = rp.csv_flags({"_plane": plane, "_qa": qa, "_thin_slice": v, "_thick_slice": 1.0})
        kind = ("near-isotropic" if f["near_iso"] else "axial below 1.0 mm" if f["alt_axial"]
                else "1.0 mm ct_qa" if f["alt_ct_qa"] else "none of the three")
        rows.append([plane, qa or "(empty)", f"{v:g}", n, kind])
    t2 = rp.table(["thin_plane", "thin_qa_table", "thin_slice_mm", "pairs", "counted as"], rows)
    notes = Counter(p["note"] for p in pairs)
    t3 = rp.table(["pairs", "note"], [[n, t or "(empty)"] for t, n in notes.most_common()])
    return (f"thick_slice_mm and its bin:\n{t1}\n\nthin reference:\n{t2}\n\nnotes:\n{t3}")


def identifier_shapes(pairs: Sequence[Dict]) -> str:
    """The shape of the identifiers (digits written as d<length>), never the values."""
    out = []
    for col in ("pair_id", "patient", "session"):
        c = Counter(rp.signature(p[col]) for p in pairs)
        out.append(f"{col}: " + ", ".join(f"{s} x{n}" for s, n in c.most_common(6)))
    sess = Counter("session == <patient>_<rest>" if p["session"].startswith(p["patient"] + "_")
                   else "session does not start with the patient" for p in pairs)
    out.append("session and patient: " + ", ".join(f"{s} x{n}" for s, n in sess.most_common()))
    both = Counter(len({p["session"] for p in pairs if p["patient"] == pat})
                   for pat in {p["patient"] for p in pairs})
    out.append("sessions per patient: " + ", ".join(f"{k} session(s): {n} patients" for k, n in sorted(both.items())))
    out.append(f"distinct session strings: {len({p['session'] for p in pairs})} "
               f"(distinct (patient, session): {len({(p['patient'], p['session']) for p in pairs})})")
    for role in rp.ROLES:
        paths = sorted({p[f"{role}_path"] for p in pairs})
        inside = [q for q in paths if q == rp.PHOTON_ROOT or q.startswith(rp.PHOTON_ROOT.rstrip("/") + "/")]
        out.append(f"{role}_path: {len(inside)} of {len(paths)} distinct paths are under {rp.PHOTON_ROOT}")
        c = Counter(rp.signature(os.path.relpath(q, rp.PHOTON_ROOT) if q in inside else q) for q in paths)
        for s, n in c.most_common(8):
            out.append(f"    x{n}  {s}")
        if len(c) > 8:
            out.append(f"    ... {len(c) - 8} more shapes")
    return "\n".join("  " + line for line in out)


def series_consistency(pairs: Sequence[Dict]) -> List[str]:
    rows = rp.series_rows(pairs)
    msgs = []
    for r in rows:
        if r["csv_inconsistent"]:
            msgs.append(f"{r['role']} series of pairs {r['pair_ids'][:4]}: the CSV gives different "
                        f"{'/'.join(r['csv_inconsistent'])} for the same path")
        if len(r["patients"]) > 1:
            msgs.append(f"{r['role']} series of pairs {r['pair_ids'][:4]}: one path, patients {r['patients']}")
    thick = {r["path"] for r in rows if r["role"] == "thick"}
    thin = {r["path"] for r in rows if r["role"] == "thin"}
    if thick & thin:
        msgs.append(f"{len(thick & thin)} path(s) are the thick series of one pair and the thin series of another")
    same = [p["pair_id"] for p in pairs if p["thick_path"] == p["thin_path"]]
    if same:
        msgs.append(f"thick_path == thin_path in pairs {same[:10]}")
    return msgs


def run(csv_path: Path) -> int:
    pairs = rp.read_pairs(csv_path)
    print(f"[pairs] {csv_path}")
    print(f"[pairs] sha256 {ss.sha256_file(csv_path)}  rows {len(pairs)}  code {ss.git_head()}")
    print()
    rp.print_rules()
    print()
    text, ok = rp.check_csv(pairs)
    print(text)
    print("\nPairs marked by the CSV rules B1 to B4 (descriptions = the series description in the path, "
          "and the CSV label):")
    print(marked_pairs(pairs))
    print("\nSeries descriptions in the paths (series folder '<number>-x-<description>-x-<description>'; the "
          "file name '..._CT_<number>_<DESCRIPTION>' where there is no such folder):")
    print(description_table(pairs))
    print()
    print(value_tables(pairs))
    print("\nShape of the identifiers and paths (every run of digits is written d<length>):")
    print(identifier_shapes(pairs))

    gate = rp.stem_gate(pairs)
    print(f"\nG1 (part C rests on it): file names that follow the naming read by "
          f"statistics/stat_nnunet.py and give the CSV's patient and session: {gate['ok']} of {gate['n']}"
          f" -> {'PASS' if gate['passed'] else 'NOT SHOWN'}")
    print(f"    the CSV's patient is a folder of the path in {gate['patient_is_path_component']} of {gate['n']}")
    print(f"    the CSV's label is the image label of the file name in {gate['label_is_image_label']} of {gate['n']}")
    for e in gate["examples"]:
        print(f"    e.g. {e}")

    notes = series_consistency(pairs)
    print("\nPer-series columns:")
    for m in notes or ["every path has one label, slice_mm, inplane_mm and coverage in all its rows"]:
        print(f"  {m}")

    stops = []
    if not ok:
        stops.append("a count of the task text is not reproduced (lines marked DIFFERENT above)")
    outside = [p["pair_id"] for p in pairs for role in rp.ROLES
               if not p[f"{role}_path"].startswith(rp.PHOTON_ROOT.rstrip("/") + "/")]
    if outside:
        stops.append(f"{len(outside)} path(s) do not point into {rp.PHOTON_ROOT}")
    if any("different" in m or "patients" in m or "==" in m for m in notes):
        stops.append("the CSV contradicts itself on a series (lines above)")
    print()
    if stops:
        for s_ in stops:
            print(f"STOP: {s_}")
        print("CSV CHECK: STOP")
        return 2
    print("CSV CHECK: PASS (every count of the task text is reproduced)")
    return 0


# ── self-test ────────────────────────────────────────────────────────
def _row(pid, patient, session, thick_mm, thin_mm, plane, qa="", note="", thick_label="AX 5MM",
         thin_label="AX THIN", thick_path=None, thin_path=None, thick_inplane="0.45", thin_inplane="0.45"):
    root = rp.PHOTON_ROOT
    k = int(pid[1:])                                   # every pair has its own two series
    return {"pair_id": pid, "patient": patient, "session": session, "thick_label": thick_label,
            "thick_slice_mm": str(thick_mm), "thick_inplane_mm": thick_inplane, "thick_coverage": "150",
            "thin_label": thin_label, "thin_slice_mm": str(thin_mm), "thin_inplane_mm": thin_inplane,
            "thin_plane": plane, "thin_coverage": "160", "thin_qa_table": qa, "note": note,
            "thick_path": thick_path or f"{root}/{patient}/{session}/{patient}_{session}_CT_{2 * k - 1}_na__0.nii.gz",
            "thin_path": thin_path or f"{root}/{patient}/{session}/{patient}_{session}_CT_{2 * k}_na__0.nii.gz"}


def synthetic_rows() -> List[Dict]:
    """12 pairs of 7 patients that touch every CSV rule; the numbers the tests
    expect are worked out by hand beside each row."""
    r = _row
    return [
        r("p01", "100", "100_20300101", 3.0, 0.625, "iso"),                          # 3 mm, near-iso
        r("p02", "100", "100_20300101", 5.0, 0.625, "iso"),                          # 5 mm, near-iso
        r("p03", "101", "101_20300202", 3.49, 0.75, "iso"),                          # 3 mm (below 3.5), 0.75 is near-iso
        r("p04", "101", "101_20300303", 3.5, 0.76, "iso"),                           # 4-4.5, iso but not near-iso
        r("p05", "102", "102_20300404", 4.75, 0.9, "axial"),                         # 5 mm, axial below 1.0
        r("p06", "102", "102_20300404", 6.0, 1.0, "axial", qa="ct_qa"),              # 5 mm (6.0 included), ct_qa
        r("p07", "103", "103_20300505", 6.01, 0.6, "iso"),                           # B4
        r("p08", "103", "103_20300505", 5.0, 0.6, "iso", thick_label="15",            # B1 mips, in the path only
          thick_path=f"{rp.PHOTON_ROOT}/103/103_20300505/15-x-ax_mips-x-ax_mips/NIFTI/103_20300505_CT_15_AXMIPS.nii.gz"),
        r("p09", "104", "104_20300606", 5.0, 0.6, "iso", thin_label="3D Bone"),       # B1 3d
        r("p10", "104", "104_20300606", 5.0, 0.6, "iso", thick_label="Valsalva ax"),  # B2 valsalva
        r("p11", "105", "105_20300707", 5.0, 0.6, "iso", thin_label="CTV head"),      # B2 ctv
        r("p12", "106", "106_20300808", 5.0, 1.0, "axial", note="Thick CT has fewer than 20 slices"),  # B3
    ]


def self_test() -> int:
    pairs = rp.parse_pairs(synthetic_rows())
    c = rp.csv_counts(pairs)
    assert list(c.values()) == [12, 7, 8, 12, 12, 9, 3, 1, 0, 1], list(c.values())
    d = rp.desc_counts(pairs)
    assert list(d.values()) == [1, 1, 1, 1], d
    d5 = rp.d5_counts(pairs)
    # kept after B1-B4: p01..p06 (6 pairs, patients 100, 101, 102); near-iso: p01, p02, p03
    assert list(d5.values()) == [(6, 3), (3, 2), (2, 2), (0, 0), (1, 1), (4, 3), (4, 3)], list(d5.values())
    print("[self-test] counts, description counts and D5 of 12 hand-made pairs: OK")

    assert [rp.bin_of(v) for v in (2.0, 3.49, 3.5, 4.74, 4.75, 6.0, 6.01, 9.0)] == \
        ["3 mm", "3 mm", "4-4.5 mm", "4-4.5 mm", "5 mm", "5 mm", "> 6 mm", "> 6 mm"]
    f = {p["pair_id"]: rp.csv_flags(p) for p in pairs}
    assert f["p03"]["near_iso"] and not f["p04"]["near_iso"]
    assert f["p05"]["alt_axial"] and not f["p06"]["alt_axial"] and f["p06"]["alt_ct_qa"]
    assert not f["p12"]["alt_axial"] and not f["p12"]["alt_ct_qa"] and f["p12"]["B3"]
    assert f["p08"]["desc_mips"] == ["thick"] and f["p09"]["desc_3d"] == ["thin"]
    root = rp.PHOTON_ROOT
    pd_ = rp.path_description
    assert pd_(f"{root}/11332/11332_20160205_CT/4-x-traumahead-x-traumahead/NIFTI/"
               f"11332_20160205_CT_4_TRAUMAHEAD.nii.gz") == "traumahead"
    assert pd_(f"{root}/110/110_20220209_CT/14-x-_8__4-x-_8__4/NIFTI/110_20220209_CT_14_84.nii.gz") == "_8__4"
    assert pd_(f"{root}/10178/10178_20090603_CT/0-x-na-x-na/NIFTI/10178_20090603_CT_0_na.nii.gz") == ""
    assert pd_(f"{root}/200/200_20100101_CT/3-x-3d-x-3d/NIFTI/200_20100101_CT_3_3D.nii.gz") == "3d"
    assert pd_(f"{root}/200/200_20100101_CT/200_20100101_CT_3_3D.nii.gz") == "3D"          # no series folder
    assert pd_(f"{root}/200/200_20100101_CT/9-x-post_3_days-x-post_3_days/NIFTI/200_20100101_CT_9_POST3DAYS.nii.gz") \
        == "post_3_days"                                                                 # not '3d'
    assert not rp.desc_terms(pd_(f"{root}/200/200_20100101_CT/9-x-post_3_days-x-post_3_days/NIFTI/"
                                 f"200_20100101_CT_9_POST3DAYS.nii.gz"), rp.B1_DESC_TERMS)
    assert pd_(f"{root}/200/200_20100101_CT/5-x-ctv-x-head/NIFTI/other_name.nii.gz") == "ctv | head"
    assert pd_(pairs[0]["thick_path"]) == "" and pd_("") == ""
    assert "MIPS" in pd_(pairs[7]["thick_path"]).upper() and pairs[7]["thick_label"] == "15"
    assert rp.session_matches("10178", "10178_20090603_CT", "20090603")
    assert rp.session_matches("10178", "10178_20090603", "20090603") and rp.session_matches("1", "20090603", "20090603")
    assert not rp.session_matches("10178", "10179_20090603_CT", "20090603")
    real = rp.parse_pairs([_row("p01", "10178", "10178_20090603_CT", 5.0, 0.6, "iso", thick_label="0", thin_label="2",
                                thick_path=f"{root}/10178/10178_20090603_CT/0-x-na-x-na/NIFTI/10178_20090603_CT_0_na.nii.gz",
                                thin_path=f"{root}/10178/10178_20090603_CT/2-x-na-x-na/NIFTI/10178_20090603_CT_2_na.nii.gz")])
    gr = rp.stem_gate(real)
    assert gr["passed"] and gr["ok"] == 2 and gr["label_is_image_label"] == 2, gr
    assert gr["keys"][("p01", "thin")]["key"] == "10178_20090603_CT_2"
    assert "ax_mips" in marked_pairs(pairs) and "(none: 'na')" in description_table(pairs)
    print("[self-test] the series description is read from the path (series folder, else file name); a session "
          "written <patient>_<date>_CT passes G1: OK")
    print("[self-test] bin edges, thin-reference edges, case-blind description terms: OK")

    rows, ok = rp.compare_expected({"a": 1, "b": (2, 3)}, {"a": 1, "b": (2, 4)})
    assert not ok and rows[0][-1] == "ok" and rows[1][-1] == "DIFFERENT"
    text, ok = rp.check_csv(pairs)
    assert not ok and "DIFFERENT" in text          # 12 pairs are not the 199 of the task text
    print("[self-test] a count that differs from the task text is reported as DIFFERENT: OK")

    print("[self-test] the next four STOP messages are the expected ones")
    for bad, word in (({"thick_slice_mm": "thick"}, "positive number"), ({"thin_plane": "coronal"}, "neither"),
                      ({"pair_id": "p01"}, "not unique"), ({"thin_path": ""}, "empty thin_path")):
        rows_ = synthetic_rows()
        rows_[1].update(bad)
        try:
            rp.parse_pairs(rows_)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"no STOP for {bad}")
    print("[self-test] unreadable cells, an unknown thin_plane and a repeated pair_id STOP: OK")

    assert rp.floats_in("0.43x0.45 mm") == [0.43, 0.45] and rp.floats_in("0.5") == [0.5]
    assert rp.signature("10148_20310424_CT_1") == "d5_d8_CT_d1"
    assert rp.photon_ids("10148_10148_20310424_CT_3_na__0")["key"] == "10148_20310424_CT_3"
    assert rp.photon_ids("10148_20310424_CT_3")["key"] == "10148_20310424_CT_3"
    assert rp.photon_ids("orbit0012") is None
    assert rp.corrector_ids("corr_10148_20310424_CT_3_step06")["key"] == "10148_20310424_CT_3"
    g = rp.stem_gate(pairs)
    assert g["passed"] and g["ok"] == 24 and g["patient_is_path_component"] == 24, g
    assert g["keys"][("p01", "thin")]["key"] == "100_20300101_CT_2"
    other = [dict(p) for p in pairs]
    other[0]["thick_path"] = rp.PHOTON_ROOT + "/100/CT_1.nii.gz"
    other[1]["thick_path"] = rp.PHOTON_ROOT + "/999/999_20300101/999_999_20300101_CT_1_na__0.nii.gz"
    g = rp.stem_gate(other)
    assert not g["passed"] and g["ok"] == 22 and len(g["examples"]) == 2, g
    print("[self-test] identifiers by the repository's parsers; gate G1 passes and fails: OK")

    rows_ = synthetic_rows()
    rows_[1]["thick_path"] = rows_[0]["thick_path"]            # same path, 3.0 vs 5.0 mm in the CSV
    rows_[2]["thin_path"] = rows_[0]["thick_path"]             # thick in one pair, thin in another
    ser = rp.series_rows(rp.parse_pairs(rows_))
    assert len(ser) == 11 + 12 and sum(s["role"] == "thick" for s in ser) == 11
    notes = series_consistency(rp.parse_pairs(rows_))
    assert any("different slice_mm" in m for m in notes) and any("thick series of one pair" in m for m in notes)
    assert series_consistency(pairs) == []
    print("[self-test] one row per distinct path and role; a CSV that contradicts itself is reported: OK")

    assert "p07" in marked_pairs(pairs) and "p01" not in marked_pairs(pairs)
    assert "near-isotropic" in value_tables(pairs) and "d3" in identifier_shapes(pairs)
    print("SELF-TEST PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(rp.PAIR_CSV), help="the pair list (default: %(default)s)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return run(Path(args.csv))


if __name__ == "__main__":
    sys.exit(main())
