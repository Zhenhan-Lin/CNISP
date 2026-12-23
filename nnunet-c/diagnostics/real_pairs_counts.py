#!/usr/bin/env python3
"""E1a: counts for a choice that excludes the tilted pairs (read only; nothing is written).

Stated 2026-12-22: pairs with a tilted series are excluded instead of being
corrected. This prints, per bin, the pairs and patients that would be left
under two readings of B6 and three overlap rules. It selects nothing, changes
no rule of ``pairs_all.csv`` and writes no file: B6 itself stays suspended and
its threshold is the one of ``lib/real_pairs.py``.

The base, in this order: B1, B2, B3, B4 and ISO as ``pairs_all.csv`` has them;
then B5e (either series tilted or oblique) excludes the pair; then a pair whose
alignment was not computed for want of common coverage is excluded.

  M1  B6 "not moved" only;
  M2  M1 plus the pairs whose B6 result is a translation below 10 mm with a
      rotation below 2 degrees (in E1b the thin reference would be moved by
      that rigid transform).

Each under these overlap rules: C as it is; C limited to stage 2, CNISP and
the pairs whose own thick or thin series is a Dataset835 scan (found by name,
file or grid) of the train split of the fold the stage-1 model was trained on
(the validation split did not train checkpoint_final); the same with a
Dataset835 series in either split (the rule of the E1b selection,
real_pairs_selection.py); no C.

No atlas case is a PHOTON patient by the statement of 2026-12-22
(``rp.ATLAS_STATEMENT``), which is printed with the counts.

Read: the pair list, ``pairs_all.csv`` and the three results it was made from
(series inventory, alignment records, ``overlap.json``). ``pairs_all.csv`` is
the source; it is first compared with what the current code makes of those
results, and a file that differs stops the run (an older file knows nothing of
the series found by file or grid).

Three values as everywhere in E1a: a pair a rule cannot decide is counted
nowhere and is listed.

    python3 nnunet-c/diagnostics/real_pairs_counts.py
    python3 nnunet-c/diagnostics/real_pairs_counts.py --list
    python3 nnunet-c/diagnostics/real_pairs_counts.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import real_pairs as rp  # noqa: E402

import real_pairs_alignment as alignment  # noqa: E402
import real_pairs_overlap as overlap  # noqa: E402
import real_pairs_tables as tables  # noqa: E402

M2_BELOW_MM = 10.0               # M2: translation below this ...
M2_BELOW_DEG = 2.0               # ... with a rotation below this
NO_COVERAGE = "no common coverage"   # the reason real_pairs_alignment.py gives (its Skip messages)
BASE_RULES = ("B1", "B2", "B3", "B4", "ISO")
STEPS = BASE_RULES + ("B5e", "COV")
LIMITED_PATIENT_SETS = ("stage2", "cnisp")      # the patient in the set, any scan
LIMITED_SERIES_SETS = ("835",)                  # only the pair's own thick or thin series, train split only
ALL_BINS = "all three bins"
LIMITED_EITHER = "C limited, either split"      # the overlap rule of the E1b selection

STEP_TEXT = OrderedDict([
    ("B5e", "here it EXCLUDES the pair (stated 2026-12-22: pairs with a tilted series are excluded): "
            + rp.REPORT_RULES["B5e"]),
    ("COV", f"the alignment of the pair was not computed because the two series have {NO_COVERAGE}"),
])
READINGS = OrderedDict([
    ("M1", f"B6 'not moved': translation at most {rp.MOVED_MM:.1f} mm and rotation at most "
           f"{rp.MOVED_DEG:.1f} degree (B6 as it is; it stays suspended in pairs_all.csv)"),
    ("M2", f"M1, plus the pairs whose B6 result is a translation below {M2_BELOW_MM:g} mm with a rotation "
           f"below {M2_BELOW_DEG:g} degree (in E1b the thin reference would be moved by that rigid transform)"),
])
OVERLAP_RULES = OrderedDict([
    ("C", "C as it is: " + rp.RULES["C"][1]),
    ("C limited", "the patient has a scan among the stage-2 scans or in the CNISP pool (either split), or the "
                  "pair's own thick or thin series is a Dataset835 scan (by name, file or grid) in the train "
                  "split of the fold; a series in the validation split only does not count (the validation "
                  "split did not train checkpoint_final), nor do other Dataset835 scans of the patient"),
    (LIMITED_EITHER, "the patient has a scan among the stage-2 scans or in the CNISP pool, or the pair's own "
                     "thick or thin series is a Dataset835 scan (by name, file or grid), each in either split; "
                     "other Dataset835 scans of the patient do not count"),
    ("no C", "no overlap rule"),
])


# ── the outcome of every step and rule for one pair (pure) ───────────
def step_outcomes(rec: Dict) -> "OrderedDict[str, Tuple[str, str]]":
    """(pass|fail|undetermined, why) for B1..B4, ISO, B5e and COV, in that order."""
    out: "OrderedDict[str, Tuple[str, str]]" = OrderedDict((r, rec["_outcomes"][r]) for r in BASE_RULES)
    if rec["B5e_tilt_or_oblique"] == rp.YES:
        out["B5e"] = (rp.FAIL, rec["B5e_evidence"])
    else:
        unread = [role for role in rp.ROLES
                  if rec[f"{role}_tilt_deg"] is None or rec[f"{role}_oblique_deg"] is None]
        out["B5e"] = ((rp.UNKNOWN, "header not read: " + "+".join(unread)) if unread else (rp.PASS, ""))
    if rec["B6_moved"] in (rp.YES, rp.NO):
        out["COV"] = (rp.PASS, "")
    else:
        why = rec["_outcomes"]["B6"][1]
        out["COV"] = (rp.FAIL, why) if NO_COVERAGE in why else (rp.UNKNOWN, why)
    return out


def tilted_roles(rec: Dict) -> Tuple[str, ...]:
    """The series B5e names, from its evidence ('thick: ...; thin: ...')."""
    parts = [x for x in str(rec["B5e_evidence"]).split("; ") if x]
    return tuple(role for role in rp.ROLES if any(x.startswith(f"{role}: ") for x in parts))


def b6_reading(rec: Dict) -> str:
    """'M1' (not moved), 'M2' (moved, within the limits of M2), 'beyond', or '' without a B6 result."""
    if rec["B6_moved"] not in (rp.YES, rp.NO):
        return ""
    within = rp.lt(rec["reg_translation_mm"], M2_BELOW_MM) and rp.lt(rec["reg_rotation_deg"], M2_BELOW_DEG)
    if rec["B6_moved"] == rp.NO:
        assert within, (rec["pair_id"], rec["reg_translation_mm"], rec["reg_rotation_deg"])
        return "M1"
    return "M2" if within else "beyond"


def overlap_outcome(rec: Dict, rule: str) -> Tuple[str, str]:
    if rule == "no C":
        return rp.PASS, ""
    if rule == "C":
        return rec["_outcomes"]["C"]
    assert rule in ("C limited", LIMITED_EITHER), rule
    train_only = rule == "C limited"
    hit = [f"patient in {s} ({rec[f'C_{s}']})" for s in LIMITED_PATIENT_SETS
           if rec[f"C_{s}"] not in ("none", "undetermined")]
    for s in LIMITED_SERIES_SETS:
        own = OrderedDict((role, split) for role, split in rp.own_series(rec[f"C_{s}_series"]).items()
                          if rp.in_train(split) or not train_only)
        if own and train_only:
            hit.append(f"own {'+'.join(own)} series in the train split of {s}")
        elif own:
            hit.append("own " + ", ".join(f"{role} series ({split})" for role, split in own.items()) + f" in {s}")
    if hit:
        return rp.FAIL, "; ".join(hit)
    unknown = [s for s in LIMITED_PATIENT_SETS + LIMITED_SERIES_SETS if rec[f"C_{s}"] == "undetermined"]
    if unknown:
        return rp.UNKNOWN, "undetermined for " + ", ".join(unknown)
    return rp.PASS, ""


# ── tables (pure) ────────────────────────────────────────────────────
def _np(recs) -> str:
    n, p = rp.n_pairs_patients(recs)
    return f"{n} ({p})"


def cascade(recs: Sequence[Dict]) -> Tuple[str, List[Dict], List[Dict]]:
    """The steps in order. Returns (table, the pairs every step passes, the pairs
    a step could not decide and no step excludes)."""
    left = list(recs)
    rows = [["(all pairs)", "", "", _np(left), ""] + [_np(r for r in left if r["bin"] == b) for b in rp.BINS]]
    for step in STEPS:
        gone = [r for r in left if r["_steps"][step][0] == rp.FAIL]
        unknown = sum(r["_steps"][step][0] == rp.UNKNOWN for r in left)
        before = {r["patient"] for r in left}
        left = [r for r in left if r["_steps"][step][0] != rp.FAIL]
        rows.append([step, len(gone), len(before) - len({r["patient"] for r in left}), _np(left), unknown]
                    + [_np(r for r in left if r["bin"] == b) for b in rp.BINS])
    ok = [r for r in left if all(o == rp.PASS for o, _ in r["_steps"].values())]
    und = [r for r in left if r not in ok]
    return (rp.table(["step", "pairs removed", "patients removed", "pairs left (patients)", "undetermined here"]
                     + [f"left in {b}" for b in rp.BINS], rows), ok, und)


def b6_table(cands: Sequence[Dict]) -> str:
    rows = []
    for b in rp.BINS + (ALL_BINS,):
        inb = [r for r in cands if b == ALL_BINS or r["bin"] == b]
        rows.append([b, _np(inb)] + [_np(r for r in inb if r["_reading"] == k) for k in ("M1", "M2", "beyond")])
    return rp.table(["bin", "pairs (patients)", "not moved", f"moved, below {M2_BELOW_MM:g} mm and "
                     f"{M2_BELOW_DEG:g} deg", "moved beyond that"], rows)


def counts(cands: Sequence[Dict], rule: str) -> "OrderedDict[str, Dict[str, Tuple[int, int]]]":
    """bin -> {'M1': (pairs, patients), 'M2': ..., 'marked': ..., 'undetermined': ...}."""
    out: "OrderedDict[str, Dict[str, Tuple[int, int]]]" = OrderedDict()
    for b in rp.BINS + (ALL_BINS,):
        inb = [r for r in cands if b == ALL_BINS or r["bin"] == b]
        keep = [r for r in inb if r["_overlap"][rule][0] == rp.PASS]
        out[b] = {
            "M1": rp.n_pairs_patients(r for r in keep if r["_reading"] == "M1"),
            "M2": rp.n_pairs_patients(r for r in keep if r["_reading"] in ("M1", "M2")),
            "marked": rp.n_pairs_patients(r for r in inb if r["_overlap"][rule][0] == rp.FAIL),
            "undetermined": rp.n_pairs_patients(r for r in inb if r["_overlap"][rule][0] == rp.UNKNOWN),
        }
    return out


def counts_table(c: Dict) -> str:
    rows = [[b, v["M1"][0], v["M1"][1], v["M2"][0], v["M2"][1], v["M2"][0] - v["M1"][0],
             v["marked"][0], v["undetermined"][0]] for b, v in c.items()]
    return rp.table(["bin", "M1 pairs", "M1 patients", "M2 pairs", "M2 patients", "M2 minus M1: pairs to move",
                     "pairs this overlap rule marks", "pairs it cannot decide"], rows)


def prepare(recs: Sequence[Dict]) -> None:
    for r in recs:
        r["_steps"] = step_outcomes(r)
        r["_reading"] = b6_reading(r)
        r["_overlap"] = OrderedDict((rule, overlap_outcome(r, rule)) for rule in OVERLAP_RULES)


def print_rules() -> None:
    print("Rules of this count (in the code before it ran; pairs_all.csv and its rules are unchanged):")
    for rid in BASE_RULES:
        print(f"  {rid:<4} as in pairs_all.csv: {rp.RULES[rid][1]}")
    for sid, text in STEP_TEXT.items():
        print(f"  {sid:<4} {text}")
    print("  order: " + " > ".join(STEPS) + "; a pair a step cannot decide is counted nowhere")
    for k, text in READINGS.items():
        print(f"  {k:<4} {text}")
    for k, text in OVERLAP_RULES.items():
        print(f"  overlap rule '{k}': {text}")
    print(f"  bins by thick_slice_mm of the CSV, as in pairs_all.csv: " + ", ".join(rp.BINS)
          + f" ('{rp.BIN_NONE}' is excluded by B4)")
    print("  patients: a patient with pairs in two bins is counted in each of them and once under "
          f"'{ALL_BINS}'")


# ── the stored pairs_all.csv against the current results ─────────────
def check_stored(pairs, inv, al, ov, path: Path) -> List[Dict]:
    """The records of every pair, after showing that ``pairs_all.csv`` is what the
    current code makes of the current results; stops when it is not."""
    if not path.is_file():
        raise ss.Stop(f"no {path}. Run\n      python3 nnunet-c/diagnostics/real_pairs_tables.py")
    stored = path.read_text()
    rows = list(csv.DictReader(io.StringIO(stored)))
    for col in ("pair_id", "C_statement", "C_835_series", "rule_B6", "B5e_tilt_or_oblique", "reg_translation_mm"):
        if not rows or col not in rows[0]:
            raise ss.Stop(f"{path} has no column {col!r}: it was written by an older version. Move it away and "
                          f"run\n      python3 nnunet-c/diagnostics/real_pairs_tables.py")
    hits = [h for s in rp.OVERLAP_SETS for rec in (ov["sets"][s].get("patients") or {}).values()
            for h in rec["scans"]]
    if any("series_not_by_name" not in h for h in hits):
        raise ss.Stop(f"overlap.json was written before series were matched by file and grid. Move the three "
                      f"overlap files and pairs_all.csv away and run 12.5 and 12.6 again")
    recs = tables.build(pairs, inv, al, ov)
    expected = tables.to_csv_text(pairs, recs, ov)
    if expected != stored:
        want = list(csv.DictReader(io.StringIO(expected)))
        cols = Counter()
        bad_rows = 0
        for a, b in zip(rows, want):
            diff = [c for c in set(a) | set(b) if a.get(c) != b.get(c)]
            bad_rows += bool(diff)
            cols.update(diff)
        raise ss.Stop(
            f"{path} is not what the current code makes of the series inventory, the alignment records and "
            f"overlap.json: {len(rows)} rows stored, {len(want)} expected; {bad_rows} row(s) differ"
            + (", in the column(s) " + ", ".join(f"{c} ({n})" for c, n in cols.most_common(8)) if cols else "")
            + f". It is older than one of them, or than the code. Move it away and run\n"
              f"      python3 nnunet-c/diagnostics/real_pairs_tables.py")
    return recs


def own_series_lines(recs: Sequence[Dict], ov: Dict) -> List[str]:
    lines = []
    for s in rp.OVERLAP_SETS:
        own = {role: {r["pair_id"]: rp.own_series(r[f"C_{s}_series"])[role] for r in recs
                      if role in rp.own_series(r[f"C_{s}_series"])} for role in rp.ROLES}
        train = {role: {pid for pid, split in v.items() if rp.in_train(split)} for role, v in own.items()}
        either = set(own["thick"]) | set(own["thin"])
        other_name = {x.split(" of ")[1].split(" ")[0]
                      for rec in (ov["sets"][s].get("patients") or {}).values() for h in rec["scans"]
                      for x in h.get("series_not_by_name", [])}
        lines.append(f"  {s}: pairs whose own thick series is a scan of the set {len(own['thick'])} (in the train "
                     f"split {len(train['thick'])}), own thin series {len(own['thin'])} (train "
                     f"{len(train['thin'])}), either {len(either)} (train {len(train['thick'] | train['thin'])}); "
                     f"of the {len(either)} found by file or grid under another name {len(other_name & either)}")
    return lines


# ── run ──────────────────────────────────────────────────────────────
def report(recs: Sequence[Dict], ov: Dict, listing: bool) -> int:
    prepare(recs)
    print_rules()

    print("\n1. The base, in the order of application (pairs, and patients in brackets):")
    text, cands, und = cascade(recs)
    print(text)
    b5e = [r for r in recs if r["_steps"]["B5e"][0] == rp.FAIL
           and all(r["_steps"][s][0] == rp.PASS for s in BASE_RULES)]
    by = Counter("+".join(tilted_roles(r)) or "sidecar only" for r in b5e)
    print(f"  B5e removes {len(b5e)} pair(s): tilted or oblique series "
          + ", ".join(f"{k} x{n}" for k, n in sorted(by.items())))
    print(f"  left after the last step: {len(cands) + len(und)} pair(s); every step decided and passed for "
          f"{len(cands)} of them ({len({r['patient'] for r in cands})} patients): these have a B6 result")
    if und:
        print(f"  NOT DETERMINED, counted nowhere below: {len(und)} pair(s)")
        print(rp.table(["pair_id", "patient", "bin", "step", "why"],
                       [[r["pair_id"], r["patient"], r["bin"], s, why] for r in und
                        for s, (o, why) in r["_steps"].items() if o == rp.UNKNOWN]))

    print(f"\n2. B6 of the {len(cands)} pairs of the base (pairs, and patients in brackets):")
    print(b6_table(cands))

    print("\n3. The pair's own series in the training sets (all pairs of the pair list):")
    for line in own_series_lines(recs, ov):
        print(line)
    for s in LIMITED_SERIES_SETS:
        print(f"  the splits of {s} are those of: {ov['sets'][s].get('title', s)}")

    undecided = 0
    for k, (rule, text) in enumerate(OVERLAP_RULES.items(), start=4):
        print(f"\n{k}. Overlap rule '{rule}': {text}")
        c = counts(cands, rule)
        print(counts_table(c))
        undecided += c[ALL_BINS]["undetermined"][0]

    if listing:
        print("\nThe pairs of the base:")
        print(rp.table(
            ["pair_id", "patient", "bin", "B6", "translation mm", "rotation deg"]
            + [f"'{rule}'" for rule in OVERLAP_RULES if rule != "no C"],
            [[r["pair_id"], r["patient"], r["bin"],
              {"M1": "not moved (M1)", "M2": "moved, in M2", "beyond": "moved beyond M2"}[r["_reading"]],
              f"{r['reg_translation_mm']:.2f}", f"{r['reg_rotation_deg']:.2f}"]
             + [(o if o != rp.FAIL else f"marked: {why}") for rule in OVERLAP_RULES if rule != "no C"
                for o, why in [r["_overlap"][rule]]]
             for r in cands]))

    if und or undecided:
        print(f"\nCOUNTS: printed, nothing was written; NOT DETERMINED for {len(und)} pair(s) of the base"
              + (f", and an overlap rule cannot decide {undecided} pair-rule case(s)" if undecided else ""))
        return 2
    print("\nCOUNTS: printed, nothing was written; every step and rule was decided for every pair")
    return 0


def run(csv_path: Path, out_dir: Path, listing: bool = False) -> int:
    pairs, inv, al, ov = tables.load_all(csv_path, out_dir)
    stored = out_dir / rp.PAIRS_CSV.name
    recs = check_stored(pairs, inv, al, ov, stored)
    print(f"[counts] pair list {csv_path} (sha256 {ss.sha256_file(csv_path)[:16]}), code {ss.git_head()}")
    print(f"[counts] {stored} ({len(recs)} rows) is what the current code makes of the series inventory, the "
          f"alignment records and overlap.json (code {ov.get('code', '?')}): checked, cell by cell")
    print("[counts] atlas cases (rules 'C' and 'C limited' rest on this): "
          + (tables.statement(ov) or "none in a set"))
    print("[counts] read only: nothing is written, no rule of pairs_all.csv changes, B6 stays suspended\n")
    return report(recs, ov, listing)


# ── self-test (synthetic results in a temporary folder) ──────────────
def _fixture(tmp: Path, cnisp_not_read: bool = False, notes: Dict[str, List[str]] = None):
    """20 pairs of 16 patients whose counts are worked out by hand in self_test."""
    import contextlib
    import json

    import real_pairs_csv_check as cc

    r = cc._row
    rows = [
        r("q01", "200", "200_20300101", 3.0, 0.6, "iso"),      # not moved
        r("q02", "200", "200_20300101", 5.0, 0.6, "iso"),      # moved 4 mm, 0.5 deg: M2 only
        r("q03", "201", "201_20300101", 3.0, 0.6, "iso"),      # moved 12 mm: beyond
        r("q04", "201", "201_20300101", 3.0, 0.6, "iso"),      # 3 mm with 2.5 deg: beyond
        r("q05", "202", "202_20300101", 5.0, 0.6, "iso"),      # thick tilted: B5e
        r("q06", "202", "202_20300101", 5.0, 0.6, "iso"),      # thin oblique: B5e
        r("q07", "203", "203_20300101", 4.0, 0.6, "iso"),      # no common coverage
        r("q08", "204", "204_20300101", 5.0, 0.6, "iso"),      # not moved; another scan of the patient in 835
        r("q09", "205", "205_20300101", 5.0, 0.6, "iso"),      # not moved; own thick series in 835, by name
        r("q10", "206", "206_20300101", 3.0, 0.6, "iso"),      # M2 only; own thin series in 835 (val), by grid only
        r("q11", "207", "207_20300101", 5.0, 0.6, "iso"),      # not moved; patient in stage 2
        r("q12", "208", "208_20300101", 4.5, 0.6, "iso"),      # M2 only; patient in the CNISP pool
        r("q13", "209", "209_20300101", 5.0, 0.9, "axial"),    # ISO
        r("q14", "210", "210_20300101", 6.5, 0.6, "iso"),      # B4
        r("q15", "200", "200_20300101", 5.0, 0.6, "iso"),      # not moved (patient 200 again, 5 mm)
        r("q16", "211", "211_20300101", 4.0, 0.6, "iso"),      # not moved
        r("q17", "212", "212_20300101", 5.0, 0.6, "iso"),      # alignment failed for another reason
        r("q18", "213", "213_20300101", 5.0, 0.6, "iso", thin_label="3D Bone"),   # B1
        r("q19", "214", "214_20300101", 3.0, 0.6, "iso"),      # exactly 10 mm: not below
        r("q20", "215", "215_20300101", 3.0, 0.6, "iso"),      # 9.99 mm and 1.99 deg: M2 only
    ]
    pairs = rp.parse_pairs(rows)
    by_id = {p["pair_id"]: p for p in pairs}
    over = {("thick", "q05"): {"tilt_deg": 12.0, "oblique_deg": 12.0}, ("thin", "q06"): {"oblique_deg": 5.0}}
    inv_rows = [tables._series_row(s, **over.get((s["role"], s["pair_ids"][0]), {})) for s in rp.series_rows(pairs)]

    al = {p["pair_id"]: tables._align_record(p) for p in pairs}
    for pid, t, rot in (("q02", (0.0, 0.0, 4.0), (0.5, 0.0, 0.0)), ("q03", (0.0, 0.0, 12.0), (0.0, 0.0, 0.0)),
                        ("q04", (0.0, 0.0, 3.0), (2.5, 0.0, 0.0)), ("q10", (0.0, 0.0, 2.0), (0.0, 0.0, 0.0)),
                        ("q12", (0.0, 3.0, 0.0), (0.0, 0.0, 1.5)), ("q19", (0.0, 0.0, 10.0), (0.0, 0.0, 0.0)),
                        ("q20", (0.0, 0.0, 9.99), (1.99, 0.0, 0.0))):
        al[pid] = tables._align_record(by_id[pid], t=t, rot=rot)
    for pid, text in (notes or {}).items():
        al[pid]["notes"] = list(text)
    for pid, why in (("q07", f"{NO_COVERAGE} (the common box is [200.0, 200.0, 4.0] mm)"),
                     ("q17", "ValueError: intensities that are not HU")):
        al[pid] = {"pair_id": pid, "thick_path": by_id[pid]["thick_path"], "thin_path": by_id[pid]["thin_path"],
                   "status": "error", "error": why}

    G1 = overlap.pair_keys(pairs)
    assert G1["passed"]
    key = lambda pid, role: G1["keys"][(pid, role)]       # noqa: E731
    S835 = overlap.new_set("835", "C1")
    overlap.add_case(S835, "204_20290101_CT_3", rp.photon_ids("204_20290101_CT_3"), "train", dataset="D835", case="a")
    overlap.add_case(S835, key("q09", "thick")["key"], key("q09", "thick"), "train", dataset="D835", case="b")
    overlap.add_case(S835, "206_20290101_CT_7", rp.photon_ids("206_20290101_CT_7"), "val", dataset="D835", case="c",
                     file="/raw/D835/c_0000.nii.gz")
    S2 = overlap.new_set("stage2", "C2")
    overlap.add_case(S2, "207_20290101_CT_3", rp.photon_ids("207_20290101_CT_3"), "val", dataset="D855", case="d")
    SC = overlap.new_set("cnisp", "C3")
    overlap.add_case(SC, "208_20290101_CT_3", rp.photon_ids("208_20290101_CT_3"), "train", dataset="pool", case="e")
    SC["unmapped"]["atlas"] = {"cases": 6, "scans": 3, "examples": ["atlas_orbit0001"]}
    if cnisp_not_read:
        overlap.stop(SC, "could not be read: X")
    ST = overlap.new_set("test", "C4")
    ST["unmapped"]["atlas"] = {"cases": 25, "scans": 25, "examples": [], "on_pair_grid": 0, "images_read": 25}
    for S in (S835, S2, SC):
        overlap.match_set(S, pairs, G1["keys"])
    grid = ((512, 512, 300), tuple(float(v) for v in range(12)))
    same = {"/raw/D835/c_0000.nii.gz", by_id["q10"]["thin_path"]}
    overlap.file_evidence(S835, pairs, lambda x: grid if x in same else ((1, 1, 1), tuple(float(len(x))
                          for _ in range(12))), realpath=lambda x: x)

    out = tmp / "real_pairs"
    (out / rp.ALIGN_DIR.name).mkdir(parents=True)
    csv_path = out / rp.PAIR_CSV.name
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rp.CSV_COLUMNS))
        w.writeheader()
        w.writerows(rows)
    import real_pairs_inventory as inventory
    (out / rp.SERIES_CSV.name).write_text(inventory.to_csv_text(inv_rows))
    for pid, rec in al.items():
        alignment.record_path(pid, out / rp.ALIGN_DIR.name).write_text(json.dumps(rec))
    ov = overlap.to_json(G1, [S835, S2, SC, ST], {"pair_csv_sha256": ss.sha256_file(csv_path), "code": "x",
                                                  "stage2_fold": 0})
    (out / rp.OVERLAP_JSON.name).write_text(json.dumps(ov))
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        tables.run(csv_path, out, check_counts=False)
    return csv_path, out, ov


def self_test() -> int:
    import contextlib
    import inspect
    import json
    import tempfile

    assert NO_COVERAGE in inspect.getsource(alignment), "real_pairs_alignment.py no longer says " + NO_COVERAGE
    assert rp.own_series(rp.own_series_text("thin", "val")) == {"thin": "val"}
    assert rp.own_series("2 other scan(s) of the patient, 1 of the same session") == {}

    # 'C limited', pair by pair: stage 2 and CNISP by patient in either split; Dataset835 by the pair's own
    # series, and only in the train split
    def limited(series_835="", rule="C limited", **cols):
        rec = dict({"C_835": "none", "C_stage2": "none", "C_cnisp": "none"}, **cols)
        return overlap_outcome(dict(rec, C_835_series=series_835), rule)
    assert limited("thick series (val)", LIMITED_EITHER, C_835="val") == (rp.FAIL, "own thick series (val) in 835")
    assert limited("thick series (val); thin series (train)", LIMITED_EITHER, C_835="train+val") == \
        (rp.FAIL, "own thick series (val), thin series (train) in 835")
    assert limited("3 other scan(s) of the patient", LIMITED_EITHER, C_835="train") == (rp.PASS, "")
    assert limited(rule=LIMITED_EITHER, C_stage2="val")[0] == rp.FAIL
    assert limited(rule=LIMITED_EITHER, C_cnisp="undetermined")[0] == rp.UNKNOWN
    assert limited("thick series (train); 1 other scan(s) of the patient", C_835="train") == \
        (rp.FAIL, "own thick series in the train split of 835")
    assert limited("thick series (val)", C_835="val") == (rp.PASS, "")
    assert limited("thick series (val); thin series (train)", C_835="train+val") == \
        (rp.FAIL, "own thin series in the train split of 835")
    assert limited("thick series (train+val)", C_835="train+val")[0] == rp.FAIL
    assert limited("3 other scan(s) of the patient", C_835="train") == (rp.PASS, "")
    assert limited(C_stage2="val") == (rp.FAIL, "patient in stage2 (val)")
    assert limited("thick series (val)", C_835="val", C_cnisp="train")[0] == rp.FAIL
    assert limited(C_cnisp="undetermined")[0] == rp.UNKNOWN and limited(C_835="undetermined")[0] == rp.UNKNOWN
    assert limited("thick series (train)", C_835="train", C_cnisp="undetermined")[0] == rp.FAIL
    print("[self-test] 'C limited' pair by pair: a Dataset835 scan counts only as the pair's own series, in the "
          "train split, or in either split under 'C limited, either split'; stage 2 and CNISP by patient in "
          "either split: OK")

    def call(csv_path, out, **kw):
        buf, err = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
                code = run(csv_path, out, **kw)
        except ss.Stop:
            return None, err.getvalue()
        return code, buf.getvalue()

    def snapshot(out: Path) -> Dict[str, bytes]:
        return {str(f.relative_to(out)): f.read_bytes() for f in sorted(out.rglob("*")) if f.is_file()}

    def numbers(text: str, heading: str) -> Dict[str, List[str]]:
        lines = text.splitlines()
        i = next(k for k, ln in enumerate(lines) if ln.startswith(heading))
        got = {}
        for ln in lines[i + 3:]:
            if not ln.strip():
                break
            for b in rp.BINS + (ALL_BINS,):
                if ln.strip().startswith(b + "  "):
                    got[b] = ln.strip()[len(b):].split()
        return got

    with tempfile.TemporaryDirectory() as tmp:
        csv_path, out, ov = _fixture(Path(tmp))
        before = snapshot(out)
        code, text = call(csv_path, out, listing=True)
        assert code == 2, (code, text[-600:])                 # q17: alignment failed for another reason
        assert snapshot(out) == before, "the count wrote or changed a file"
        lines = text.splitlines()

        base = lines[next(k for k, ln in enumerate(lines) if ln.startswith("1. The base")):]

        def step(name):
            return next(ln.split() for ln in base if ln.strip().startswith(name + " "))
        # by hand: 20 pairs of 16 patients; B1 q18; B4 q14; ISO q13; B5e q05 q06 (patient 202); COV q07
        assert step("B1")[1:6] == ["1", "1", "19", "(15)", "0"], step("B1")
        assert step("B2")[1:6] == ["0", "0", "19", "(15)", "0"] and step("B3")[1:6] == ["0", "0", "19", "(15)", "0"]
        assert step("B4")[1:6] == ["1", "1", "18", "(14)", "0"], step("B4")
        assert step("ISO")[1:6] == ["1", "1", "17", "(13)", "0"], step("ISO")
        assert step("B5e")[1:6] == ["2", "1", "15", "(12)", "0"], step("B5e")
        assert step("COV") == ["COV", "1", "1", "14", "(11)", "1", "6", "(5)", "2", "(2)", "6", "(5)"], step("COV")
        assert "B5e removes 2 pair(s): tilted or oblique series thick x1, thin x1" in text
        assert "every step decided and passed for 13 of them (10 patients)" in text
        assert "NOT DETERMINED, counted nowhere below: 1 pair(s)" in text and "intensities that are not HU" in text
        # B6 of the 13: not moved q01 q08 q09 q11 q15 q16; M2 only q02 q10 q12 q20; beyond q03 q04 q19
        b6 = numbers(text, "2. B6 of the 13 pairs")
        assert b6[ALL_BINS] == ["13", "(10)", "6", "(5)", "4", "(4)", "3", "(2)"], b6[ALL_BINS]
        assert b6["3 mm"] == ["6", "(5)", "1", "(1)", "2", "(2)", "3", "(2)"], b6["3 mm"]
        assert b6["4-4.5 mm"] == ["2", "(2)", "1", "(1)", "1", "(1)", "0", "(0)"], b6["4-4.5 mm"]
        assert b6["5 mm"] == ["5", "(4)", "4", "(4)", "1", "(1)", "0", "(0)"], b6["5 mm"]
        # columns: M1 pairs, M1 patients, M2 pairs, M2 patients, M2 - M1, marked, undetermined
        want = {
            "'no C'": {"3 mm": "1 1 3 3 2 0 0", "4-4.5 mm": "1 1 2 2 1 0 0", "5 mm": "4 4 5 4 1 0 0",
                       ALL_BINS: "6 5 10 8 4 0 0"},
            # q10 (own thin series in the validation split of 835) is not marked: 3 mm M2 is q01 q10 q20
            "'C limited'": {"3 mm": "1 1 3 3 2 0 0", "4-4.5 mm": "1 1 1 1 0 1 0", "5 mm": "2 2 3 2 1 2 0",
                            ALL_BINS: "4 3 7 5 3 3 0"},
            # either split: q10 is marked again
            f"'{LIMITED_EITHER}'": {"3 mm": "1 1 2 2 1 1 0", "4-4.5 mm": "1 1 1 1 0 1 0", "5 mm": "2 2 3 2 1 2 0",
                                    ALL_BINS: "4 3 6 4 2 4 0"},
            "'C'": {"3 mm": "1 1 2 2 1 1 0", "4-4.5 mm": "1 1 1 1 0 1 0", "5 mm": "1 1 2 1 1 3 0",
                    ALL_BINS: "3 2 5 3 2 5 0"},
        }
        for rule, by_bin in want.items():
            head = next(ln for ln in lines if f"Overlap rule {rule}:" in ln)
            got = numbers(text, head)
            assert {b: " ".join(v) for b, v in got.items()} == by_bin, (rule, got)
        assert ("835: pairs whose own thick series is a scan of the set 1 (in the train split 1), own thin "
                "series 1 (train 0), either 2 (train 1); of the 2 found by file or grid under another name 1") in text
        assert (f"[counts] atlas cases (rules 'C' and 'C limited' rest on this): cnisp: 6 atlas cases (3 scans): "
                f"{rp.ATLAS_RECORD}; test: 25 atlas cases (25 scans): {rp.ATLAS_RECORD}") in text
        row = next(ln for ln in lines if ln.strip().startswith("q10 "))
        assert "moved, in M2" in row and "marked: patient in 835 (val)" in row \
            and row.split("marked: patient in 835 (val)")[1].split(None, 1) == \
            ["pass", "marked: own thin series (val) in 835"], row
        row = next(ln for ln in lines if ln.strip().startswith("q09 "))
        assert "marked: own thick series in the train split of 835" in row \
            and row.rstrip().endswith("marked: own thick series (train) in 835"), row
        row = next(ln for ln in lines if ln.strip().startswith("q08 "))
        assert "not moved (M1)" in row and "marked: patient in 835 (train)" in row \
            and row.split("marked: patient in 835 (train)")[1].split() == ["pass", "pass"], row
        assert next(ln for ln in lines if ln.strip().startswith("q19 ")).split()[4:7] == ["moved", "beyond", "M2"]
        assert "COUNTS: printed, nothing was written; NOT DETERMINED for 1 pair(s) of the base" in lines[-1]
        print("[self-test] 20 synthetic pairs: the base in order, B6 per bin, and M1 and M2 per bin under the "
              "three overlap rules against counts worked out by hand (10 mm exactly is not 'below'; a series "
              "found by grid under another name is the pair's own; in the validation split it is not marked "
              "by 'C limited'; atlas cases by the statement of 2026-12-22): OK")
        print("[self-test] nothing is written or changed in the results folder: OK")

        # a pairs_all.csv that is not what the current results give
        stored = out / rp.PAIRS_CSV.name
        good = stored.read_text()
        stored.write_text(good.replace("thin series (val)", ""))
        code, msg = call(csv_path, out)
        assert code is None and "is not what the current code makes" in msg and "C_835_series (1)" in msg, msg
        stored.unlink()
        code, msg = call(csv_path, out)
        assert code is None and "no " in msg and "real_pairs_tables.py" in msg, msg
        stored.write_text(good)
        old = json.loads(json.dumps(ov))
        for rec in old["sets"]["835"]["patients"].values():
            for h in rec["scans"]:
                del h["series_not_by_name"]
        (out / rp.OVERLAP_JSON.name).write_text(json.dumps(old))
        code, msg = call(csv_path, out)
        assert code is None and "before series were matched by file and grid" in msg, msg
        print("[self-test] a pairs_all.csv that differs from what the current results give, a missing one, and "
              "an overlap.json from before the match by file and grid each stop the count: OK")

    # a training set that could not be read: the overlap rules that need it cannot decide
    with tempfile.TemporaryDirectory() as tmp:
        csv_path, out, _ = _fixture(Path(tmp), cnisp_not_read=True)
        code, text = call(csv_path, out)
        assert code == 2 and "rest on this): test: 25 atlas cases" in text
        lines = text.splitlines()
        for rule, marked in (("'C'", ["4", "9"]), ("'C limited'", ["2", "11"]), (f"'{LIMITED_EITHER}'", ["3", "10"])):
            got = numbers(text, next(ln for ln in lines if f"Overlap rule {rule}:" in ln))
            # decided only where another set marks the pair: q08 q09 q10 q11 under C, q09 q11 under C limited,
            # q09 q10 q11 under C limited with either split
            assert got[ALL_BINS][:4] == ["0", "0", "0", "0"], (rule, got)
            assert got[ALL_BINS][5:] == marked, (rule, got)
        got = numbers(text, next(ln for ln in lines if "Overlap rule 'no C':" in ln))
        assert " ".join(got[ALL_BINS]) == "6 5 10 8 4 0 0", got
        assert "an overlap rule cannot decide 30 pair-rule case(s)" in lines[-1], lines[-1]
        print("[self-test] with a training set that could not be read, the overlap rules decide only the "
              "pairs another set marks; the other pairs are 'undetermined' and counted nowhere: OK")

    print("SELF-TEST PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(rp.PAIR_CSV), help="the pair list (default: %(default)s)")
    ap.add_argument("--out-dir", default=str(rp.OUT_DIR),
                    help="where pairs_all.csv and the results it was made from are (default: %(default)s)")
    ap.add_argument("--list", action="store_true", dest="listing",
                    help="also print every pair of the base with its B6 numbers and overlap outcomes")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return run(Path(args.csv), Path(args.out_dir), args.listing)


if __name__ == "__main__":
    sys.exit(main())
