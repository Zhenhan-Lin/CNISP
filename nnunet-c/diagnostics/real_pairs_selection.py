#!/usr/bin/env python3
"""E1a: the selection of pairs for E1b (writes selection.csv and selection_rules.txt, nothing else).

No inference, no image read or written. The selection is made from
``pairs_all.csv`` with the steps and rules of ``real_pairs_counts.py``; no rule
of ``pairs_all.csv`` changes and B6 stays suspended there.

  Base         B1, B2, B3, B4 and ISO as ``pairs_all.csv`` has them; then B5e
               (either series tilted or oblique) excludes the pair; then a pair
               without common coverage is excluded.
  Overlap      'C limited, either split': the patient has a scan among the
               stage-2 scans or in the CNISP pool, or the pair's own thick or thin
               series is a Dataset835 scan (by name, file or grid), each in
               either split.
  Dice set     the base pairs in M2 (B6 not moved, or a translation below 10 mm
               with a rotation below 2 degree). For a moved pair, E1b moves the
               thin reference by its B6 rigid transform.
  Volume set   every base pair; B6 is not needed, since a rigid move does not
               change a volume. After the E1b inference a pair leaves it if a
               structure touches the border of its image (rule recorded here,
               applied in E1b).
  Bins         3 mm, and 4-5 mm (the 4-4.5 mm and the 5 mm bins together).
  Sensitivity  the same two sets under rule 'C' as it is.

Three values as everywhere in E1a: ``yes``, ``no``, and ``undetermined`` (no
rule excludes the pair, but one could not be decided). Only ``yes`` is in a set.

Written to nnunet-c/real_pairs/ (results; git ignores the folder), never
overwritten:
  selection.csv        pair_id, patient, bin, dice_set, volume_set, dice_set_C,
                       volume_set_C; one row per pair of the pair list
  selection_rules.txt  the rules, the atlas statement, the sha256 of
                       pairs_all.csv and of the pair list, the code commit

    python3 nnunet-c/diagnostics/real_pairs_selection.py
    python3 nnunet-c/diagnostics/real_pairs_selection.py --list
    python3 nnunet-c/diagnostics/real_pairs_selection.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import io
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import real_pairs as rp  # noqa: E402

import real_pairs_alignment as alignment  # noqa: E402
import real_pairs_counts as counts  # noqa: E402
import real_pairs_tables as tables  # noqa: E402

SELECTION_CSV = "selection.csv"
RULES_TXT = "selection_rules.txt"
RULE_MAIN = counts.LIMITED_EITHER
RULE_SENSITIVITY = "C"
SEL_BINS = OrderedDict([("3 mm", ("3 mm",)), ("4-5 mm", ("4-4.5 mm", "5 mm"))])
ALL_BINS = "both bins"
MIN_PATIENTS_FOR_TEST = 6        # a two-sided Wilcoxon signed-rank test cannot reach p < 0.05 below 6
SETS = OrderedDict([              # column -> (kind, overlap rule)
    ("dice_set", ("dice", RULE_MAIN)), ("volume_set", ("volume", RULE_MAIN)),
    ("dice_set_C", ("dice", RULE_SENSITIVITY)), ("volume_set_C", ("volume", RULE_SENSITIVITY)),
])
COLUMNS = ["pair_id", "patient", "bin"] + list(SETS)
BORDER_RULE = ("after the E1b inference and before any comparison of methods, a pair leaves the volume set if a "
               "structure of the thin reference, or of the stage-1 prediction (Dataset835 fold 2, "
               "checkpoint_final) on the thick series, touches the border of its image")
# The notes real_pairs_alignment.py writes into a record, by how they begin or what they hold.
NOTE_KINDS = OrderedDict([
    ("Powell used all rounds", lambda n: n.startswith("Powell used all")),
    ("worse than the identity", lambda n: n.startswith("the registration ended at a worse correlation")),
    ("Powell from the identity", lambda n: n.startswith("stage 1 of the registration ended at a worse")),
    ("no bone centroid", lambda n: "no bone centroid" in n),
])
OTHER_NOTE = "another note"


# ── pure ─────────────────────────────────────────────────────────────
def sel_bin(rec: Dict) -> str:
    """'3 mm', '4-5 mm', or the bin of pairs_all.csv for a pair outside both ('> 6 mm')."""
    for name, members in SEL_BINS.items():
        if rec["bin"] in members:
            return name
    return rec["bin"]


def membership(rec: Dict, kind: str, rule: str) -> Tuple[str, str]:
    """(yes|no|undetermined, the first step that decides it) for one set.

    'no' as soon as a step excludes the pair; otherwise 'undetermined' when a
    step could not be decided. ``rec`` carries the outcomes of
    ``counts.prepare``."""
    steps = list(rec["_steps"].items()) + [(f"overlap '{rule}'", rec["_overlap"][rule])]
    if kind == "dice":
        reading = rec["_reading"]
        steps.append(("B6 within M2", {
            "M1": (rp.PASS, ""), "M2": (rp.PASS, ""),
            "beyond": (rp.FAIL, "moved by {:.2f} mm and {:.2f} degree".format(
                rec["reg_translation_mm"] or 0.0, rec["reg_rotation_deg"] or 0.0) if reading == "beyond" else ""),
            "": (rp.UNKNOWN, "no B6 result"),
        }[reading]))
    else:
        assert kind == "volume", kind
    for wanted, value in ((rp.FAIL, rp.NO), (rp.UNKNOWN, rp.UNKNOWN)):
        for name, (o, why) in steps:
            if o == wanted:
                return value, f"{name}: {why}" if why else name
    return rp.YES, ""


def select(recs: Sequence[Dict]) -> None:
    """Adds ``_sel_bin`` and, per set, ``_<column>`` = (value, why) to every record."""
    counts.prepare(recs)
    for r in recs:
        r["_sel_bin"] = sel_bin(r)
        for col, (kind, rule) in SETS.items():
            r[f"_{col}"] = membership(r, kind, rule)


def reporting(n_patients: int) -> str:
    return "test" if n_patients >= MIN_PATIENTS_FOR_TEST else "descriptive only"


def set_table(recs: Sequence[Dict]) -> str:
    rows = []
    for col in SETS:
        for b in tuple(SEL_BINS) + (ALL_BINS,):
            inb = [r for r in recs if (b == ALL_BINS and r["_sel_bin"] in SEL_BINS) or r["_sel_bin"] == b]
            n, p = rp.n_pairs_patients(r for r in inb if r[f"_{col}"][0] == rp.YES)
            rows.append([col, b, n, p, reporting(p) if b != ALL_BINS else "",
                         sum(r[f"_{col}"][0] == rp.UNKNOWN for r in inb)])
    return rp.table(["set", "bin", "pairs", "patients", f"reporting (test from {MIN_PATIENTS_FOR_TEST} patients)",
                     "pairs undetermined"], rows)


def note_kinds(notes: Sequence[str]) -> List[str]:
    out = []
    for n in notes:
        kinds = [k for k, is_kind in NOTE_KINDS.items() if is_kind(n)]
        out.append(kinds[0] if kinds else OTHER_NOTE)
    return out


def dice_rows(recs: Sequence[Dict], al: Dict) -> List[List]:
    rows = []
    for r in recs:
        if r["_dice_set"][0] != rp.YES:
            continue
        notes = list((al.get(r["pair_id"]) or {}).get("notes") or [])
        rows.append([r["pair_id"], r["patient"], r["_sel_bin"],
                     "not moved" if r["_reading"] == "M1" else "moved: E1b moves the thin reference",
                     f"{r['reg_translation_mm']:.2f}", f"{r['reg_rotation_deg']:.2f}",
                     r["_dice_set_C"][0], "; ".join(note_kinds(notes)) or "-", " | ".join(notes) or "-"])
    return rows


def csv_text(recs: Sequence[Dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLUMNS)
    for r in recs:
        w.writerow([r["pair_id"], r["patient"], r["_sel_bin"]] + [r[f"_{col}"][0] for col in SETS])
    return buf.getvalue()


def rule_lines(ov: Dict) -> List[str]:
    """The rules of the selection: printed with the result and written to selection_rules.txt."""
    lines = ["Base, in this order (a pair a step excludes is in no set):"]
    lines += [f"  {rid:<4} as in pairs_all.csv: {rp.RULES[rid][1]}" for rid in counts.BASE_RULES]
    lines += [f"  {sid:<4} {text}" for sid, text in counts.STEP_TEXT.items()]
    lines += [
        f"Overlap: '{RULE_MAIN}': {counts.OVERLAP_RULES[RULE_MAIN]}",
        f"Dice set (dice_set): the base pairs that pass the overlap rule and are in M2. "
        f"M1: {counts.READINGS['M1']}. M2: {counts.READINGS['M2']}. For a moved pair, E1b moves the thin "
        f"reference by its B6 rigid transform (the alignment record of the pair).",
        "Volume set (volume_set): every base pair that passes the overlap rule; B6 is not needed, since a "
        "rigid move does not change a volume.",
        f"Volume set, rule for E1b (not applied here; no inference was run): {BORDER_RULE}.",
        "Bins, by thick_slice_mm of the CSV: " + "; ".join(
            f"{name} ({' and '.join(members)} of pairs_all.csv)" for name, members in SEL_BINS.items())
        + f". A pair outside both keeps the bin of pairs_all.csv ('{rp.BIN_NONE}') and is in no set.",
        f"Sensitivity (dice_set_C, volume_set_C): the same two sets under rule '{RULE_SENSITIVITY}': "
        f"{counts.OVERLAP_RULES[RULE_SENSITIVITY]}",
        f"Reporting: a set with fewer than {MIN_PATIENTS_FOR_TEST} patients in a bin is reported descriptively, "
        f"without a test (a two-sided Wilcoxon signed-rank test cannot reach p < 0.05 below "
        f"{MIN_PATIENTS_FOR_TEST}).",
        f"Values: {rp.YES}, {rp.NO}, {rp.UNKNOWN} (no step excludes the pair, but one could not be decided). "
        f"Only '{rp.YES}' is in a set.",
        "B6 itself is unchanged: it stays suspended in pairs_all.csv with its threshold "
        f"({rp.MOVED_MM:.1f} mm, {rp.MOVED_DEG:.1f} degree).",
        f"Atlas cases: {rp.ATLAS_RECORD}.",
    ]
    statement = tables.statement(ov)
    if statement:
        lines += [f"  {part}" for part in statement.split("; test: ")[:1]] + \
                 [f"  test: {part}" for part in statement.split("; test: ")[1:]]
    return lines


def rules_text(ov: Dict, provenance: "OrderedDict[str, str]") -> str:
    out = ["E1b selection of same-session thick/thin pairs (E1a)", ""]
    out += [f"{k}: {v}" for k, v in provenance.items()]
    out += ["", "Rules", "-----"] + rule_lines(ov)
    out += ["", "Columns of selection.csv", "------------------------",
            "pair_id, patient: as in the pair list; one row per pair of the pair list",
            "bin: " + ", ".join(SEL_BINS) + f" (or '{rp.BIN_NONE}')"]
    out += [f"{col}: the {kind} set under overlap rule '{rule}'" for col, (kind, rule) in SETS.items()]
    return "\n".join(out) + "\n"


# ── run ──────────────────────────────────────────────────────────────
def code_commit() -> str:
    """The commit of the checkout, and whether the tracked code under nnunet-c/ is that commit's."""
    head = ss.git_head()
    if not head:
        return "not read (no git checkout)"
    same = subprocess.call(["git", "-C", str(ss.REPO_ROOT), "diff", "--quiet", "HEAD", "--", "nnunet-c"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    return head if same else f"{head}, with uncommitted changes under nnunet-c/"


def report(recs: Sequence[Dict], al: Dict, ov: Dict, listing: bool) -> int:
    """Print the rules, the counts and the Dice set; return the number of undetermined pair-set cases."""
    print("Rules of the selection (in the code before it ran):")
    for line in rule_lines(ov):
        print(f"  {line}")

    print("\n1. Pairs and patients per bin, for each set (a patient with pairs in both bins is counted in each, "
          f"and once under '{ALL_BINS}'):")
    print(set_table(recs))
    only_main = [r["pair_id"] for r in recs
                 if r["_volume_set"][0] == rp.YES and r["_volume_set_C"][0] != rp.YES]
    print(f"  in volume_set and not in volume_set_C (another Dataset835 scan of the patient): {len(only_main)} "
          f"pair(s)")
    val_only = [r["pair_id"] for r in recs
                if r["_overlap"][RULE_MAIN][0] == rp.FAIL and r["_overlap"]["C limited"][0] == rp.PASS
                and all(o == rp.PASS for o, _ in r["_steps"].values())]
    print(f"  base pairs this overlap rule excludes only because their own Dataset835 series is in the "
          f"validation split (rule 'C limited' of real_pairs_counts.py would keep them): {len(val_only)}"
          + (f": {', '.join(val_only)}" if val_only else ""))

    rows = dice_rows(recs, al)
    moved = sum(r[3] != "not moved" for r in rows)
    print(f"\n2. The Dice set: {len(rows)} pair(s), {moved} of them moved (E1b moves the thin reference by the "
          f"B6 rigid transform); B6 notes of the alignment record:")
    kinds = OrderedDict((k, [r for r in rows if k in r[7].split("; ")]) for k in list(NOTE_KINDS) + [OTHER_NOTE])
    print(rp.table(["B6 note", "pairs of the Dice set", "of them moved", "of them in dice_set_C"],
                   [[k, len(v), sum(r[3] != "not moved" for r in v), sum(r[6] == rp.YES for r in v)]
                    for k, v in kinds.items()]
                   + [["(no note)", sum(r[7] == "-" for r in rows),
                       sum(r[7] == "-" and r[3] != "not moved" for r in rows),
                       sum(r[7] == "-" and r[6] == rp.YES for r in rows)]]))
    print("  every pair of the Dice set:")
    print(rp.table(["pair_id", "patient", "bin", "B6", "translation mm", "rotation deg", "dice_set_C", "B6 note",
                    "the note as written"], rows) if rows else "  none")

    und = [(r, col) for r in recs for col in SETS if r[f"_{col}"][0] == rp.UNKNOWN]
    if und:
        pairs_und = OrderedDict((r["pair_id"], r) for r, _ in und)
        print(f"\nNOT DETERMINED, in no set: {len(pairs_und)} pair(s)")
        print(rp.table(["pair_id", "patient", "bin"] + list(SETS) + ["why"],
                       [[r["pair_id"], r["patient"], r["_sel_bin"]] + [r[f"_{col}"][0] for col in SETS]
                        + [next(r[f"_{col}"][1] for col in SETS if r[f"_{col}"][0] == rp.UNKNOWN)]
                        for r in pairs_und.values()]))
    if listing:
        print("\nEvery pair of the pair list (why: the first step that keeps it out of volume_set, then out of "
              "dice_set):")
        print(rp.table(["pair_id", "patient", "bin"] + list(SETS) + ["why"],
                       [[r["pair_id"], r["patient"], r["_sel_bin"]] + [r[f"_{col}"][0] for col in SETS]
                        + [r["_volume_set"][1] or r["_dice_set"][1] or "-"] for r in recs]))
    return len(und)


def run(csv_path: Path, out_dir: Path, listing: bool = False) -> int:
    pairs, inv, al, ov = tables.load_all(csv_path, out_dir)
    stored = out_dir / rp.PAIRS_CSV.name
    out_csv = rp.refuse_overwrite(out_dir / SELECTION_CSV)
    out_txt = rp.refuse_overwrite(out_dir / RULES_TXT)
    recs = counts.check_stored(pairs, inv, al, ov, stored)
    head = code_commit()
    print(f"[selection] pair list {csv_path} (sha256 {ss.sha256_file(csv_path)[:16]}), code {head}")
    print(f"[selection] {stored} ({len(recs)} rows, sha256 {ss.sha256_file(stored)[:16]}) is what the current "
          f"code makes of the series inventory, the alignment records and overlap.json (code "
          f"{ov.get('code', '?')}): checked, cell by cell")
    print("[selection] no inference, no image read or written; pairs_all.csv and its rules are unchanged\n")
    select(recs)
    n_und = report(recs, al, ov, listing)

    text = csv_text(recs)
    out_csv.write_text(text)
    provenance = OrderedDict([
        ("written", time.strftime("%Y-%m-%d %H:%M:%S %Z") + " by nnunet-c/diagnostics/real_pairs_selection.py"),
        ("code commit", head),
        ("pair list", f"{csv_path} sha256 {ss.sha256_file(csv_path)}"),
        ("pairs_all.csv", f"{stored} sha256 {ss.sha256_file(stored)}"),
        ("overlap.json", f"written by code {ov.get('code', '?')}"),
        (SELECTION_CSV, f"{out_csv} sha256 {ss.sha256_file(out_csv)} ({len(recs)} rows)"),
    ])
    out_txt.write_text(rules_text(ov, provenance))
    print(f"\n[selection] wrote {out_csv} ({len(recs)} rows; columns {', '.join(COLUMNS)})")
    print(f"[selection] wrote {out_txt}")
    if n_und:
        print(f"SELECTION: written; NOT DETERMINED for {n_und} pair-set case(s), which are in no set")
        return 2
    print("SELECTION: written; every step and rule was decided for every pair")
    return 0


# ── self-test (synthetic results in a temporary folder) ──────────────
def self_test() -> int:
    import contextlib
    import inspect
    import tempfile

    src = inspect.getsource(alignment)
    for needle in ("Powell used all", "the registration ended at a worse correlation than the identity",
                   "stage 1 of the registration ended at a worse correlation than the identity",
                   "no bone centroid"):
        assert needle in src, "real_pairs_alignment.py no longer writes the note: " + needle
    assert note_kinds([
        "Powell used all 6 rounds", "the registration ended at a worse correlation than the identity",
        "stage 1 of the registration ended at a worse correlation than the identity; the result is Powell's "
        "from the identity", "no voxel above 300 HU in the common box of a series: no bone centroid", "x",
    ]) == list(NOTE_KINDS) + [OTHER_NOTE]
    # the smallest two-sided p of a Wilcoxon signed-rank test on n pairs is 2 / 2**n
    assert 2 / 2 ** (MIN_PATIENTS_FOR_TEST - 1) > 0.05 > 2 / 2 ** MIN_PATIENTS_FOR_TEST
    assert reporting(5) == "descriptive only" and reporting(6) == "test"
    assert sel_bin({"bin": "4-4.5 mm"}) == "4-5 mm" == sel_bin({"bin": "5 mm"}) and sel_bin({"bin": "3 mm"}) == "3 mm"
    assert sel_bin({"bin": rp.BIN_NONE}) == rp.BIN_NONE

    def rec(reading="M1", steps=(), overlap_main=rp.PASS, overlap_c=rp.PASS):
        s = OrderedDict((k, (rp.PASS, "")) for k in counts.STEPS)
        s.update(steps)
        return {"_steps": s, "_reading": reading, "reg_translation_mm": 12.0, "reg_rotation_deg": 0.0,
                "_overlap": {RULE_MAIN: (overlap_main, "x"), "C": (overlap_c, "y")}}
    assert membership(rec(), "dice", RULE_MAIN) == (rp.YES, "") == membership(rec("M2"), "dice", RULE_MAIN)
    assert membership(rec("beyond"), "dice", RULE_MAIN) == (rp.NO, "B6 within M2: moved by 12.00 mm and 0.00 degree")
    assert membership(rec("beyond"), "volume", RULE_MAIN) == (rp.YES, "")
    assert membership(rec(overlap_main=rp.FAIL), "volume", RULE_MAIN) == (rp.NO, f"overlap '{RULE_MAIN}': x")
    assert membership(rec(overlap_c=rp.FAIL), "volume", RULE_MAIN)[0] == rp.YES
    assert membership(rec(overlap_c=rp.FAIL), "dice", "C") == (rp.NO, "overlap 'C': y")
    und = rec("", steps={"COV": (rp.UNKNOWN, "not HU")})
    assert membership(und, "volume", RULE_MAIN) == (rp.UNKNOWN, "COV: not HU") == membership(und, "dice", RULE_MAIN)
    und["_overlap"][RULE_MAIN] = (rp.FAIL, "x")             # a step that excludes decides, whatever is unknown
    assert membership(und, "volume", RULE_MAIN)[0] == rp.NO
    assert membership(rec("", steps={"COV": (rp.FAIL, "no common coverage")}), "dice", RULE_MAIN) == \
        (rp.NO, "COV: no common coverage")
    assert membership(rec(overlap_main=rp.UNKNOWN), "volume", RULE_MAIN)[0] == rp.UNKNOWN
    print("[self-test] membership pair by pair: a step that excludes gives 'no', an undecided one "
          "'undetermined'; the volume set does not ask for B6, the Dice set asks for M2; the B6 notes by kind; "
          "the bins; fewer than 6 patients is descriptive only: OK")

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

    notes = {"q02": ["Powell used all 6 rounds"],
             "q16": ["stage 1 of the registration ended at a worse correlation than the identity; the result is "
                     "Powell's from the identity", "no voxel above 300 HU in the common box of a series: no bone "
                     "centroid"],
             "q03": ["the registration ended at a worse correlation than the identity"]}
    with tempfile.TemporaryDirectory() as tmp:
        csv_path, out, _ = counts._fixture(Path(tmp), notes=notes)
        before = snapshot(out)
        code, text = call(csv_path, out, listing=True)
        assert code == 2, (code, text[-800:])                  # q17: its alignment failed for another reason
        after = snapshot(out)
        assert sorted(set(after) - set(before)) == [SELECTION_CSV, RULES_TXT], sorted(set(after) - set(before))
        assert all(after[k] == v for k, v in before.items()), "the selection changed a file it only reads"

        table = list(csv.DictReader(io.StringIO((out / SELECTION_CSV).read_text())))
        assert list(table[0]) == COLUMNS and len(table) == 20
        got = {t["pair_id"]: tuple(t[c] for c in COLUMNS[2:]) for t in table}
        y, n, u = rp.YES, rp.NO, rp.UNKNOWN
        # by hand, from the 20 pairs of real_pairs_counts.py: base q01 q02 q03 q04 q08 q09 q10 q11 q12 q15 q16
        # q19 q20; 'C limited, either split' excludes q09 (own thick, train) q10 (own thin, val) q11 (stage 2)
        # q12 (CNISP); 'C' also q08 (another Dataset835 scan); beyond M2: q03 q04 q19
        want = {
            "q01": ("3 mm", y, y, y, y), "q02": ("4-5 mm", y, y, y, y), "q03": ("3 mm", n, y, n, y),
            "q04": ("3 mm", n, y, n, y), "q05": ("4-5 mm", n, n, n, n), "q06": ("4-5 mm", n, n, n, n),
            "q07": ("4-5 mm", n, n, n, n), "q08": ("4-5 mm", y, y, n, n), "q09": ("4-5 mm", n, n, n, n),
            "q10": ("3 mm", n, n, n, n), "q11": ("4-5 mm", n, n, n, n), "q12": ("4-5 mm", n, n, n, n),
            "q13": ("4-5 mm", n, n, n, n), "q14": (rp.BIN_NONE, n, n, n, n), "q15": ("4-5 mm", y, y, y, y),
            "q16": ("4-5 mm", y, y, y, y), "q17": ("4-5 mm", u, u, u, u), "q18": ("4-5 mm", n, n, n, n),
            "q19": ("3 mm", n, y, n, y), "q20": ("3 mm", y, y, y, y),
        }
        assert got == want, {k: (got[k], want[k]) for k in want if got[k] != want[k]}

        lines = text.splitlines()

        def counted(col, b):
            return next(ln.split()[-5:] if b != ALL_BINS else ln.split()[-3:] for ln in lines
                        if ln.strip().startswith(col + " ") and f" {b} " in ln)
        # pairs, patients, reporting, undetermined (patients 200 q01 q02 q15; 201 q03 q04; 204 q08; 211 q16;
        # 214 q19; 215 q20)
        assert counted("dice_set", "3 mm") == ["2", "2", "descriptive", "only", "0"], counted("dice_set", "3 mm")
        assert counted("dice_set", "4-5 mm") == ["4", "3", "descriptive", "only", "1"]
        assert counted("dice_set", ALL_BINS) == ["6", "4", "1"], counted("dice_set", ALL_BINS)
        assert counted("volume_set", "3 mm")[:2] == ["5", "4"] and counted("volume_set", "4-5 mm")[:2] == ["4", "3"]
        assert counted("volume_set", ALL_BINS) == ["9", "6", "1"]
        assert counted("dice_set_C", "3 mm")[:2] == ["2", "2"] and counted("dice_set_C", "4-5 mm")[:2] == ["3", "2"]
        assert counted("dice_set_C", ALL_BINS) == ["5", "3", "1"]
        assert counted("volume_set_C", "3 mm")[:2] == ["5", "4"] and counted("volume_set_C", "4-5 mm")[:2] == ["3", "2"]
        assert counted("volume_set_C", ALL_BINS) == ["8", "5", "1"]
        assert "in volume_set and not in volume_set_C (another Dataset835 scan of the patient): 1 pair(s)" in text
        assert "validation split (rule 'C limited' of real_pairs_counts.py would keep them): 1: q10" in text
        # the Dice set: q01 q02 q08 q15 q16 q20; moved q02 (4 mm) and q20 (9.99 mm)
        assert "2. The Dice set: 6 pair(s), 2 of them moved" in text

        def note_row(kind):
            return next(ln.split()[-3:] for ln in lines if ln.strip().startswith(kind + "  "))
        assert note_row("Powell used all rounds") == ["1", "1", "1"]            # q02
        assert note_row("Powell from the identity") == ["1", "0", "1"] == note_row("no bone centroid")   # q16
        assert note_row("worse than the identity") == ["0", "0", "0"]           # q03 is not in the Dice set
        assert note_row("(no note)") == ["4", "1", "3"], note_row("(no note)")  # q01 q08 q15 q20; q08 not in _C
        row = next(ln for ln in lines if ln.strip().startswith("q16 "))
        assert "not moved" in row and "Powell from the identity; no bone centroid" in row \
            and "Powell's from the identity | no voxel above 300 HU" in row, row
        row = next(ln for ln in lines if ln.strip().startswith("q20 "))
        assert "moved: E1b moves the thin reference" in row and "9.99" in row, row
        assert "NOT DETERMINED, in no set: 1 pair(s)" in text and "COV: alignment not computed" in text
        row = [ln for ln in lines if ln.strip().startswith("q10 ")][-1]
        assert row.rstrip().endswith(f"overlap '{RULE_MAIN}': own thin series (val) in 835"), row
        assert lines[-1] == "SELECTION: written; NOT DETERMINED for 4 pair-set case(s), which are in no set"

        rules = (out / RULES_TXT).read_text()
        for needle in (
                f"code commit: {code_commit()}", f"sha256 {ss.sha256_file(csv_path)}",
                f"sha256 {ss.sha256_file(out / rp.PAIRS_CSV.name)}", f"sha256 {ss.sha256_file(out / SELECTION_CSV)}",
                rp.ATLAS_RECORD, "cnisp: 6 atlas cases (3 scans)", "test: 25 atlas cases (25 scans)",
                f"Overlap: '{RULE_MAIN}'", "each in either split", BORDER_RULE, "3 mm (3 mm of pairs_all.csv); "
                "4-5 mm (4-4.5 mm and 5 mm of pairs_all.csv)", "fewer than 6 patients in a bin",
                "translation below 10 mm with a rotation below 2 degree", "B5e  here it EXCLUDES the pair",
                "moves the thin reference by its B6 rigid transform", "dice_set_C: the dice set under overlap "
                "rule 'C'"):
            assert needle in rules, needle
        assert all(ln in text for ln in ("  " + x for x in rule_lines(ss.load_json(out / rp.OVERLAP_JSON.name))))
        print("[self-test] 20 synthetic pairs: the four sets of every pair, pairs and patients per bin, the B6 "
              "notes of the Dice set and the rules file against values worked out by hand; only selection.csv "
              "and selection_rules.txt are written, every other file is unchanged: OK")

        # nothing is overwritten
        kept = snapshot(out)
        code, msg = call(csv_path, out)
        assert code is None and "refusing to overwrite" in msg and snapshot(out) == kept, msg
        # a pairs_all.csv that is not what the current results give: nothing is written
        (out / SELECTION_CSV).unlink()
        (out / RULES_TXT).unlink()
        stored = out / rp.PAIRS_CSV.name
        stored.write_text(stored.read_text().replace("thin series (val)", ""))
        code, msg = call(csv_path, out)
        assert code is None and "is not what the current code makes" in msg, msg
        assert not (out / SELECTION_CSV).exists() and not (out / RULES_TXT).exists()
        print("[self-test] an existing selection is not overwritten; a pairs_all.csv that differs from what the "
              "current results give stops the selection before anything is written: OK")

    print("SELF-TEST PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(rp.PAIR_CSV), help="the pair list (default: %(default)s)")
    ap.add_argument("--out-dir", default=str(rp.OUT_DIR),
                    help="where pairs_all.csv and the results it was made from are, and where selection.csv and "
                         "selection_rules.txt are written (default: %(default)s)")
    ap.add_argument("--list", action="store_true", dest="listing",
                    help="also print every pair with its four values and the first step that keeps it out")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return run(Path(args.csv), Path(args.out_dir), args.listing)


if __name__ == "__main__":
    sys.exit(main())
