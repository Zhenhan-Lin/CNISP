#!/usr/bin/env python3
"""Mask index of the regenerated comparison (part C1), and the check of its table.

The paper's table is built by simulation/evaluation/build_metrics.py from
comparison/viz/evaluation__thick/mask_index.json. This script derives a NEW
index from it:

    "nnUNet", "CNISP", "Oracle"   unchanged entries
    "Cascade UNet", "Proposed"    only pred_path changed: the same file name in
                                  the control's regenerated folder
                                  (nnunet-c/predictions/<name>__best/fold_<f>[_subset])
    "Single-stage"                (--with-single-stage) the "Cascade UNet"
                                  entries with only arm and pred_path changed

Every other key (case, step, mode, eff_res, gt_path, schemes, offsets) is the
paper's. With ``--selection subset`` every arm is restricted to the subset's
pairs. The index and the CSV that nnunet-c/run_build_regenerated_table.sh then
builds from it are written beside metrics_long.csv under new names;
mask_index.json and metrics_long.csv are read, never written.

It refuses
  * an arm of B or C without a complete provenance.json, with other pairs than
    the table's, with a prediction older than its checkpoint, or whose
    checkpoint_best.pth is no longer the file the predictions were made with;
  * an arm (B, C, Single-stage) without a PASS record of the alignment check for
    exactly the prediction files that are there now. An arm of Task D2 (--trainer)
    is not asked for that record (decision of 2026-12-30): in its place every one
    of its predictions must be on the grid of D1's prediction of the same case and
    step (shape and affine equal), counted as the prediction launcher counts it.

    build     derive and write the index and its record (commit, provenance files)
    assemble  (--with-single-stage only) write the new CSV without computing the
              other arms again: only the "Single-stage" rows are computed; the
              rows of every other arm are copied, as text, from the table of the
              same fold and selection without the single stage
              (metrics_long_regenerated_fold<f>_<selection>.csv), whose path and
              sha256 the record holds. It refuses when an expected (arm, case,
              step, structure) row is missing or doubled there, when that table
              was built from other prediction files, or when one of three
              observations per reused arm, computed again with the current code,
              differs from the file by more than 1e-9.
    check     after the CSV is written: the rows of the unchanged arms in the new
              CSV against the paper's metrics_long.csv, and the pairs per arm

    python3 nnunet-c/scripts/build_regenerated_index.py build --fold 0 --selection all
    python3 nnunet-c/scripts/build_regenerated_index.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diagnostics"))
from lib import single_stage as ss  # noqa: E402
from lib import stage2_regen as rg  # noqa: E402

Key = Tuple[str, int]


def key_of(e: Dict) -> Key:
    return (str(e.get("case")), int(e.get("step", -1)))


def derive_index(paper_index: Sequence[Dict], keep: Optional[Set[Key]],
                 redirect: Dict[str, Tuple[Path, Path]],
                 single: Optional[Tuple[str, str, Path]] = None) -> List[Dict]:
    """``keep``: the (case, step) pairs of the table (None: every entry).
    ``redirect``: arm -> (old prediction folder, new prediction folder).
    ``single``: (arm to copy from, new arm label, D1's prediction folder)."""
    arms = {str(e.get("arm")) for e in paper_index}
    for a in redirect:
        if a not in arms:
            raise ss.Stop(f"the paper's index has no arm {a!r}")
    if single and (single[1] in arms or single[0] not in arms):
        raise ss.Stop(f"arm label {single[1]!r} is already used in the paper's index, or "
                      f"{single[0]!r} is not in it")
    out: List[Dict] = []
    seen = set()
    for e in paper_index:
        k, arm = key_of(e), str(e.get("arm"))
        if keep is not None and k not in keep:
            continue
        if (arm, k, e.get("mode")) in seen:
            raise ss.Stop(f"the paper's index has {k} twice for arm {arm!r}")
        seen.add((arm, k, e.get("mode")))
        new = dict(e)
        if arm in redirect:
            old_dir, new_dir = redirect[arm]
            old = Path(e["pred_path"])
            if old.resolve().parent != Path(old_dir).resolve():
                raise ss.Stop(f"{k}: the paper's prediction of {arm!r}, {old}, is not in {old_dir}")
            new["pred_path"] = str(Path(new_dir) / old.name)
        out.append(new)
        if single and arm == single[0]:
            out.append(dict(e, arm=single[1], pred_path=str(Path(single[2]) / Path(e["pred_path"]).name)))
    if keep is not None:
        for a in list(redirect) + ([single[0]] if single else []):
            have = {key_of(e) for e in out if e["arm"] == a}
            if have != set(keep):
                raise ss.Stop(f"arm {a!r} has {len(have)} of the table's {len(keep)} pairs in the paper's index")
    return out


def check_derivation(paper_index: Sequence[Dict], derived: Sequence[Dict], redirect_arms: Sequence[str],
                     single_arm: Optional[str], from_arm: Optional[str]) -> None:
    """Every derived entry equals a paper entry in every key but the allowed ones."""
    by = {(str(e["arm"]), key_of(e), e.get("mode")): e for e in paper_index}
    for d in derived:
        arm = str(d["arm"])
        src_arm = from_arm if arm == single_arm else arm
        p = by.get((src_arm, key_of(d), d.get("mode")))
        if p is None:
            raise ss.Stop(f"derived entry {arm!r} {key_of(d)} has no entry in the paper's index")
        diff = sorted(k for k in set(p) | set(d) if p.get(k) != d.get(k))
        allowed = ["arm", "pred_path"] if arm == single_arm else (["pred_path"] if arm in redirect_arms else [])
        if diff != allowed:
            raise ss.Stop(f"derived entry {arm!r} {key_of(d)} differs from the paper's in {diff}, "
                          f"not exactly in {allowed}")


def compare_unchanged(new_rows, paper_rows, arms: Sequence[str], metrics: Sequence[str],
                      atol: float = 1e-9) -> Tuple[int, List[str]]:
    """Rows (dicts) of the unchanged arms: every row of the new table must be in
    the paper's with the same values. -> (rows compared, differences)."""
    idx = {(str(r["case"]), str(r["arm"]), int(r["step"]), str(r["mode"]), str(r["structure"])): r
           for r in paper_rows if str(r["arm"]) in arms}
    n, diffs = 0, []
    for r in new_rows:
        if str(r["arm"]) not in arms:
            continue
        k = (str(r["case"]), str(r["arm"]), int(r["step"]), str(r["mode"]), str(r["structure"]))
        p = idx.get(k)
        if p is None:
            diffs.append(f"{k}: not in the paper's table")
            continue
        n += 1
        for m in metrics:
            a, b = float(r[m]), float(p[m])
            if (math.isnan(a) != math.isnan(b)) or (not math.isnan(a) and abs(a - b) > atol):
                diffs.append(f"{k} {m}: paper {b!r}, now {a!r}")
    return n, diffs


# ── reusing the rows of a table that exists (assemble) ───────────────
REUSE_ATOL = 1e-9
N_RECOMPUTED = 3                      # observations per reused arm computed again with the current code
ROW_KEY = ("arm", "case", "step", "mode")


def obs_key(e: Dict) -> Tuple[str, str, int, str]:
    return (str(e["arm"]), str(e["case"]), int(e["step"]), str(e["mode"]))


def reuse_problems(expected: Sequence[Tuple[str, str, int, str]], rows: Sequence[Dict],
                   structures: Sequence[str]) -> List[str]:
    """``expected``: the (arm, case, step, mode) of every reused index entry;
    ``rows``: the rows of the table they are taken from. Every expected
    observation must have each structure exactly once, and the table must hold
    no other observation of these arms."""
    count: Dict[Tuple, int] = {}
    for r in rows:
        k = obs_key(r) + (str(r["structure"]),)
        count[k] = count.get(k, 0) + 1
    want, out = set(expected), []
    if len(want) != len(expected):
        out.append("the index names an observation twice")
    for k in sorted(want):
        for s in structures:
            n = count.get(k + (s,), 0)
            if n != 1:
                out.append(f"{k + (s,)}: {'missing' if n == 0 else f'{n} rows'}")
    arms = {k[0] for k in want}
    extra = sorted({k[:4] for k in count if k[0] in arms and k[:4] not in want})
    if extra:
        out.append(f"{len(extra)} observation(s) of the reused arms are not in the index, e.g. {extra[:3]}")
    odd = sorted({k[4] for k in count if k[:4] in want} - set(structures))
    if odd:
        out.append(f"structures {odd} are not {list(structures)}")
    return out


def pick_recomputed(entries: Sequence[Dict], n: int = N_RECOMPUTED) -> List[Dict]:
    """Per arm: the first, the middle and the last entry in (case, step) order."""
    by_arm: Dict[str, List[Dict]] = {}
    for e in entries:
        by_arm.setdefault(str(e["arm"]), []).append(e)
    out = []
    for arm in sorted(by_arm):
        es = sorted(by_arm[arm], key=lambda e: (str(e["case"]), int(e["step"])))
        idx = sorted({round(i * (len(es) - 1) / max(n - 1, 1)) for i in range(n)}) if es else []
        out += [es[i] for i in idx]
    return out


def value_differences(new_rows: Sequence[Dict], file_rows: Sequence[Dict], columns: Sequence[str],
                      atol: float = REUSE_ATOL) -> List[str]:
    """Rows computed now against the rows of the file (values of the file are text)."""
    idx = {obs_key(r) + (str(r["structure"]),): r for r in file_rows}
    out = []
    for r in new_rows:
        k = obs_key(r) + (str(r["structure"]),)
        f = idx.get(k)
        if f is None:
            out.append(f"{k}: not in the file")
            continue
        for c in columns:
            try:
                a, b = float(r[c]), float(f[c]) if str(f[c]) != "" else float("nan")
            except (TypeError, ValueError):
                if str(r[c]) != str(f[c]):
                    out.append(f"{k} {c}: file {f[c]!r}, now {r[c]!r}")
                continue
            if (math.isnan(a) != math.isnan(b)) or (not math.isnan(a) and abs(a - b) > atol):
                out.append(f"{k} {c}: file {b!r}, now {a!r} (difference {a - b:+.3e})")
    return out


# ── the disk ─────────────────────────────────────────────────────────
def gate_arm(control: str, env: Dict[str, str], fold, selection: str, cids: Sequence[str]) -> Dict:
    """provenance.json and the alignment record of one regenerated arm."""
    import check_stage2_alignment as csa
    import regenerate_stage2 as rs
    names = rg.run_names(control, env, fold, selection)
    arm, pred, prov_p = names["R_ARM"], Path(names["R_PRED_DIR"]), Path(names["R_PROVENANCE"])
    if not prov_p.is_file():
        raise ss.Stop(f"arm {arm!r}: no {prov_p}. Its predictions were not made by "
                      f"nnunet-c/run_regenerate_stage2.sh {control} {fold} {selection}.")
    ck = Path(names["R_FOLD_DIR"]) / rg.EVAL_CHK
    bad = rs.verify_provenance(ss.load_json(prov_p), pred, cids, ck.stat().st_mtime if ck.is_file() else None,
                               ss.sha256_file(ck) if ck.is_file() else "missing", rs.pred_mtimes(pred))
    rec_p = Path(names["R_ALIGNMENT_JSON"])
    sha = {c: (ss.sha256_file(pred / f"{c}.nii.gz") if (pred / f"{c}.nii.gz").is_file() else None) for c in cids}
    bad += csa.verify_record(ss.load_json(rec_p) if rec_p.is_file() else None, rec_p, sha)
    if bad:
        raise ss.Stop(f"arm {arm!r} ({pred}) is not read:\n" + "\n".join(f"      - {b}" for b in bad))
    print(f"[table] {arm!r}: {len(cids)} pairs, provenance complete ({rg.EVAL_CHK} as it is now), "
          f"alignment PASS: {pred}")
    return {"file": str(prov_p), "sha256": ss.sha256_file(prov_p), "pred_dir": str(pred),
            "alignment": str(rec_p), "checkpoint_sha256": ss.load_json(prov_p)["checkpoint"]["sha256"]}


def gate_single(fold, selection: str, cids: Sequence[str], d1_root=None) -> Dict:
    import check_stage2_alignment as csa
    names = ss.run_names(fold, selection)
    pred, rec_p = Path(names["S_PRED_DIR"]), Path(names["S_ALIGNMENT_JSON"])
    run_rec, prov = Path(names["S_RUN_RECORD"]), pred / "prediction_provenance.json"
    bad = [f"no {p}" for p in (run_rec, prov) if not p.is_file()]
    key, how = "alignment", "alignment PASS"
    if ss.S_BASE_TABLE:
        # Task D2 (decision of 2026-12-30): no alignment record is asked of an arm of D2. Every one
        # of its predictions must be on the grid of D1's prediction of the same case and step, by
        # the count of the prediction launcher (one copy of the rule); rec_p is D1's folder here.
        import select_single_stage_cases as sel
        key, how, rec_p = "grid_of", "on the grid of D1's predictions", Path(d1_root) / pred.name
        if sel.count_predictions(Path(names["S_MAP"]), pred, rec_p):
            bad.append(f"not every prediction is there and on the grid of D1's prediction in {rec_p}")
    else:
        sha = {c: (ss.sha256_file(pred / f"{c}.nii.gz") if (pred / f"{c}.nii.gz").is_file() else None) for c in cids}
        bad += csa.verify_record(ss.load_json(rec_p) if rec_p.is_file() else None, rec_p, sha)
    if bad:
        raise ss.Stop(f"arm {ss.S_ARM!r} ({pred}) is not read:\n" + "\n".join(f"      - {b}" for b in bad))
    print(f"[table] {ss.S_ARM!r}: {len(cids)} pairs, {how}: {pred}")
    return {"file": str(run_rec), "sha256": ss.sha256_file(run_rec), "pred_dir": str(pred),
            key: str(rec_p), "prediction_provenance": str(prov)}


def run_build(args) -> int:
    import regenerate_stage2 as rs
    paper_index_p, paper_csv = Path(args.mask_index), Path(args.metrics_csv)
    t = rg.table_names(paper_csv, args.fold, args.selection, args.with_single_stage)
    for f in (t["index"], t["csv"], t["record"]):
        if f.resolve() in (paper_index_p.resolve(), paper_csv.resolve()):
            raise ss.Stop(f"{f} is a file of the paper's table")
        ss.refuse_overwrite(f)
    paper_index = ss.load_json(paper_index_p)
    redirect, prov, keys = {}, {}, None
    for control in rg.CONTROLS:
        env = ss.corrector_env(control, args.config)
        pairs = rs.sel.select_pairs(rg.stage2_pairs(paper_index, control, env, args.fold), args.selection)
        k = {(p["case"], p["step"]) for p in pairs}
        if keys is not None and k != keys:
            raise ss.Stop(f"the arms of B and C do not have the same {args.selection} pairs in the paper's index")
        keys = k
        names = rg.run_names(control, env, args.fold, args.selection)
        prov[names["R_ARM"]] = gate_arm(control, env, args.fold, args.selection, [p["case_id"] for p in pairs])
        redirect[names["R_ARM"]] = (Path(names["R_OLD_PRED_DIR"]), Path(names["R_PRED_DIR"]))
        if control == ss.B_CONTROL:
            b_cids = [p["case_id"] for p in pairs]
    single = None
    if args.with_single_stage:
        prov[ss.S_ARM] = gate_single(args.fold, args.selection, b_cids, args.d1_root)
        single = (rg.arm_of(ss.B_CONTROL), ss.S_ARM, Path(ss.run_names(args.fold, args.selection)["S_PRED_DIR"]))
    derived = derive_index(paper_index, keys if args.selection != "all" else None, redirect, single)
    check_derivation(paper_index, derived, list(redirect), ss.S_ARM if single else None,
                     single[0] if single else None)
    if single and ss.S_BASE_TABLE:
        # Task D2: the single-stage arms the copied table already holds, as its index has them
        have = {e["arm"] for e in derived}
        derived += [e for e in ss.load_json(reuse_source(args)["index"]) if e["arm"] not in have]
    gone = [e["pred_path"] for e in derived if e["arm"] in list(redirect) + [ss.S_ARM]
            and not Path(e["pred_path"]).is_file()]
    if gone:
        raise ss.Stop(f"{len(gone)} new prediction(s) are missing, e.g. {gone[:3]}")
    counts: Dict[str, int] = {}
    for e in derived:
        counts[e["arm"]] = counts.get(e["arm"], 0) + 1
    with open(t["index"], "x") as f:
        json.dump(derived, f, indent=1)
    with open(t["record"], "x") as f:
        json.dump({"index": str(t["index"]), "csv": str(t["csv"]), "fold": str(args.fold),
                   "selection": args.selection, "with_single_stage": bool(args.with_single_stage),
                   "paper_mask_index": str(paper_index_p), "paper_mask_index_sha256": ss.sha256_file(paper_index_p),
                   "entries_per_arm": counts, "redirected_arms": sorted(redirect), "provenance": prov,
                   "reused_rows": reuse_source(args) if args.with_single_stage else None,
                   "checkpoint": rg.EVAL_CHK, "git_head": ss.git_head(),
                   "created": time.strftime("%Y-%m-%d %H:%M:%S %Z")}, f, indent=1)
    print(f"[table] entries per arm: {counts}")
    print(f"[table] index  -> {t['index']}")
    print(f"[table] record -> {t['record']}")
    print(f"INDEX={t['index']}")
    print(f"CSV={t['csv']}")
    return 0


def reuse_source(args) -> Dict:
    """The table whose rows `assemble` copies: the one of the same fold and
    selection without the single stage (Task D2: the one ss.S_BASE_TABLE names, which
    holds D1). It must exist, with its index and record, and must have been built
    from the regenerated predictions that are there now."""
    src = rg.table_names(args.metrics_csv, args.fold, args.selection, ss.S_BASE_TABLE)
    missing = [str(src[k]) for k in ("csv", "index", "record") if not src[k].is_file()]
    if missing:
        raise ss.Stop("the table the other rows are copied from is not there:\n      " + "\n      ".join(missing)
                      + f"\n      Build it first: bash nnunet-c/run_build_regenerated_table.sh {args.fold} "
                        f"{args.selection}" + (" with_single_stage" if ss.S_BASE_TABLE else ""))
    return {"csv": str(src["csv"]), "sha256": ss.sha256_file(src["csv"]),
            "index": str(src["index"]), "index_sha256": ss.sha256_file(src["index"]),
            "record": str(src["record"]), "record_sha256": ss.sha256_file(src["record"])}


def run_assemble(args) -> int:
    import csv
    import io
    if not args.with_single_stage:
        raise ss.Stop("assemble is for --with-single-stage; the table without it is computed by build_metrics.py")
    t = rg.table_names(args.metrics_csv, args.fold, args.selection, True)
    ss.refuse_overwrite(t["csv"])
    for k in ("index", "record"):
        if not t[k].is_file():
            raise ss.Stop(f"no {t[k]}: run build first")
    rec, index = ss.load_json(t["record"]), ss.load_json(t["index"])
    src = rec.get("reused_rows")
    if not src:
        raise ss.Stop(f"{t['record']} names no table to take rows from (it was written by an older build): "
                      f"move the index and the record away and run build again")
    now = reuse_source(args)
    changed = [k for k in ("sha256", "index_sha256", "record_sha256") if now[k] != src[k]]
    if changed:
        raise ss.Stop(f"{src['csv']} or its index or record changed since build ({changed})")
    src_rec, src_index = ss.load_json(src["record"]), ss.load_json(src["index"])
    single = [e for e in index if e["arm"] == ss.S_ARM]
    reused = [e for e in index if e["arm"] != ss.S_ARM]
    if not single:
        raise ss.Stop(f"{t['index']} has no entry of arm {ss.S_ARM!r}")
    # the same prediction files: the entries, and the provenance of the regenerated arms
    if sorted(json.dumps(e, sort_keys=True) for e in reused) != sorted(json.dumps(e, sort_keys=True) for e in src_index):
        raise ss.Stop(f"the entries of the reused arms in {t['index']} are not the entries of {src['index']}")
    for arm in rec["redirected_arms"]:
        a, b = rec["provenance"][arm], (src_rec.get("provenance") or {}).get(arm) or {}
        if a.get("sha256") != b.get("sha256") or a.get("checkpoint_sha256") != b.get("checkpoint_sha256"):
            raise ss.Stop(f"arm {arm!r}: {src['csv']} was built from predictions with another provenance.json "
                          f"or checkpoint than the ones there now")
    metrics = ss.import_evaluation("metrics")
    structures = list(metrics.STRUCTURES)
    with open(src["csv"], newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        lines = [row for row in reader]
    rows = [dict(zip(header, row)) for row in lines]
    bad = reuse_problems([obs_key(e) for e in reused], rows, structures)
    if bad:
        raise ss.Stop(f"{src['csv']} cannot be reused:\n" + "\n".join(f"      - {b}" for b in bad[:20])
                      + (f"\n      ... {len(bad) - 20} more" if len(bad) > 20 else ""))
    print(f"[table] reused: {len(rows)} rows of {len(reused)} observations from {src['csv']} "
          f"(sha256 {src['sha256'][:16]}..)")
    picked = pick_recomputed(reused)
    print(f"[table] computing {len(picked)} reused observations again with the current code "
          f"({N_RECOMPUTED} per arm: first, middle, last in (case, step) order)")
    again = metrics.build_metrics_table(picked, progress=True)
    if list(again.columns) != header:
        raise ss.Stop(f"the columns computed now {list(again.columns)} are not those of {src['csv']} {header}")
    value_cols = [c for c in header if c not in ROW_KEY + ("structure",)]
    diffs = value_differences(again.to_dict("records"), rows, value_cols)
    if diffs:
        for d in diffs[:10]:
            print(f"  DIFFERS  {d}")
        raise ss.Stop(f"{len(diffs)} value(s) computed now differ from {src['csv']} by more than {REUSE_ATOL:g}: "
                      f"its rows are not reused. Nothing was written.")
    print(f"[table] {len(again)} rows computed again equal the file within {REUSE_ATOL:g} on {value_cols}")
    print(f"[table] computing arm {ss.S_ARM!r}: {len(single)} observations")
    new = metrics.build_metrics_table(single, progress=True)
    if list(new.columns) != header:
        raise ss.Stop(f"the columns of the new rows {list(new.columns)} are not those of {src['csv']} {header}")
    bad = reuse_problems([obs_key(e) for e in single], new.astype({"case": str}).to_dict("records"), structures)
    if bad:
        raise ss.Stop(f"the rows of arm {ss.S_ARM!r} are not complete: {bad[:5]}")
    print(f"[table] arm {ss.S_ARM!r}: {len(new)} rows = {len(single)} observations x {len(structures)} "
          f"structures; empty values in them: {int(new.isna().to_numpy().sum())}")
    buf = io.StringIO()
    new.to_csv(buf, index=False, header=False)
    with open(t["csv"], "x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(lines)
        f.write(buf.getvalue())
    print(f"[table] {t['csv']}: {len(lines)} rows copied + {len(new)} rows of arm {ss.S_ARM!r}")
    return 0


def run_check(args) -> int:
    import pandas as pd
    t = rg.table_names(args.metrics_csv, args.fold, args.selection, args.with_single_stage)
    if not t["csv"].is_file():
        raise ss.Stop(f"no {t['csv']} yet")
    new, paper = pd.read_csv(t["csv"], dtype={"case": str}), pd.read_csv(args.metrics_csv, dtype={"case": str})
    rec = ss.load_json(t["record"])
    changed = set(rec["redirected_arms"]) | (set(ss.S_ARMS) if rec["with_single_stage"] else set())
    unchanged = sorted(set(new["arm"].astype(str)) - changed)
    metrics = [c for c in ("dice", "vol_pred", "vol_gt", "assd", "hd95", "signed_pct") if c in new.columns]
    n, diffs = compare_unchanged(new.to_dict("records"), paper.to_dict("records"), unchanged, metrics)
    print(f"[table] {t['csv']}")
    print(f"[table] built at commit {rec.get('git_head')} from:")
    for a, pr in rec["provenance"].items():
        print(f"          {a}: {pr['file']}")
    per = new.drop_duplicates(["case", "arm", "step"]).groupby("arm").size().to_dict()
    print(f"[table] (case, step) pairs per arm: {per}")
    print(f"[table] unchanged arms {unchanged}: {n} rows compared with the paper's metrics_long.csv on {metrics}")
    if diffs:
        for d in diffs[:10]:
            print(f"  DIFFERS  {d}")
        raise ss.Stop(f"{len(diffs)} value(s) of the unchanged arms differ from the paper's table. Nothing is "
                      f"corrected here; the new table is not the paper's for these arms.")
    print("[table] every row of the unchanged arms equals the paper's")
    return 0


def _selftest() -> int:
    print("  (the STOP lines below are the refusals being tested)")
    arms = rg.arm_labels()
    N, B, C, K, O = (arms[k] for k in ("ARM_NNUNET", "ARM_CASCADE", "ARM_PROPOSED", "ARM_CNISP", "ARM_ORACLE"))
    old_b, old_c = Path("/x/predictions/B/fold_0"), Path("/x/predictions/C/fold_0")
    new_b, new_c, s_dir = Path("/x/predictions/B__best/fold_0"), Path("/x/predictions/C__best/fold_0"), Path("/x/S/fold_0")
    index = []
    for case in ("a", "b"):
        for step in (3, 6, 9):
            base = {"case": case, "step": step, "mode": "thick", "eff_res": 0.6 * step,
                    "gt_path": f"/gt/{case}.nii.gz", "gt_scheme": "labelfusion", "pred_scheme": "nnunet",
                    "offset_gt": 1000}
            index.append(dict(base, arm=N, pred_path=f"/nn/step{step}/{case}.nii.gz"))
            index.append(dict(base, arm=K, pred_path=f"/cnisp/step{step}/{case}.nii.gz"))
            index.append(dict(base, arm=O, pred_path=f"/oracle/step{step}/{case}.nii.gz"))
            index.append(dict(base, arm=B, pred_path=str(old_b / f"corr_{case}_step{step:02d}.nii.gz")))
            index.append(dict(base, arm=C, pred_path=str(old_c / f"corr_{case}_step{step:02d}.nii.gz")))
    before = json.dumps(index, sort_keys=True)
    red = {B: (old_b, new_b), C: (old_c, new_c)}
    d = derive_index(index, None, red)
    check_derivation(index, d, [B, C], None, None)
    assert len(d) == len(index) and json.dumps(index, sort_keys=True) == before
    assert all(e == p for e, p in zip(d, index) if e["arm"] in (N, K, O))
    assert all(Path(e["pred_path"]).parent == new_b for e in d if e["arm"] == B)
    assert all(Path(e["pred_path"]).parent == new_c and Path(e["pred_path"]).name == Path(p["pred_path"]).name
               for e, p in zip(d, index) if e["arm"] == C)
    print(f"  ok    all pairs: {N!r}, {K!r}, {O!r} unchanged; {B!r} and {C!r} differ in pred_path only (same "
          f"file name, new folder); the paper's entries untouched in memory")
    keep = {("a", 6), ("b", 9)}
    d = derive_index(index, keep, red, (B, ss.S_ARM, s_dir))
    check_derivation(index, d, [B, C], ss.S_ARM, B)
    assert {key_of(e) for e in d} == keep and len(d) == 12
    s = [e for e in d if e["arm"] == ss.S_ARM]
    assert len(s) == 2 and s[0]["pred_path"] == str(s_dir / "corr_a_step06.nii.gz") and s[0]["gt_path"] == "/gt/a.nii.gz"
    print(f"  ok    subset + {ss.S_ARM!r}: every arm restricted to the subset's pairs; {ss.S_ARM!r} is the "
          f"{B!r} entry with arm and pred_path changed, 6 arms x 2 pairs = 12 entries")
    for bad, why in (
        (lambda: derive_index(index, None, {B: (Path("/elsewhere"), new_b)}), "a paper prediction outside the old folder"),
        (lambda: derive_index(index, None, {"Other": (old_b, new_b)}), "an arm the paper lacks"),
        (lambda: derive_index(index, None, red, (B, N, s_dir)), "an arm label already in use"),
        (lambda: derive_index(index + [dict(index[3])], None, red), "a duplicated paper entry"),
        (lambda: derive_index(index, {("a", 6), ("z", 3)}, red), "a pair the paper lacks"),
        (lambda: check_derivation(index, [dict(d[0], eff_res=1.0)], [B, C], ss.S_ARM, B), "a changed key in an unchanged arm"),
        (lambda: check_derivation(index, [dict(e, gt_path="/other") if e["arm"] == B else e for e in d], [B, C], ss.S_ARM, B),
         "a second changed key in a redirected arm"),
    ):
        try:
            bad()
            raise AssertionError(f"accepted: {why}")
        except SystemExit:
            pass
    print("  ok    stops: a paper prediction outside the old folder, an arm the paper lacks, an arm label "
          "already in use, a duplicated entry, a pair the paper lacks, any other changed key")
    rows = [{"case": "a", "arm": N, "step": 3, "mode": "thick", "structure": "Globe", "dice": 0.9, "assd": float("nan")},
            {"case": "a", "arm": B, "step": 3, "mode": "thick", "structure": "Globe", "dice": 0.8, "assd": 1.0}]
    new_rows = [dict(rows[0]), dict(rows[1], dice=0.7)]
    n, diffs = compare_unchanged(new_rows, rows, [N], ["dice", "assd"])
    assert n == 1 and diffs == []
    n, diffs = compare_unchanged([dict(rows[0], dice=0.9001)], rows, [N], ["dice", "assd"])
    assert len(diffs) == 1
    n, diffs = compare_unchanged([dict(rows[0], assd=1.0)], rows, [N], ["dice", "assd"])
    assert len(diffs) == 1
    n, diffs = compare_unchanged([dict(rows[0], step=6)], rows, [N], ["dice"])
    assert n == 0 and len(diffs) == 1
    print("  ok    after build_metrics.py: rows of the unchanged arms must equal the paper's (NaN equals NaN; a "
          "changed value, or a row the paper lacks, is reported); the regenerated arms are not compared here")
    S = ["Globe", "Fat"]
    obs = [("B", "a", 3, "thick"), ("B", "a", 6, "thick"), ("N", "a", 3, "thick")]
    full = [{"arm": k[0], "case": k[1], "step": str(k[2]), "mode": k[3], "structure": s, "dice": "0.5", "assd": ""}
            for k in obs for s in S]
    assert reuse_problems(obs, full, S) == []
    assert len(reuse_problems(obs, full[1:], S)) == 1 and "missing" in reuse_problems(obs, full[1:], S)[0]
    assert "2 rows" in reuse_problems(obs, full + [full[0]], S)[0]
    assert "not in the index" in reuse_problems(obs[:2], full[:4] + [dict(full[0], step="9")], S)[0]
    assert reuse_problems(obs[:2], full, S) == []                      # rows of an arm that is not reused do not count
    assert "structures" in reuse_problems(obs, full + [dict(full[0], structure="Lens")], S)[0]
    assert "twice" in reuse_problems(obs + obs[:1], full, S)[0]
    ents = [{"arm": a, "case": c, "step": s} for a in ("B", "N") for c in ("a", "b") for s in (3, 6, 9)]
    got = pick_recomputed(ents)
    assert [(e["arm"], e["case"], e["step"]) for e in got] == [
        ("B", "a", 3), ("B", "a", 9), ("B", "b", 9), ("N", "a", 3), ("N", "a", 9), ("N", "b", 9)], got
    assert len(pick_recomputed(ents[:2])) == 2 and len(pick_recomputed(ents[:1])) == 1
    now = [{"arm": "B", "case": "a", "step": 3, "mode": "thick", "structure": "Globe", "dice": 0.5, "assd": float("nan")}]
    assert value_differences(now, full, ["dice", "assd"]) == []        # an empty cell of the file is NaN
    assert len(value_differences([dict(now[0], dice=0.5 + 2e-9)], full, ["dice", "assd"])) == 1
    assert value_differences([dict(now[0], dice=0.5 + 5e-10)], full, ["dice", "assd"]) == []
    assert len(value_differences([dict(now[0], assd=1.0)], full, ["dice", "assd"])) == 1
    assert "not in the file" in value_differences([dict(now[0], step=7)], full, ["dice"])[0]
    print("  ok    assemble: a missing or doubled (arm, case, step, structure) row, an observation the index "
          "lacks or another structure stops the reuse; three observations per reused arm (first, middle, last) are "
          "computed again; a value further than 1e-9 from the file is reported (an empty cell equals NaN)")
    print("REGENERATED INDEX SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", choices=("build", "assemble", "check"))
    ap.add_argument("--fold", default="0")
    ap.add_argument("--selection", choices=ss.SELECTIONS)
    ap.add_argument("--with-single-stage", action="store_true")
    ap.add_argument("--trainer", default=None,
                    help="Task D2, with --with-single-stage: one of lib.single_stage.S_VARIANTS; its arm is "
                         "added to the table that holds D1, under a new name")
    ap.add_argument("--config", default=None)
    ap.add_argument("--mask-index", default=str(ss.PAPER_MASK_INDEX))
    ap.add_argument("--metrics-csv", default=str(ss.PAPER_METRICS_CSV))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _selftest()
    if not args.what or not args.selection:
        ap.error("say build|assemble|check with --selection")
    args.d1_root = ss.s_prediction_root()      # D1's, before a trainer of D2 is named
    ss.use_trainer(args.trainer)
    return {"build": run_build, "assemble": run_assemble, "check": run_check}[args.what](args)


if __name__ == "__main__":
    sys.exit(main())
