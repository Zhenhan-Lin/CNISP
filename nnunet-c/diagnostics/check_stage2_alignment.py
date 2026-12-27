#!/usr/bin/env python3
"""Grid alignment of a new prediction folder (Task D1 part G; part E of the
regeneration task). Runs on every new prediction of a run BEFORE any metric is
read: the evaluation launchers and the new table refuse to start without its
PASS record for exactly the prediction files that are in the folder now.

    --arm S   the single-stage predictions; reference: B's NEW predictions of
              the same fold and selection
    --arm B   B's regenerated predictions ("Cascade UNet"); reference: B's old
    --arm C   C's regenerated predictions ("Proposed");     predictions of the
              same pairs, but only when part A (stage2_checks.py) recorded that
              the stored test inputs did not change after the old predictions.
              Otherwise there is no reference: grid against the input CT and
              rule R2 against the label still apply, and this is said.

The rules (i), (ii), R1, R2 and, for B and C, R3 are those of
check_single_stage_alignment.py (one copy of the arithmetic). It reads images
and headers; it resamples nothing, changes no grid and writes no image. A FAIL
stops the metrics of that arm; nothing is corrected here.

    python3 nnunet-c/diagnostics/check_stage2_alignment.py --arm B --fold 0 --selection subset
    python3 nnunet-c/diagnostics/check_stage2_alignment.py --arm B --fold 0 --selection subset --verify
    python3 nnunet-c/diagnostics/check_stage2_alignment.py --self-test

``--verify`` writes nothing: exit 0 only when the PASS record exists and was made
for exactly the prediction files that are in the folder now.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lib import single_stage as ss  # noqa: E402
from lib import stage2_regen as rg  # noqa: E402

ARMS = ("S", "B", "C")


def verify_record(rec: Optional[Dict], record_path, file_sha: Dict[str, Optional[str]]) -> List[str]:
    """Why the metrics of a folder must not be read (empty: they may).
    ``file_sha``: case id -> SHA-256 of the prediction that is in the folder now."""
    if rec is None:
        return [f"no alignment record at {record_path}: run the alignment check first; no metric is "
                f"read before it"]
    if rec.get("status") != "PASS":
        return [f"the alignment check did not pass ({record_path}):"] + \
               [f"  {f}" for f in rec.get("failures", [])]
    files = rec.get("files", {})
    if set(files) != set(file_sha):
        return [f"{record_path} covers {len(files)} predictions, the run has {len(file_sha)}: the check "
                f"runs on every prediction. Move the record away and run it again."]
    changed = sorted(c for c, h in file_sha.items() if h is None or h != files[c])
    if changed:
        return [f"{len(changed)} prediction(s) are not the files the alignment check read, e.g. "
                f"{changed[:3]}. Move the record away and run the check again."]
    return []


def reference_decision(arm: str, inputs_unchanged: Optional[bool]) -> Dict:
    """Which reference an arm is compared with, and why."""
    if arm == "S":
        return {"use": True, "names": ("D1", "B"), "trend": False,
                "why": "B's new predictions of the same pairs"}
    if inputs_unchanged is True:
        return {"use": True, "names": ("new", "old"), "trend": True,
                "why": "the old predictions of the same pairs (part A: the stored inputs did not "
                       "change after them)"}
    return {"use": False, "names": ("new", "old"), "trend": False,
            "why": "none: part A did not record that the stored inputs are unchanged since the old "
                   "predictions, so new and old are not compared"}


def resolve(args) -> Dict:
    """The places of one run, per arm."""
    import regenerate_stage2 as rs
    arm = args.arm.upper()
    index = ss.load_json(args.mask_index)
    if arm == "S":
        env = ss.corrector_env(ss.B_CONTROL, args.config)
        names = ss.run_names(args.fold, args.selection)
        b = rg.run_names(ss.B_CONTROL, env, args.fold, args.selection)
        pairs = rs.sel.select_pairs(rg.stage2_pairs(index, ss.B_CONTROL, env, args.fold), args.selection)
        ref_prov = Path(b["R_PROVENANCE"])
        if not args.verify:
            if not ref_prov.is_file():
                raise ss.Stop(f"B has no new predictions for '{args.selection}' ({ref_prov}): D1 is "
                              f"compared with them, so this check waits for them.")
            ck = Path(b["R_FOLD_DIR"]) / rg.EVAL_CHK
            bad = rs.verify_provenance(ss.load_json(ref_prov), Path(b["R_PRED_DIR"]),
                                       [p["case_id"] for p in pairs], ck.stat().st_mtime if ck.is_file() else None,
                                       ss.sha256_file(ck) if ck.is_file() else "missing",
                                       rs.pred_mtimes(Path(b["R_PRED_DIR"])))
            if bad:
                raise ss.Stop(f"B's new predictions ({b['R_PRED_DIR']}) must not be read:\n"
                              + "\n".join(f"      - {x}" for x in bad))
        dec = reference_decision(arm, None)
        return {"arm": arm, "env": env, "pairs": pairs, "pred_dir": Path(names["S_PRED_DIR"]),
                "in_dir": Path(names["S_INPUT_DIR"]), "map": Path(names["S_MAP"]),
                "record": Path(names["S_ALIGNMENT_JSON"]), "ref_dir": Path(b["R_PRED_DIR"]), **dec}
    env = ss.corrector_env(arm, args.config)
    names = rg.run_names(arm, env, args.fold, args.selection)
    pairs = rs.sel.select_pairs(rg.stage2_pairs(index, arm, env, args.fold), args.selection)
    unchanged = None
    if rg.CHECKS_JSON.is_file():
        unchanged = ss.load_json(rg.CHECKS_JSON).get("controls", {}).get(arm, {}) \
            .get("inputs", {}).get("inputs_unchanged")
    dec = reference_decision(arm, unchanged)
    return {"arm": arm, "env": env, "pairs": pairs, "pred_dir": Path(names["R_PRED_DIR"]),
            "in_dir": Path(names["R_INPUT_DIR"]), "map": Path(names["R_MAP"]),
            "record": Path(names["R_ALIGNMENT_JSON"]),
            "ref_dir": Path(names["R_OLD_PRED_DIR"]) if dec["use"] else None, **dec}


def run(args) -> int:
    r = resolve(args)
    if not r["map"].is_file():
        raise ss.Stop(f"no {r['map']}: the predictions of this arm and selection "
                      f"have not been made yet")
    cases = ss.load_json(r["map"])["cases"]
    pred_dir, record_path = r["pred_dir"], r["record"]
    want = sorted(p["case_id"] for p in r["pairs"])
    if sorted(cases) != want:
        raise ss.Stop(f"{r['map']} lists {len(cases)} pairs, the selection has {len(want)}")
    if args.verify:
        sha = {c: (ss.sha256_file(pred_dir / e["pred_file"]) if (pred_dir / e["pred_file"]).is_file() else None)
               for c, e in cases.items()}
        bad = verify_record(ss.load_json(record_path) if record_path.is_file() else None, record_path, sha)
        if bad:
            raise ss.Stop("\n      ".join(bad))
        print(f"[align-{r['arm']}] PASS record verified for {len(cases)} predictions: {record_path}")
        return 0
    ss.refuse_overwrite(record_path)

    import nibabel as nib
    import numpy as np
    import yaml
    import check_single_stage_alignment as al
    nn_labels = ss.nnunet_labels()                  # label ids (single copy, via lib/labels.py)
    from lib.labels import remap_to_nnunet          # manual label -> nnU-Net scheme (single copy)
    smap = ss.load_json(r["map"])
    structures = list(smap.get("structures", list(nn_labels)))
    labels = {s: int(nn_labels[s]) for s in structures}
    spacing_of = {p["case_id"]: p["slice_spacing"] for p in r["pairs"]}
    cfg_yaml = r["env"].get("NNUNET_CONFIG_YAML")
    if not cfg_yaml or not Path(cfg_yaml).is_file():
        raise ss.Stop(f"the nnunet config that corrector.yaml names is not there: {cfg_yaml!r}")
    with open(cfg_yaml) as f:
        ncfg = yaml.safe_load(f) or {}
    if "cnisp_slice_step_axis" not in ncfg:
        raise ss.Stop(f"{cfg_yaml} has no cnisp_slice_step_axis: the slice axis is not stated")
    ras_axis = int(ncfg["cnisp_slice_step_axis"])
    names, ref_dir, in_dir = r["names"], r["ref_dir"], r["in_dir"]
    new, ref = names
    tag = f"[align-{r['arm']}]"

    print("=" * 78)
    print(f"{tag} fold {args.fold}, {args.selection}: {len(cases)} predictions")
    print(f"{tag} {new} predictions: {pred_dir}")
    print(f"{tag} reference ({ref}): {ref_dir if ref_dir else '-'}   ({r['why']})")
    print(f"{tag} slice axis: world axis {ras_axis} (cnisp_slice_step_axis in {cfg_yaml})")
    print("=" * 78)
    missing = [c for c, e in cases.items() if not (pred_dir / e["pred_file"]).is_file()]
    if missing:
        raise ss.Stop(f"{len(missing)} of {len(cases)} predictions are missing in {pred_dir}, e.g. "
                      f"{missing[:3]}. The check runs on every prediction of the run.")

    rows: List[Dict] = []
    grid_failures: List[str] = []
    files: Dict[str, str] = {}
    ratios: List[float] = []
    for i, (cid, c) in enumerate(sorted(cases.items()), 1):
        sp = ss.slice_spacing(spacing_of.get(cid))
        if sp is None:
            raise ss.Stop(f"{cid}: no slice spacing (eff_res) in the paper's index")
        p_new = pred_dir / c["pred_file"]
        p_ref = (ref_dir / c["pred_file"]) if ref_dir else None
        p_ct, p_gt = in_dir / f"{cid}_0000.nii.gz", Path(c["gt_label_path"])
        for p in (p_ref, p_ct, p_gt):
            if p is not None and not p.exists():
                raise ss.Stop(f"{cid}: missing {p}")
        n_img, ct_img, gt_img = (nib.load(str(p)) for p in (p_new, p_ct, p_gt))
        r_img = nib.load(str(p_ref)) if p_ref else None
        stv = {k: int(v) for k, v in c["gt_struct_to_value"].items()}
        gt_nn = remap_to_nnunet(np.asanyarray(gt_img.dataobj), stv, structures)
        problems, coms = al.measure_case(
            (np.asanyarray(n_img.dataobj), n_img.affine),
            None if r_img is None else (np.asanyarray(r_img.dataobj), r_img.affine),
            (gt_nn, gt_img.affine), ct_img.shape, ct_img.affine, labels, ras_axis, names)
        grid_failures += [f"(i) {cid}: {p}" for p in problems]
        geo = int(c["step"]) * al.native_slice_spacing(gt_img.affine, ras_axis)
        ratios.append(sp / geo if geo > 0 else float("nan"))
        for s in structures:
            rows.append({"case_id": cid, "source_id": c.get("source_id"), "step": int(c["step"]),
                         "slice_spacing": sp, "structure": s, **coms[s], **al.offsets_of(coms[s])})
        files[cid] = ss.sha256_file(p_new)
        print(f"  [{i}/{len(cases)}] {cid}  slice spacing {sp:.3f} mm  "
              + ("grid ok" if not problems else "GRID DIFFERS"), flush=True)

    summary = al.summarise(rows, structures)
    failures, notes = al.evaluate(summary, structures, names, has_reference=r["use"])
    trend = None
    if r["trend"]:
        trend = al.step_trend(rows, structures)
        f3, n3 = al.evaluate_trend(trend, structures, names)
        failures += f3
        notes += n3
    failures = grid_failures + failures
    if not r["use"]:
        notes.append(f"no reference: {r['why']}. R1 and R3 were not applied.")
    n_empty = sum(1 for x in rows if x["d1"] is None or x["label"] is None or (r["use"] and x["b"] is None))
    if n_empty:
        notes.append(f"{n_empty} (case, structure) entries have an empty mask; their offsets are "
                     f"undefined and not in the means")
    fin = [x for x in ratios if math.isfinite(x)]
    if fin:
        notes.append(f"slice spacing used (eff_res) / (step x label voxel size along the slice axis): "
                     f"{min(fin):.3f} .. {max(fin):.3f} over {len(fin)} cases (for reading)")

    print("-" * 78)
    print(f"(i) grid: {len(cases) - len({f.split(':')[0] for f in grid_failures})} of {len(cases)} {new} "
          f"predictions on the grid of their input CT" + (f" and of the {ref} prediction" if r["use"] else ""))
    print("(ii) centre of mass along the slice axis")
    al.print_summary(summary, structures, names)
    print("  for scale: half a slice spacing is 0.500; (step-1)/2 native slices is "
          + ", ".join(f"{(s - 1) / (2 * s):.3f} at step {s}" for s in sorted({e['step'] for e in summary})))
    for n in notes:
        print(f"  note  {n}")
    status = "PASS" if not failures else "FAIL"
    for f in failures:
        print(f"  FAIL  {f}")
    print("-" * 78)
    print(f"ALIGNMENT ({r['arm']}, {args.selection}): {status}")
    if failures:
        print("Nothing is corrected here. No metric of this arm is to be read; tell the person "
              "who owns the comparison.")
    record_path.parent.mkdir(parents=True, exist_ok=True)
    with open(record_path, "x") as f:
        json.dump({
            "status": status, "failures": failures, "notes": notes, "arm": r["arm"],
            "fold": str(args.fold), "selection": args.selection, "checkpoint": rg.EVAL_CHK,
            "pred_dir": str(pred_dir), "reference_dir": str(ref_dir) if ref_dir else None,
            "reference": r["why"], "ras_axis": ras_axis, "nnunet_config": str(cfg_yaml),
            "rules": {"affine_atol": al.AFFINE_ATOL, "r1_min_cases": al.R1_MIN_CASES,
                      "r1_max_fraction": al.R1_MAX_FRACTION, "r2_min_step": al.R2_MIN_STEP,
                      "r2_max_fraction": al.R2_MAX_FRACTION, "r3_min_steps": al.R3_MIN_STEPS,
                      "r3_max_slope": al.R3_MAX_SLOPE},
            "n_cases": len(cases), "per_step": summary, "trend": trend, "per_case": rows, "files": files,
            "mask_index_sha256": ss.sha256_file(args.mask_index),
            "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "git_head": ss.git_head(),
        }, f, indent=1)
    print(f"{tag} record -> {record_path}")
    return 0 if status == "PASS" else 2


def _selftest() -> int:
    sha = {"a": "1", "b": "2"}
    ok = {"status": "PASS", "files": dict(sha)}
    assert verify_record(ok, "r.json", sha) == []
    assert verify_record(None, "r.json", sha)
    assert verify_record({"status": "FAIL", "failures": ["R1 step 3"], "files": sha}, "r.json", sha)
    assert verify_record(ok, "r.json", {"a": "1"})                      # the record covers another set
    assert verify_record(ok, "r.json", {"a": "1", "b": "other"})        # a file was predicted again
    assert verify_record(ok, "r.json", {"a": "1", "b": None})           # a file is gone
    print("  ok    metrics are read only with a PASS record for exactly the prediction files that are "
          "there now: no record, a FAIL, another set of files, a changed or a missing file each refuse")
    assert reference_decision("S", None)["names"] == ("D1", "B") and reference_decision("S", None)["use"]
    d = reference_decision("B", True)
    assert d["use"] and d["trend"] and d["names"] == ("new", "old")
    for u in (False, None):
        d = reference_decision("C", u)
        assert not d["use"] and not d["trend"]
    print("  ok    reference: D1 against B's new predictions; B and C against their old predictions only "
          "when part A recorded unchanged inputs (not recorded, or changed -> no comparison of new with old)")
    print("STAGE-2 ALIGNMENT SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=ARMS + tuple(a.lower() for a in ARMS))
    ap.add_argument("--fold", default="0")
    ap.add_argument("--selection", choices=ss.SELECTIONS)
    ap.add_argument("--verify", action="store_true",
                    help="write nothing; exit 0 only when the PASS record matches the predictions")
    ap.add_argument("--config", default=None, help="corrector.yaml (default: the repo's)")
    ap.add_argument("--mask-index", default=str(ss.PAPER_MASK_INDEX))
    ap.add_argument("--trainer", default=None,
                    help="Task D2, with --arm S: one of lib.single_stage.S_VARIANTS instead of D1's trainer")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _selftest()
    if not args.arm or not args.selection:
        ap.error("--arm and --selection are required")
    ss.use_trainer(args.trainer)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
