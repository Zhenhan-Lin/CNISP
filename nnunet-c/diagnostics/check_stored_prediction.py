#!/usr/bin/env python3
"""Which weights made a stored test prediction? One case, report only (B1).

Run AFTER the environment check (B0) passed. One stored test case of a stage-2
arm ("Cascade UNet" = control B, "Proposed" = control C) is predicted again with
``checkpoint_final.pth`` from its stored inputs and compared with the stored
file. With B0 passed, this environment reproduces what the final weights give;
so a mismatch here shows that the stored file came from OTHER weights.

It decides nothing and gates nothing: every stage-2 model is evaluated with
checkpoint_final.pth, and both arms are predicted again whatever this prints.
It also runs when the inventory says STOP.

    python3 nnunet-c/diagnostics/check_stored_prediction.py plan --control B
    python3 nnunet-c/diagnostics/check_stored_prediction.py compare --control B --stored S --new N
    python3 nnunet-c/diagnostics/check_stored_prediction.py --self-test

The launcher is nnunet-c/run_check_stored_prediction.sh <B|C>.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import stage2_regen as rg  # noqa: E402


def record_path(control: str) -> Path:
    return rg.STAGING / f"stored_check_{control.upper()}.json"


def pick_case(pairs: Sequence[Dict], wanted: Optional[str] = None) -> Dict:
    """The pair with the LARGEST slice spacing (predictions of different weights
    differ most there); ties -> smallest case id. ``wanted`` overrides."""
    if wanted:
        hit = [p for p in pairs if p["case_id"] == wanted]
        if not hit:
            raise ss.Stop(f"{wanted!r} is not one of the arm's pairs in the paper's index")
        return hit[0]
    return sorted(pairs, key=lambda p: (-(p.get("slice_spacing") or 0.0), p["case_id"]))[0]


def reading(ok: bool, n_diff: int) -> str:
    if ok and n_diff == 0:
        return "the stored file is what checkpoint_final.pth gives here: it came from the final weights"
    if ok:
        return ("the stored file agrees with checkpoint_final.pth within the tolerance of the environment "
                "check: nothing here shows other weights")
    return ("the stored file is NOT what checkpoint_final.pth gives. With the environment check passed, "
            "it came from other weights")


def require_env_check() -> Dict:
    if not rg.ENV_CHECK_JSON.is_file():
        raise ss.Stop(f"no environment check at {rg.ENV_CHECK_JSON}. Run nnunet-c/run_check_env_reproduces.sh first: "
                      f"without it a mismatch could also be the environment.")
    ec = ss.load_json(rg.ENV_CHECK_JSON)
    if ec.get("status") != "PASS":
        raise ss.Stop(f"the environment check ({rg.ENV_CHECK_JSON}) says {ec.get('status')!r}: this comparison "
                      f"would not tell weights from environment")
    return ec


def run_plan(args) -> int:
    control = args.control.upper()
    require_env_check()
    ss.refuse_overwrite(record_path(control))
    env = ss.corrector_env(control, args.config)
    names = rg.run_names(control, env, args.fold, "all")
    pairs = rg.stage2_pairs(ss.load_json(args.mask_index), control, env, args.fold)
    plan = ss.load_json(ss.preprocessed_dataset_dir(env) / f"{rg.PLAN_NAME}.json")
    rg.check_modules(plan, env["CONFIGURATION"], quiet=True)
    p = pick_case(pairs, args.case)
    cid = p["case_id"]
    lines = {"SP_CASE": cid, "SP_SPACING": p["slice_spacing"], "SP_ARM": names["R_ARM"],
             "SP_IMAGE": Path(names["R_STORED_IMAGES"]) / f"{cid}_0000.nii.gz",
             "SP_PREVSEG": Path(names["R_STORED_PREVSEG"]) / f"{cid}.nii.gz",
             "SP_STORED": p["pred_path"], "SP_D": env["CTRL_DATASET_ID"], "SP_C": env["CONFIGURATION"],
             "SP_TR": env["CORRECTOR_TRAINER"], "SP_P": rg.PLAN_NAME, "SP_F": args.fold,
             "SP_CKPT": Path(names["R_FOLD_DIR"]) / rg.FINAL_CHK, "SP_OUT": record_path(control)}
    for k, v in lines.items():
        print(f"{k}={shlex.quote(str(v))}")
    return 0


def run_compare(args) -> int:
    import nibabel as nib
    import numpy as np
    control = args.control.upper()
    out_path = record_path(control)
    ss.refuse_overwrite(out_path)
    s_img, n_img = nib.load(args.stored), nib.load(args.new)
    cmp = rg.compare_masks(np.asanyarray(s_img.dataobj), np.asanyarray(n_img.dataobj), ss.nnunet_labels(),
                           s_img.affine, n_img.affine)
    ok, text = rg.masks_verdict(cmp)
    print("=" * 78)
    print(f"[stored-check] control {control} (\"{rg.arm_of(control)}\"), case {args.case}")
    print(f"[stored-check] stored {args.stored}  (written {rg.fmt_t(Path(args.stored).stat().st_mtime)})")
    print(f"[stored-check] new    {args.new}  (checkpoint_final.pth)")
    rg.print_compare(cmp, "  ")
    print("-" * 78)
    print(f"REPORT ({control}): {text}")
    print(f"  -> {reading(ok, cmp.get('n_diff', -1))}.")
    print("  Report only: both arms are predicted again with checkpoint_final.pth in any case.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x") as f:
        json.dump({"control": control, "case": args.case, "stored": str(args.stored), "new": str(args.new),
                   "agrees_with_final": bool(ok), "text": text, "compare": cmp,
                   "git_head": ss.git_head(), "created": time.strftime("%Y-%m-%d %H:%M:%S %Z")}, f, indent=1)
    print(f"[stored-check] record -> {out_path}")
    return 0


def _selftest() -> int:
    pairs = [{"case_id": "corr_a_step03", "slice_spacing": 3.75}, {"case_id": "corr_b_step09", "slice_spacing": 11.25},
             {"case_id": "corr_a_step09", "slice_spacing": 11.25}, {"case_id": "corr_c_step01", "slice_spacing": None}]
    assert pick_case(pairs)["case_id"] == "corr_a_step09"
    assert pick_case(pairs, "corr_a_step03")["case_id"] == "corr_a_step03"
    try:
        pick_case(pairs, "corr_x_step01")
        raise AssertionError("a case outside the table was accepted")
    except SystemExit:
        pass
    print("  ok    the case is the pair with the largest slice spacing (ties: smallest id); another one must be a pair of the table")
    assert "final weights" in reading(True, 0) and "other weights" in reading(False, 5000)
    assert "nothing here shows other weights" in reading(True, 7)
    print("  ok    identical -> final weights; within tolerance -> nothing shown; otherwise -> other weights")
    assert record_path("b").name == "stored_check_B.json" and record_path("C") != record_path("B")
    print("  ok    one record per control; it is a report and never a gate")
    print("STORED-PREDICTION CHECK SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", choices=("plan", "compare"))
    ap.add_argument("--control", choices=("B", "C", "b", "c"))
    ap.add_argument("--fold", default="0")
    ap.add_argument("--config", default=None)
    ap.add_argument("--mask-index", default=str(ss.PAPER_MASK_INDEX))
    ap.add_argument("--case", default=None)
    ap.add_argument("--stored")
    ap.add_argument("--new")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _selftest()
    if not args.control:
        ap.error("--control B or C")
    return run_plan(args) if args.what == "plan" else run_compare(args) if args.what == "compare" else 2


if __name__ == "__main__":
    sys.exit(main())
