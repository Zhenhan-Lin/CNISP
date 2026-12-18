#!/usr/bin/env python3
"""Does this environment reproduce what the July training exported? (B0)

nnunetv2 was reinstalled after B and C were trained, and the four runtime modules
were installed again from the repository. That the installed copies equal the
repository now says nothing about the copies the trainings ran with. This check
tests the environment instead:

  * nnunetv2 exported ``fold_<f>/validation/<case>.nii.gz`` at the END of B's
    training, with its final weights;
  * the launcher predicts the same case again here, from its raw image and the
    prior B trained with, with ``checkpoint_final.pth``;
  * this script compares the two masks.

PASS when the masks are identical, or when every structure has Dice >= 0.999
(the differing voxels are counted). Otherwise STOP, with the Dice per structure
and where the differences lie.

The prior B trained with is the label of the parallel prior dataset
(``$nnUNet_raw/Dataset<id+1>_<name>_prior/labelsTr``, scripts/relocate_prevseg.py).
If it is not on disk as an image, ``plan`` falls back to one case of the
Dataset835 fold-2 validation and says so: that tests nnunetv2 and torch, but not
the four runtime modules.

    python3 nnunet-c/diagnostics/check_env_reproduces.py plan            # shell lines
    python3 nnunet-c/diagnostics/check_env_reproduces.py compare --stored S --new N ...
    python3 nnunet-c/diagnostics/check_env_reproduces.py --self-test

The launcher is nnunet-c/run_check_env_reproduces.sh.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import stage2_regen as rg  # noqa: E402


def pick_case(stored: List[str], has_image, has_prior, wanted: Optional[str] = None) -> Optional[str]:
    """The first (sorted) validation case whose raw image and prior are on disk."""
    if wanted:
        if wanted not in stored:
            raise ss.Stop(f"{wanted!r} is not a case of the validation folder")
        if not (has_image(wanted) and has_prior(wanted)):
            raise ss.Stop(f"{wanted}: its raw image or its prior is not on disk")
        return wanted
    for c in sorted(stored):
        if has_image(c) and has_prior(c):
            return c
    return None


versions = rg.runtime_versions


def stems(folder: Path) -> List[str]:
    return sorted(p.name[:-7] for p in folder.glob("*.nii.gz")) if folder.is_dir() else []


def run_plan(args) -> int:
    env = ss.corrector_env("B", args.config)
    roots = ss.need_env("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results")
    raw = Path(roots["nnUNet_raw"])
    fold = args.fold
    plan = ss.load_json(ss.preprocessed_dataset_dir(env) / f"{rg.PLAN_NAME}.json")
    rows = rg.check_modules(plan, env["CONFIGURATION"], quiet=True)
    fold_dir = rg.model_dir(env) / f"fold_{fold}"
    if not (fold_dir / rg.FINAL_CHK).is_file():
        raise ss.Stop(f"no {fold_dir / rg.FINAL_CHK}")
    val = fold_dir / "validation"
    images = raw / ss.dataset_dirname(env) / "imagesTr"
    prior_ds = f"Dataset{int(env['CTRL_DATASET_ID']) + 1:03d}_{env['CTRL_DATASET_NAME']}_prior"
    priors = raw / prior_ds / "labelsTr"
    case = pick_case(stems(val), lambda c: (images / f"{c}_0000.nii.gz").is_file(),
                     lambda c: (priors / f"{c}.nii.gz").is_file(), args.case)
    lines: Dict[str, object] = {"EC_MODULES_SHA": ",".join(f"{r['name']}={r['installed_sha256']}" for r in rows)}
    if case is not None:
        lines.update({"EC_MODE": "B", "EC_CASE": case, "EC_IMAGE": images / f"{case}_0000.nii.gz",
                      "EC_PRIOR": priors / f"{case}.nii.gz", "EC_STORED": val / f"{case}.nii.gz",
                      "EC_D": env["CTRL_DATASET_ID"], "EC_C": env["CONFIGURATION"],
                      "EC_TR": env["CORRECTOR_TRAINER"], "EC_P": rg.PLAN_NAME, "EC_F": fold,
                      "EC_CKPT": fold_dir / rg.FINAL_CHK})
        print(f"[env-check] case {case}: B's validation export, its raw image and the prior B trained with "
              f"({priors}) are on disk", file=sys.stderr)
    else:
        # fallback: the Dataset835 model itself (stock trainer; no runtime module involved)
        ref_ds = f"Dataset{int(env['REF_DATASET_ID']):03d}_{env['REF_DATASET_NAME']}"
        ref_fold_dir = Path(env["REF_CKPT"]).parent
        val835, img835 = ref_fold_dir / "validation", raw / ref_ds / "imagesTr"
        case = pick_case(stems(val835), lambda c: (img835 / f"{c}_0000.nii.gz").is_file(), lambda c: True, None)
        if case is None:
            raise ss.Stop(f"no validation case of B with its raw image and prior ({images}, {priors}), and none "
                          f"of {ref_ds} with its raw image ({img835}): the environment check cannot be built "
                          f"from what is on disk")
        print(f"[env-check] FALLBACK: the prior B trained with is not on disk as an image ({priors}). "
              f"Using one case of the {ref_ds} fold-{env['REF_FOLD']} validation instead: {case}. This tests "
              f"nnunetv2 and torch, NOT the four reinstalled runtime modules.", file=sys.stderr)
        lines.update({"EC_MODE": "835", "EC_CASE": case, "EC_IMAGE": img835 / f"{case}_0000.nii.gz",
                      "EC_PRIOR": "", "EC_STORED": val835 / f"{case}.nii.gz",
                      "EC_D": env["REF_DATASET_ID"], "EC_C": env["CONFIGURATION"], "EC_TR": env["TRAINER"],
                      "EC_P": env["REF_PLAN"], "EC_F": env["REF_FOLD"], "EC_CKPT": env["REF_CKPT"]})
    for k, v in lines.items():
        print(f"{k}={shlex.quote(str(v))}")
    return 0


def run_compare(args) -> int:
    import nibabel as nib
    import numpy as np
    out_path = Path(args.out)
    ss.refuse_overwrite(out_path)
    labels = ss.nnunet_labels()
    s_img, n_img = nib.load(args.stored), nib.load(args.new)
    cmp = rg.compare_masks(np.asanyarray(s_img.dataobj), np.asanyarray(n_img.dataobj), labels,
                           s_img.affine, n_img.affine)
    ok, text = rg.masks_verdict(cmp)
    print("=" * 78)
    print(f"[env-check] case {args.case}  ({'B: validation export of the July training' if args.mode == 'B' else 'FALLBACK: Dataset835 validation'})")
    print(f"[env-check] stored {args.stored}  (written {rg.fmt_t(Path(args.stored).stat().st_mtime)})")
    print(f"[env-check] new    {args.new}")
    rg.print_compare(cmp, "  ")
    v = versions()
    print(f"[env-check] host {v['host']}  GPU {v['gpu']} (CUDA_VISIBLE_DEVICES={v['CUDA_VISIBLE_DEVICES']})  "
          f"nnunetv2 {v['nnunetv2']}  torch {v['torch']}  nnUNet_compile={v['nnUNet_compile']}")
    status = "PASS" if ok else "STOP"
    print("-" * 78)
    print(f"ENVIRONMENT CHECK: {status}  ({text})")
    if args.mode != "B":
        print("  This was the fallback case: it does not exercise the four runtime modules.")
    if not ok:
        print("  This environment does not reproduce the mask the training exported with its final weights.\n"
              "  Nothing is predicted for the table and no training is started until this is understood.")
    modules = dict(kv.split("=", 1) for kv in args.modules_sha.split(",")) if args.modules_sha else {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x") as f:
        json.dump({"status": status, "text": text, "mode": args.mode, "case": args.case,
                   "stored": str(args.stored), "new": str(args.new), "checkpoint": args.checkpoint,
                   "checkpoint_sha256": ss.sha256_file(args.checkpoint) if args.checkpoint else None,
                   "compare": cmp, "near_dice": rg.NEAR_DICE, "modules_sha256": modules, "versions": v,
                   "git_head": ss.git_head(), "created": time.strftime("%Y-%m-%d %H:%M:%S %Z")}, f, indent=1)
    print(f"[env-check] record -> {out_path}")
    return 0 if ok else 2


def _selftest() -> int:
    import numpy as np
    labels = {"Optic nerve": 1, "Recti": 2, "Globe": 3, "Fat": 4}
    shape = (96, 96, 96)
    zz, yy, xx = np.indices(shape)

    def ball(c, r):
        return (zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2 <= r * r

    def volume(globe_centre=(48, 48, 48)):
        a = np.zeros(shape, np.uint8)
        a[ball((48, 48, 48), 40)] = 4                      # fat
        a[ball(globe_centre, 25)] = 3                      # globe, ~25 voxels radius at 0.48 mm
        a[(np.abs(zz - 48) <= 3) & (np.abs(yy - 20) <= 3) & (xx >= 40) & (xx < 60)] = 2
        a[(np.abs(zz - 48) <= 2) & (np.abs(yy - 78) <= 2) & (xx >= 30) & (xx < 70)] = 1
        return a
    stored = volume()
    aff = np.diag([0.4765625] * 3 + [1.0])

    cmp = rg.compare_masks(stored, stored.copy(), labels, aff, aff)
    ok, text = rg.masks_verdict(cmp)
    assert ok and cmp["n_diff"] == 0 and "identical" in text
    print(f"  ok    identical masks                         -> PASS ({text})")

    moved = volume(globe_centre=(48, 48, 49))             # ONE structure moved by ONE voxel
    cmp = rg.compare_masks(stored, moved, labels, aff, aff)
    ok, text = rg.masks_verdict(cmp)
    assert not ok and cmp["dice"]["Globe"] < rg.NEAR_DICE, cmp["dice"]
    assert cmp["dice"]["Optic nerve"] == 1.0 and cmp["dice"]["Recti"] == 1.0
    assert cmp["diff_bbox_min"] is not None and cmp["n_diff_touching"]["Globe"] == cmp["n_diff"]
    print(f"  ok    the globe moved by one voxel            -> STOP (Globe Dice {cmp['dice']['Globe']:.5f} "
          f"< {rg.NEAR_DICE}; {cmp['n_diff']} differing voxels, all touching the globe; "
          f"box {cmp['diff_bbox_min']} .. {cmp['diff_bbox_max']})")

    few = stored.copy()                                    # a handful of boundary voxels
    few[48, 48, 73] = 4
    few[48, 48, 23] = 4
    cmp = rg.compare_masks(stored, few, labels, aff, aff)
    ok, text = rg.masks_verdict(cmp)
    assert ok and cmp["n_diff"] == 2 and min(cmp["dice"].values()) >= rg.NEAR_DICE
    print(f"  ok    two boundary voxels differ              -> PASS, counted ({text})")

    thin = stored.copy()                                   # the same count hurts a thin structure more
    on = np.argwhere(stored == 1)
    for z, y, x in on[:: max(1, len(on) // 40)][:40]:
        thin[z, y, x] = 4
    cmp = rg.compare_masks(stored, thin, labels, aff, aff)
    ok, _ = rg.masks_verdict(cmp)
    assert not ok and cmp["dice"]["Optic nerve"] < rg.NEAR_DICE and cmp["dice"]["Globe"] == 1.0
    print(f"  ok    40 voxels of the optic nerve differ     -> STOP (Optic nerve Dice "
          f"{cmp['dice']['Optic nerve']:.5f}; each structure is judged on its own)")

    cmp = rg.compare_masks(stored, stored[:, :, :-1], labels, aff, aff)
    assert not rg.masks_verdict(cmp)[0]
    aff2 = aff.copy()
    aff2[2, 3] = 0.5
    assert not rg.masks_verdict(rg.compare_masks(stored, stored.copy(), labels, aff, aff2))[0]
    print("  ok    another shape, or another affine         -> STOP")

    assert pick_case(["b", "a", "c"], lambda c: c != "a", lambda c: True) == "b"
    assert pick_case(["a", "b"], lambda c: True, lambda c: False) is None
    assert pick_case(["a", "b"], lambda c: True, lambda c: True, wanted="b") == "b"
    print("  ok    the case is the first validation case whose raw image and prior are on disk; none -> fallback")
    print("ENVIRONMENT CHECK SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", choices=("plan", "compare"))
    ap.add_argument("--fold", default="0")
    ap.add_argument("--config", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--mode", default="B", choices=("B", "835"))
    ap.add_argument("--stored")
    ap.add_argument("--new")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--modules-sha", default="")
    ap.add_argument("--out", default=str(rg.ENV_CHECK_JSON))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _selftest()
    if args.what == "plan":
        return run_plan(args)
    if args.what == "compare":
        return run_compare(args)
    ap.error("say plan, compare or --self-test")
    return 2


if __name__ == "__main__":
    sys.exit(main())
