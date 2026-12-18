#!/usr/bin/env python3
"""Mask index of the single-stage arm for the paper's metrics (Task D1, part F2).

The paper's table is built by ``simulation/evaluation/build_metrics.py`` from
``mask_index.json``. This script writes the index of the single-stage arm: the
entries of arm "Cascade UNet" for the (case, step) pairs of a D1 test run, with
ONLY two keys changed:

    arm        "Cascade UNet"  ->  "Single-stage"
    pred_path  B's stored prediction  ->  D1's prediction of the same pair
               (same file name, in D1's prediction folder)

Every other key (case, step, mode, eff_res, gt_path, schemes, offsets) is the
paper's, so build_metrics.py scores D1 against the same manual label, on the same
grid rule, as it scored B. The index is written beside metrics_long.csv under a
new name; mask_index.json and metrics_long.csv are read, never written.

    python3 nnunet-c/scripts/build_single_stage_index.py --fold 0 --selection subset
    python3 nnunet-c/scripts/build_single_stage_index.py --self-test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402

CHANGED_KEYS = ("arm", "pred_path")


def derive_index(paper_index: Sequence[Dict], pairs: Sequence[Tuple[str, int]], b_pred_dir: Path,
                 s_pred_dir: Path, cascade_arm: str, new_arm: str) -> List[Dict]:
    """The ``cascade_arm`` entries of ``pairs`` with arm and pred_path changed."""
    if new_arm == cascade_arm or any(e.get("arm") == new_arm for e in paper_index):
        raise ss.Stop(f"arm label {new_arm!r} is already used in the paper's index")
    want = {(str(c), int(s)) for c, s in pairs}
    if len(want) != len(pairs):
        raise ss.Stop("the run names a (case, step) pair twice")
    b_pred_dir, s_pred_dir = Path(b_pred_dir), Path(s_pred_dir)
    out: List[Dict] = []
    seen = set()
    for e in paper_index:
        key = (str(e.get("case")), int(e.get("step", -1)))
        if e.get("arm") != cascade_arm or key not in want:
            continue
        if key in seen:
            raise ss.Stop(f"the paper's index has {key} twice for arm {cascade_arm!r}")
        seen.add(key)
        old = Path(e["pred_path"])
        if old.resolve().parent != b_pred_dir.resolve():
            raise ss.Stop(f"{key}: the paper's prediction {old} is not in B's stored prediction "
                          f"folder {b_pred_dir}")
        new = dict(e)
        new["arm"] = new_arm
        new["pred_path"] = str(s_pred_dir / old.name)
        out.append(new)
    missing = sorted(want - seen)
    if missing:
        raise ss.Stop(f"{len(missing)} pair(s) of the run have no {cascade_arm!r} entry in the "
                      f"paper's index, e.g. {missing[:3]}")
    return out


def check_only_two_keys(paper_index: Sequence[Dict], derived: Sequence[Dict], cascade_arm: str) -> None:
    """Every derived entry equals its paper entry in every key but the two."""
    by_key = {(str(e["case"]), int(e["step"])): e for e in paper_index if e.get("arm") == cascade_arm}
    for d in derived:
        p = by_key[(str(d["case"]), int(d["step"]))]
        diff = sorted(k for k in set(p) | set(d) if p.get(k) != d.get(k))
        if diff != sorted(CHANGED_KEYS):
            raise ss.Stop(f"derived entry {d['case']} step {d['step']} differs from the paper's in "
                          f"{diff}, not exactly in {sorted(CHANGED_KEYS)}")


def run(args) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import single_stage_env as sse
    inv_path = Path(args.inventory)
    inv = ss.load_inventory(inv_path)
    env = ss.corrector_env(ss.B_CONTROL, args.config)
    sse.check_identity(inv, env)
    ss.check_pins(inv, whats=("paper_mask_index", "paper_metrics_csv", "b_test_map"))
    chk = sse.gate_checkpoint(inv_path)
    fold = inv["b_run"]["fold"]
    if str(args.fold) != str(fold):
        raise ss.Stop(f"fold {args.fold} is not the fold B was trained on ({fold})")
    names = ss.run_names(fold, args.selection, args.chk, chk["checkpoint_rule"],
                         inv["paper"]["metrics_csv"])
    out = Path(names["S_INDEX_JSON"])
    paper_index_path = Path(inv["paper"]["mask_index"])
    if out.resolve() in (paper_index_path.resolve(), Path(inv["paper"]["metrics_csv"]).resolve()):
        raise ss.Stop(f"{out} is a file of the paper's table")
    ss.refuse_overwrite(out)

    cases = ss.load_json(names["S_MAP"])["cases"]
    pairs = [(str(c["source_id"]), int(c["step"])) for c in cases.values()]
    s_pred_dir = Path(names["S_PRED_DIR"])
    paper_index = ss.load_json(paper_index_path)
    arms = ss.paper_arms()
    derived = derive_index(paper_index, pairs, Path(inv["test_inputs"]["b_pred_dir"]), s_pred_dir,
                           arms["ARM_CASCADE"], ss.S_ARM)
    check_only_two_keys(paper_index, derived, arms["ARM_CASCADE"])
    gone = [e["pred_path"] for e in derived if not Path(e["pred_path"]).is_file()]
    if gone:
        raise ss.Stop(f"{len(gone)} D1 prediction(s) are missing, e.g. {gone[:3]}")
    with open(out, "x") as f:
        json.dump(derived, f, indent=1)
    print(f"[index-S] {len(derived)} entries: arm {arms['ARM_CASCADE']!r} -> {ss.S_ARM!r}, "
          f"pred_path -> {s_pred_dir}/<same file name>; every other key is the paper's")
    print(f"[index-S] wrote {out}")
    return 0


def _selftest() -> int:
    print("  (the STOP lines below are the refusals being tested)")
    arms = ss.paper_arms()
    casc, first = arms["ARM_CASCADE"], arms["ARM_NNUNET"]
    assert ss.S_ARM not in arms.values()
    b_dir, s_dir = Path("/x/predictions/B/fold_0"), Path("/x/predictions/S/fold_0")
    index = []
    for case in ("a", "b"):
        for step in (3, 6, 9):
            base = {"case": case, "step": step, "mode": "thick", "eff_res": 0.6 * step,
                    "gt_path": f"/gt/{case}.nii.gz", "gt_scheme": "labelfusion",
                    "pred_scheme": "nnunet", "offset_pred": 0, "offset_gt": 1000}
            index.append(dict(base, arm=first, pred_path=f"/nn/step{step}/{case}.nii.gz"))
            index.append(dict(base, arm=casc, pred_path=str(b_dir / f"corr_{case}_step{step:02d}.nii.gz")))
    before = json.dumps(index, sort_keys=True)
    d = derive_index(index, [("a", 6), ("b", 9)], b_dir, s_dir, casc, ss.S_ARM)
    check_only_two_keys(index, d, casc)
    assert [(e["case"], e["step"], e["arm"]) for e in d] == [("a", 6, ss.S_ARM), ("b", 9, ss.S_ARM)]
    assert d[0]["pred_path"] == str(s_dir / "corr_a_step06.nii.gz")
    assert d[0]["gt_path"] == "/gt/a.nii.gz" and d[0]["offset_gt"] == 1000 and d[0]["eff_res"] == 0.6 * 6
    assert json.dumps(index, sort_keys=True) == before, "the paper's index was modified in memory"
    print(f"  ok    2 of 6 pairs: arm {casc!r} -> {ss.S_ARM!r}, pred_path into D1's folder with the same "
          f"file name; every other key unchanged; the paper's entries untouched")
    full = derive_index(index, [(c, s) for c in ("a", "b") for s in (3, 6, 9)], b_dir, s_dir, casc, ss.S_ARM)
    assert len(full) == 6 and all(e["arm"] == ss.S_ARM for e in full)
    for bad, why in (
        (lambda: derive_index(index, [("a", 12)], b_dir, s_dir, casc, ss.S_ARM), "a pair the paper lacks"),
        (lambda: derive_index(index, [("a", 6), ("a", 6)], b_dir, s_dir, casc, ss.S_ARM), "a repeated pair"),
        (lambda: derive_index(index, [("a", 6)], Path("/elsewhere"), s_dir, casc, ss.S_ARM),
         "a paper prediction outside B's folder"),
        (lambda: derive_index(index, [("a", 6)], b_dir, s_dir, casc, first), "an arm label already in use"),
        (lambda: derive_index(index + [dict(index[1])], [("a", 3)], b_dir, s_dir, casc, ss.S_ARM),
         "a duplicated paper entry"),
        (lambda: check_only_two_keys(index, [dict(d[0], eff_res=1.0)], casc), "a third changed key"),
    ):
        try:
            bad()
            raise AssertionError(f"accepted: {why}")
        except SystemExit:
            pass
    print("  ok    stops: a pair the paper lacks, a repeated pair, a paper prediction outside B's folder, "
          "an arm label already in use, a duplicated paper entry, a third changed key")
    print("SINGLE-STAGE INDEX SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold")
    ap.add_argument("--selection", choices=ss.SELECTIONS)
    ap.add_argument("--chk", default=None, help="checkpoint of the run (default: B's checkpoint rule)")
    ap.add_argument("--config", default=None, help="corrector.yaml (default: the repo's)")
    ap.add_argument("--inventory", default=str(ss.INVENTORY_JSON))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _selftest()
    if args.fold is None or not args.selection:
        ap.error("--fold and --selection are required")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
