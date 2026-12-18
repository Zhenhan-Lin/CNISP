#!/usr/bin/env python3
"""Which checkpoint made B's stored test predictions? (Task D1, part A5)

nnunetv2 does not record the checkpoint name with a prediction
(predict_from_raw_data_args.json has none), so it is shown by doing it again:
``nnunet-c/run_check_b_checkpoint.sh`` predicts ONE stored test case of B from the
stored imagesTs and prevsegTs files (linked into a scratch folder) with
checkpoint_best.pth, and this script compares the result with the stored
prediction: Dice per label and the number of differing voxels. If that does not
reproduce it: checkpoint_final.pth (when its weights differ from best), then the
snapshots, newest first.

Sub-commands (called by the launcher; nothing here predicts):
    plan     candidates in order + the case, as shell lines
    compare  stored prediction vs one new prediction -> compare_<checkpoint>.json
    decide   all comparisons -> nnunet-c/staging/_single_stage/checkpoint_check.json

Decision (``decide``):
    reproduced by checkpoint_best.pth or checkpoint_final.pth
        -> PASS, that file name is "B's checkpoint rule"
           (checkpoint_best.pth when both hold the same weights)
    reproduced by a snapshot, or the reproducing file is the one a RUNBOOK Stage-7
    selection (select_checkpoint.py, scored on test inputs) marked best, or a
    selection folder for B exists without a summary, or nothing reproduces it
        -> STOP (how to compare is then not this script's decision)

"Reproduced" means: same grid and ZERO differing voxels. If no candidate is
bit-identical (GPU arithmetic is not guaranteed to repeat across drivers), every
candidate is compared and the closest one is accepted only when it is unmistakable:
Dice >= 0.999 on every label AND at least 10 times fewer differing voxels than the
runner-up. Otherwise: nothing reproduces it. The numbers are printed either way.

    python3 nnunet-c/diagnostics/check_b_checkpoint.py --self-test

The Dice per label is ``_dice`` of diagnostics/eval_corrector.py (its single copy).
That file imports lib/config.py and with it PyYAML, so this self-test needs PyYAML
beside numpy; without it, it stops and says so.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402

BEST, FINAL = "checkpoint_best.pth", "checkpoint_final.pth"
NEAR_DICE = 0.999        # closest-candidate rule: Dice on every label at least this ...
NEAR_FACTOR = 10         # ... and this many times fewer differing voxels than the runner-up


# ── pure rules ───────────────────────────────────────────────────────
def candidate_order(checkpoints: Sequence[Dict]) -> List[Dict]:
    """best; final (when its weights differ); then the snapshots, newest first.

    A file whose weights equal an earlier candidate's is not predicted a second
    time: it is listed under that candidate as ``same_weights_as``.
    """
    by = {c["name"]: c for c in checkpoints}
    order: List[Dict] = []

    def add(c: Dict) -> None:
        for o in order:
            if o["weights_sha256"] == c["weights_sha256"]:
                o["same_weights_as"].append(c["name"])
                return
        order.append({"name": c["name"], "stored_epoch": c.get("stored_epoch"),
                      "name_epoch": c.get("name_epoch"),
                      "weights_sha256": c["weights_sha256"], "same_weights_as": []})

    for name in (BEST, FINAL):
        if name in by:
            add(by[name])
    for c in sorted((c for c in checkpoints if c.get("name_epoch") is not None),
                    key=lambda c: -int(c["name_epoch"])):
        add(c)
    return order


def pick_case(pairs: Sequence[Dict], wanted: Optional[str] = None) -> Dict:
    """The one stored test case: the paper pair with the LARGEST slice spacing
    (predictions of different checkpoints differ most there, so the comparison
    discriminates best); ties -> smallest case id. ``wanted`` overrides."""
    usable = [p for p in pairs if p.get("case_id")]
    if not usable:
        raise ss.Stop("the inventory lists no paper pair with a stored B case id")
    if wanted:
        hit = [p for p in usable if p["case_id"] == wanted]
        if not hit:
            raise ss.Stop(f"{wanted!r} is not one of the paper's 'Cascade UNet' pairs")
        return hit[0]
    return sorted(usable, key=lambda p: (-(p.get("slice_spacing") or 0.0), p["case_id"]))[0]


def compare_arrays(stored, new, labels: Dict[str, int], dice_fn) -> Dict:
    """Dice per label (the rule of diagnostics/eval_corrector.py) and the number
    of differing voxels between two label arrays on the same grid."""
    import numpy as np
    if tuple(stored.shape) != tuple(new.shape):
        return {"same_grid": False, "shape_stored": list(stored.shape), "shape_new": list(new.shape)}
    n_diff = int(np.count_nonzero(stored != new))
    return {
        "same_grid": True, "n_voxels": int(stored.size), "n_diff": n_diff,
        "n_foreground_stored": int(np.count_nonzero(stored)),
        "dice": {name: float(dice_fn(new == lab, stored == lab)) for name, lab in labels.items()},
    }


def stage7_verdict(stage7: Sequence[Dict], winner_files: Sequence[str]) -> Dict:
    """Was the reproducing checkpoint chosen with the test inputs (RUNBOOK Stage 7)?

    'chosen'  : a selection summary over B's fold folder marks it best
    'unclear' : a selection folder for B exists, but no summary over B's fold folder
    'clear'   : neither
    """
    csv_b = [e for e in stage7 if e.get("kind") == "csv" and e.get("from_b_fold")]
    dir_b = [e for e in stage7 if e.get("kind") == "dir"
             and (e.get("name_says_b") or e.get("uses_b_inputs"))]
    marked = sorted({b for e in csv_b for b in e.get("best_in_b_fold", [])})
    hit = sorted(set(marked) & set(winner_files))
    if hit:
        return {"state": "chosen",
                "text": f"a Stage-7 selection over B's checkpoints, scored on test inputs, marks "
                        f"{hit} best ({[e['path'] for e in csv_b]}): the checkpoint that made "
                        f"B's predictions was chosen with the test inputs"}
    if dir_b and not csv_b:
        return {"state": "unclear",
                "text": f"a Stage-7 selection folder for B exists ({[e['path'] for e in dir_b]}) "
                        f"but no summary over B's fold folder: it cannot be ruled out that the "
                        f"checkpoint was chosen with the test inputs"}
    if csv_b:
        return {"state": "clear",
                "text": f"a Stage-7 selection over B's checkpoints exists and marks {marked}; "
                        f"B's stored predictions come from a different file"}
    return {"state": "clear", "text": "no Stage-7 selection over B's checkpoints"}


def decide(candidates: Sequence[Dict], comparisons: Sequence[Dict], stage7: Sequence[Dict]) -> Dict:
    """Apply the decision rule. Returns status / reason / checkpoint_rule / ..."""
    cand = {c["name"]: c for c in candidates}
    comps = [c for c in comparisons if c["checkpoint"] in cand]
    out: Dict = {"status": "STOP", "checkpoint_rule": None, "reproduced_by": None,
                 "how": None, "stored_epoch": None, "notes": []}
    if not comps:
        out["reason"] = "no comparison was made"
        return out
    order = [c["name"] for c in candidates]
    comps = sorted(comps, key=lambda c: order.index(c["checkpoint"]))
    exact = [c for c in comps if c.get("same_grid") and c.get("n_diff") == 0]
    winner = None
    if exact:
        winner, out["how"] = exact[0], "identical"
    else:
        missing = [n for n in order if n not in {c["checkpoint"] for c in comps}]
        if missing:
            out["reason"] = (f"no candidate tried so far is bit-identical and {missing} "
                             f"were not tried: the check is incomplete")
            return out
        usable = sorted((c for c in comps if c.get("same_grid")), key=lambda c: c["n_diff"])
        if len(usable) >= 2:
            top, second = usable[0], usable[1]
            if (min(top["dice"].values()) >= NEAR_DICE
                    and second["n_diff"] >= NEAR_FACTOR * max(top["n_diff"], 1)):
                winner, out["how"] = top, "closest"
                out["notes"].append(
                    f"not bit-identical: {top['checkpoint']} differs from the stored prediction "
                    f"in {top['n_diff']} voxels (lowest label Dice {min(top['dice'].values()):.5f}); "
                    f"the runner-up {second['checkpoint']} differs in {second['n_diff']}")
        if winner is None:
            out["reason"] = ("nothing reproduces B's stored prediction: no candidate is "
                             "bit-identical and none is unmistakably the closest "
                             f"(Dice >= {NEAR_DICE} on every label and {NEAR_FACTOR}x fewer "
                             f"differing voxels than the runner-up)")
            return out
    c = cand[winner["checkpoint"]]
    files = [c["name"]] + list(c["same_weights_as"])
    out["reproduced_by"], out["stored_epoch"] = c["name"], c["stored_epoch"]
    out["same_weights_as"] = list(c["same_weights_as"])
    rule = BEST if BEST in files else (FINAL if FINAL in files else None)
    if rule is None:
        out["reason"] = (f"a snapshot reproduces B's stored prediction: {c['name']} "
                         f"(epoch stored in it: {c['stored_epoch']}), not checkpoint_best.pth "
                         f"or checkpoint_final.pth")
        return out
    s7 = stage7_verdict(stage7, files)
    out["stage7"] = s7
    if s7["state"] != "clear":
        out["reason"] = s7["text"]
        return out
    if s7["text"].startswith("a Stage-7"):
        out["notes"].append(s7["text"])
    out["status"], out["checkpoint_rule"] = "PASS", rule
    both = BEST in files and FINAL in files
    out["reason"] = (f"{c['name']} reproduces B's stored prediction ({out['how']}); "
                     + ("checkpoint_best.pth and checkpoint_final.pth hold the same weights"
                        if both else f"epoch stored in it: {c['stored_epoch']}"))
    return out


# ── sub-commands ─────────────────────────────────────────────────────
def _q(v) -> str:
    return shlex.quote(str(v))


def cmd_plan(args) -> int:
    inv = ss.load_inventory(args.inventory)
    cands = candidate_order(inv["b_run"]["checkpoints"])
    case = pick_case(inv["paper"]["pairs"], args.case)
    t = inv["test_inputs"]
    cid = case["case_id"]
    lines = {
        "CK_CASE": cid,
        "CK_CASE_SPACING": case.get("slice_spacing"),
        "CK_CANDIDATES": " ".join(c["name"] for c in cands),
        "CK_B_IMAGE": Path(t["images_ts"]) / f"{cid}_0000.nii.gz",
        "CK_B_PREVSEG": Path(t["prevseg_ts"]) / f"{cid}.nii.gz",
        "CK_B_PRED": Path(t["b_pred_dir"]) / f"{cid}.nii.gz",
    }
    for k, v in lines.items():
        print(f"{k}={_q(v)}")
    for c in cands:
        same = f"  (same weights: {', '.join(c['same_weights_as'])})" if c["same_weights_as"] else ""
        print(f"[ckpt-check] candidate {c['name']}: epoch stored {c['stored_epoch']}{same}",
              file=sys.stderr)
    return 0


def cmd_compare(args) -> int:
    """Exit 0: identical. Exit 10: different (the launcher then tries the next)."""
    import nibabel as nib
    import numpy as np
    ec = ss.import_eval_corrector()
    out = ss.refuse_overwrite(Path(args.scratch) / f"compare_{Path(args.checkpoint).stem}.json")
    s_img, n_img = nib.load(args.stored), nib.load(args.new)
    res = compare_arrays(np.asanyarray(s_img.dataobj), np.asanyarray(n_img.dataobj),
                         dict(ec.NNUNET_LABELS), ec._dice)
    if res["same_grid"] and not np.allclose(s_img.affine, n_img.affine, atol=1e-3):
        res["same_grid"] = False
        res["affine_differs"] = True
    res.update({"checkpoint": args.checkpoint, "stored": str(args.stored), "new": str(args.new)})
    with open(out, "x") as f:
        json.dump(res, f, indent=2)
    if not res["same_grid"]:
        print(f"[ckpt-check] {args.checkpoint}: NOT on the stored prediction's grid: {res}")
        return 10
    dice = "  ".join(f"{k}={v:.5f}" for k, v in res["dice"].items())
    print(f"[ckpt-check] {args.checkpoint}: differing voxels {res['n_diff']} of {res['n_voxels']} "
          f"({res['n_foreground_stored']} foreground in the stored prediction)   Dice per label: {dice}")
    if res["n_diff"] == 0:
        print(f"[ckpt-check] {args.checkpoint}: IDENTICAL to B's stored prediction")
        return 0
    return 10


def cmd_decide(args) -> int:
    out_path = ss.refuse_overwrite(args.out)
    inv = ss.load_inventory(args.inventory)
    cands = candidate_order(inv["b_run"]["checkpoints"])
    comps = [ss.load_json(p) for p in sorted(Path(args.scratch).glob("compare_*.json"))]
    res = decide(cands, comps, inv["test_inputs"].get("stage7", []))
    res.update({
        "case": args.case, "candidates": cands, "comparisons": comps,
        "scratch": str(args.scratch), "inventory": str(args.inventory),
        "inventory_sha256": ss.sha256_file(args.inventory),
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "git_head": ss.git_head(),
    })
    print("=" * 76)
    print(f"B's checkpoint check on {args.case}")
    for c in sorted(comps, key=lambda c: [x["name"] for x in cands].index(c["checkpoint"])
                    if c["checkpoint"] in [x["name"] for x in cands] else 99):
        if c.get("same_grid"):
            print(f"  {c['checkpoint']:28s} differing voxels {c['n_diff']:>9d}   lowest label Dice "
                  f"{min(c['dice'].values()):.5f}")
        else:
            print(f"  {c['checkpoint']:28s} not on the stored prediction's grid")
    for n in res.get("notes", []):
        print(f"  NOTE  {n}")
    print(f"  {res['status']}: {res['reason']}")
    if res["status"] == "PASS":
        print(f"  B's checkpoint rule: {res['checkpoint_rule']}")
    else:
        print("  How to compare D1 with B is then your and your advisor's decision; "
              "no D1 launcher runs without a named checkpoint rule.")
    print("=" * 76)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x") as f:
        json.dump(res, f, indent=2)
    print(f"wrote {out_path}")
    return 0 if res["status"] == "PASS" else 2


# ── self-test ────────────────────────────────────────────────────────
def _selftest() -> int:
    import numpy as np
    ec = ss.import_eval_corrector()
    labels = dict(ec.NNUNET_LABELS)

    def ck(name, stored, w, label=None):
        return {"name": name, "stored_epoch": stored, "name_epoch": label, "weights_sha256": w}

    snaps = [ck(f"checkpoint_epoch_{e:04d}.pth", e - 50, f"w{e - 50}", e) for e in (100, 150, 200, 250, 300)]
    same = [ck(BEST, 300, "w300"), ck(FINAL, 300, "w300")] + snaps
    diff = [ck(BEST, 271, "w271"), ck(FINAL, 300, "w300")] + snaps

    o = candidate_order(same)
    assert [c["name"] for c in o] == [BEST] + [f"checkpoint_epoch_{e:04d}.pth" for e in (300, 250, 200, 150, 100)]
    assert o[0]["same_weights_as"] == [FINAL]
    o2 = candidate_order(diff)
    assert [c["name"] for c in o2][:3] == [BEST, FINAL, "checkpoint_epoch_0300.pth"]
    print("  ok    order: best, final only when its weights differ, then snapshots newest first")

    # comparison of two label arrays
    rng = np.random.default_rng(1)
    a = rng.integers(0, 5, size=(24, 24, 24)).astype(np.uint8)
    r = compare_arrays(a, a.copy(), labels, ec._dice)
    assert r["same_grid"] and r["n_diff"] == 0 and all(v == 1.0 for v in r["dice"].values())
    b = a.copy()
    b[0, 0, :5] = (b[0, 0, :5] + 1) % 5
    r2 = compare_arrays(a, b, labels, ec._dice)
    assert r2["n_diff"] == 5 and min(r2["dice"].values()) < 1.0
    assert compare_arrays(a, a[:-1], labels, ec._dice)["same_grid"] is False
    print(f"  ok    compare: identical arrays -> 0 differing voxels, Dice 1 on {list(labels)}; "
          f"5 changed voxels are counted; another shape is 'not the same grid'")

    def comp(name, n_diff, dmin=1.0):
        return {"checkpoint": name, "same_grid": True, "n_diff": n_diff, "n_voxels": 10 ** 6,
                "dice": {k: dmin for k in labels}}

    # 1. best reproduces, best == final
    d = decide(o, [comp(BEST, 0)], [])
    assert d["status"] == "PASS" and d["checkpoint_rule"] == BEST and d["how"] == "identical"
    print(f"  ok    best reproduces (best == final)      -> PASS, rule {d['checkpoint_rule']}")
    # 2. best differs from final, final reproduces
    d = decide(o2, [comp(BEST, 5123, 0.97), comp(FINAL, 0)], [])
    assert d["status"] == "PASS" and d["checkpoint_rule"] == FINAL
    print(f"  ok    final reproduces (best != final)     -> PASS, rule {d['checkpoint_rule']}")
    # 3. a snapshot reproduces
    d = decide(o2, [comp(BEST, 5123, 0.97), comp(FINAL, 4000, 0.97),
                    comp("checkpoint_epoch_0300.pth", 0)], [])
    assert d["status"] == "STOP" and "snapshot" in d["reason"] and d["stored_epoch"] == 250
    print("  ok    a snapshot reproduces                -> STOP (names the file and epoch 250)")
    # 4. nothing identical, all tried, none close
    allc = [comp(c["name"], 3000 + 100 * i, 0.97) for i, c in enumerate(o2)]
    d = decide(o2, allc, [])
    assert d["status"] == "STOP" and "nothing reproduces" in d["reason"]
    print("  ok    nothing reproduces                   -> STOP")
    # 5. not identical, but unmistakably the closest
    near = [comp(BEST, 14, 0.9996)] + allc[1:]
    d = decide(o2, near, [])
    assert d["status"] == "PASS" and d["how"] == "closest" and d["notes"]
    print("  ok    14 voxels off, runner-up 3100        -> PASS (closest), with a note")
    # 6. close, but the runner-up is close too -> ambiguous
    amb = [comp(BEST, 14, 0.9996), comp(FINAL, 60, 0.9993)] + allc[2:]
    assert decide(o2, amb, [])["status"] == "STOP"
    # 7. close in voxels but a label below the Dice bar
    low = [comp(BEST, 14, 0.99)] + allc[1:]
    assert decide(o2, low, [])["status"] == "STOP"
    print("  ok    ambiguous runner-up / low label Dice -> STOP")
    # 8. not identical and not every candidate tried -> incomplete
    d = decide(o2, [comp(BEST, 14, 0.9996)], [])
    assert d["status"] == "STOP" and "incomplete" in d["reason"]
    print("  ok    not identical, candidates left       -> STOP (incomplete)")
    # 9. Stage 7 marks the reproducing file
    s7 = [{"kind": "csv", "path": "/p/select_B.csv", "from_b_fold": [BEST, "checkpoint_epoch_0250.pth"],
           "best_in_b_fold": [BEST]}]
    d = decide(o, [comp(BEST, 0)], s7)
    assert d["status"] == "STOP" and "chosen with the test inputs" in d["reason"]
    # same weights under another name count as the same checkpoint
    s7b = [{"kind": "csv", "path": "/p/select_B.csv", "from_b_fold": [FINAL], "best_in_b_fold": [FINAL]}]
    assert decide(o, [comp(BEST, 0)], s7b)["status"] == "STOP"
    print("  ok    Stage 7 marked that file best        -> STOP (chosen with the test inputs)")
    # 10. Stage 7 over B exists but marks another file -> PASS with a note
    s7c = [{"kind": "csv", "path": "/p/select_B.csv", "from_b_fold": ["checkpoint_epoch_0250.pth"],
            "best_in_b_fold": ["checkpoint_epoch_0250.pth"]}]
    d = decide(o, [comp(BEST, 0)], s7c)
    assert d["status"] == "PASS" and d["notes"]
    # 11. a selection folder for B without a summary -> STOP
    s7d = [{"kind": "dir", "path": "/p/_select_B", "name_says_b": True, "uses_b_inputs": False}]
    d = decide(o, [comp(BEST, 0)], s7d)
    assert d["status"] == "STOP" and "cannot be ruled out" in d["reason"]
    # a selection for C only is not B's business
    s7e = [{"kind": "dir", "path": "/p/_select_C", "name_says_b": False, "uses_b_inputs": False},
           {"kind": "csv", "path": "/p/select_C.csv", "from_b_fold": [], "best_in_b_fold": []}]
    assert decide(o, [comp(BEST, 0)], s7e)["status"] == "PASS"
    print("  ok    Stage 7: other file marked -> PASS + note; B folder without summary -> STOP; "
          "C only -> PASS")
    # case choice
    pairs = [{"case": "a", "step": 3, "slice_spacing": 1.8, "case_id": "corr_a_step03"},
             {"case": "b", "step": 12, "slice_spacing": 7.2, "case_id": "corr_b_step12"},
             {"case": "a", "step": 12, "slice_spacing": 7.2, "case_id": "corr_a_step12"}]
    assert pick_case(pairs)["case_id"] == "corr_a_step12"
    assert pick_case(pairs, "corr_a_step03")["step"] == 3
    print("  ok    case: largest slice spacing, ties by case id; CASE= overrides")
    print("B CHECKPOINT CHECK SELF-TEST PASSED")
    return 0


def main() -> int:
    if "--self-test" in sys.argv[1:]:
        return _selftest()
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--inventory", default=str(ss.INVENTORY_JSON))
    p.add_argument("--case", default=None, help="a B test case id (default: largest slice spacing)")
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("compare")
    p.add_argument("--stored", required=True)
    p.add_argument("--new", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--scratch", required=True)
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("decide")
    p.add_argument("--scratch", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--inventory", default=str(ss.INVENTORY_JSON))
    p.add_argument("--out", default=str(ss.CHECKPOINT_CHECK_JSON))
    p.set_defaults(fn=cmd_decide)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
