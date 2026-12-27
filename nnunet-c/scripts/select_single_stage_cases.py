#!/usr/bin/env python3
"""Test inputs of the single-stage control arm (Task D1, part D2).

D1 predicts from B's stored test inputs. This script puts LINKS to B's stored
``imagesTs/{cid}_0000.nii.gz`` files into an input folder of D1 (no copy, no
rebuilt image) and writes, beside them, B's ``test_cases_map.json`` restricted to
the selected (case, step) pairs:

    nnunet-c/test_input/PHOTON_CT_CORR_S_single/<selection>/imagesTs/{cid}_0000.nii.gz -> B's file
    nnunet-c/test_input/PHOTON_CT_CORR_S_single/<selection>/test_cases_map.json

Selections:
    all     the (case, step) pairs of arm "Cascade UNet" in the paper's mask_index.json
    subset  for each case, the pair with the smallest slice spacing above 3 mm
            (eff_res rounded to 3 decimals; ties: the smaller step): one volume per
            subject

The pairs and their slice spacings are the ones the inventory read from the
paper's mask_index.json. An existing folder is left alone when it already holds
exactly this selection, and is never changed otherwise.

    python3 nnunet-c/scripts/select_single_stage_cases.py --selection subset
    python3 nnunet-c/scripts/select_single_stage_cases.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402

SELECTIONS = ss.SELECTIONS
ENDPOINT_MM = ss.ENDPOINT_SPACING_MM   # "slice spacing above 3 mm" (parts D2 and H2)


def select_pairs(pairs: Sequence[Dict], selection: str) -> List[Dict]:
    """pairs: [{'case', 'step', 'slice_spacing', 'case_id'}], as in the inventory."""
    if selection not in SELECTIONS:
        raise ss.Stop(f"selection must be one of {SELECTIONS}, not {selection!r}")
    pairs = sorted(pairs, key=lambda p: (str(p["case"]), int(p["step"])))
    if selection == "all":
        return list(pairs)
    out: List[Dict] = []
    without = []
    for case in sorted({str(p["case"]) for p in pairs}):
        mine = [p for p in pairs if str(p["case"]) == case]
        if any(p.get("slice_spacing") is None for p in mine):
            raise ss.Stop(f"case {case} has a pair without slice spacing (eff_res)")
        above = [p for p in mine if ss.slice_spacing(p["slice_spacing"]) > ENDPOINT_MM]
        if not above:
            without.append(case)
            continue
        out.append(min(above, key=lambda p: (ss.slice_spacing(p["slice_spacing"]), int(p["step"]))))
    if without:
        raise ss.Stop(f"{len(without)} case(s) have no pair with slice spacing above "
                      f"{ENDPOINT_MM:g} mm: {without[:5]}. The subset is one volume per subject; "
                      f"this is not decided here.")
    return out


def restrict_map(b_map: Dict, case_ids: Sequence[str]) -> Dict:
    """B's test_cases_map.json with only the selected cases (and their count)."""
    missing = [c for c in case_ids if c not in b_map["cases"]]
    if missing:
        raise ss.Stop(f"{len(missing)} selected case(s) are not in B's test_cases_map.json: {missing[:3]}")
    out = dict(b_map)
    out["cases"] = {c: b_map["cases"][c] for c in sorted(case_ids)}
    if "n" in out:
        out["n"] = len(out["cases"])
    return out


def build(target_dir: Path, b_images_ts: Path, b_map: Dict, selected: Sequence[Dict]) -> str:
    """Create the input folder, or verify that an existing one is exactly this.
    Returns 'created' or 'unchanged'."""
    cids = [p["case_id"] for p in selected]
    if len(set(cids)) != len(cids) or any(not c for c in cids):
        raise ss.Stop("selected pairs without (or with repeated) B case ids")
    want_map = restrict_map(b_map, cids)
    want_links = {f"{c}_0000.nii.gz": (b_images_ts / f"{c}_0000.nii.gz").resolve() for c in cids}
    gone = [str(t) for t in want_links.values() if not t.is_file()]
    if gone:
        raise ss.Stop(f"{len(gone)} stored imagesTs file(s) of B are missing, e.g. {gone[:3]}")
    images = target_dir / "imagesTs"
    map_path = target_dir / "test_cases_map.json"
    if target_dir.exists():
        have = {p.name: p for p in images.iterdir()} if images.is_dir() else {}
        same_links = (set(have) == set(want_links) and all(
            have[n].is_symlink() and have[n].resolve() == want_links[n] for n in want_links))
        same_map = map_path.is_file() and ss.load_json(map_path) == want_map
        if same_links and same_map:
            return "unchanged"
        raise ss.Stop(f"{target_dir} exists and is not this selection "
                      f"(links identical: {same_links}, map identical: {same_map}). "
                      f"D1 does not change it; move it away yourself.")
    images.mkdir(parents=True)
    for name, tgt in want_links.items():
        os.symlink(tgt, images / name)
    with open(map_path, "x") as f:
        json.dump(want_map, f, indent=2)
    return "created"


def count_predictions(map_path: Path, pred_dir: Path, d1_dir=None) -> int:
    """How many of the map's prediction files exist in ``pred_dir``. Exit 0 only
    when every one does. ``d1_dir`` (Task D2): also how many of them are on the grid
    of D1's prediction of the same case and step, which must be all."""
    cases = ss.load_json(map_path)["cases"]
    missing = sorted(c for c, e in cases.items() if not (Path(pred_dir) / e["pred_file"]).is_file())
    print(f"[select] {len(cases) - len(missing)} of {len(cases)} predictions present in {pred_dir}")
    for c in missing[:10]:
        print(f"[select]   missing: {c}")
    if len(missing) > 10:
        print(f"[select]   ... and {len(missing) - 10} more")
    if d1_dir is None:
        return 0 if not missing else 3
    import nibabel as nib
    import numpy as np
    same = 0
    for e in cases.values():
        new, d1 = Path(pred_dir) / e["pred_file"], Path(d1_dir) / e["pred_file"]
        if new.is_file() and d1.is_file():
            new, d1 = nib.load(str(new)), nib.load(str(d1))
            same += int(new.shape == d1.shape and np.array_equal(new.affine, d1.affine))
    print(f"[select] {same} of {len(cases)} are on the grid of D1's prediction of the same case and step "
          f"(shape and affine equal): {d1_dir}")
    return 0 if not missing and same == len(cases) else 3


def run(args) -> int:
    if args.count_predictions:
        return count_predictions(ss.s_test_input_dir(args.selection) / "test_cases_map.json",
                                 Path(args.count_predictions), args.d1_dir)
    inv = ss.load_inventory(args.inventory)
    ss.check_pins(inv, whats=("b_test_map", "paper_mask_index"))
    selected = select_pairs(inv["paper"]["pairs"], args.selection)
    t = inv["test_inputs"]
    target = ss.s_test_input_dir(args.selection)
    state = build(target, Path(t["images_ts"]), ss.load_json(t["map"]), selected)
    cases = sorted({str(p["case"]) for p in selected})
    per_step: Dict[int, int] = {}
    for p in selected:
        per_step[int(p["step"])] = per_step.get(int(p["step"]), 0) + 1
    print(f"[select] {args.selection}: {len(selected)} (case, step) pairs from {len(cases)} cases "
          f"({state}): {target}")
    print("[select] pairs per step: " + ", ".join(f"step {s}: {n}" for s, n in sorted(per_step.items())))
    sp = [float(p["slice_spacing"]) for p in selected if p.get("slice_spacing") is not None]
    if sp:
        print(f"[select] slice spacing {min(sp):.3f} .. {max(sp):.3f} mm")
    if args.selection == "subset":
        for p in selected:
            print(f"[select]   {p['case_id']}  slice spacing {float(p['slice_spacing']):.3f} mm")
    return 0


def _selftest() -> int:
    import tempfile
    print("  (the STOP lines below are the refusals being tested)")

    def pair(case, step, sp):
        return {"case": case, "step": step, "slice_spacing": sp, "case_id": ss.case_id(case, step)}

    pairs = [pair("a", 2, 1.2), pair("a", 3, 3.0), pair("a", 5, 3.0004), pair("a", 6, 3.6), pair("a", 9, 5.4),
             pair("b", 3, 1.875), pair("b", 6, 3.75), pair("b", 9, 5.625),
             pair("c", 4, 3.0006), pair("c", 8, 6.0),
             pair("d", 6, 4.5), pair("d", 7, 4.5)]
    assert len(select_pairs(pairs, "all")) == len(pairs)
    sub = select_pairs(pairs, "subset")
    got = {p["case"]: (p["step"], p["slice_spacing"]) for p in sub}
    # a: 3.0 and 3.0004 (-> 3.000) are NOT above 3 mm; 3.6 is the smallest above
    # c: 3.0006 rounds to 3.001, which is above;   d: tie at 4.5 -> the smaller step
    assert got == {"a": (6, 3.6), "b": (6, 3.75), "c": (4, 3.0006), "d": (6, 4.5)}, got
    assert len(sub) == 4
    print(f"  ok    subset: one pair per case, the smallest slice spacing above 3 mm: {got}")
    print("  ok    subset: 3.000 and 3.0004 (rounds to 3.000) are not above 3 mm; 3.0006 "
          "(rounds to 3.001) is; a tie takes the smaller step")
    try:
        select_pairs(pairs + [pair("e", 2, 1.0), pair("e", 4, 2.9)], "subset")
        raise AssertionError("a case without a pair above 3 mm was accepted")
    except SystemExit:
        pass
    try:
        select_pairs([pair("f", 6, None)], "subset")
        raise AssertionError("a pair without slice spacing was accepted")
    except SystemExit:
        pass
    print("  ok    subset: a case with no pair above 3 mm, or without slice spacing, stops")

    b_map = {"control": "B", "casefile": "x.txt", "structures": ["ON"], "labels": {"ON": 1}, "n": 99,
             "cases": {p["case_id"]: {"source_id": p["case"], "step": p["step"],
                                      "gt_label_path": f"/gt/{p['case']}.nii.gz",
                                      "gt_struct_to_value": {"ON": 1},
                                      "pred_file": f"{p['case_id']}.nii.gz"} for p in pairs}}
    b_map["cases"]["corr_chk_x_step03"] = {"source_id": "chk_x", "step": 3}
    r = restrict_map(b_map, [p["case_id"] for p in sub])
    assert set(r["cases"]) == {p["case_id"] for p in sub} and r["n"] == 4
    assert {k: v for k, v in r.items() if k not in ("cases", "n")} == \
        {k: v for k, v in b_map.items() if k not in ("cases", "n")}
    assert all(r["cases"][c] == b_map["cases"][c] for c in r["cases"])
    print("  ok    map: B's map with only the selected cases; every other key and every entry unchanged")

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        b_img = d / "B" / "imagesTs"
        b_img.mkdir(parents=True)
        for p in pairs:
            (b_img / f"{p['case_id']}_0000.nii.gz").write_bytes(b"stand-in, not an image")
        tgt = d / "S" / "subset"
        assert build(tgt, b_img, b_map, sub) == "created"
        links = sorted((tgt / "imagesTs").iterdir())
        assert len(links) == 4 and all(p.is_symlink() for p in links)
        assert all(p.resolve().parent == b_img.resolve() for p in links)
        assert build(tgt, b_img, b_map, sub) == "unchanged"
        print("  ok    folder: links to B's stored files (no copy); a second call changes nothing")
        try:
            build(tgt, b_img, b_map, select_pairs(pairs, "all"))
            raise AssertionError("an existing folder with another selection was changed")
        except SystemExit:
            pass
        (b_img / f"{sub[0]['case_id']}_0000.nii.gz").unlink()
        try:
            build(d / "S" / "again", b_img, b_map, sub)
            raise AssertionError("a missing stored input was accepted")
        except SystemExit:
            pass
        print("  ok    folder: another selection in an existing folder, or a missing stored input, stops")
    print("SINGLE-STAGE CASE SELECTION SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selection", choices=SELECTIONS)
    ap.add_argument("--inventory", default=str(ss.INVENTORY_JSON))
    ap.add_argument("--count-predictions", default=None, metavar="PRED_DIR",
                    help="only count how many predictions of the selection exist in PRED_DIR "
                         "(exit 0 when all do, 3 otherwise)")
    ap.add_argument("--trainer", default=None,
                    help="Task D2: one of lib.single_stage.S_VARIANTS instead of D1's trainer (default)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _selftest()
    if not args.selection:
        ap.error("--selection subset|all is required")
    d1_root = ss.s_prediction_root()           # D1's, before a trainer of D2 is named
    ss.use_trainer(args.trainer)
    args.d1_dir = (d1_root / Path(args.count_predictions).name
                   if args.count_predictions and ss.s_prediction_root() != d1_root else None)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
