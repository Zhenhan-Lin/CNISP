#!/usr/bin/env python3
"""Gates, inputs and provenance of one regeneration run (parts B2 and B3).

Used by nnunet-c/run_regenerate_stage2.sh <B|C> <fold> <subset|all>; it starts
no prediction itself.

    prepare   every gate, then the input folder (LINKS to the control's stored
              test inputs of the selected pairs, and its test_cases_map.json
              restricted to them; no copy, no rebuilt image), the empty output
              folder and provenance.json (start). Prints shell lines.
    finish    after nnUNetv2_predict: every pair predicted, the options nnU-Net
              recorded equal those of the control's original call, end time
              into provenance.json.
    verify    exit 0 only when the run is complete and still what its
              provenance.json says (the evaluation and the table call it).

Gates of ``prepare`` (each one refuses, with its reason):
  * the environment check (B0) passed;
  * part A has a record for this control without a STOP, made for the paper's
    index as it is now;
  * the installed runtime modules and corrector_resampling.py are the
    repository's (their SHA-256 are recorded);
  * the training has ended, so checkpoint_best.pth cannot change any more:
    checkpoint_final.pth exists, stores the epoch num_epochs of the fold's
    debug.json, and is not older than checkpoint_best.pth;
  * the output folder holds no prediction (never --continue_prediction, never
    an old folder).

Selections, as in Task D1: ``all`` = the arm's pairs of the paper's index;
``subset`` = for each subject the pair with the smallest slice spacing above 3 mm.

    python3 nnunet-c/scripts/regenerate_stage2.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import single_stage as ss  # noqa: E402
from lib import stage2_regen as rg  # noqa: E402
import select_single_stage_cases as sel  # noqa: E402  (select_pairs, restrict_map: one copy)

# what nnunetv2 records of a predict call besides its folders
OPTION_KEYS = ("save_probabilities", "num_parts", "part_id",
               "num_processes_preprocessing", "num_processes_segmentation_export")


# ── pure logic (self-tested) ─────────────────────────────────────────
def link_plan(cids: Sequence[str], images: Path, prevseg: Path) -> Dict[str, Dict[str, Path]]:
    return {"imagesTs": {f"{c}_0000.nii.gz": images / f"{c}_0000.nii.gz" for c in cids},
            "prevsegTs": {f"{c}.nii.gz": prevseg / f"{c}.nii.gz" for c in cids}}


def build_inputs(target: Path, images: Path, prevseg: Path, stored_map: Dict, selected: Sequence[Dict]) -> str:
    """Create the folder of links and the restricted map, or verify that an
    existing one is exactly this. -> 'created' | 'unchanged'."""
    cids = [p["case_id"] for p in selected]
    if len(set(cids)) != len(cids):
        raise ss.Stop("a pair is selected twice")
    want_map = sel.restrict_map(stored_map, cids)
    plan = {k: {n: t.resolve() for n, t in v.items()} for k, v in link_plan(cids, images, prevseg).items()}
    gone = [str(t) for v in plan.values() for t in v.values() if not t.is_file()]
    if gone:
        raise ss.Stop(f"{len(gone)} stored test input file(s) are missing, e.g. {gone[:3]}")
    map_path = target / "test_cases_map.json"
    if target.exists():
        same = map_path.is_file() and ss.load_json(map_path) == want_map
        for sub, links in plan.items():
            have = {p.name: p for p in (target / sub).iterdir()} if (target / sub).is_dir() else {}
            same = same and set(have) == set(links) and all(
                have[n].is_symlink() and have[n].resolve() == links[n] for n in links)
        if same:
            return "unchanged"
        raise ss.Stop(f"{target} exists and is not this selection of links. It is not changed here; "
                      f"move it away yourself.")
    for sub, links in plan.items():
        (target / sub).mkdir(parents=True)
        for n, t in links.items():
            os.symlink(t, target / sub / n)
    with open(map_path, "x") as f:
        json.dump(want_map, f, indent=2)
    return "created"


def options_differ(old_args: Optional[Dict], new_args: Dict) -> List[str]:
    """Options nnunetv2 recorded for the original call that differ in the new one."""
    if not old_args:
        return []
    return [f"{k}: original {old_args.get(k)!r}, now {new_args.get(k)!r}"
            for k in OPTION_KEYS if k in old_args and old_args.get(k) != new_args.get(k)]


def check_frozen(state: Dict) -> None:
    if state["problems"]:
        raise ss.Stop(f"{rg.EVAL_CHK} of {Path(state['best']).parent} must not be used:\n"
                      + "\n".join(f"      - {b}" for b in state["problems"]))


def verify_provenance(prov: Dict, pred_dir: Path, case_ids: Sequence[str], ckpt_mtime: Optional[float] = None,
                      ckpt_sha: Optional[str] = None, pred_mtimes: Optional[Dict[str, float]] = None) -> List[str]:
    """Why a regenerated folder must not be read (empty list: it may)."""
    bad: List[str] = []
    if prov.get("status") != "complete":
        bad.append(f"provenance.json says status {prov.get('status')!r}, not 'complete'")
    if prov.get("checkpoint", {}).get("name") != rg.EVAL_CHK:
        bad.append(f"it was predicted with {prov.get('checkpoint', {}).get('name')!r}, not {rg.EVAL_CHK}")
    if sorted(prov.get("case_ids", [])) != sorted(case_ids):
        bad.append(f"its provenance lists {len(prov.get('case_ids', []))} pair(s), the selection has {len(case_ids)}")
    if ckpt_sha is not None and prov.get("checkpoint", {}).get("sha256") != ckpt_sha:
        bad.append(f"{rg.EVAL_CHK} is no longer the file the predictions were made with")
    if pred_mtimes is not None:
        missing = sorted(c for c in case_ids if c not in pred_mtimes)
        if missing:
            bad.append(f"{len(missing)} prediction(s) are missing, e.g. {missing[:3]}")
        t_ck = ckpt_mtime if ckpt_mtime is not None else prov.get("checkpoint", {}).get("mtime")
        older = sorted(c for c, t in pred_mtimes.items() if c in set(case_ids) and t_ck is not None and t < t_ck)
        if older:
            bad.append(f"{len(older)} prediction(s) are OLDER than the checkpoint, e.g. {older[:3]}")
    return bad


# ── the disk ─────────────────────────────────────────────────────────
def load_run(args):
    control = args.control.upper()
    env = ss.corrector_env(control, args.config)
    names = rg.run_names(control, env, args.fold, args.selection)
    return control, env, names


def selected_pairs(args, control: str, env: Dict[str, str]) -> List[Dict]:
    pairs = rg.stage2_pairs(ss.load_json(args.mask_index), control, env, args.fold)
    return sel.select_pairs(pairs, args.selection)


def git_clean() -> Optional[bool]:
    try:
        return subprocess.check_output(["git", "-C", str(ss.REPO_ROOT), "status", "--porcelain"],
                                       text=True, stderr=subprocess.DEVNULL).strip() == ""
    except Exception:  # noqa: BLE001
        return None


def pred_mtimes(pred_dir: Path) -> Dict[str, float]:
    return {p.name[:-7]: p.stat().st_mtime for p in pred_dir.glob("*.nii.gz")}


def run_prepare(args) -> int:
    control, env, names = load_run(args)
    ss.need_env("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results")
    say = lambda m: print(f"[regen-{control}] {m}", file=sys.stderr)  # noqa: E731

    # gate: environment check
    if not rg.ENV_CHECK_JSON.is_file() or ss.load_json(rg.ENV_CHECK_JSON).get("status") != "PASS":
        raise ss.Stop(f"the environment check has not passed ({rg.ENV_CHECK_JSON}). "
                      f"Run nnunet-c/run_check_env_reproduces.sh first.")
    ec = ss.load_json(rg.ENV_CHECK_JSON)
    say(f"environment check PASS ({ec.get('created')}; {ec.get('text')})")
    # gate: part A
    if not rg.CHECKS_JSON.is_file():
        raise ss.Stop(f"no record of part A ({rg.CHECKS_JSON}). Run nnunet-c/diagnostics/stage2_checks.py first.")
    checks = ss.load_json(rg.CHECKS_JSON)
    if checks.get("mask_index_sha256") != ss.sha256_file(args.mask_index):
        raise ss.Stop(f"{rg.CHECKS_JSON} was made for another mask index. Move it away and run part A again.")
    mine = checks.get("controls", {}).get(control, {})
    if mine.get("status") != "PASS":
        raise ss.Stop(f"part A stopped for control {control}:\n"
                      + "\n".join(f"      - {s}" for s in mine.get("stops", ["(no record)"])))
    say(f"part A: no STOP for {control} ({checks.get('created')}); inputs unchanged since the old "
        f"predictions: {mine.get('inputs', {}).get('inputs_unchanged')}")
    # gate: installed modules
    plan = ss.load_json(ss.preprocessed_dataset_dir(env) / f"{rg.PLAN_NAME}.json")
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):
        rows = rg.check_modules(plan, env["CONFIGURATION"])
    # gate: the checkpoint
    fold_dir = Path(names["R_FOLD_DIR"])
    ckpt = fold_dir / rg.EVAL_CHK
    ck = rg.checkpoint_state(fold_dir)
    check_frozen(ck)
    stored_epoch = ck["best_epoch"]
    dbg = {"num_epochs": ck["num_epochs_debug_json"]}
    say(f"training ended: {rg.FINAL_CHK} stores epoch {ck['final_epoch']} = num_epochs of debug.json")
    say(f"checkpoint {ckpt}: stored epoch {stored_epoch}, written {rg.fmt_t(ck['best_mtime'])}, "
        f"not after {rg.FINAL_CHK} ({rg.fmt_t(ck['final_mtime'])})")
    # the pairs and the links
    selected = selected_pairs(args, control, env)
    cids = [p["case_id"] for p in selected]
    old = Path(names["R_OLD_PRED_DIR"]).resolve()
    pred = Path(names["R_PRED_DIR"])
    if pred.resolve() == old or old in pred.resolve().parents:
        raise ss.Stop(f"{pred} is inside the old prediction folder")
    if pred.exists() and (any(pred.glob("*.nii.gz")) or (pred / "provenance.json").exists()):
        raise ss.Stop(f"{pred} already holds a prediction or a provenance.json. Nothing is continued or "
                      f"overwritten; move the folder away yourself to predict again.")
    target = Path(names["R_INPUT_DIR"]).parent
    state = build_inputs(target, Path(names["R_STORED_IMAGES"]), Path(names["R_STORED_PREVSEG"]),
                         ss.load_json(names["R_STORED_MAP"]), selected)
    say(f"{args.selection}: {len(selected)} (case, step) pairs from {len({p['case'] for p in selected})} "
        f"cases; links {state}: {target}")
    old_args_p = old / "predict_from_raw_data_args.json"
    old_args = ss.load_json(old_args_p) if old_args_p.is_file() else None
    pred.mkdir(parents=True, exist_ok=True)
    prov = {
        "status": "started", "control": control, "arm": names["R_ARM"], "fold": str(args.fold),
        "selection": args.selection, "n_pairs": len(cids), "case_ids": cids,
        "checkpoint": {"name": rg.EVAL_CHK, "path": str(ckpt), "sha256": ck["best_sha256"],
                       "training_end": {"name": rg.FINAL_CHK, "sha256": ck["final_sha256"],
                                        "stored_epoch": ck["final_epoch"], "mtime": ck["final_mtime"]},
                       "stored_epoch": int(stored_epoch), "mtime": ckpt.stat().st_mtime,
                       "mtime_text": rg.fmt_t(ckpt.stat().st_mtime), "num_epochs_debug_json": dbg.get("num_epochs")},
        "modules": [{k: r[k] for k in ("name", "kind", "installed", "installed_sha256", "repo_sha256", "state")}
                    for r in rows],
        "versions": rg.runtime_versions(),
        "git": {"commit": ss.git_head(), "clean": git_clean()},
        "inputs": {"images": str(names["R_INPUT_DIR"]), "prev_stage": str(names["R_PREVSEG_DIR"]),
                   "map": str(names["R_MAP"]), "stored_images": str(names["R_STORED_IMAGES"]),
                   "stored_prev_stage": str(names["R_STORED_PREVSEG"]),
                   "stored_map_sha256": ss.sha256_file(names["R_STORED_MAP"])},
        "old_pred_dir": str(old), "original_call_options": {k: (old_args or {}).get(k) for k in OPTION_KEYS},
        "env_check": {"created": ec.get("created"), "mode": ec.get("mode"), "text": ec.get("text")},
        "start": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "start_epoch_s": time.time(), "end": None,
        "command": None,
    }
    with open(names["R_PROVENANCE"], "x") as f:
        json.dump(prov, f, indent=1)
    out = dict(names)
    out.update({"CTRL_DATASET_ID": env["CTRL_DATASET_ID"], "CONFIGURATION": env["CONFIGURATION"],
                "CORRECTOR_TRAINER": env["CORRECTOR_TRAINER"], "R_N_PAIRS": len(cids),
                "R_CKPT": ckpt})
    for k, v in out.items():
        print(f"{k}={shlex.quote(str(v))}")
    return 0


def run_finish(args) -> int:
    control, env, names = load_run(args)
    pred = Path(names["R_PRED_DIR"])
    prov_p = Path(names["R_PROVENANCE"])
    prov = ss.load_json(prov_p)
    if prov.get("status") != "started":
        raise ss.Stop(f"{prov_p} says status {prov.get('status')!r}; 'finish' follows 'prepare' once")
    have = pred_mtimes(pred)
    missing = sorted(set(prov["case_ids"]) - set(have))
    extra = sorted(set(have) - set(prov["case_ids"]))
    print(f"[regen-{control}] {len(prov['case_ids']) - len(missing)} of {len(prov['case_ids'])} predictions present in {pred}")
    if missing or extra:
        raise ss.Stop(f"{len(missing)} prediction(s) missing (e.g. {missing[:3]}), {len(extra)} unexpected "
                      f"(e.g. {extra[:3]}). The folder is left as it is; it is not read.")
    new_args_p = pred / "predict_from_raw_data_args.json"
    new_args = ss.load_json(new_args_p) if new_args_p.is_file() else {}
    old_args_p = Path(names["R_OLD_PRED_DIR"]) / "predict_from_raw_data_args.json"
    diffs = options_differ(ss.load_json(old_args_p) if old_args_p.is_file() else None, new_args)
    if new_args.get("overwrite") is not True:
        diffs.append(f"overwrite: {new_args.get('overwrite')!r} (must be True: --continue_prediction is never passed)")
    for k, want in (("list_of_lists_or_source_folder", names["R_INPUT_DIR"]),
                    ("folder_with_segs_from_prev_stage", names["R_PREVSEG_DIR"])):
        if new_args and Path(str(new_args.get(k))).resolve() != Path(want).resolve():
            diffs.append(f"{k}: {new_args.get(k)!r}, expected {want}")
    if diffs:
        raise ss.Stop("the options nnunetv2 recorded for this call are not those of the original call:\n"
                      + "\n".join(f"      - {d}" for d in diffs))
    print(f"[regen-{control}] options recorded by nnunetv2 equal those of the original call "
          f"({', '.join(OPTION_KEYS)}); overwrite=True")
    prov.update({"status": "complete", "end": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                 "end_epoch_s": time.time(), "command": args.command,
                 "n_predicted": len(have), "predict_args": {k: new_args.get(k) for k in OPTION_KEYS + ("overwrite",)}})
    tmp = prov_p.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(prov, f, indent=1)
    os.replace(tmp, prov_p)
    print(f"[regen-{control}] provenance -> {prov_p}")
    return 0


def run_verify(args) -> int:
    control, env, names = load_run(args)
    prov_p = Path(names["R_PROVENANCE"])
    if not prov_p.is_file():
        raise ss.Stop(f"no {prov_p}: this run was not made by nnunet-c/run_regenerate_stage2.sh")
    cids = [p["case_id"] for p in selected_pairs(args, control, env)]
    ckpt = Path(names["R_FOLD_DIR"]) / rg.EVAL_CHK
    bad = verify_provenance(ss.load_json(prov_p), Path(names["R_PRED_DIR"]), cids,
                            ckpt.stat().st_mtime if ckpt.is_file() else None,
                            ss.sha256_file(ckpt) if ckpt.is_file() else "missing",
                            pred_mtimes(Path(names["R_PRED_DIR"])))
    if bad:
        raise ss.Stop(f"{names['R_PRED_DIR']} must not be read:\n" + "\n".join(f"      - {b}" for b in bad))
    print(f"[regen-{control}] {names['R_PRED_DIR']}: complete, {len(cids)} pairs, predicted with "
          f"{rg.EVAL_CHK} as it is now, every prediction newer than the checkpoint")
    if args.print_names:
        for k, v in names.items():
            print(f"{k}={shlex.quote(str(v))}")
    return 0


def _selftest() -> int:
    import tempfile
    print("  (the STOP lines below are the refusals being tested)")
    with tempfile.TemporaryDirectory() as dd:
        d = Path(dd)
        images, prevseg = d / "stored" / "imagesTs", d / "stored" / "prevsegTs"
        images.mkdir(parents=True)
        prevseg.mkdir()
        cids = ["corr_a_step03", "corr_b_step06", "corr_b_step09"]
        for c in cids:
            (images / f"{c}_0000.nii.gz").write_text("ct " + c)
            (prevseg / f"{c}.nii.gz").write_text("prior " + c)
        smap = {"control": "B", "n": 3, "cases": {c: {"source_id": c[5:6], "step": int(c[-2:]),
                                                      "pred_file": c + ".nii.gz"} for c in cids}}
        sel2 = [{"case_id": cids[0]}, {"case_id": cids[2]}]
        tgt = d / "new" / "fold_0_subset"
        assert build_inputs(tgt, images, prevseg, smap, sel2) == "created"
        links = sorted(p for p in tgt.rglob("*.nii.gz"))
        assert len(links) == 4 and all(p.is_symlink() for p in links)
        assert (tgt / "imagesTs" / f"{cids[0]}_0000.nii.gz").read_text() == "ct " + cids[0]
        m = ss.load_json(tgt / "test_cases_map.json")
        assert sorted(m["cases"]) == [cids[0], cids[2]] and m["n"] == 2 and m["control"] == "B"
        assert build_inputs(tgt, images, prevseg, smap, sel2) == "unchanged"
        before = sorted((str(p), os.readlink(p)) for p in links)
        try:
            build_inputs(tgt, images, prevseg, smap, [{"case_id": cids[1]}])
            raise AssertionError("another selection was written over an existing folder")
        except SystemExit:
            pass
        assert sorted((str(p), os.readlink(p)) for p in tgt.rglob("*.nii.gz")) == before
        (prevseg / f"{cids[1]}.nii.gz").unlink()
        try:
            build_inputs(d / "new" / "other", images, prevseg, smap, [{"case_id": cids[1]}])
            raise AssertionError("a missing stored prior was accepted")
        except SystemExit:
            pass
        assert not (d / "new" / "other").exists()
        stored_now = sorted(p.name for p in (d / "stored").rglob("*.nii.gz"))
        assert len(stored_now) == 5, "a stored input was touched"
    print("  ok    inputs are links to the stored files plus the restricted map; a second call changes nothing; "
          "another selection, or a missing stored file, is refused and nothing is written")

    old = {"save_probabilities": False, "num_parts": 1, "part_id": 0, "num_processes_preprocessing": 3,
           "num_processes_segmentation_export": 3, "overwrite": False}
    assert options_differ(old, dict(old, overwrite=True)) == []
    assert len(options_differ(old, dict(old, save_probabilities=True, num_parts=2))) == 2
    assert options_differ(None, {}) == []
    print("  ok    the options nnunetv2 records must equal the original call's; 'overwrite' is the one that "
          "must differ (True now)")

    F = rg.frozen_best_problems
    assert F(True, True, 300, "300", 300, 10.0, 10.0) == [] and F(True, True, 300, 300, 212, 5.0, 10.0) == []
    for bad in ((True, False, None, 300, 40, 5.0, None),      # mid-training: no checkpoint_final.pth yet
                (True, True, 250, 300, 212, 5.0, 10.0),       # final of another length
                (True, True, 300, None, 212, 5.0, 10.0),      # no num_epochs to compare with
                (True, True, 300, 300, 212, 11.0, 10.0),      # best written after the end of training
                (True, True, 300, 300, None, 5.0, 10.0),      # best without a stored epoch
                (False, True, 300, 300, None, None, 10.0)):   # no checkpoint_best.pth
        assert F(*bad), f"accepted {bad}"
    try:
        check_frozen({"best": "/m/fold_0/checkpoint_best.pth", "problems": F(True, False, None, 300, 40, 5.0, None)})
        raise AssertionError("a checkpoint_best.pth of a running training was accepted")
    except SystemExit:
        pass
    print("  ok    checkpoint_best.pth is used only after the training ended (checkpoint_final.pth of the full "
          "length exists and is not older); mid-training it is refused")

    prov = {"status": "complete", "checkpoint": {"name": rg.EVAL_CHK, "sha256": "s", "mtime": 100.0},
            "case_ids": ["a", "b"]}
    t = {"a": 200.0, "b": 201.0}
    assert verify_provenance(prov, Path("x"), ["a", "b"], 100.0, "s", t) == []
    assert verify_provenance(dict(prov, status="started"), Path("x"), ["a", "b"], 100.0, "s", t)
    assert verify_provenance(prov, Path("x"), ["a", "b", "c"], 100.0, "s", dict(t, c=300.0))
    assert verify_provenance(prov, Path("x"), ["a", "b"], 100.0, "other", t)
    assert verify_provenance(prov, Path("x"), ["a", "b"], 100.0, "s", {"a": 200.0})
    assert any("OLDER" in b for b in verify_provenance(prov, Path("x"), ["a", "b"], 100.0, "s", {"a": 50.0, "b": 201.0}))
    assert verify_provenance(dict(prov, checkpoint=dict(prov["checkpoint"], name="checkpoint_final.pth")),
                             Path("x"), ["a", "b"], 100.0, "s", t)
    print("  ok    a folder is read only when its provenance is complete, names checkpoint_best.pth as it is "
          "now, lists exactly the selection, and no prediction is older than the checkpoint")

    names = rg.run_names("B", {"CTRL_DATASET_ID": "855", "CTRL_DATASET_NAME": "X_B", "CONFIGURATION": "3d_fullres",
                               "CORRECTOR_TRAINER": "T"}, 0, "subset") if os.environ.get("nnUNet_results") else None
    env = {"CTRL_DATASET_NAME": "X_B"}
    a, b = rg.new_pred_dir(env, 0, "all"), rg.new_pred_dir(env, 0, "subset")
    assert a.name == "fold_0" and b.name == "fold_0_subset" and a.parent.name == "X_B__best" == b.parent.name
    assert rg.old_pred_dir(env, 0).parent.name == "X_B" and rg.old_pred_dir(env, 0) not in (a, b)
    assert rg.new_input_dir(env, 0, "subset").parent.name == "X_B__best"
    t1, t2 = rg.table_names("/p/e/metrics_long.csv", 0, "all", False), rg.table_names("/p/e/metrics_long.csv", 0, "all", True)
    assert {t1["csv"].name, t2["csv"].name, t1["index"].name} & {"metrics_long.csv", "mask_index.json"} == set()
    assert t1["csv"] != t2["csv"] and str(t1["csv"].parent) == "/p/e"
    del names
    print("  ok    new predictions go to <name>__best/fold_<f> (subset: fold_<f>_subset), never into the old "
          "folder; the new table never carries the paper's file names")
    print("REGENERATE STAGE-2 SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", choices=("prepare", "finish", "verify", "checkpoint"))
    ap.add_argument("--use", choices=("best", "final"), default="best", help="checkpoint: which file is to be used")
    ap.add_argument("--fold-dir", default=None, help="checkpoint: a fold folder; exit 1 when its "
                    "checkpoint_best.pth must not be used yet")
    ap.add_argument("--control", choices=("B", "C", "b", "c"))
    ap.add_argument("--fold", default="0")
    ap.add_argument("--selection", choices=ss.SELECTIONS)
    ap.add_argument("--config", default=None)
    ap.add_argument("--mask-index", default=str(ss.PAPER_MASK_INDEX))
    ap.add_argument("--command", default=None, help="finish: the nnUNetv2_predict command line that ran")
    ap.add_argument("--print-names", action="store_true", help="verify: also print the run's shell lines")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _selftest()
    if args.what == "checkpoint":
        if not args.fold_dir:
            ap.error("checkpoint needs --fold-dir")
        st = rg.checkpoint_state(Path(args.fold_dir))
        if args.use == "final":      # D1: only that the training ended with the full length
            st["problems"] = rg.frozen_best_problems(True, st["final_epoch"] is not None, st["final_epoch"],
                                                     st["num_epochs_debug_json"], 0, None, None)
            if st["problems"]:
                raise ss.Stop(f"{rg.FINAL_CHK} of {args.fold_dir} must not be used:\n"
                              + "\n".join(f"      - {b}" for b in st["problems"]))
            print(f"[checkpoint] {st['final']}: stored epoch {st['final_epoch']} = num_epochs of debug.json, "
                  f"written {rg.fmt_t(st['final_mtime'])}")
            if st["best_epoch"] is not None:
                print(f"[checkpoint] for reading: {rg.EVAL_CHK} of this fold stores epoch {st['best_epoch']}")
            return 0
        check_frozen(st)
        same = "the same file content" if st["best_sha256"] == st["final_sha256"] else "another file"
        print(f"[checkpoint] training ended: {rg.FINAL_CHK} stores epoch {st['final_epoch']} = num_epochs of debug.json")
        print(f"[checkpoint] {st['best']}: stored epoch {st['best_epoch']}, written "
              f"{rg.fmt_t(st['best_mtime'])}, not after {rg.FINAL_CHK} ({same} as {rg.FINAL_CHK})")
        return 0
    if not (args.what and args.control and args.selection):
        ap.error("say prepare|finish|verify with --control and --selection")
    return {"prepare": run_prepare, "finish": run_finish, "verify": run_verify}[args.what](args)


if __name__ == "__main__":
    sys.exit(main())
