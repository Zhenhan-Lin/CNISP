#!/usr/bin/env python3
"""Shell variables and gates for the single-stage (D1) launchers.

    S_ENV="$(python3 nnunet-c/scripts/single_stage_env.py --require plan)" || exit 1
    eval "$S_ENV"

Nothing is restated here:
  * B's identities (dataset, configuration, trainer, the Dataset835 checkpoint)
    come from ``scripts/corrector_env.py --control B``;
  * what B's run recorded (fold, epochs, LR, strata, stratified batching, the
    prior-augmentation knobs) comes from B's debug.json through the inventory.

Every D1 model is evaluated with checkpoint_final.pth (the weights at the end of training); no other checkpoint
rule and no sensitivity run.

Gates (``--require``, repeatable; ``inventory`` always applies):
    inventory   the TRAINING gate of inventory.json says PASS (facts, A1 to A4);
                the identities are still the ones it was written for; every file
                it looked at is still the same file
    env         the environment check (B0) passed
    modules     the installed runtime modules, corrector_resampling.py and the
                single-stage trainer are the repository's (nothing is installed
                here); with ``--record <file>`` their SHA-256, the host, the GPU
                and the nnunetv2 / torch versions are written to that new file
    plan        the derived plan exists and is exactly the derivation of B's plan
    smoke       the smoke test passed for this inventory, this derived plan, this
                trainer file and this Dataset835 checkpoint
    comparison  the comparison gate: the inventory's part on the paper's table
                (A6) passed, and B's NEW predictions of this fold and selection
                are complete (provenance.json, checkpoint_best.pth as it is now)

The training gate is inventory + env + modules + plan + smoke. Every step that
compares D1 with B asks for ``comparison`` too.

``--export-training-env`` adds ``export CORRECTOR_...=`` lines: the values B's
debug.json records, as the environment variables B's trainer classes read.

``--fold F`` must be the fold B was trained on. With ``--selection subset|all``
the places of that test run are printed too (S_PRED_DIR, S_MAP, S_EVAL_CSV, ...,
``lib.single_stage.run_names``) and those of B's new predictions of the same
selection (B_NEW_PRED_DIR, B_NEW_EVAL_CSV).

A failed gate prints STOP on stderr and exits 2 (the launcher then stops).

    python3 nnunet-c/scripts/single_stage_env.py --self-test
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import stage2_regen as rg  # noqa: E402

GATES = ("inventory", "env", "modules", "plan", "smoke", "comparison")
IDENTITY_KEYS = ("CTRL_DATASET_ID", "CTRL_DATASET_NAME", "CONFIGURATION",
                 "CORRECTOR_TRAINER", "REF_CKPT")


def recorded_training_env(b_run: Dict) -> Dict[str, str]:
    """B's debug.json record -> the environment variables its trainer reads.

    nnUNetTrainer_corrector:     CORRECTOR_EPOCHS, CORRECTOR_LR
    nnUNetTrainer_OrbitalCascade: CORRECTOR_STRATA, CORRECTOR_STRATIFIED and the
    prior-augmentation knobs. The single-stage trainer has no prior channels, so
    the last four change nothing in D1; they are exported only so that D1's
    debug.json records what B's records.
    """
    need = ("num_epochs", "initial_lr", "strata", "stratified")
    missing = [k for k in need if b_run.get(k) is None]
    if missing:
        raise ss.Stop(f"the inventory has no record of {missing} for B's run")
    env = {
        "CORRECTOR_EPOCHS": str(int(b_run["num_epochs"])),
        "CORRECTOR_LR": repr(float(b_run["initial_lr"])),
        "CORRECTOR_STRATA": ",".join(str(int(s)) for s in b_run["strata"]),
        "CORRECTOR_STRATIFIED": "1" if b_run["stratified"] is True else "0",
    }
    if b_run.get("prior_aug") is not None:
        env["CORRECTOR_PRIOR_AUG"] = "1" if b_run["prior_aug"] is True else "0"
    if b_run.get("jitter_max") is not None:
        env["CORRECTOR_JITTER_VOXELS"] = ",".join(str(int(v)) for v in b_run["jitter_max"])
    if b_run.get("drop_all") is not None:
        env["CORRECTOR_DROP_ALL"] = repr(float(b_run["drop_all"]))
    if b_run.get("drop_each") is not None:
        env["CORRECTOR_DROP_EACH"] = repr(float(b_run["drop_each"]))
    return env


def yaml_differences(b_run: Dict, env: Dict[str, str]) -> List[str]:
    """Where corrector.yaml (through corrector_env.py) differs from B's record."""
    out = []
    if env.get("CORRECTOR_EPOCHS") not in (None, "") and int(env["CORRECTOR_EPOCHS"]) != int(b_run["num_epochs"]):
        out.append(f"corrector.yaml says epochs={env['CORRECTOR_EPOCHS']}; B's debug.json records "
                   f"{b_run['num_epochs']}. B's record is used.")
    if env.get("CORRECTOR_LR") not in (None, "") and \
            abs(float(env["CORRECTOR_LR"]) - float(b_run["initial_lr"])) > 1e-12:
        out.append(f"corrector.yaml says initial_lr={env['CORRECTOR_LR']}; B's debug.json records "
                   f"{b_run['initial_lr']}. B's record is used.")
    return out


def check_identity(inv: Dict, env: Dict[str, str]) -> None:
    rec = inv.get("identity", {})
    bad = [f"{k}: inventory {rec.get(k)!r}, now {env.get(k)!r}"
           for k in IDENTITY_KEYS if str(rec.get(k)) != str(env.get(k))]
    if bad:
        raise ss.Stop("corrector.yaml or $nnUNet_results changed since the inventory was written:\n"
                      + "\n".join(f"      - {b}" for b in bad))


def gate_env() -> Dict:
    if not rg.ENV_CHECK_JSON.is_file():
        raise ss.Stop(f"no environment check at {rg.ENV_CHECK_JSON}. "
                      f"Run nnunet-c/run_check_env_reproduces.sh first.")
    ec = ss.load_json(rg.ENV_CHECK_JSON)
    if ec.get("status") != "PASS":
        raise ss.Stop(f"the environment check ({rg.ENV_CHECK_JSON}) did not pass: {ec.get('text')}")
    return ec


def gate_modules(plan_path: Path, env: Dict[str, str], record: Optional[str], what: str) -> List[Dict]:
    """Refuse unless the installed modules are the repository's; record their SHA-256."""
    import json
    import time
    plan = ss.load_json(plan_path)
    with _stdout_to_stderr():
        rows = rg.check_modules(plan, env["CONFIGURATION"], with_single_stage_trainer=True)
    if record:
        rec = ss.refuse_overwrite(record)
        rec.parent.mkdir(parents=True, exist_ok=True)
        with open(rec, "x") as f:
            json.dump({"what": what, "modules": rows, "versions": rg.runtime_versions(),
                       "git": {"commit": ss.git_head()}, "plan": str(plan_path),
                       "plan_sha256": ss.sha256_file(plan_path),
                       "created": time.strftime("%Y-%m-%d %H:%M:%S %Z")}, f, indent=1)
        print(f"[single-stage] modules, host, GPU and versions recorded: {rec}", file=sys.stderr)
    return rows


class _stdout_to_stderr:
    def __enter__(self):
        self._o, sys.stdout = sys.stdout, sys.stderr

    def __exit__(self, *a):
        sys.stdout = self._o


def gate_comparison(inv_path: Path, env: Dict[str, str], fold, selection: str, mask_index) -> Dict:
    """B's new predictions of this selection are there, complete, and made by
    checkpoint_best.pth as it is now (scripts/regenerate_stage2.py: one copy)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import regenerate_stage2 as rs
    ss.load_inventory(inv_path, comparison=True)
    names = rg.run_names(ss.B_CONTROL, env, fold, selection)
    prov_p = Path(names["R_PROVENANCE"])
    if not prov_p.is_file():
        raise ss.Stop(f"B has no new predictions for '{selection}' yet ({prov_p}). Every comparison "
                      f"waits for them:  bash nnunet-c/run_regenerate_stage2.sh B {fold} {selection}")
    cids = [p["case_id"] for p in rs.sel.select_pairs(
        rg.stage2_pairs(ss.load_json(mask_index), ss.B_CONTROL, env, fold), selection)]
    ckpt = Path(names["R_FOLD_DIR"]) / rg.EVAL_CHK
    bad = rs.verify_provenance(ss.load_json(prov_p), Path(names["R_PRED_DIR"]), cids,
                               ckpt.stat().st_mtime if ckpt.is_file() else None,
                               ss.sha256_file(ckpt) if ckpt.is_file() else "missing",
                               rs.pred_mtimes(Path(names["R_PRED_DIR"])))
    if bad:
        raise ss.Stop(f"B's new predictions ({names['R_PRED_DIR']}) must not be read:\n"
                      + "\n".join(f"      - {b}" for b in bad))
    return names


def gate_plan(inv: Dict, env: Dict[str, str]) -> Path:
    """The derived plan on disk is exactly the derivation of the pinned B plan."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_single_stage_plan as bsp
    src = Path(inv["data"]["plan_path"])
    dst = src.with_name(f"{ss.S_PLAN_NAME}.json")
    if not dst.is_file():
        raise ss.Stop(f"the derived plan does not exist: {dst}\n"
                      f"      run nnunet-c/scripts/build_single_stage_plan.py first.")
    want, _ = bsp.derive_single_stage_plan(ss.load_json(src), env["CONFIGURATION"],
                                           ss.B_PLAN_NAME, ss.S_PLAN_NAME)
    if ss.load_json(dst) != want:
        raise ss.Stop(f"{dst} is not the derivation of {src.name} (it was edited, or B's plan "
                      f"is another one now).")
    return dst


def gate_smoke(inv_path: Path, plan_path: Path, env: Dict[str, str]) -> Dict:
    sm = ss.load_smoke()
    want = {
        "inventory_sha256": ss.sha256_file(inv_path),
        "plan_sha256": ss.sha256_file(plan_path),
        "trainer_sha256": ss.sha256_file(ss.ENGINE_DIR / ss.S_TRAINER_FILE),
    }
    bad = [k for k, v in want.items() if sm.get(k) != v]
    if sm.get("ref_ckpt") != env["REF_CKPT"]:
        bad.append("ref_ckpt")
    if bad:
        raise ss.Stop(f"{ss.SMOKE_JSON} was made for another {', '.join(bad)}. Move it away and "
                      f"run nnunet-c/run_smoke_single_stage.sh again.")
    return sm


def build_lines(inv: Dict, env: Dict[str, str]) -> Dict[str, object]:
    b = inv["b_run"]
    t = inv["test_inputs"]
    lines: Dict[str, object] = {
        # B's identities (scripts/corrector_env.py --control B)
        "CTRL_DATASET_ID": env["CTRL_DATASET_ID"],
        "CTRL_DATASET_NAME": env["CTRL_DATASET_NAME"],
        "CONFIGURATION": env["CONFIGURATION"],
        "B_TRAINER": env["CORRECTOR_TRAINER"],
        "REF_CKPT": env["REF_CKPT"],
        "NNUNET_CONFIG_YAML": env.get("NNUNET_CONFIG_YAML", ""),
        # names
        "B_PLAN_NAME": ss.B_PLAN_NAME, "S_PLAN_NAME": ss.S_PLAN_NAME,
        "S_TRAINER": ss.S_TRAINER, "S_TAG": ss.S_TAG, "S_ARM": ss.S_ARM,
        "D1_TRAINER": Path(ss.S_TRAINER_FILE).stem,     # the class D1's trainer file is named after
        # B's run, as recorded
        "B_FOLD": b["fold"],
        "B_MODEL_DIR": b["model_dir"], "B_FOLD_DIR": b["fold_dir"],
        "B_IMAGES_TS": t["images_ts"], "B_PREVSEG_TS": t["prevseg_ts"],
        "B_MAP": t["map"], "B_OLD_PRED_DIR": t["b_pred_dir"],
        "PREPROCESSED_DIR": inv["data"]["preprocessed_dataset_dir"],
        "PAPER_MASK_INDEX": inv["paper"]["mask_index"],
        "PAPER_METRICS_CSV": inv["paper"]["metrics_csv"],
        # D1's own places
        "S_MODEL_DIR": ss.s_model_dir(env),
        "S_PLAN_PATH": Path(inv["data"]["plan_path"]).with_name(f"{ss.S_PLAN_NAME}.json"),
        "S_STAGING": ss.STAGING,
        "S_PRED_ROOT": ss.s_prediction_root(),
        "S_INVENTORY": ss.INVENTORY_JSON,
    }
    for k, v in recorded_training_env(b).items():
        lines["B_" + k] = v            # B_CORRECTOR_EPOCHS, B_CORRECTOR_LR, ...
    return lines


def run(args) -> int:
    require = set(args.require or [])
    inv_path = Path(args.inventory)
    inv = ss.load_inventory(inv_path)
    env = ss.corrector_env(ss.B_CONTROL, args.config)
    check_identity(inv, env)
    n = ss.check_pins(inv)
    print(f"[single-stage] inventory: training gate PASS ({inv.get('created')}); {n} recorded files "
          f"unchanged", file=sys.stderr)
    for d in yaml_differences(inv["b_run"], env):
        print(f"[single-stage] NOTE: {d}", file=sys.stderr)
    if "env" in require:
        ec = gate_env()
        print(f"[single-stage] environment check PASS ({ec.get('created')}; {ec.get('text')})", file=sys.stderr)
    plan_path = gate_plan(inv, env) if (require & {"plan", "smoke", "modules"}) else None
    if plan_path is not None:
        print(f"[single-stage] derived plan verified: {plan_path}", file=sys.stderr)
    if "modules" in require:
        gate_modules(plan_path, env, args.record, args.what or "")
    elif args.record:
        raise ss.Stop("--record needs --require modules")
    if "smoke" in require:
        sm = gate_smoke(inv_path, plan_path, env)
        print(f"[single-stage] smoke test PASS ({sm.get('created')})", file=sys.stderr)
    lines = build_lines(inv, env)
    if args.fold is not None and str(args.fold) != str(inv["b_run"]["fold"]):
        raise ss.Stop(f"fold {args.fold} is not the fold B was trained on "
                      f"({inv['b_run']['fold']}). D1 uses B's fold and B's split.")
    fold = args.fold if args.fold is not None else inv["b_run"]["fold"]
    if args.selection:
        lines.update(ss.run_names(fold, args.selection))
        b_new = rg.run_names(ss.B_CONTROL, env, fold, args.selection)
        lines.update({"B_NEW_PRED_DIR": b_new["R_PRED_DIR"], "B_NEW_EVAL_CSV": b_new["R_EVAL_CSV"]})
    if "comparison" in require:
        if not args.selection:
            raise ss.Stop("--require comparison needs --selection")
        b_new = gate_comparison(inv_path, env, fold, args.selection, inv["paper"]["mask_index"])
        print(f"[single-stage] comparison gate PASS: B's new predictions of '{args.selection}' are "
              f"complete ({b_new['R_PRED_DIR']})", file=sys.stderr)
    for k, v in lines.items():
        print(f"{k}={shlex.quote(str(v))}")
    if args.export_training_env:
        # what B's debug.json records, as the variables B's trainer classes read
        for k, v in recorded_training_env(inv["b_run"]).items():
            print(f"export {k}={shlex.quote(v)}")
    return 0


def _selftest() -> int:
    print("  (the STOP lines below are the refusals being tested)")
    b = {"num_epochs": 300, "initial_lr": 0.01, "strata": [3, 6, 9], "stratified": True,
         "prior_aug": True, "jitter_max": [4, 2, 2], "drop_all": 0.1, "drop_each": 0.25}
    e = recorded_training_env(b)
    assert e == {"CORRECTOR_EPOCHS": "300", "CORRECTOR_LR": "0.01", "CORRECTOR_STRATA": "3,6,9",
                 "CORRECTOR_STRATIFIED": "1", "CORRECTOR_PRIOR_AUG": "1",
                 "CORRECTOR_JITTER_VOXELS": "4,2,2", "CORRECTOR_DROP_ALL": "0.1",
                 "CORRECTOR_DROP_EACH": "0.25"}, e
    # the strings must give back exactly what the trainers parse
    assert int(e["CORRECTOR_EPOCHS"]) == 300 and float(e["CORRECTOR_LR"]) == 0.01
    assert tuple(int(x) for x in e["CORRECTOR_STRATA"].split(",")) == (3, 6, 9)
    assert float(e["CORRECTOR_DROP_ALL"]) == 0.1 and float(e["CORRECTOR_DROP_EACH"]) == 0.25
    print(f"  ok    B's record -> trainer environment: {e}")
    e2 = recorded_training_env(dict(b, stratified=False, initial_lr=0.005))
    assert e2["CORRECTOR_STRATIFIED"] == "0" and float(e2["CORRECTOR_LR"]) == 0.005
    try:
        recorded_training_env({"num_epochs": 300})
        raise AssertionError("missing record accepted")
    except SystemExit:
        pass
    print("  ok    stock sampling recorded -> CORRECTOR_STRATIFIED=0; a missing record stops")
    d = yaml_differences(b, {"CORRECTOR_EPOCHS": "200", "CORRECTOR_LR": "0.005"})
    assert len(d) == 2 and all("B's record is used" in x for x in d)
    assert yaml_differences(b, {"CORRECTOR_EPOCHS": "300", "CORRECTOR_LR": "0.01"}) == []
    print("  ok    corrector.yaml differing from B's record is said, and B's record wins")
    inv = {"identity": {"CTRL_DATASET_ID": "855", "CTRL_DATASET_NAME": "X", "CONFIGURATION": "3d_fullres",
                        "CORRECTOR_TRAINER": "T", "REF_CKPT": "/r/c.pth"}}
    env = dict(inv["identity"])
    check_identity(inv, env)
    try:
        check_identity(inv, dict(env, REF_CKPT="/other/c.pth"))
        raise AssertionError("changed identity accepted")
    except SystemExit:
        pass
    print("  ok    identities that changed since the inventory stop the launcher")
    # pins: a changed file is caught
    import tempfile
    with tempfile.TemporaryDirectory() as dd:
        f = Path(dd) / "plan.json"
        f.write_text("{}")
        pinned = {"pins": [{"what": "plan", "path": str(f), "sha256": ss.sha256_file(f)}]}
        assert ss.check_pins(pinned) == 1
        f.write_text('{"x": 1}')
        try:
            ss.check_pins(pinned)
            raise AssertionError("changed file accepted")
        except SystemExit:
            pass
        f.unlink()
        try:
            ss.check_pins(pinned)
            raise AssertionError("missing file accepted")
        except SystemExit:
            pass
    print("  ok    a file the inventory looked at that changed or vanished stops the launcher")
    # test-run names
    a = ss.run_names(0, "subset")
    b2 = ss.run_names(0, "all")
    assert a["S_CHK"] == b2["S_CHK"] == "checkpoint_final.pth"
    assert a["S_PRED_DIR"] == b2["S_PRED_DIR"] and a["S_PRED_DIR"].name == "fold_0"
    assert a["S_EVAL_CSV"].name == "eval_S_fold0.csv"
    assert all(a[k] != b2[k] for k in a if k not in ("S_PRED_DIR", "S_CHK")), "subset and all share an output"
    try:
        ss.run_names(0, "some")
        raise AssertionError("accepted an unknown selection")
    except SystemExit:
        pass
    print("  ok    test-run names: always checkpoint_final.pth; subset and all share only the "
          "prediction folder")
    # the two gates of the inventory are separate
    import json
    with tempfile.TemporaryDirectory() as dd:
        f = Path(dd) / "inventory.json"
        f.write_text(json.dumps({"status": "PASS", "comparison_status": "STOP",
                                 "comparison_stop_reasons": ["A6: x"]}))
        assert ss.load_inventory(f)["status"] == "PASS"
        try:
            ss.load_inventory(f, comparison=True)
            raise AssertionError("comparison gate ignored")
        except SystemExit:
            pass
        f.write_text(json.dumps({"status": "STOP", "stop_reasons": ["A2: y"], "comparison_status": "PASS"}))
        try:
            ss.load_inventory(f)
            raise AssertionError("training gate ignored")
        except SystemExit:
            pass
        f.write_text(json.dumps({"status": "PASS"}))
        try:
            ss.load_inventory(f)
            raise AssertionError("an inventory of the old kind was accepted")
        except SystemExit:
            pass
    print("  ok    inventory: the training gate (A1 to A4) and the comparison gate (A6) are read "
          "separately; an inventory written before they were separated is refused")
    print("SINGLE-STAGE ENV SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--require", action="append", choices=GATES, default=[])
    ap.add_argument("--config", default=None, help="corrector.yaml (default: the repo's)")
    ap.add_argument("--inventory", default=str(ss.INVENTORY_JSON))
    ap.add_argument("--export-training-env", action="store_true",
                    help="also print `export CORRECTOR_...=` lines with the values B's debug.json "
                         "records (epochs, LR, strata, stratified batching, prior-aug knobs)")
    ap.add_argument("--fold", default=None, help="must be B's fold")
    ap.add_argument("--selection", choices=ss.SELECTIONS, default=None,
                    help="also print the places of this test run")
    ap.add_argument("--record", default=None,
                    help="with --require modules: new JSON file for the module SHA-256, host, GPU and versions")
    ap.add_argument("--what", default=None, help="with --record: what is about to run")
    ap.add_argument("--trainer", default=None,
                    help="Task D2: one of lib.single_stage.S_VARIANTS instead of D1's trainer (default)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _selftest()
    ss.use_trainer(args.trainer)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
