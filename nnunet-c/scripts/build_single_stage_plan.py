#!/usr/bin/env python3
"""Derive the single-stage plan (Task D1, part B) from B's finetune plan.

Writes ``nnUNetPlansFinetuneSingle.json`` beside ``nnUNetPlansFinetune.json`` in
``$nnUNet_preprocessed/Dataset855_.../``: a copy of B's plan in which

  1. ``plans_name`` is the new name,
  2. ``previous_stage`` is removed from the trained configuration (3d_fullres),
  3. the mirror configuration that exists only for the cascade (the key that
     ``previous_stage`` named) is removed.

Nothing else changes. In particular ``data_identifier`` stays
``nnUNetPlansFinetune_3d_fullres``: D1 reads the SAME preprocessed arrays as B and
nothing is preprocessed or resampled again.

The script prints the key-by-key difference between the two plans and stops on any
difference beyond these three. It never overwrites: an identical file that is
already there is left alone, a different one is a STOP.

Usage (GPU box, after the inventory says PASS):
    python3 nnunet-c/scripts/build_single_stage_plan.py
    python3 nnunet-c/scripts/build_single_stage_plan.py --dry-run     # print only

Pure logic check (numpy-free, runs anywhere):
    python3 nnunet-c/scripts/build_single_stage_plan.py --self-test
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib.single_stage import plan_diff  # noqa: E402


class PlanError(Exception):
    """The source plan is not what the task text says."""


def resolve_configuration(plan: Dict, name: str, _visited: Tuple[str, ...] = ()) -> Dict:
    """nnunetv2 PlansManager._internal_resolve_configuration_inheritance."""
    cfgs = plan["configurations"]
    if name not in cfgs:
        raise PlanError(f"configuration {name!r} not in the plan ({sorted(cfgs)})")
    cfg = copy.deepcopy(cfgs[name])
    if "inherits_from" in cfg:
        parent = cfg["inherits_from"]
        if parent in _visited or parent == name:
            raise PlanError(f"circular inherits_from at {name!r}")
        base = resolve_configuration(plan, parent, _visited + (name,))
        base.update(cfg)
        cfg = base
    return cfg


def derive_single_stage_plan(plan: Dict, configuration: str,
                             src_name: str = ss.B_PLAN_NAME,
                             new_name: str = ss.S_PLAN_NAME) -> Tuple[Dict, str]:
    """Return (new_plan, mirror_key). Raises PlanError where the source plan is
    not B's native-cascade plan as build_finetune_plan.py --cascade writes it."""
    if plan.get("plans_name") != src_name:
        raise PlanError(f"plans_name is {plan.get('plans_name')!r}, expected {src_name!r}")
    cfgs = plan.get("configurations", {})
    if configuration not in cfgs:
        raise PlanError(f"configuration {configuration!r} not in the plan ({sorted(cfgs)})")
    cfg = cfgs[configuration]
    if "inherits_from" in cfg:
        raise PlanError(f"{configuration} inherits_from {cfg['inherits_from']!r}: "
                        f"previous_stage could come back through the parent")
    mirror = cfg.get("previous_stage")
    if not isinstance(mirror, str) or not mirror:
        raise PlanError(f"{configuration} has no previous_stage: this is not the cascade plan")
    if cfg.get("data_identifier") != f"{src_name}_{configuration}":
        raise PlanError(f"{configuration}.data_identifier is {cfg.get('data_identifier')!r}, "
                        f"expected {src_name}_{configuration!s}")
    if mirror not in cfgs:
        raise PlanError(f"previous_stage names {mirror!r}, which is not a configuration")

    # the mirror must exist only for the cascade: the trained configuration without
    # previous_stage, plus next_stage back to it and its own data_identifier.
    drop_m = {"next_stage", "data_identifier"}
    drop_c = {"previous_stage", "data_identifier"}
    mirror_core = {k: v for k, v in cfgs[mirror].items() if k not in drop_m}
    cfg_core = {k: v for k, v in cfg.items() if k not in drop_c}
    if mirror_core != cfg_core:
        d = plan_diff(cfg_core, mirror_core)
        raise PlanError(f"configuration {mirror!r} is not a pure mirror of {configuration}: "
                        + "; ".join(f"{p} {kind}" for p, kind, _, _ in d[:8]))
    nxt = cfgs[mirror].get("next_stage")
    if nxt not in (configuration, [configuration]):
        raise PlanError(f"{mirror}.next_stage is {nxt!r}, expected {configuration!r}")
    for name, other in cfgs.items():
        if name in (configuration, mirror):
            continue
        for key in ("previous_stage", "inherits_from"):
            if other.get(key) == mirror:
                raise PlanError(f"configuration {name!r} refers to {mirror!r} ({key}): "
                                f"the mirror does not exist only for {configuration}")
        ns = other.get("next_stage")
        if ns == mirror or (isinstance(ns, list) and mirror in ns):
            raise PlanError(f"configuration {name!r} has next_stage {mirror!r}")

    new = copy.deepcopy(plan)
    new["plans_name"] = new_name
    del new["configurations"][configuration]["previous_stage"]
    del new["configurations"][mirror]

    resolved = resolve_configuration(new, configuration)
    if resolved.get("previous_stage") is not None:
        raise PlanError("derived configuration still resolves to a previous_stage")
    if resolved.get("data_identifier") != cfg["data_identifier"]:
        raise PlanError("derived configuration changed data_identifier")
    return new, mirror


def expected_differences(configuration: str, mirror: str) -> List[Tuple[str, str]]:
    return [("plans_name", "changed"),
            (f"configurations.{configuration}.previous_stage", "removed"),
            (f"configurations.{mirror}", "removed")]


def check_only_three(plan: Dict, new: Dict, configuration: str, mirror: str):
    d = plan_diff(plan, new)
    got = sorted((p, kind) for p, kind, _, _ in d)
    want = sorted(expected_differences(configuration, mirror))
    if got != want:
        extra = [x for x in got if x not in want]
        missing = [x for x in want if x not in got]
        raise PlanError(f"difference beyond the three allowed ones: extra={extra} missing={missing}")
    return d


def _short(v, n: int = 70) -> str:
    s = json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else repr(v)
    return s if len(s) <= n else s[: n - 3] + "..."


def print_diff(d, src_label: str, new_label: str) -> None:
    print(f"key-by-key difference  ({src_label}  ->  {new_label}):")
    for p, kind, old, new in d:
        if kind == "changed":
            print(f"  changed  {p}: {_short(old)} -> {_short(new)}")
        elif kind == "removed":
            what = (f"configuration with {len(old)} keys" if isinstance(old, dict)
                    else _short(old))
            print(f"  removed  {p}  (was {what})")
        else:
            print(f"  added    {p}: {_short(new)}")
    print(f"  = {len(d)} difference(s); everything else is identical")


def dumps(plan: Dict) -> str:
    return json.dumps(plan, indent=4, sort_keys=False) + "\n"


def run(args) -> int:
    env = ss.corrector_env(ss.B_CONTROL, args.config)
    configuration = env["CONFIGURATION"]
    pp_dir = ss.preprocessed_dataset_dir(env)
    src = pp_dir / f"{ss.B_PLAN_NAME}.json"
    dst = pp_dir / f"{ss.S_PLAN_NAME}.json"
    print(f"[plan] source : {src}")
    print(f"[plan] derived: {dst}")
    if not src.is_file():
        raise ss.Stop(f"B's plan not found: {src}")

    if not args.no_inventory:
        inv = ss.load_inventory(args.inventory)
        want = inv.get("data", {}).get("plan_sha256")
        have = ss.sha256_file(src)
        if want != have:
            raise ss.Stop(f"{src} is not the file the inventory verified against B's run "
                          f"(sha256 {have[:12]}.. vs inventory {str(want)[:12]}..). "
                          f"Run the inventory again.")
        print(f"[plan] source is the plan the inventory verified (sha256 {have[:12]}..)")

    plan = ss.load_json(src)
    try:
        new, mirror = derive_single_stage_plan(plan, configuration)
        d = check_only_three(plan, new, configuration, mirror)
    except PlanError as e:
        raise ss.Stop(f"cannot derive the single-stage plan as written: {e}")
    print_diff(d, src.name, dst.name)
    print(f"[plan] {configuration}.data_identifier stays "
          f"{new['configurations'][configuration]['data_identifier']!r} "
          f"(same preprocessed arrays; nothing is preprocessed again)")

    # fact (a) against the nnunetv2 that is installed here, when there is one
    try:
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
        from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
        dj = ss.load_json(pp_dir / "dataset.json")
        for label, p in ((src.name, plan), (dst.name, new)):
            pm = PlansManager(copy.deepcopy(p))
            cm = pm.get_configuration(configuration)
            print(f"[plan] installed nnunetv2 reads {label}: previous_stage="
                  f"{cm.previous_stage_name!r} input_channels="
                  f"{determine_num_input_channels(pm, cm, dj)} "
                  f"data_identifier={cm.data_identifier!r}")
        pm = PlansManager(copy.deepcopy(new))
        cm = pm.get_configuration(configuration)
        if cm.previous_stage_name is not None or determine_num_input_channels(pm, cm, dj) != 1:
            raise ss.Stop("the installed nnunetv2 does not read the derived plan as a "
                          "1-channel, non-cascaded configuration")
    except ImportError:
        print("[plan] nnunetv2 not importable here: skipped the installed-version reading")

    if dst.exists():
        if ss.load_json(dst) == new:
            print(f"[plan] {dst.name} is already there and identical: nothing written")
            return 0
        raise ss.Stop(f"{dst} exists and differs from the plan derived now. D1 does not "
                      f"overwrite; compare it with B's plan and move it away yourself.")
    if args.dry_run:
        print("[plan] --dry-run: nothing written")
        return 0
    with open(dst, "x") as f:
        f.write(dumps(new))
    if ss.load_json(dst) != new:
        raise ss.Stop(f"wrote {dst} but it does not read back as derived")
    print(f"[plan] wrote {dst}  (sha256 {ss.sha256_file(dst)[:12]}..)")
    return 0


# ── self-test ────────────────────────────────────────────────────────
def _synthetic_plan() -> Dict:
    full = {
        "data_identifier": "nnUNetPlansFinetune_3d_fullres",
        "preprocessor_name": "DefaultPreprocessor", "batch_size": 2,
        "patch_size": [96, 160, 160], "spacing": [0.4765625, 0.4765625, 0.4765625],
        "normalization_schemes": ["CTNormalization"], "use_mask_for_norm": [False],
        "resampling_fn_data": "resample_data_or_seg_to_shape",
        "resampling_fn_data_kwargs": {"is_seg": False, "order": 3, "order_z": 0,
                                      "force_separate_z": None},
        "architecture": {"network_class_name": "PlainConvUNet",
                         "arch_kwargs": {"n_stages": 6}},
        "batch_dice": False,
    }
    mirror = copy.deepcopy(full)
    mirror["data_identifier"] = "nnUNetPlansFinetune_cnisp_prior"
    mirror["next_stage"] = "3d_fullres"
    full["previous_stage"] = "cnisp_prior"
    return {
        "dataset_name": "Dataset855_PHOTON_CT_CORR_B_stacked",
        "plans_name": "nnUNetPlansFinetune",
        "original_median_spacing_after_transp": [0.5, 0.5, 0.5],
        "transpose_forward": [0, 1, 2], "transpose_backward": [0, 1, 2],
        "configurations": {
            "2d": {"data_identifier": "nnUNetPlansFinetune_2d", "batch_size": 12},
            "3d_fullres": full,
            "cnisp_prior": mirror,
        },
        "foreground_intensity_properties_per_channel": {"0": {"mean": 40.0, "std": 60.0}},
    }


def _expect_error(fn, needle: str, label: str) -> None:
    try:
        fn()
    except PlanError as e:
        assert needle in str(e), f"{label}: wrong reason: {e}"
        print(f"  stop  {label}: {e}")
        return
    raise AssertionError(f"{label}: expected a PlanError")


def _selftest() -> int:
    import tempfile

    src = _synthetic_plan()
    frozen = copy.deepcopy(src)
    new, mirror = derive_single_stage_plan(src, "3d_fullres")
    assert src == frozen, "source plan was mutated"
    d = check_only_three(src, new, "3d_fullres", mirror)
    print_diff(d, "nnUNetPlansFinetune.json", "nnUNetPlansFinetuneSingle.json")
    assert mirror == "cnisp_prior" and len(d) == 3
    assert new["plans_name"] == "nnUNetPlansFinetuneSingle"
    assert "previous_stage" not in new["configurations"]["3d_fullres"]
    assert "cnisp_prior" not in new["configurations"]
    assert new["configurations"]["3d_fullres"]["data_identifier"] == "nnUNetPlansFinetune_3d_fullres"
    assert new["configurations"]["2d"] == src["configurations"]["2d"]
    assert list(new) == list(src), "top-level key order changed"
    assert resolve_configuration(new, "3d_fullres").get("previous_stage") is None
    assert resolve_configuration(src, "3d_fullres").get("previous_stage") == "cnisp_prior"
    assert json.loads(dumps(new)) == new, "the written text does not read back as derived"
    print("  ok    faithful cascade plan -> exactly the three differences")

    def variant(mut):
        p = _synthetic_plan()
        mut(p)
        return lambda: check_only_three(p, *_derive(p))

    def _derive(p):
        n, m = derive_single_stage_plan(p, "3d_fullres")
        return n, "3d_fullres", m

    _expect_error(variant(lambda p: p["configurations"]["3d_fullres"].pop("previous_stage")),
                  "no previous_stage", "plan without previous_stage")
    _expect_error(variant(lambda p: p["configurations"]["cnisp_prior"].__setitem__(
        "patch_size", [64, 64, 64])), "not a pure mirror", "mirror differs from 3d_fullres")
    _expect_error(variant(lambda p: p["configurations"].__setitem__(
        "extra", {"inherits_from": "cnisp_prior"})), "refers to", "mirror used by another configuration")
    _expect_error(variant(lambda p: p.__setitem__("plans_name", "nnUNetPlans")),
                  "plans_name", "unexpected plans_name")
    _expect_error(variant(lambda p: p["configurations"]["3d_fullres"].__setitem__(
        "data_identifier", "nnUNetPlans_3d_fullres")), "data_identifier", "foreign data_identifier")
    _expect_error(variant(lambda p: p["configurations"]["3d_fullres"].__setitem__(
        "inherits_from", "2d")), "inherits_from", "3d_fullres inherits from a parent")
    _expect_error(variant(lambda p: p["configurations"].pop("cnisp_prior")),
                  "not a configuration", "previous_stage names a missing key")
    _expect_error(variant(lambda p: p["configurations"]["cnisp_prior"].__setitem__(
        "next_stage", "2d")), "next_stage", "mirror points elsewhere")

    # a difference beyond the three is caught by the diff itself
    tampered = copy.deepcopy(new)
    tampered["configurations"]["3d_fullres"]["batch_size"] = 4
    _expect_error(lambda: check_only_three(src, tampered, "3d_fullres", mirror),
                  "beyond the three", "a fourth difference")

    # never overwrite
    with tempfile.TemporaryDirectory() as d_:
        dst = Path(d_) / "nnUNetPlansFinetuneSingle.json"
        with open(dst, "x") as f:
            f.write(dumps(new))
        assert json.load(open(dst)) == new
        try:
            open(dst, "x")
        except FileExistsError:
            print("  ok    an existing derived plan is not overwritten (exclusive create)")
        else:
            raise AssertionError("exclusive create did not refuse")
    print("SINGLE-STAGE PLAN SELF-TEST PASSED")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="corrector.yaml (default: the repo's)")
    ap.add_argument("--inventory", default=str(ss.INVENTORY_JSON))
    ap.add_argument("--no-inventory", action="store_true",
                    help="do not require a PASS inventory (for --dry-run inspection only)")
    ap.add_argument("--dry-run", action="store_true", help="print the difference, write nothing")
    ap.add_argument("--self-test", action="store_true")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.self_test:
        return _selftest()
    if args.no_inventory and not args.dry_run:
        raise ss.Stop("--no-inventory is for --dry-run only")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
