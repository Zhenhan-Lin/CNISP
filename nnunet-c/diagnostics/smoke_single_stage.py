#!/usr/bin/env python3
"""Smoke test of the single-stage control arm (Task D1, part E).

Run through ``nnunet-c/run_smoke_single_stage.sh`` on the GPU box BEFORE the
training. The launcher points ``nnUNet_results`` at a scratch folder, so nothing
is written into the real results tree, and exports ``nnUNet_compile=f``.

It builds the trainer the way ``nnUNetv2_train 855 3d_fullres <fold>
-p nnUNetPlansFinetuneSingle -tr nnUNetTrainer_OrbitalSingleStage
-pretrained_weights <Dataset835 checkpoint>`` does (the same two nnunetv2
functions), and asserts:

  1. one input channel, not cascaded, no seg_prev folder;
  2. every tensor whose key has no ".seg_layers." equals the Dataset835 checkpoint;
  3. two training batches: data has 1 channel, target has 1 channel, labels within
     {0..4}, and the step composition the stratified loader promises;
  4. the training transforms are those of a nnUNetTrainer_OrbitalCascade built
     from B's plan in this same process, minus MoveSegAsOneHotToDataTransform,
     ApplyRandomBinaryOperatorTransform,
     RemoveRandomConnectedComponentFromOneHotEncodingTransform,
     PriorCentroidJitterTransform and PriorChannelDropoutTransform: same order,
     same parameters;
  5. two training steps and one validation step give a finite loss.

Then it compares the debug.json it wrote with B's, key by key, and prints the
differences in three groups: INTENDED (the mask input and what follows from it),
ENVIRONMENT (paths, host, dates), UNEXPLAINED. It passes only if UNEXPLAINED is
empty, and then writes nnunet-c/staging/_single_stage/smoke_pass.json.

The comparison logic runs anywhere:
    python3 nnunet-c/diagnostics/smoke_single_stage.py --self-test
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402

# what D1 removes from B's training transforms (task text, part E)
REMOVED_TRANSFORMS = (
    "MoveSegAsOneHotToDataTransform",
    "ApplyRandomBinaryOperatorTransform",
    "RemoveRandomConnectedComponentFromOneHotEncodingTransform",
    "PriorCentroidJitterTransform",
    "PriorChannelDropoutTransform",
)
ALLOWED_LABELS = {0, 1, 2, 3, 4}

_ADDR = re.compile(r"0x[0-9a-fA-F]+")
_DEVICE = re.compile(r"device\(([^()]*)\)")
_LOGNAME = re.compile(r"^training_log_\d+_\d+_\d+_\d+_\d+_\d+\.txt$")


def strip_addr(s) -> str:
    return _ADDR.sub("0x#", str(s))


# ── transforms: description, subtraction, comparison (pure) ──────────
def describe(obj):
    """A comparable description of a transform or of one of its parameters:
    class name + every attribute, recursively; arrays as lists; memory addresses
    removed."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [describe(o) for o in obj]
    if isinstance(obj, dict):
        return {str(k): describe(v) for k, v in obj.items()}
    if inspect.isroutine(obj) or inspect.isclass(obj):
        return f"<{getattr(obj, '__module__', '?')}.{getattr(obj, '__qualname__', repr(obj))}>"
    if hasattr(obj, "tolist"):                       # numpy array / scalar, torch tensor
        return describe(obj.tolist())
    if hasattr(obj, "__dict__"):
        return {"class": type(obj).__name__,
                "params": {k: describe(v) for k, v in sorted(vars(obj).items())}}
    return strip_addr(repr(obj))


def core_class(desc: Dict) -> str:
    """Class of a top-level transform; for RandomTransform the wrapped one."""
    if isinstance(desc, dict) and desc.get("class") == "RandomTransform":
        inner = desc.get("params", {}).get("transform")
        if isinstance(inner, dict):
            return str(inner.get("class"))
    return str(desc.get("class")) if isinstance(desc, dict) else str(desc)


def label(desc: Dict) -> str:
    if isinstance(desc, dict) and desc.get("class") == "RandomTransform":
        return f"RandomTransform(p={desc['params'].get('apply_probability')}, {core_class(desc)})"
    return core_class(desc)


def subtract(descs: Sequence[Dict], removed: Sequence[str] = REMOVED_TRANSFORMS):
    kept = [d for d in descs if core_class(d) not in removed]
    gone = [d for d in descs if core_class(d) in removed]
    return kept, gone


def first_difference(a, b, path: str = "") -> Optional[str]:
    if type(a) is not type(b):
        return f"{path or '.'}: {a!r} vs {b!r}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}.{k}: only on one side"
            d = first_difference(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: {len(a)} vs {len(b)} entries"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path or '.'}: {a!r} vs {b!r}"


def compare_transforms(b_descs: Sequence[Dict], s_descs: Sequence[Dict]) -> Dict:
    """B's top-level training transforms minus the five == D1's, in order."""
    kept, gone = subtract(b_descs)
    problems: List[str] = []
    not_in_b = [n for n in REMOVED_TRANSFORMS if n not in {core_class(d) for d in gone}]
    stray = [core_class(d) for d in s_descs if core_class(d) in REMOVED_TRANSFORMS]
    if stray:
        problems.append(f"D1's transforms still contain {stray}")
    if len(kept) != len(s_descs):
        problems.append(f"B minus the removed transforms has {len(kept)} entries, D1 has {len(s_descs)}: "
                        f"{[label(d) for d in kept]} vs {[label(d) for d in s_descs]}")
    else:
        for i, (x, y) in enumerate(zip(kept, s_descs)):
            d = first_difference(x, y, f"[{i}] {label(x)}")
            if d:
                problems.append(f"transform {i} differs: {d}")
    return {"ok": not problems, "problems": problems, "kept": [label(d) for d in kept],
            "removed": [label(d) for d in gone], "removed_but_absent_in_b": not_in_b,
            "single_stage": [label(d) for d in s_descs]}


# ── batches (pure part) ──────────────────────────────────────────────
def check_step_composition(keys: Sequence[str], strata: Sequence[int], step_of: Callable) -> List[str]:
    """StepStratifiednnUNetDataLoader.get_indices: position 0 = any case,
    positions 1.. = one case per stratum, in the order of the strata."""
    problems = []
    if len(keys) != 1 + len(strata):
        problems.append(f"batch has {len(keys)} cases, the stratified loader promises {1 + len(strata)}")
        return problems
    steps = [step_of(k) for k in keys]
    if steps[1:] != list(strata):
        problems.append(f"steps at positions 1.. are {steps[1:]}, the strata are {list(strata)} "
                        f"(cases {list(keys)})")
    return problems


# ── debug.json: key-by-key difference in three groups (pure) ─────────
def _literal(text: str):
    """repr of a dict of JSON-like values -> dict; torch devices become strings."""
    return ast.literal_eval(_DEVICE.sub(lambda m: repr(f"device({m.group(1)})"), text))


def _diff_set(a, b) -> List[Tuple[str, str]]:
    return sorted((p, kind) for p, kind, _, _ in ss.plan_diff(a, b))


def _float_or_none(text) -> Optional[float]:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _optimizer_fields(text: str) -> Dict[str, str]:
    out = {}
    for line in str(text).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def classify_debug(b: Dict[str, str], s: Dict[str, str], ctx: Dict) -> Dict[str, List[str]]:
    """Differences of D1's debug.json (``s``) from B's (``b``).

    ctx: plan_diff        expected [(path, kind)] of the derived plan vs B's plan
         configuration    e.g. '3d_fullres'
         b_model, s_model results folder names (<trainer>__<plans>__<cfg>)
         dataset_dir      e.g. 'Dataset855_PHOTON_CT_CORR_B_stacked'
         n_image, n_prior number of image channels / of mask channels B adds
         resume           optional, ss.resume_record(...) of D1's logs: set when
                          D1's debug.json was written by a start that CONTINUED
                          the training (--c). nnunetv2 rewrites debug.json at
                          every start, so current_epoch, _best_ema and the
                          optimizer's lr then describe the continuation. Each of
                          the three is accepted only when it equals what D1's
                          earlier log printed (group 'resume'); the smoke test
                          never sets this key.
    """
    intended: List[str] = []
    environment: List[str] = []
    resume: List[str] = []
    unexplained: List[str] = []
    equal = 0
    res = ctx.get("resume")
    env_keys = {"hostname", "gpu_name", "device", "torch_version", "cudnn_version",
                "dataloader_train.num_processes", "dataloader_val.num_processes"}
    cfg = ctx["configuration"]
    want_plan = sorted(tuple(x) for x in ctx["plan_diff"])
    want_cfg = sorted((p[len(f"configurations.{cfg}."):], k) for p, k in want_plan
                      if p.startswith(f"configurations.{cfg}."))

    def short(v, n=110):
        v = str(v)
        return v if len(v) <= n else v[:n] + f"... ({len(v)} chars)"

    def tail(path: str) -> Optional[str]:
        marker = "/" + ctx["dataset_dir"] + "/"
        i = str(path).find(marker)
        return None if i < 0 else str(path)[i + len(marker):]

    for k in sorted(set(b) | set(s)):
        if k not in b or k not in s:
            unexplained.append(f"{k}: only in {'B' if k in b else 'D1'}'s debug.json "
                               f"({short(b.get(k, s.get(k)))})")
            continue
        vb, vs = str(b[k]), str(s[k])
        if strip_addr(vb) == strip_addr(vs):
            equal += 1
            continue
        if k == "current_epoch" and res is not None:
            ok = vb == "0" and res.get("epoch") is not None and vs == str(res["epoch"])
            (resume if ok else unexplained).append(
                f"{k}: {vb} -> {vs} (the log {res['log']} starts at epoch {res.get('epoch')})")
        elif k == "_best_ema" and res is not None:
            # the log prints np.round(_best_ema, decimals=4)
            cands, got = list(res.get("best_ema_before") or []), _float_or_none(vs)
            hit = [(e, v) for e, v in cands if got is not None and abs(got - v) <= 5e-5 + 1e-9]
            if vb == "None" and hit:
                resume.append(f"{k}: {vb} -> {vs} (the earlier log printed 'New best EMA pseudo "
                              f"Dice: {hit[0][1]}' at epoch {hit[0][0]})")
            else:
                unexplained.append(f"{k}: {vb} -> {vs} (the earlier log's last 'New best EMA pseudo "
                                   f"Dice' lines before epoch {res.get('epoch')}, as (epoch, value): "
                                   f"{cands if cands else 'none'})")
        elif k == "is_cascaded":
            (intended if (vb, vs) == ("True", "False") else unexplained).append(f"{k}: {vb} -> {vs}")
        elif k == "num_input_channels":
            ok = (vb, vs) == (str(ctx["n_image"] + ctx["n_prior"]), str(ctx["n_image"]))
            (intended if ok else unexplained).append(f"{k}: {vb} -> {vs}")
        elif k == "folder_with_segs_from_previous_stage":
            ok = vs == "None" and vb != "None"
            (intended if ok else unexplained).append(f"{k}: {short(vb)} -> {vs}")
        elif k in ("plans_manager", "configuration_manager", "my_init_kwargs"):
            try:
                pb, ps = _literal(vb), _literal(vs)
            except Exception as e:  # noqa: BLE001
                unexplained.append(f"{k}: differs and cannot be parsed ({type(e).__name__})")
                continue
            if k == "my_init_kwargs":
                rest_b = {x: y for x, y in pb.items() if x not in ("plans", "device")}
                rest_s = {x: y for x, y in ps.items() if x not in ("plans", "device")}
                if rest_b != rest_s:
                    unexplained.append(f"{k}: {_diff_set(rest_b, rest_s)}")
                if pb.get("device") != ps.get("device"):
                    environment.append(f"{k}.device: {pb.get('device')} -> {ps.get('device')}")
                got, want, name = _diff_set(pb.get("plans"), ps.get("plans")), want_plan, f"{k}.plans"
            elif k == "plans_manager":
                got, want, name = _diff_set(pb, ps), want_plan, k
            else:
                got, want, name = _diff_set(pb, ps), want_cfg, k
            if got == want:
                intended.append(f"{name}: " + "; ".join(f"{kind} {p}" for p, kind in got))
            elif got:
                extra = [x for x in got if x not in want]
                missing = [x for x in want if x not in got]
                unexplained.append(f"{name}: beyond the plan derivation: extra {extra}, missing {missing}")
        elif k in ("output_folder_base", "output_folder", "log_file"):
            tb, ts = tail(vb), tail(vs)
            if k == "log_file" and tb and ts:
                nb, ns = tb.rsplit("/", 1)[-1], ts.rsplit("/", 1)[-1]
                names_ok = bool(_LOGNAME.match(nb) and _LOGNAME.match(ns))
                tb, ts = tb.rsplit("/", 1)[0], ts.rsplit("/", 1)[0]
            else:
                names_ok = True
            if tb is None or ts is None or not names_ok or tb.replace(ctx["b_model"], ctx["s_model"], 1) != ts:
                unexplained.append(f"{k}: {short(vb)} -> {short(vs)}")
                continue
            if ctx["b_model"] != ctx["s_model"]:
                intended.append(f"{k}: results folder {ctx['b_model']} -> {ctx['s_model']} "
                                f"(trainer class and plan name)")
            root_b, root_s = vb[:vb.find(tb)], vs[:vs.find(ts)]
            if root_b != root_s:
                environment.append(f"{k}: root {root_b} -> {root_s}")
            if k == "log_file":
                environment.append(f"{k}: file name carries the start time")
        elif k == "optimizer":
            fb, fs = _optimizer_fields(vb), _optimizer_fields(vs)
            diff = [x for x in sorted(set(fb) & set(fs)) if fb[x] != fs[x]]
            if res is not None and "lr" in diff:
                # the log prints np.round(lr, decimals=5); a checkpoint holds the
                # optimizer of the epoch that wrote it, i.e. the one before `epoch`
                want, got = res.get("lr_before"), _float_or_none(fs["lr"])
                if want is not None and got is not None and abs(got - want) <= 5e-6 + 1e-12:
                    resume.append(f"{k}: lr: {fb['lr']} -> {fs['lr']} (the earlier log printed "
                                  f"{want} for epoch {res['epoch'] - 1})")
                    diff.remove("lr")
            changed = [f"{x}: {fb[x]} -> {fs[x]}" for x in diff]
            one_side = sorted(set(fb) ^ set(fs))
            if changed:
                unexplained.append(f"{k}: " + "; ".join(changed))
            if one_side:
                torch_changed = str(b.get("torch_version")) != str(s.get("torch_version"))
                (environment if torch_changed else unexplained).append(
                    f"{k}: fields on one side only {one_side}"
                    + (" (torch version differs)" if torch_changed else ""))
        elif k in env_keys:
            environment.append(f"{k}: {short(vb)} -> {short(vs)}")
        else:
            unexplained.append(f"{k}: {short(vb)} -> {short(vs)}")
    # the intended differences must BE there: a D1 run that is still cascaded is
    # not "no difference", it is the failure
    for k in ("is_cascaded", "num_input_channels", "folder_with_segs_from_previous_stage",
              "plans_manager", "configuration_manager"):
        if k in b and k in s and not any(line.startswith(k + ":") for line in intended + unexplained):
            unexplained.append(f"{k}: equal in both files, but D1 is meant to differ from B here")
    return {"intended": intended, "environment": environment, "resume": resume,
            "unexplained": unexplained, "n_equal": [str(equal)]}


def print_groups(groups: Dict[str, List[str]]) -> None:
    print(f"  {groups['n_equal'][0]} keys are equal (memory addresses ignored)")
    for name, title in (("intended", "INTENDED (the mask input and what follows from it)"),
                        ("environment", "ENVIRONMENT (paths, host, dates)"),
                        ("resume", "CONTINUED WITH --c (debug.json is rewritten at every start; "
                                   "checked against the earlier log)"),
                        ("unexplained", "UNEXPLAINED")):
        if name == "resume" and not groups.get(name):
            continue
        print(f"  {title}: {len(groups[name])}")
        for line in groups[name]:
            print(f"      {line}")


# ── the GPU-box run ──────────────────────────────────────────────────
def training_transforms_of(tr):
    """The arguments nnUNetTrainer.get_dataloaders (and the OrbitalCascade override)
    pass to get_training_transforms, in the same sequence."""
    patch_size = tr.configuration_manager.patch_size
    ds_scales = tr._get_deep_supervision_scales()
    rot, dummy2d, _initial, mirror_axes = tr.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
    return tr.get_training_transforms(
        patch_size, rot, ds_scales, mirror_axes, dummy2d,
        use_mask_for_norm=tr.configuration_manager.use_mask_for_norm,
        is_cascaded=tr.is_cascaded, foreground_labels=tr.label_manager.foreground_labels,
        regions=tr.label_manager.foreground_regions if tr.label_manager.has_regions else None,
        ignore_label=tr.label_manager.ignore_label)


def loader_of(augmenter):
    for attr in ("generator", "data_loader"):
        if hasattr(augmenter, attr):
            return getattr(augmenter, attr)
    return augmenter


def run(args) -> int:
    out_path = ss.refuse_overwrite(args.out)
    import numpy as np
    import torch
    import nnunetv2
    from nnunetv2.paths import nnUNet_preprocessed, nnUNet_results
    from nnunetv2.run.run_training import get_trainer_from_args, maybe_load_checkpoint
    from nnunetv2.training.nnUNetTrainer.corrector_stratified_loader import step_of
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

    failures: List[str] = []

    def check(ok: bool, msg: str) -> bool:
        print(f"  {'ok  ' if ok else 'FAIL'}  {msg}")
        if not ok:
            failures.append(msg)
        return ok

    def head(t: str) -> None:
        print("\n" + "=" * 76 + f"\n{t}\n" + "=" * 76)

    inv = ss.load_inventory(args.inventory)
    b_run = inv["b_run"]
    fold = int(b_run["fold"])
    cfg = inv["identity"]["CONFIGURATION"]
    dataset_id = str(inv["identity"]["CTRL_DATASET_ID"])
    b_trainer_name = inv["identity"]["CORRECTOR_TRAINER"]
    ref_ckpt = inv["identity"]["REF_CKPT"]
    b_plan_path = Path(inv["data"]["plan_path"])
    s_plan_path = b_plan_path.with_name(f"{ss.S_PLAN_NAME}.json")
    b_debug_path = Path(b_run["debug_json"])

    head("Smoke test of the single-stage control (D1)")
    real = Path(args.real_results).resolve()
    scratch = Path(nnUNet_results).resolve()
    print(f"  nnUNet_results (this process) = {scratch}")
    print(f"  the real results tree         = {real}")
    print(f"  nnUNet_preprocessed           = {nnUNet_preprocessed}")
    print(f"  nnUNet_compile                = {os.environ.get('nnUNet_compile')!r}")
    if scratch == real or ss.STAGING.resolve() not in scratch.parents:
        raise ss.Stop("nnUNet_results must point at a scratch folder under "
                      f"{ss.STAGING}, not at the real results tree. Run the smoke test through "
                      "nnunet-c/run_smoke_single_stage.sh.")
    if os.environ.get("nnUNet_compile") != "f":
        raise ss.Stop("nnUNet_compile is not 'f'. Run the smoke test through its launcher.")
    for name, value in ss_env_expected(b_run).items():
        if os.environ.get(name) != value:
            raise ss.Stop(f"{name} is {os.environ.get(name)!r} in this process; B's record says "
                          f"{value!r}. Run the smoke test through its launcher.")
    if not s_plan_path.is_file():
        raise ss.Stop(f"the derived plan does not exist: {s_plan_path}")

    # ── build the trainer as nnUNetv2_train does ─────────────────────
    head("1  Trainer, as nnUNetv2_train builds it")
    tr = get_trainer_from_args(dataset_id, cfg, fold, ss.S_TRAINER, ss.S_PLAN_NAME,
                               device=torch.device("cuda"))
    maybe_load_checkpoint(tr, False, False, ref_ckpt)      # initialize() + pretrained weights
    print(f"  class {type(tr).__name__}  (mro: {[c.__name__ for c in type(tr).__mro__[:-1]]})")
    print(f"  output folder {tr.output_folder}")
    check(Path(tr.output_folder).resolve().is_relative_to(scratch),
          "the trainer writes under the scratch results folder")
    check(tr.num_input_channels == 1, f"num_input_channels == 1 (is {tr.num_input_channels})")
    check(tr.is_cascaded is False, f"not cascaded (is_cascaded = {tr.is_cascaded})")
    check(tr.folder_with_segs_from_previous_stage is None,
          f"no seg_prev folder (is {tr.folder_with_segs_from_previous_stage})")
    check(tr._do_i_compile() is False, "torch.compile is off")
    check(Path(tr.preprocessed_dataset_folder).resolve()
          == (Path(inv["data"]["data_dir"])).resolve(),
          f"reads B's preprocessed arrays: {tr.preprocessed_dataset_folder}")
    for attr, key in (("num_epochs", "num_epochs"), ("initial_lr", "initial_lr"),
                      ("batch_size", "batch_size"),
                      ("oversample_foreground_percent", "oversample_foreground_percent"),
                      ("fold", "fold")):
        check(getattr(tr, attr) == b_run[key], f"{attr} = {getattr(tr, attr)!r} (B recorded {b_run[key]!r})")
    check(list(tr.STRATA) == list(b_run["strata"]) and tr._stratified == b_run["stratified"],
          f"STRATA = {tuple(tr.STRATA)}, stratified = {tr._stratified} "
          f"(B recorded {b_run['strata']}, {b_run['stratified']})")

    # ── pretrained weights ────────────────────────────────────────────
    head("2  Starting weights = the Dataset835 checkpoint")
    net = tr.network
    net = getattr(net, "module", net)
    net = getattr(net, "_orig_mod", net)
    model_sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    ref_sd = torch.load(ref_ckpt, map_location="cpu", weights_only=False)["network_weights"]
    body = [k for k in model_sd if ".seg_layers." not in k]
    heads = [k for k in model_sd if ".seg_layers." in k]
    missing = [k for k in body if k not in ref_sd]
    unequal = [k for k in body if k in ref_sd and not torch.equal(model_sd[k], ref_sd[k].cpu())]
    unused = [k for k in ref_sd if k not in model_sd]
    check(not missing and not unequal,
          f"{len(body) - len(missing) - len(unequal)} of {len(body)} tensors without '.seg_layers.' "
          f"equal the Dataset835 checkpoint" + (f"; missing {missing[:3]}, unequal {unequal[:3]}"
                                                if (missing or unequal) else ""))
    check(not unused, f"no tensor of the checkpoint is left unused ({len(unused)} unused)")
    same_heads = [k for k in heads if k in ref_sd and model_sd[k].shape == ref_sd[k].shape
                  and torch.equal(model_sd[k], ref_sd[k].cpu())]
    print(f"        {len(heads)} '.seg_layers.' tensors are not copied by -pretrained_weights "
          f"(as for B): {len(heads) - len(same_heads)} differ from the checkpoint, "
          f"{len(same_heads)} happen to be equal")
    first_conv = next((k for k in body if model_sd[k].ndim == 5), None)
    if first_conv:
        print(f"        first conv {first_conv}: shape {list(model_sd[first_conv].shape)}")
    del ref_sd

    # ── nothing outside the scratch may be written by on_train_start ──
    head("3  Data loaders and two training batches")
    splits = Path(tr.preprocessed_dataset_folder_base) / "splits_final.json"
    if not splits.is_file() or fold >= len(ss.load_json(splits)):
        raise ss.Stop(f"{splits} has no fold {fold}: nnunetv2 would create or randomise a split")
    ds_class = tr.dataset_class.__name__
    if ds_class != "nnUNetDatasetBlosc2":
        npz = list(Path(tr.preprocessed_dataset_folder).glob("*.npz"))
        if any(not p.with_suffix(".npy").is_file() for p in npz):
            raise ss.Stop(f"dataset class {ds_class}: on_train_start would unpack .npz files into "
                          f"the preprocessed folder. Not done by a smoke test.")
    print(f"  dataset class {ds_class}; split file {splits}")
    tr.on_train_start()                                      # loaders, plans.json, debug.json
    dl = loader_of(tr.dataloader_train)
    print(f"  training loader: {type(dl).__module__}.{type(dl).__name__}")
    n_tr, n_val = len(dl.indices), len(loader_of(tr.dataloader_val).indices)
    check([n_tr, n_val] == list(b_run["split"]),
          f"{n_tr} training / {n_val} validation cases (B's log: {b_run['split']})")
    strata = list(tr.STRATA)
    batches = []
    for i in range(2):
        batch = next(tr.dataloader_train)
        batches.append(batch)
        data, target = batch["data"], batch["target"]
        tlist = list(target) if isinstance(target, (list, tuple)) else [target]
        labels = sorted({int(v) for t in tlist for v in torch.unique(t).tolist()})
        keys = [str(k) for k in batch.get("keys", [])]
        print(f"  batch {i + 1}: data {list(data.shape)}  target {[list(t.shape) for t in tlist]}")
        print(f"           labels {labels}  cases {keys}")
        check(data.shape[1] == 1, f"batch {i + 1}: data has 1 channel (has {data.shape[1]})")
        check(all(t.shape[1] == 1 for t in tlist),
              f"batch {i + 1}: target has 1 channel at every deep-supervision scale")
        check(set(labels) <= ALLOWED_LABELS, f"batch {i + 1}: labels within {sorted(ALLOWED_LABELS)}")
        check(data.shape[0] == tr.batch_size, f"batch {i + 1}: {data.shape[0]} patches = batch_size")
        if tr._stratified:
            probs = check_step_composition(keys, strata, step_of)
            check(not probs, f"batch {i + 1}: step composition [any, " + ", ".join(
                f"step {s}" for s in strata) + "]" + (": " + "; ".join(probs) if probs else
                                                      f" (steps {[step_of(k) for k in keys]})"))
        else:
            print("           B recorded stock sampling (no stratified loader): no step promise")

    # ── transforms ────────────────────────────────────────────────────
    head("4  Training transforms: B's minus the mask transforms")
    held = [describe(t) for t in dl.transforms.transforms]
    rebuilt = [describe(t) for t in training_transforms_of(tr).transforms]
    check(first_difference(held, rebuilt) is None,
          "the transforms rebuilt here from the trainer equal the ones its loader holds"
          + ("" if first_difference(held, rebuilt) is None else f": {first_difference(held, rebuilt)}"))
    b_cls = recursive_find_python_class(os.path.join(nnunetv2.__path__[0], "training", "nnUNetTrainer"),
                                        b_trainer_name, "nnunetv2.training.nnUNetTrainer")
    b_tr = b_cls(plans=ss.load_json(b_plan_path), configuration=cfg, fold=fold,
                 dataset_json=tr.dataset_json, device=torch.device("cpu"))
    b_tr.initialize()
    check(b_tr.is_cascaded and b_tr.num_input_channels == 1 + len(b_tr.label_manager.foreground_labels),
          f"B's trainer from B's plan: cascaded, {b_tr.num_input_channels} input channels")
    b_descs = [describe(t) for t in training_transforms_of(b_tr).transforms]
    cmp_t = compare_transforms(b_descs, held)
    print(f"  B ({b_trainer_name}, {len(b_descs)} transforms):")
    for d in b_descs:
        mark = "  - removed in D1" if core_class(d) in REMOVED_TRANSFORMS else ""
        print(f"      {label(d)}{mark}")
    print(f"  D1 ({ss.S_TRAINER}, {len(held)} transforms):")
    for name in cmp_t["single_stage"]:
        print(f"      {name}")
    if cmp_t["removed_but_absent_in_b"]:
        print(f"  NOTE  not in B's list to begin with: {cmp_t['removed_but_absent_in_b']}")
    check(cmp_t["ok"], "D1's transforms = B's minus the five mask transforms, same order, same "
                       "parameters" + ("" if cmp_t["ok"] else ": " + "; ".join(cmp_t["problems"])))
    del b_tr

    # ── steps ─────────────────────────────────────────────────────────
    head("5  Two training steps and one validation step")
    tr.on_train_epoch_start()
    losses = [float(tr.train_step(b)["loss"]) for b in batches]
    with torch.no_grad():
        tr.on_validation_epoch_start()
        val_loss = float(tr.validation_step(next(tr.dataloader_val))["loss"])
    check(all(np.isfinite(losses)), f"training losses finite: {losses}")
    check(bool(np.isfinite(val_loss)), f"validation loss finite: {val_loss}")
    for aug in (tr.dataloader_train, tr.dataloader_val):
        if hasattr(aug, "_finish"):
            aug._finish()

    # ── debug.json ────────────────────────────────────────────────────
    head("6  debug.json of this run against B's, key by key")
    s_debug_path = Path(tr.output_folder) / "debug.json"
    print(f"  D1: {s_debug_path}")
    print(f"  B : {b_debug_path}")
    b_plan, s_plan = ss.load_json(b_plan_path), ss.load_json(s_plan_path)
    ctx = {
        "plan_diff": [(p, kind) for p, kind, _, _ in ss.plan_diff(b_plan, s_plan)],
        "configuration": cfg,
        "b_model": ss.model_dirname(b_trainer_name, ss.B_PLAN_NAME, cfg),
        "s_model": ss.model_dirname(ss.S_TRAINER, ss.S_PLAN_NAME, cfg),
        "dataset_dir": tr.plans_manager.dataset_name,
        "n_image": 1, "n_prior": len(tr.label_manager.foreground_labels),
    }
    groups = classify_debug(ss.load_json(b_debug_path), ss.load_json(s_debug_path), ctx)
    print_groups(groups)
    check(not groups["unexplained"], "no unexplained difference between D1's debug.json and B's")

    head("SMOKE TEST: " + ("PASS" if not failures else "FAIL"))
    for f in failures:
        print(f"  FAIL  {f}")
    if failures:
        print("  Nothing was recorded; the training launcher will not start.")
        return 2
    record = {
        "status": "PASS", "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "git_head": ss.git_head(), "inventory_sha256": ss.sha256_file(args.inventory),
        "plan": str(s_plan_path), "plan_sha256": ss.sha256_file(s_plan_path),
        "trainer_sha256": ss.sha256_file(ss.ENGINE_DIR / ss.S_TRAINER_FILE),
        "ref_ckpt": ref_ckpt, "scratch_results": str(scratch),
        "train_losses": losses, "val_loss": val_loss,
        "transforms": cmp_t, "debug_differences": groups,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x") as f:
        json.dump(record, f, indent=2)
    print(f"  wrote {out_path}")
    return 0


def ss_env_expected(b_run: Dict) -> Dict[str, str]:
    """The CORRECTOR_* variables the launcher must have exported (B's record)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import single_stage_env
    return single_stage_env.recorded_training_env(b_run)


# ── self-test ────────────────────────────────────────────────────────
def _selftest() -> int:
    import numpy as np

    # stand-ins with the attribute layout of batchgeneratorsv2 transforms
    class _T:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    def T(name, **kw):
        return type(name, (_T,), {})(**kw)

    def RT(inner, p):
        return type("RandomTransform", (_T,), {})(transform=inner, apply_probability=p)

    def stock(cascaded: bool, prior: bool, sigma=(0.5, 1.0)):
        ts = [T("SpatialTransform", patch_size=(96, 160, 160), rotation=(-0.5, 0.5),
                scaling=np.array([0.7, 1.4]), p_rotation=0.2),
              RT(T("GaussianNoiseTransform", noise_variance=(0, 0.1), p_per_channel=1), 0.1),
              RT(T("GaussianBlurTransform", blur_sigma=sigma, p_per_channel=0.5), 0.2),
              RT(T("GammaTransform", gamma=T("BGContrast", contrast_range=(0.7, 1.5)), p_invert_image=1), 0.1),
              RT(T("GammaTransform", gamma=T("BGContrast", contrast_range=(0.7, 1.5)), p_invert_image=0), 0.3),
              T("MirrorTransform", allowed_axes=(0, 1, 2)),
              T("RemoveLabelTansform", label_value=-1, set_to=0)]
        if cascaded:
            ts += [T("MoveSegAsOneHotToDataTransform", source_channel_idx=1, all_labels=[1, 2, 3, 4]),
                   RT(T("ApplyRandomBinaryOperatorTransform", channel_idx=[-4, -3, -2, -1], strel_size=(1, 8)), 0.4),
                   RT(T("RemoveRandomConnectedComponentFromOneHotEncodingTransform",
                        channel_idx=[-4, -3, -2, -1], fill_with_other_class_p=0), 0.2)]
            if prior:
                ts += [T("PriorCentroidJitterTransform", prior_channel_indices=(1, 2, 3, 4), max_shift_voxels=(4, 2, 2)),
                       T("PriorChannelDropoutTransform", prior_channel_indices=(1, 2, 3, 4), p_all=0.1, p_each=0.25)]
        ts.append(T("DownsampleSegForDSTransform", ds_scales=[[1, 1, 1], [0.5, 0.5, 0.5]]))
        return [describe(t) for t in ts]

    b_list, s_list = stock(True, True), stock(False, False)
    r = compare_transforms(b_list, s_list)
    assert r["ok"] and len(r["removed"]) == 5 and not r["removed_but_absent_in_b"], r
    print(f"  ok    transforms: B has {len(b_list)}, the five are removed, {len(r['kept'])} remain "
          f"and equal D1's in order and parameters")
    assert not compare_transforms(b_list, stock(False, False, sigma=(0.5, 1.5)))["ok"]
    assert not compare_transforms(b_list, s_list[:-1])["ok"]
    swapped = list(s_list)
    swapped[1], swapped[2] = swapped[2], swapped[1]
    assert not compare_transforms(b_list, swapped)["ok"]
    assert not compare_transforms(b_list, stock(True, False))["ok"]       # mask transforms left in D1
    r2 = compare_transforms(stock(True, False), s_list)
    assert r2["ok"] and len(r2["removed_but_absent_in_b"]) == 2
    print("  ok    transforms: a changed parameter, a missing transform, a changed order and a "
          "left-over mask transform each fail; prior augmentation off in B is noted")

    # step composition
    def step_of(k):
        m = re.search(r"_step(\d+)$", k)
        return int(m.group(1)) if m else None

    good = ["corr_a_step09", "corr_b_step03", "corr_c_step06", "corr_d_step09"]
    assert check_step_composition(good, [3, 6, 9], step_of) == []
    assert check_step_composition(["corr_a_step03", "corr_b_step06", "corr_c_step03", "corr_d_step09"],
                                  [3, 6, 9], step_of)
    assert check_step_composition(good[:3], [3, 6, 9], step_of)
    print("  ok    batch: [any, step 3, step 6, step 9] passes; a wrong step or a short batch fails")

    # debug.json groups
    cfg = "3d_fullres"
    conf = {"data_identifier": "nnUNetPlansFinetune_3d_fullres", "batch_size": 2,
            "patch_size": [96, 160, 160], "previous_stage": "cnisp_prior"}
    mirror = {k: v for k, v in conf.items() if k != "previous_stage"}
    mirror.update(next_stage=cfg, data_identifier="nnUNetPlansFinetune_cnisp_prior")
    b_plan = {"dataset_name": "Dataset855_X", "plans_name": "nnUNetPlansFinetune",
              "configurations": {cfg: conf, "cnisp_prior": mirror}}
    s_plan = {"dataset_name": "Dataset855_X", "plans_name": "nnUNetPlansFinetuneSingle",
              "configurations": {cfg: {k: v for k, v in conf.items() if k != "previous_stage"}}}
    dj = {"channel_names": {"0": "CT"}, "labels": {"background": 0, "ON": 1}}
    bm, sm = f"nnUNetTrainer_OrbitalCascade__nnUNetPlansFinetune__{cfg}", \
        f"nnUNetTrainer_OrbitalSingleStage__nnUNetPlansFinetuneSingle__{cfg}"

    def dbg(plan, model, root, cascaded, host="masi-55", lr="0.01", stamp="2026_7_16_12_25_30"):
        c = plan["configurations"][cfg]
        return {
            "is_cascaded": str(cascaded), "num_input_channels": "5" if cascaded else "1",
            "folder_with_segs_from_previous_stage":
                f"{root}/Dataset855_X/{model.replace(cfg, 'cnisp_prior')}/predicted_next_stage/{cfg}"
                if cascaded else "None",
            "plans_manager": repr(plan), "configuration_manager": repr(c),
            "my_init_kwargs": "{'plans': %r, 'configuration': %r, 'fold': 0, 'dataset_json': %r, "
                              "'device': device(type='cuda')}" % (plan, cfg, dj),
            "output_folder_base": f"{root}/Dataset855_X/{model}",
            "output_folder": f"{root}/Dataset855_X/{model}/fold_0",
            "log_file": f"{root}/Dataset855_X/{model}/fold_0/training_log_{stamp}.txt",
            "preprocessed_dataset_folder": "/pp/Dataset855_X/nnUNetPlansFinetune_3d_fullres",
            "num_epochs": "300", "initial_lr": lr, "batch_size": "4",
            "current_epoch": "0", "_best_ema": "None",
            "oversample_foreground_percent": "0.75", "STRATA": "(3, 6, 9)", "_stratified": "True",
            "_prior_aug": "True", "fold": "0", "dataset_json": repr(dj),
            "optimizer": f"SGD (\nParameter Group 0\n    lr: {lr}\n    momentum: 0.99\n    weight_decay: 3e-05\n)",
            "lr_scheduler": "<nnunetv2.training.lr_scheduler.polylr.PolyLRScheduler object at 0x7f1a2b>"
            if cascaded else "<nnunetv2.training.lr_scheduler.polylr.PolyLRScheduler object at 0x7fffee>",
            "dataloader_train.generator": "<...StepStratifiednnUNetDataLoader object at 0x%x>" % (1 if cascaded else 2),
            "hostname": host, "gpu_name": "A", "torch_version": "2.6.0", "device": "cuda:0",
        }

    ctx = {"plan_diff": [(p, k) for p, k, _, _ in ss.plan_diff(b_plan, s_plan)], "configuration": cfg,
           "b_model": bm, "s_model": sm, "dataset_dir": "Dataset855_X", "n_image": 1, "n_prior": 4}
    assert sorted(ctx["plan_diff"]) == [("configurations.3d_fullres.previous_stage", "removed"),
                                        ("configurations.cnisp_prior", "removed"),
                                        ("plans_name", "changed")]
    B = dbg(b_plan, bm, "/fs5/results", True)
    S = dbg(s_plan, sm, "/repo/nnunet-c/staging/_single_stage/smoke_ab12/results", False,
            host="masi-55", stamp="2026_12_18_9_00_01")
    g = classify_debug(B, S, ctx)
    assert not g["unexplained"], g["unexplained"]
    assert len(g["intended"]) == 9, g["intended"]
    assert any("root" in e for e in g["environment"]) and any("start time" in e for e in g["environment"])
    print(f"  ok    debug.json: a faithful D1 run -> {len(g['intended'])} intended, "
          f"{len(g['environment'])} environment, 0 unexplained differences")
    for name, mutate in (
        ("another learning rate", lambda d: d.update(initial_lr="0.005", optimizer=d["optimizer"].replace("0.01", "0.005"))),
        ("another batch size", lambda d: d.update(batch_size="2")),
        ("other strata", lambda d: d.update(STRATA="(3, 6, 9, 12)")),
        ("another preprocessed folder", lambda d: d.update(preprocessed_dataset_folder="/pp/Dataset855_X/other")),
        ("a fourth plan difference", lambda d: d.update(plans_manager=repr(
            dict(s_plan, configurations={cfg: dict(s_plan["configurations"][cfg], batch_size=3)})))),
        ("another fold", lambda d: d.update(fold="1")),
        ("a key B does not have", lambda d: d.update(new_attribute="x")),
        ("still cascaded", lambda d: d.update(is_cascaded="True")),
        ("another results folder name", lambda d: d.update(output_folder=d["output_folder"].replace("Single", "Other"))),
    ):
        bad = dict(S)
        mutate(bad)
        assert classify_debug(B, bad, ctx)["unexplained"], name
    print("  ok    debug.json: another LR, batch size, strata, preprocessed folder, fold, a fourth "
          "plan difference, an extra key, is_cascaded left on, a wrong folder name -> unexplained")
    other_host = dict(S, hostname="masi-56", gpu_name="B")
    g2 = classify_debug(B, other_host, ctx)
    assert not g2["unexplained"] and len(g2["environment"]) == len(g["environment"]) + 2
    print("  ok    debug.json: another host or GPU is environment, not unexplained")

    # a D1 training that was continued with --c: nnunetv2 rewrote debug.json at
    # the second start, so three entries describe the continuation
    resumed = dict(S, current_epoch="100", _best_ema="0.790549266657375",
                   optimizer=S["optimizer"].replace("lr: 0.01", "lr: 0.006973765222869263"))
    g3 = classify_debug(B, resumed, ctx)
    assert len(g3["unexplained"]) == 3 and not g3["resume"], g3
    rec = {"log": "training_log_2026_12_19_8_00_00.txt", "n_starts_before": 1, "epoch": 100,
           "best_ema_before": [(98, 0.7905), (99, 0.7919)], "lr_before": 0.00697}
    g4 = classify_debug(B, resumed, dict(ctx, resume=rec))
    assert not g4["unexplained"] and len(g4["resume"]) == 3, g4
    assert g4["intended"] == g["intended"]
    print("  ok    debug.json of a continued D1 run: current_epoch, _best_ema and the optimizer's lr "
          "are unexplained without the earlier log's record, accepted when they equal it")
    for name, bad_rec in (("another epoch", dict(rec, epoch=150)),
                          ("another best EMA", dict(rec, best_ema_before=[(98, 0.80)])),
                          ("no best EMA line", dict(rec, best_ema_before=[])),
                          ("another learning rate", dict(rec, lr_before=0.005)),
                          ("no learning-rate line", dict(rec, lr_before=None)),
                          ("a log that starts no epoch", dict(rec, epoch=None, best_ema_before=[],
                                                             lr_before=None))):
        assert classify_debug(B, resumed, dict(ctx, resume=bad_rec))["unexplained"], name
    # the value of the epoch that wrote the checkpoint is accepted too (order inside nnunetv2)
    g5 = classify_debug(B, dict(resumed, _best_ema="0.79190001"), dict(ctx, resume=rec))
    assert not g5["unexplained"] and any("at epoch 99" in e for e in g5["resume"]), g5
    assert classify_debug(B, dict(resumed, initial_lr="0.005"), dict(ctx, resume=rec))["unexplained"]
    assert classify_debug(B, dict(resumed, num_epochs="400"), dict(ctx, resume=rec))["unexplained"]
    print("  ok    continued run: a record that does not fit (epoch, best EMA, learning rate, or none "
          "at all) and a continuation with another initial_lr or num_epochs stay unexplained")
    print("SMOKE COMPARISON SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", default=str(ss.INVENTORY_JSON))
    ap.add_argument("--real-results", default=None,
                    help="the real $nnUNet_results (the launcher passes it; this process must "
                         "run with nnUNet_results pointing somewhere else)")
    ap.add_argument("--out", default=str(ss.SMOKE_JSON))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _selftest()
    if not args.real_results:
        ap.error("--real-results is required (run nnunet-c/run_smoke_single_stage.sh)")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
