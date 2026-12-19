#!/usr/bin/env python3
"""Provenance inventory for the single-stage control arm (Task D1, part A).

D1 is control B with one thing removed. Before anything is built this script shows,
from the files on disk, what "B" is: its run, its code, its data, its starting
weights, its test inputs and the paper's table. It READS ONLY (B, C and the paper's
files are never written), prints a report, and writes

    nnunet-c/staging/_single_stage/inventory.json      status: PASS | STOP + reasons

  A1  B's run: fold folder, plans.json, dataset.json, debug.json, logs, checkpoints
      (epoch stored in each beside the epoch in its name), best == final?,
      validation/summary.json; the values debug.json and the log record.
  A2  the four runtime modules: installed copy == repo copy, no uncommitted change,
      last commit older than the start of B's training (else STOP, with the diff).
  A3  data now == data B trained on: 1 channel, plan == B's plans.json, case counts
      == B's log, nothing newer than the end of B's training; sample / step / source
      scan counts in plain words.
  A4  starting weights: Dataset835 fold-2 checkpoint vs the adapted checkpoint.
  A5  (listing only) test inputs / predictions of B and RUNBOOK Stage-7 artefacts.
      Report only: B is predicted again with checkpoint_best.pth (the one-case
      re-prediction is nnunet-c/run_check_stored_prediction.sh).
  A6  the paper's table: mask_index.json / metrics_long.csv, the (case, step) pairs
      of arm "Cascade UNet", three of them recomputed with build_metrics.py.
  A7  (for reading) how the degraded CT reaches plan spacing in the baseline arm
      and in stage 2.

Also checks facts a, b, d, h of the task text against the nnunetv2 installed here.

Usage (GPU box, repo root, environment activated, section-0 exports done):
    python3 nnunet-c/diagnostics/single_stage_inventory.py

An expectation of the task text that does not hold is a STOP. If you decide the
files are right and the text was not, state the new value explicitly, e.g.
``--expect-pairs 112``; it is recorded in inventory.json.

Pure parts (log parsing, snapshot arithmetic, sample counts, weight comparison,
paper-table checks) run anywhere:
    python3 nnunet-c/diagnostics/single_stage_inventory.py --self-test
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402

_ARMS = ss.paper_arms()             # simulation/evaluation/build_mask_index.py, the one definition
FIRST_STAGE_ARM = _ARMS["ARM_NNUNET"]
CASCADE_ARM = _ARMS["ARM_CASCADE"]
ENDPOINT_MM = ss.ENDPOINT_SPACING_MM   # primary endpoint: slice spacing above 3 mm (part H2)


# How nnunetv2 2.6.3 leaves a trace of torch.compile (nnUNetTrainer.initialize and
# _save_debug_information): this log line, and this class name under "network".
COMPILE_LOG_LINE = "Using torch.compile"
COMPILED_NETWORK_CLASS = "OptimizedModule"


# ── report ───────────────────────────────────────────────────────────
class Report:
    def __init__(self, quiet: bool = False) -> None:
        self.stops: List[str] = []
        self.notes: List[str] = []
        self.quiet = quiet            # the self-test keeps only its own lines

    def _p(self, msg: str) -> None:
        if not self.quiet:
            print(msg)

    def head(self, title: str) -> None:
        self._p("\n" + "=" * 76 + "\n" + title + "\n" + "=" * 76)

    def say(self, msg: str = "") -> None:
        self._p(msg)

    def ok(self, msg: str) -> None:
        self._p(f"  ok    {msg}")

    def note(self, tag: str, msg: str) -> None:
        self._p(f"  NOTE  {msg}")
        self.notes.append(f"{tag}: {msg}")

    def stop(self, tag: str, msg: str) -> None:
        self._p(f"  STOP  {msg}")
        self.stops.append(f"{tag}: {msg}")


def fmt_t(epoch_s: Optional[float]) -> str:
    if epoch_s is None:
        return "?"
    return (time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(epoch_s))
            + time.strftime(" (%Y-%m-%d %H:%M:%S UTC)", time.gmtime(epoch_s)))


def git(*args: str) -> str:
    r = subprocess.run(["git", "-C", str(ss.REPO_ROOT), *args], capture_output=True, text=True)
    return r.stdout


def _np(t):
    """torch tensor or array -> numpy array on the CPU."""
    import numpy as np
    if hasattr(t, "detach"):
        return t.detach().cpu().numpy()
    return np.asarray(t)


def weights_digest(state_dict) -> str:
    """sha256 over (key, shape, dtype, bytes) of every tensor, keys sorted."""
    h = hashlib.sha256()
    for k in sorted(state_dict):
        a = _np(state_dict[k])
        h.update(k.encode())
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def debug_value(dbg: Dict, key: str):
    """debug.json stores every attribute as str(); bring literals back."""
    if key not in dbg:
        return None
    raw = dbg[key]
    try:
        return ast.literal_eval(raw)
    except Exception:  # noqa: BLE001
        return raw


# ── pure rules ───────────────────────────────────────────────────────
def expected_snapshots(num_epochs: int, every: int) -> Dict[int, int]:
    """Fact (d): {label: epoch stored} of the checkpoint_epoch_XXXX.pth copies.

    Stock on_epoch_end (epoch e, 0-based) writes checkpoint_latest when
    (e + 1) % every == 0 and e != num_epochs - 1, storing current_epoch = e + 1,
    and then increments current_epoch. The subclass runs after that and copies
    checkpoint_latest when (current_epoch + 1) % every == 0, i.e. at e with
    (e + 2) % every == 0, under the label e + 2. So a copy is made one epoch early
    and holds the checkpoint_latest of `every` epochs before its label.
    """
    out: Dict[int, int] = {}
    latest = None
    for e in range(num_epochs):
        if (e + 1) % every == 0 and e != num_epochs - 1:
            latest = e + 1
        cur = e + 1                               # after the stock increment
        if (cur + 1) % every == 0 and latest is not None:
            out[cur + 1] = latest
    return out


def sample_statistics(train_ids: Sequence[str], val_ids: Sequence[str]) -> Dict:
    """Counts the manuscript states: samples, per step and side, source scans, and
    source scans with samples on both sides of the fold."""
    def side(ids):
        per_step: Dict[int, int] = {}
        sources = set()
        for cid in ids:
            sid, step = ss.parse_case_id(cid)
            per_step[step] = per_step.get(step, 0) + 1
            sources.add(sid)
        return per_step, sources

    tr_steps, tr_src = side(train_ids)
    va_steps, va_src = side(val_ids)
    both = sorted(tr_src & va_src)
    return {
        "n_samples": len(train_ids) + len(val_ids),
        "n_train": len(train_ids), "n_val": len(val_ids),
        "steps": sorted(set(tr_steps) | set(va_steps)),
        "train_per_step": {str(k): tr_steps[k] for k in sorted(tr_steps)},
        "val_per_step": {str(k): va_steps[k] for k in sorted(va_steps)},
        "n_source_scans": len(tr_src | va_src),
        "n_source_scans_train": len(tr_src), "n_source_scans_val": len(va_src),
        "n_source_scans_both_sides": len(both),
        "source_scans_both_sides_examples": both[:5],
    }


def compare_start_weights(ref_sd: Dict, adapted_sd: Dict) -> Dict:
    """Every tensor of the reference equals the same-key tensor of the adapted
    checkpoint, except the first conv (in-channels 1 -> N), where channel 0 does."""
    import numpy as np
    equal, first_conv, bad = 0, [], []
    for k in ref_sd:
        if k not in adapted_sd:
            bad.append(f"{k}: missing in the adapted checkpoint")
            continue
        a, b = _np(ref_sd[k]), _np(adapted_sd[k])
        if a.shape == b.shape:
            if np.array_equal(a, b):
                equal += 1
            else:
                bad.append(f"{k}: same shape, different values")
            continue
        widened = (a.ndim in (4, 5) and b.ndim == a.ndim and a.shape[1] == 1
                   and b.shape[1] > 1 and a.shape[0] == b.shape[0] and a.shape[2:] == b.shape[2:])
        if not widened:
            bad.append(f"{k}: shape {a.shape} vs {b.shape}")
            continue
        if not np.array_equal(a, b[:, 0:1]):
            bad.append(f"{k}: channel 0 of the widened conv differs from the reference")
            continue
        rest = b[:, 1:]
        first_conv.append({
            "key": k, "ref_shape": list(a.shape), "adapted_shape": list(b.shape),
            "mask_channels": int(rest.shape[1]),
            "mask_all_zero": bool(not rest.any()),
            "mask_abs_max": float(abs(rest).max()) if rest.size else 0.0,
            "mask_std": float(rest.std()) if rest.size else 0.0,
        })
    extra = sorted(set(adapted_sd) - set(ref_sd))
    for k in extra:
        bad.append(f"{k}: only in the adapted checkpoint")
    if not first_conv:
        init = "no widened first conv found"
    elif all(f["mask_all_zero"] for f in first_conv):
        init = "zero"
    else:
        init = "non-zero (max |w| = %.3g, std = %.3g)" % (
            max(f["mask_abs_max"] for f in first_conv), max(f["mask_std"] for f in first_conv))
    return {"n_ref_tensors": len(ref_sd), "n_equal": equal, "first_conv": first_conv,
            "mask_init": init, "bad": bad}


def cascade_pairs_from_index(index: List[Dict]) -> List[Dict]:
    return sorted((e for e in index if e.get("arm") == CASCADE_ARM),
                  key=lambda e: (str(e["case"]), int(e["step"])))


slice_spacing = ss.slice_spacing     # part H1: eff_res rounded to 3 decimals (one copy, in the lib)


def paper_checks(index: List[Dict], csv_pairs: Dict[str, set], b_map_cases: Dict,
                 b_pred_dir: Path, expect_pairs: int, expect_cases: int) -> Dict:
    """A6, without touching a mask: what the paper's index says about arm
    'Cascade UNet'. Returns {'problems': [...], 'pairs': [...], ...}."""
    problems: List[str] = []
    entries = cascade_pairs_from_index(index)
    pairs = [(str(e["case"]), int(e["step"])) for e in entries]
    cases = sorted({c for c, _ in pairs})
    if len(set(pairs)) != len(pairs):
        problems.append("duplicate (case, step) pairs for arm 'Cascade UNet' in the index")
    if len(pairs) != expect_pairs or len(cases) != expect_cases:
        problems.append(f"arm 'Cascade UNet' has {len(pairs)} pairs from {len(cases)} cases; "
                        f"the task text expects {expect_pairs} from {expect_cases}")
    in_csv = csv_pairs.get(CASCADE_ARM, set())
    if set(pairs) != in_csv:
        problems.append(f"index and metrics_long.csv disagree on the 'Cascade UNet' pairs: "
                        f"{len(set(pairs) - in_csv)} only in the index, "
                        f"{len(in_csv - set(pairs))} only in the CSV")
    first = csv_pairs.get(FIRST_STAGE_ARM, set())
    if not set(pairs) <= first:
        problems.append(f"{len(set(pairs) - first)} 'Cascade UNet' pair(s) have no '{FIRST_STAGE_ARM}' "
                        f"row in metrics_long.csv")

    by_cid = {}
    for cid, c in b_map_cases.items():
        by_cid[(str(c.get("source_id")), int(c.get("step")))] = (cid, c)
    b_dir = b_pred_dir.resolve()
    gts: Dict[str, set] = {}
    no_eff, not_b, not_map, above = [], [], [], {}
    for e in entries:
        key = (str(e["case"]), int(e["step"]))
        sp = slice_spacing(e.get("eff_res"))
        if sp is None:
            no_eff.append(key)
        elif sp > ENDPOINT_MM:
            above[key[0]] = above.get(key[0], 0) + 1
        gts.setdefault(key[0], set()).add(str(e["gt_path"]))
        p = Path(e["pred_path"])
        p = p if p.is_absolute() else ss.REPO_ROOT / p
        hit = by_cid.get(key)
        if hit is None:
            not_map.append(key)
            continue
        cid, c = hit
        if p.name != c["pred_file"] or p.resolve().parent != b_dir:
            not_b.append(key)
        if str(c.get("gt_label_path")) != str(e["gt_path"]):
            problems.append(f"{key}: manual label differs between the index and B's map")
    if no_eff:
        problems.append(f"{len(no_eff)} 'Cascade UNet' pair(s) without eff_res (slice spacing), "
                        f"e.g. {no_eff[:3]}")
    if not_map:
        problems.append(f"{len(not_map)} 'Cascade UNet' pair(s) are not in B's test_cases_map.json, "
                        f"e.g. {not_map[:3]}")
    if not_b:
        problems.append(f"{len(not_b)} 'Cascade UNet' pred_path(s) do not point into B's stored "
                        f"predictions {b_dir}, e.g. {not_b[:3]}")
    multi = sorted(c for c, g in gts.items() if len(g) != 1)
    if multi:
        problems.append(f"{len(multi)} case(s) with more than one manual label file")
    all_gt = [next(iter(g)) for g in gts.values() if len(g) == 1]
    if len(set(all_gt)) != len(all_gt):
        problems.append("two cases share one manual label file (not one scan per case)")
    none_above = sorted(c for c in cases if c not in above)
    if none_above:
        problems.append(f"{len(none_above)} case(s) have no pair with slice spacing above "
                        f"{ENDPOINT_MM:g} mm: no primary-endpoint observation and no subset volume "
                        f"for them, e.g. {none_above[:3]}")
    return {
        "problems": problems,
        "pairs": [{"case": e["case"], "step": int(e["step"]),
                   "slice_spacing": slice_spacing(e.get("eff_res")),
                   "case_id": by_cid.get((str(e["case"]), int(e["step"])), (None,))[0]}
                  for e in entries],
        "n_pairs": len(pairs), "n_cases": len(cases),
        "n_pairs_above_endpoint": int(sum(above.values())),
        "entries": entries,
    }


def pick_three(entries: List[Dict]) -> List[Dict]:
    """First, middle and last of the sorted pairs."""
    n = len(entries)
    if n <= 3:
        return list(entries)
    return [entries[0], entries[n // 2], entries[-1]]


def compare_metric_rows(recomputed, paper, keys) -> List[str]:
    """Rows of `recomputed` (DataFrame) must equal the rows of `paper` with the
    same (case, arm, step, structure). Returns the differences found."""
    import numpy as np
    diffs: List[str] = []
    idx = ["case", "arm", "step", "structure"]
    num = [c for c in recomputed.columns if c not in idx + ["mode"]]
    p = paper.copy()
    p["case"] = p["case"].astype(str)
    r = recomputed.copy()
    r["case"] = r["case"].astype(str)
    p = p.set_index(idx)
    for _, row in r.iterrows():
        k = tuple(row[c] for c in idx)
        if k not in p.index:
            diffs.append(f"{k}: no such row in metrics_long.csv")
            continue
        ref = p.loc[k]
        if hasattr(ref, "ndim") and ref.ndim > 1:
            diffs.append(f"{k}: {len(ref)} rows in metrics_long.csv")
            continue
        for c in num:
            a, b = row[c], ref[c]
            a = float("nan") if a is None else float(a)
            b = float("nan") if b is None else float(b)
            if not (np.isclose(a, b, rtol=1e-9, atol=1e-9) or (a != a and b != b)):
                diffs.append(f"{k} {c}: recomputed {a!r} vs metrics_long.csv {b!r}")
    return diffs


# ── facts against the installed nnunetv2 ─────────────────────────────
def probe_facts(rep: Report, env: Dict[str, str], plan: Dict, dataset_json: Dict) -> Dict:
    rep.head("Facts a, b, h against the nnunetv2 installed here")
    out: Dict = {}
    try:
        import inspect
        from importlib.metadata import version
        import nnunetv2  # noqa: F401
        from nnunetv2.run.load_pretrained_weights import load_pretrained_weights
        from nnunetv2.run.run_training import maybe_load_checkpoint
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
        from nnunetv2.utilities.file_path_utilities import convert_trainer_plans_config_to_identifier
        from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    except Exception as e:  # noqa: BLE001
        rep.stop("facts", f"cannot import nnunetv2 here ({type(e).__name__}: {e}). "
                          f"Run the inventory on the GPU box, environment activated.")
        return out
    try:
        import torch
        out["torch"] = torch.__version__
    except Exception:  # noqa: BLE001
        out["torch"] = None
    out["nnunetv2"] = version("nnunetv2")
    rep.say(f"  nnunetv2 {out['nnunetv2']}   torch {out['torch']}   python {platform.python_version()}")
    if out["nnunetv2"] != "2.6.3":
        rep.note("facts", f"nnunetv2 is {out['nnunetv2']}; the task text read 2.6.3. "
                          f"The probes below test this installed version.")
    cfg = env["CONFIGURATION"]

    # (a) cascade <=> previous_stage; channels; data_identifier; folder name
    pm = PlansManager(copy.deepcopy(plan))
    cm = pm.get_configuration(cfg)
    single = copy.deepcopy(plan)
    single["configurations"][cfg].pop("previous_stage", None)
    pm1 = PlansManager(single)
    cm1 = pm1.get_configuration(cfg)
    n_b = determine_num_input_channels(pm, cm, dataset_json)
    n_s = determine_num_input_channels(pm1, cm1, dataset_json)
    n_fg = len(pm.get_label_manager(dataset_json).foreground_labels)
    n_ch = len(dataset_json.get("channel_names", dataset_json.get("modality", {})))
    src_init = inspect.getsource(nnUNetTrainer.__init__)
    a_ok = (cm.previous_stage_name is not None and cm1.previous_stage_name is None
            and n_b == n_ch + n_fg and n_s == n_ch
            and cm.data_identifier == cm1.data_identifier
            and "previous_stage_name is not None" in src_init
            and "self.configuration_manager.data_identifier" in src_init
            and "self.__class__.__name__ + '__' + self.plans_manager.plans_name" in src_init
            and convert_trainer_plans_config_to_identifier("T", "P", "C") == ss.model_dirname("T", "P", "C"))
    out["a"] = bool(a_ok)
    msg = (f"(a) with previous_stage: {n_b} input channels; without: {n_s}; "
           f"data_identifier {cm.data_identifier!r} either way; folder <trainer>__<plans>__<cfg>")
    rep.ok(msg) if a_ok else rep.stop("fact a", msg + "  -- does NOT hold as the task text says")

    # (b) pretrained weights skip only '.seg_layers.'; cannot be combined with --c
    src_lw = inspect.getsource(load_pretrained_weights)
    skip = None
    try:
        tree = ast.parse(inspect.cleandoc(src_lw) if src_lw.startswith(" ") else src_lw)
        for node in ast.walk(tree):
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and getattr(node.targets[0], "id", None) == "skip_strings_in_pretrained"):
                skip = ast.literal_eval(node.value)
    except Exception:  # noqa: BLE001
        skip = None
    refuses = False
    try:
        maybe_load_checkpoint(None, True, False, "x.pth")
    except RuntimeError:
        refuses = True
    except Exception:  # noqa: BLE001
        refuses = False
    b_ok = skip == [".seg_layers."] and refuses
    out["b"] = bool(b_ok)
    msg = f"(b) -pretrained_weights skips keys containing {skip}; --c with it raises: {refuses}"
    rep.ok(msg) if b_ok else rep.stop("fact b", msg + "  -- does NOT hold as the task text says")

    # (h) debug.json at training start; the split line in the log
    h_ok = ("_save_debug_information" in inspect.getsource(nnUNetTrainer.on_train_start)
            and "This split has %d training and %d validation cases." in inspect.getsource(nnUNetTrainer.do_split)
            and "dct[k] = str(getattr(self, k))" in inspect.getsource(nnUNetTrainer._save_debug_information))
    out["h"] = bool(h_ok)
    msg = "(h) debug.json is written in on_train_start (attributes as strings); the split line is logged"
    rep.ok(msg) if h_ok else rep.stop("fact h", msg + "  -- does NOT hold as the task text says")

    # (d) is shown from the files themselves in A1 (epoch stored vs epoch in the name);
    # here only the two stock lines its arithmetic rests on.
    src_oe = inspect.getsource(nnUNetTrainer.on_epoch_end)
    d_src = ("current_epoch != (self.num_epochs - 1)" in src_oe and "self.current_epoch += 1" in src_oe
             and "'current_epoch': self.current_epoch + 1" in inspect.getsource(nnUNetTrainer.save_checkpoint))
    out["d_stock_lines"] = bool(d_src)
    msg = "(d) stock on_epoch_end saves checkpoint_latest before it increments current_epoch"
    rep.ok(msg) if d_src else rep.stop("fact d", msg + "  -- the stock code is different here")
    return out


# ── A1 ───────────────────────────────────────────────────────────────
def a1_b_run(rep: Report, fold_dir: Path, model_dir: Path, fold: int, load_ckpt: Callable,
             yaml_epochs: Optional[str] = None, yaml_lr: Optional[str] = None,
             n_foreground: int = 4, n_image_channels: int = 1) -> Dict:
    rep.head("A1  B's run (the reported U-CRC run)")
    out: Dict = {"model_dir": str(model_dir), "fold": int(fold), "fold_dir": str(fold_dir)}
    rep.say(f"  fold folder: {fold_dir}")
    if not fold_dir.is_dir():
        rep.stop("A1", f"B's fold folder does not exist: {fold_dir}")
        return out
    for name in ("plans.json", "dataset.json"):
        p = model_dir / name
        if p.is_file():
            rep.ok(f"{name}: {p}  (written {fmt_t(p.stat().st_mtime)})")
        else:
            rep.stop("A1", f"{name} missing in B's results folder {model_dir}")

    # ── debug.json ──
    dbg_p = fold_dir / "debug.json"
    dbg: Dict = {}
    if dbg_p.is_file():
        dbg = ss.load_json(dbg_p)
        out["debug_json"] = str(dbg_p)
        out["debug_json_mtime"] = dbg_p.stat().st_mtime
        rep.ok(f"debug.json: written {fmt_t(dbg_p.stat().st_mtime)}")
    else:
        rep.stop("A1", f"debug.json missing in {fold_dir}: B's recorded settings cannot be read")
    rec = {
        "num_epochs": debug_value(dbg, "num_epochs"),
        "initial_lr": debug_value(dbg, "initial_lr"),
        "batch_size": debug_value(dbg, "batch_size"),
        "oversample_foreground_percent": debug_value(dbg, "oversample_foreground_percent"),
        "strata": debug_value(dbg, "STRATA"),
        "stratified": debug_value(dbg, "_stratified"),
        "prior_aug": debug_value(dbg, "_prior_aug"),
        "jitter_max": debug_value(dbg, "_jitter_max"),
        "drop_all": debug_value(dbg, "_drop_all"),
        "drop_each": debug_value(dbg, "_drop_each"),
        "num_input_channels": debug_value(dbg, "num_input_channels"),
        "is_cascaded": debug_value(dbg, "is_cascaded"),
        "save_every": debug_value(dbg, "save_every"),
        "debug_fold": debug_value(dbg, "fold"),
        "configuration_name": dbg.get("configuration_name"),
        "seg_prev_folder": dbg.get("folder_with_segs_from_previous_stage"),
        "train_loader": dbg.get("dataloader_train.generator"),
        "num_processes": dbg.get("dataloader_train.num_processes"),
        "network_class": dbg.get("network"),
        "hostname": dbg.get("hostname"), "gpu_name": dbg.get("gpu_name"),
        "torch_version": dbg.get("torch_version"), "device": dbg.get("device"),
    }
    for k in ("strata", "jitter_max"):
        if isinstance(rec[k], tuple):
            rec[k] = list(rec[k])
    out.update(rec)
    if dbg:
        rep.say("  debug.json records:")
        for k in ("num_epochs", "initial_lr", "batch_size", "oversample_foreground_percent",
                  "strata", "stratified", "prior_aug", "jitter_max", "drop_all", "drop_each",
                  "num_input_channels", "is_cascaded", "save_every", "debug_fold",
                  "configuration_name", "seg_prev_folder", "train_loader", "num_processes",
                  "network_class", "hostname", "gpu_name", "torch_version"):
            rep.say(f"      {k:32s} {rec[k]!r}")
        for k in ("num_epochs", "initial_lr", "batch_size", "oversample_foreground_percent",
                  "strata", "stratified"):
            if rec[k] is None:
                rep.stop("A1", f"debug.json does not record {k}: D1 cannot export B's value")
        if rec["is_cascaded"] is not True:
            rep.stop("A1", f"debug.json says is_cascaded={rec['is_cascaded']!r}: this is not the "
                           f"native-cascade run the task text describes")
        want_ch = n_image_channels + n_foreground
        if rec["num_input_channels"] != want_ch:
            rep.stop("A1", f"debug.json says num_input_channels={rec['num_input_channels']!r}, "
                           f"expected {want_ch} (CT + {n_foreground} mask channels)")
        if rec["debug_fold"] is not None and int(rec["debug_fold"]) != int(fold):
            rep.stop("A1", f"debug.json says fold={rec['debug_fold']!r} inside fold_{fold}")
        if rec["stratified"] is True and isinstance(rec["strata"], list):
            n = len(rec["strata"])
            if rec["batch_size"] != 1 + n or rec["oversample_foreground_percent"] is None \
                    or abs(float(rec["oversample_foreground_percent"]) - n / (1 + n)) > 1e-12:
                rep.stop("fact d", f"stratified batching recorded with batch_size={rec['batch_size']} "
                                   f"oversample={rec['oversample_foreground_percent']} for {n} strata; "
                                   f"fact (d) says {1 + n} and {n / (1 + n)}")
            if rec["train_loader"] and "StepStratifiednnUNetDataLoader" not in str(rec["train_loader"]):
                rep.stop("fact d", f"training loader recorded as {rec['train_loader']!r}, not the "
                                   f"step-stratified loader")
        elif rec["stratified"] is False:
            rep.note("A1", "B's debug.json records _stratified=False: B trained with stock "
                           "sampling; D1 exports the same")
        if yaml_epochs is not None and rec["num_epochs"] is not None \
                and int(yaml_epochs) != int(rec["num_epochs"]):
            rep.note("A1", f"corrector.yaml says epochs={yaml_epochs}, B's debug.json records "
                           f"{rec['num_epochs']}: B's record wins")
        if yaml_lr is not None and rec["initial_lr"] is not None \
                and abs(float(yaml_lr) - float(rec["initial_lr"])) > 1e-12:
            rep.note("A1", f"corrector.yaml says initial_lr={yaml_lr}, B's debug.json records "
                           f"{rec['initial_lr']}: B's record wins")

    # ── logs ──
    logs = sorted(fold_dir.glob("training_log_*.txt"),
                  key=lambda p: ss.log_name_time(p.name) or (0,) * 6)
    out["logs"] = [p.name for p in logs]
    if not logs:
        rep.stop("A1", f"no training log in {fold_dir}")
    else:
        if len(logs) > 1:
            rep.note("A1", f"{len(logs)} training logs: B's training was started more than once "
                           f"(resumed). debug.json is rewritten at every start.")
        # one run, possibly in several logs: a later log replaces the earlier
        # one's lines from its first epoch on (ss.merge_logs)
        texts = [p.read_text(errors="replace") for p in logs]
        parsed = ss.merge_logs([ss.parse_training_log(x) for x in texts])
        # torch.compile: nnunetv2 logs COMPILE_LOG_LINE in initialize() only when it
        # compiles, and debug.json then names the network class COMPILED_NETWORK_CLASS
        compiled_logs = [p.name for p, x in zip(logs, texts) if COMPILE_LOG_LINE in x]
        compiled_dbg = rec["network_class"] == COMPILED_NETWORK_CLASS
        out["torch_compile"] = bool(compiled_logs or compiled_dbg)
        if out["torch_compile"]:
            rep.stop("A1", f"B was trained with torch.compile ON (log line {COMPILE_LOG_LINE!r} in "
                           f"{compiled_logs or 'no log'}; debug.json network = "
                           f"{rec['network_class']!r}). The task text says off, and D1's launchers "
                           f"export nnUNet_compile=f")
        else:
            rep.ok(f"torch.compile was off for B: no {COMPILE_LOG_LINE!r} line in the log(s); "
                   f"debug.json network = {rec['network_class']!r}"
                   + ("" if rec["network_class"] else " (not recorded: the log line alone says so)"))
        ema = ss.ema_summary(parsed)
        nt = ss.log_name_time(logs[0].name)
        start = ss.naive_local_to_epoch(nt) if nt else None
        out["start_epoch_s"] = start
        out["log_first_ts"], out["log_done_ts"] = parsed["first_ts"], parsed["done_ts"]
        out["split"] = list(parsed["split"]) if parsed["split"] else None
        out["epochs_logged"] = len(set(parsed["epochs"]))
        out["last_epoch_logged"] = ema["last_epoch"]
        out["ema"] = ema
        rep.say(f"  logs: {[p.name for p in logs]}")
        rep.say(f"      start of training (log name, this machine's timezone): {fmt_t(start)}")
        rep.say(f"      first log line {parsed['first_ts']}   'Training done.' {parsed['done_ts']}")
        rep.say(f"      split line: {parsed['split']}   epochs logged: {out['epochs_logged']} "
                f"(last = {ema['last_epoch']})")
        rep.say(f"      EMA pseudo Dice: best {ema['best_ema_logged']} at epoch {ema['best_ema_epoch']}; "
                f"at the last epoch {ema['ema_last_recomputed']} (recomputed from the printed values)")
        if parsed["split"] is None:
            rep.stop("A1", "the log has no 'This split has N training and M validation cases.' line")
        if rec["num_epochs"] is not None and (ema["last_epoch"] != int(rec["num_epochs"]) - 1
                                              or parsed["done_ts"] is None):
            rep.stop("A1", f"the log does not show a finished training: last epoch "
                           f"{ema['last_epoch']}, 'Training done.' {parsed['done_ts']}, "
                           f"num_epochs {rec['num_epochs']}")
        if start is not None and dbg_p.is_file():
            lag = dbg_p.stat().st_mtime - start
            if len(logs) == 1 and not (0 <= lag <= 3600):
                rep.note("A1", f"debug.json was written {lag:.0f} s after the time in the log name: "
                               f"timezone of this shell differs from the training's, or the file "
                               f"was rewritten. Dates below use file modification times.")

    # ── checkpoints ──
    ck_rows: List[Dict] = []
    for p in sorted(fold_dir.glob("checkpoint_*.pth")):
        st = p.stat()
        row = {"name": p.name, "mtime": st.st_mtime, "size": st.st_size, "name_epoch": None}
        if p.name.startswith("checkpoint_epoch_"):
            try:
                row["name_epoch"] = int(p.stem.rsplit("_", 1)[1])
            except ValueError:
                pass
        try:
            ck = load_ckpt(p)
            row["stored_epoch"] = int(ck["current_epoch"])
            row["best_ema"] = (float(ck["_best_ema"]) if ck.get("_best_ema") is not None else None)
            row["trainer_name"] = ck.get("trainer_name")
            row["weights_sha256"] = weights_digest(ck["network_weights"])
            init = ck.get("init_args") or {}
            row["init_fold"] = init.get("fold")
            row["init_configuration"] = init.get("configuration")
            del ck
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"
            rep.stop("A1", f"cannot read {p.name}: {row['error']}")
        ck_rows.append(row)
    out["checkpoints"] = ck_rows
    rep.say("  checkpoints (epoch in the name | epoch stored in the file | written | weights):")
    for r in ck_rows:
        rep.say(f"      {r['name']:28s} name={str(r['name_epoch'] or '-'):>4s}  "
                f"stored={str(r.get('stored_epoch', '?')):>4s}  {fmt_t(r['mtime'])[:23]}  "
                f"{str(r.get('weights_sha256', '?'))[:12]}")
    by_name = {r["name"]: r for r in ck_rows}
    best, final = by_name.get("checkpoint_best.pth"), by_name.get("checkpoint_final.pth")
    if not final:
        rep.stop("A1", "checkpoint_final.pth is missing: B's training did not finish in this folder")
    if not best:
        rep.stop("A1", "checkpoint_best.pth is missing")
    if "checkpoint_latest.pth" in by_name:
        rep.note("A1", "checkpoint_latest.pth is still there (a finished training removes it)")
    if final:
        out["end_epoch_s"] = final["mtime"]
        rep.say(f"      end of training (checkpoint_final.pth written): {fmt_t(final['mtime'])}")
        if rec["num_epochs"] is not None and final.get("stored_epoch") != int(rec["num_epochs"]):
            rep.stop("A1", f"checkpoint_final.pth stores epoch {final.get('stored_epoch')}, "
                           f"num_epochs is {rec['num_epochs']}")
    if best and final and "weights_sha256" in best and "weights_sha256" in final:
        same = best["weights_sha256"] == final["weights_sha256"]
        out["best_equals_final"] = bool(same)
        rep.say(f"      checkpoint_best.pth and checkpoint_final.pth hold "
                f"{'THE SAME' if same else 'DIFFERENT'} weights "
                f"(best stores epoch {best.get('stored_epoch')}, final {final.get('stored_epoch')})")
    for r in ck_rows:
        if r.get("trainer_name") not in (None, Path(model_dir).name.split("__")[0]):
            rep.stop("A1", f"{r['name']} was written by trainer {r['trainer_name']!r}")

    # fact (d): the snapshots on disk against the arithmetic
    snaps = {r["name_epoch"]: r.get("stored_epoch") for r in ck_rows if r["name_epoch"] is not None}
    if rec["num_epochs"] is not None and rec["save_every"] is not None:
        want = expected_snapshots(int(rec["num_epochs"]), int(rec["save_every"]))
        out["snapshots_expected"] = {str(k): v for k, v in want.items()}
        out["snapshots_found"] = {str(k): v for k, v in sorted(snaps.items())}
        if snaps == want:
            rep.ok(f"fact (d) holds on disk: each checkpoint_epoch_XXXX.pth stores the epoch "
                   f"{rec['save_every']} before its label {sorted(want.items())}")
        else:
            rep.stop("fact d", f"snapshots on disk {sorted(snaps.items())} are not what fact (d) "
                               f"predicts {sorted(want.items())} (label, epoch stored)")

    # ── validation ──
    val = fold_dir / "validation"
    out["validation_entries"] = len(list(val.iterdir())) if val.is_dir() else 0
    out["validation_summary"] = (val / "summary.json").is_file()
    rep.say(f"  validation/: {out['validation_entries']} entries; summary.json "
            f"{'exists' if out['validation_summary'] else 'MISSING'}")
    if not out["validation_summary"]:
        rep.note("A1", "validation/summary.json is missing: readout F1 has no Dice per class for B")
    return out


# ── A2 ───────────────────────────────────────────────────────────────
def check_repo_module(rep: Report, name: str, inst_f: Path, start_epoch_s: Optional[float]) -> Dict:
    """The three checks of A2 for one repo file that nnunetv2 loads from an
    installed copy: installed == repo, no uncommitted change, last commit older
    than the start of B's training (else STOP, with the diff)."""
    rel = f"nnunet-c/engine/{name}"
    repo_f = ss.ENGINE_DIR / name
    row: Dict = {"name": name, "installed_path": str(inst_f)}
    row["repo_sha256"] = ss.sha256_file(repo_f)
    row["installed_sha256"] = ss.sha256_file(inst_f) if inst_f.is_file() else None
    row["installed_mtime"] = inst_f.stat().st_mtime if inst_f.is_file() else None
    row["dirty"] = git("status", "--porcelain", "--", rel).strip()
    last = git("log", "-1", "--format=%H%x09%ct%x09%cI%x09%s", "--", rel).strip().split("\t")
    if len(last) == 4:
        row["commit"], row["commit_epoch"], row["commit_iso"], row["subject"] = \
            last[0], int(last[1]), last[2], last[3]
    rep.say(f"  {name}")
    rep.say(f"      last commit {row.get('commit', '?')[:9]} {row.get('commit_iso', '?')}  "
            f"{row.get('subject', '')}")
    if row["installed_sha256"] is None:
        rep.stop("A2", f"{name} is not installed in nnunetv2 ({inst_f})")
    elif row["installed_sha256"] != row["repo_sha256"]:
        rep.stop("A2", f"installed {name} is not byte-identical to the repo's")
        rep.say(subprocess.run(["diff", "-u", str(inst_f), str(repo_f)],
                               capture_output=True, text=True).stdout)
    else:
        rep.ok(f"installed copy is byte-identical (sha256 {row['repo_sha256'][:12]}.., "
               f"installed {fmt_t(row['installed_mtime'])[:23]})")
    if row["dirty"]:
        rep.stop("A2", f"{rel} has uncommitted changes")
        rep.say(git("diff", "HEAD", "--", rel))
    if "commit_epoch" not in row:
        rep.stop("A2", f"{rel} has no commit (untracked?)")
    elif start_epoch_s is None:
        rep.stop("A2", "start of B's training unknown: commit dates cannot be compared")
    elif row["commit_epoch"] >= start_epoch_s:
        rep.stop("A2", f"{rel} was last changed {fmt_t(row['commit_epoch'])}, after the start "
                       f"of B's training: B did not train with the file as it is now")
        base = git("rev-list", "-1", f"--before={int(start_epoch_s)}", "HEAD", "--", rel).strip()
        rep.say(f"      diff from the version at B's start ({base[:9] or 'none'}) to HEAD:")
        rep.say(git("diff", base, "HEAD", "--", rel) if base else repo_f.read_text())
    else:
        rep.ok(f"last changed {(start_epoch_s - row['commit_epoch']) / 3600:.1f} h before "
               f"the start of B's training")
    return row


def a2_modules(rep: Report, start_epoch_s: Optional[float], paper_mtime: Optional[float],
               plan_cfg: Optional[Dict] = None) -> Dict:
    rep.head("A2  The four runtime modules")
    out: Dict = {"modules": [], "resampling": []}
    try:
        pkg = ss.nnunet_trainer_dir()
    except SystemExit:
        rep.stop("A2", "nnunetv2 is not importable: installed copies cannot be compared")
        return out
    out["nnunet_trainer_dir"] = str(pkg)
    out["nnunetv2_dir_mtime"] = pkg.parents[1].stat().st_mtime if pkg.parents[1].is_dir() else None
    rep.say(f"  installed in: {pkg}")
    rep.say(f"  start of B's training: {fmt_t(start_epoch_s)}")
    for name in ss.RUNTIME_MODULES:
        out["modules"].append(check_repo_module(rep, name, pkg / name, start_epoch_s))

    # The plan names its resampling functions; nnunetv2 loads them from files in
    # nnunetv2/preprocessing/resampling/. run_train.sh (step 0) and
    # run_corrector_predict.sh (step 2) copy nnunet-c/engine/corrector_resampling.py
    # there. Whether B's plan uses it is read from the plan, not assumed.
    rep.say("\n  Resampling functions that B's plan names (the derived plan names the same),")
    rep.say("  and the file the installed nnunetv2 loads each from:")
    try:
        import inspect
        from nnunetv2.preprocessing.resampling.utils import recursive_find_resampling_fn_by_name
    except Exception as e:  # noqa: BLE001
        rep.stop("A2", f"cannot import nnunetv2's resampling lookup ({type(e).__name__}: {e})")
        recursive_find_resampling_fn_by_name = None
    from_repo: Dict[str, Path] = {}
    if recursive_find_resampling_fn_by_name is not None:
        for key in ("resampling_fn_data", "resampling_fn_seg", "resampling_fn_probabilities"):
            fn_name = (plan_cfg or {}).get(key)
            if not fn_name:
                rep.stop("A2", f"B's plan has no {key}")
                continue
            try:
                f = Path(inspect.getsourcefile(recursive_find_resampling_fn_by_name(fn_name))).resolve()
            except Exception as e:  # noqa: BLE001
                rep.stop("A2", f"{key}={fn_name!r} is not found by the installed nnunetv2 "
                               f"({type(e).__name__}: {e})")
                continue
            is_repo = (ss.ENGINE_DIR / f.name).is_file()
            out["resampling"].append({"key": key, "function": fn_name, "file": str(f),
                                      "sha256": ss.sha256_file(f), "repo_module": f.name if is_repo else None})
            rep.say(f"      {key:28s} {fn_name}  <- {f}" + ("   (a file of this repo)" if is_repo else ""))
            if is_repo:
                from_repo[f.name] = f
        if from_repo:
            rep.say("  B's plan uses a resampler installed from this repo: a FIFTH installed module "
                    "(the task text counts four). Same three checks:")
            for name, f in sorted(from_repo.items()):
                out["modules"].append(check_repo_module(rep, name, f, start_epoch_s))
        else:
            rep.ok("B's plan names only resampling functions that ship with nnunetv2: "
                   "corrector_resampling.py is not on B's (or D1's) path")

    # for reading: other files B's run and the paper's table went through
    rep.say("\n  For reading (not a gate): last change of other files on B's path")
    rep.say(f"      paper's metrics_long.csv written: {fmt_t(paper_mtime)}")
    others = [
        ("nnunet-c/run_train.sh", "train"), ("nnunet-c/scripts/adapt_checkpoint.py", "train"),
        ("nnunet-c/engine/finetune.py", "train"),
        ("nnunet-c/scripts/build_finetune_plan.py", "train"), ("nnunet-c/engine/plan_merge.py", "train"),
        ("nnunet-c/run_corrector_predict.sh", "table"),
        ("nnunet-c/scripts/build_corrector_testset.py", "table"),
        ("nnunet-c/lib/resample.py", "table"), ("nnunet-c/lib/channels.py", "table"),
        ("nnunet-c/diagnostics/eval_corrector.py", "table"),
        ("simulation/evaluation/build_mask_index.py", "table"),
        ("simulation/evaluation/build_metrics.py", "table"),
        ("simulation/evaluation/metrics.py", "table"),
        ("simulation/evaluation/aggregate.py", "table"),
    ]
    out["other_files"] = []
    for rel, kind in others:
        last = git("log", "-1", "--format=%h%x09%ct%x09%cI", "--", rel).strip().split("\t")
        if len(last) != 3:
            continue
        ce = int(last[1])
        ref = start_epoch_s if kind == "train" else paper_mtime
        label = "B's training start" if kind == "train" else "the paper's metrics_long.csv"
        rel_s = "?" if ref is None else ("before" if ce < ref else "AFTER")
        dirty = " (uncommitted changes!)" if git("status", "--porcelain", "--", rel).strip() else ""
        rep.say(f"      {rel:48s} {last[0]} {last[2]}  {rel_s} {label}{dirty}")
        out["other_files"].append({"path": rel, "commit": last[0], "commit_epoch": ce,
                                   "relation": rel_s, "reference": label})
    return out


# ── A3 ───────────────────────────────────────────────────────────────
def list_identifiers(folder: Path) -> Tuple[List[str], str]:
    """Case identifiers of a preprocessed nnunetv2 folder, and the file format."""
    b2 = sorted(p.name[:-len(".b2nd")] for p in folder.glob("*.b2nd")
                if not p.name.endswith("_seg.b2nd"))
    if b2:
        return b2, "blosc2"
    npz = sorted(p.name[:-len(".npz")] for p in folder.glob("*.npz"))
    if npz:
        return npz, "npz"
    npy = sorted(p.name[:-len(".npy")] for p in folder.glob("*.npy")
                 if not p.name.endswith("_seg.npy"))
    return npy, ("npy" if npy else "none")


def a3_data(rep: Report, pp_dir: Path, model_dir: Path, configuration: str, fold: int,
            b_run: Dict, expect: Dict) -> Dict:
    rep.head("A3  Data on disk now = data B trained on")
    out: Dict = {"preprocessed_dataset_dir": str(pp_dir)}
    end = b_run.get("end_epoch_s")
    start = b_run.get("start_epoch_s")

    # dataset.json
    dj_p = pp_dir / "dataset.json"
    dj = ss.load_json(dj_p) if dj_p.is_file() else {}
    n_ch = len(dj.get("channel_names", dj.get("modality", {})))
    out["n_channels"], out["numTraining"] = n_ch, dj.get("numTraining")
    out["dataset_json_sha256"] = ss.sha256_file(dj_p) if dj_p.is_file() else None
    if not dj:
        rep.stop("A3", f"dataset.json missing: {dj_p}")
    elif n_ch != 1:
        rep.stop("A3", f"dataset.json has {n_ch} channels ({dj.get('channel_names')}); "
                       f"the task text says one (CT)")
    else:
        rep.ok(f"dataset.json: one channel {dj.get('channel_names')}, numTraining {dj.get('numTraining')}")
    res_dj = model_dir / "dataset.json"
    if dj and res_dj.is_file() and ss.load_json(res_dj) != dj:
        rep.stop("A3", "dataset.json in B's results folder differs from the preprocessed one")

    # plan
    plan_p = pp_dir / f"{ss.B_PLAN_NAME}.json"
    plan = ss.load_json(plan_p) if plan_p.is_file() else {}
    out["plan_path"] = str(plan_p)
    out["plan_sha256"] = ss.sha256_file(plan_p) if plan_p.is_file() else None
    cfg = plan.get("configurations", {}).get(configuration, {})
    if not plan:
        rep.stop("A3", f"B's plan missing: {plan_p}")
    else:
        prev = cfg.get("previous_stage")
        out["previous_stage"], out["data_identifier"] = prev, cfg.get("data_identifier")
        if not prev:
            rep.stop("A3", f"{plan_p.name} has no previous_stage on {configuration}")
        else:
            rep.ok(f"{plan_p.name}: {configuration}.previous_stage = {prev!r}, "
                   f"data_identifier = {cfg.get('data_identifier')!r}, plans_name = {plan.get('plans_name')!r}")
        res_plan = model_dir / "plans.json"
        if res_plan.is_file():
            d = ss.plan_diff(ss.load_json(res_plan), plan)
            if d:
                rep.stop("A3", f"{plan_p.name} differs from plans.json in B's results folder "
                               f"({len(d)} key(s)): " + "; ".join(f"{p} {k}" for p, k, _, _ in d[:6]))
            else:
                rep.ok("equals plans.json in B's results folder (the plan B trained with)")

    # preprocessed arrays
    data_dir = pp_dir / str(cfg.get("data_identifier", f"{ss.B_PLAN_NAME}_{configuration}"))
    out["data_dir"] = str(data_dir)
    ids, fmt = list_identifiers(data_dir) if data_dir.is_dir() else ([], "none")
    out["format"], out["n_cases"] = fmt, len(ids)
    rep.say(f"  preprocessed arrays: {data_dir}  ({fmt}, {len(ids)} cases)")
    if not ids:
        rep.stop("A3", f"no preprocessed cases in {data_dir}")
    if fmt == "npz":
        missing_npy = [i for i in ids if not (data_dir / f"{i}.npy").is_file()]
        out["npz_without_npy"] = len(missing_npy)
        if missing_npy:
            rep.stop("A3", f"{len(missing_npy)} case(s) are .npz without the unpacked .npy: a "
                           f"training start would WRITE into the preprocessed folder")

    # splits
    sp_p = pp_dir / "splits_final.json"
    out["splits_path"] = str(sp_p)
    tr: List[str] = []
    va: List[str] = []
    if not sp_p.is_file():
        rep.stop("A3", f"splits_final.json missing ({sp_p}): nnunetv2 would create a new split")
    else:
        splits = ss.load_json(sp_p)
        out["splits_sha256"] = ss.sha256_file(sp_p)
        out["n_splits"] = len(splits)
        if fold >= len(splits):
            rep.stop("A3", f"splits_final.json has {len(splits)} splits, no fold {fold}: nnunetv2 "
                           f"would fall back to a random 80:20 split")
        else:
            tr, va = list(splits[fold]["train"]), list(splits[fold]["val"])
            log_split = b_run.get("split")
            rep.say(f"  splits_final.json fold {fold}: {len(tr)} train / {len(va)} val   "
                    f"(B's log: {log_split})")
            if log_split and [len(tr), len(va)] != list(log_split):
                rep.stop("A3", f"fold {fold} has {len(tr)}/{len(va)} cases, B's log says {log_split}")
            if set(tr) & set(va):
                rep.stop("A3", f"{len(set(tr) & set(va))} case(s) are in train AND val of fold {fold}")
            lost = sorted((set(tr) | set(va)) - set(ids))
            if lost:
                rep.stop("A3", f"{len(lost)} split case(s) have no preprocessed array, e.g. {lost[:3]}")
            if ids and len(ids) != len(tr) + len(va):
                rep.stop("A3", f"preprocessed folder holds {len(ids)} cases, fold {fold} uses "
                               f"{len(tr) + len(va)}")

    # nothing newer than the end of B's training
    if end is None:
        rep.stop("A3", "end of B's training unknown: file dates cannot be compared")
    else:
        files = [p for p in data_dir.iterdir() if p.is_file()] if data_dir.is_dir() else []
        files += [p for p in (sp_p, plan_p, dj_p, pp_dir / "dataset_fingerprint.json") if p.is_file()]
        newer_end = sorted((p for p in files if p.stat().st_mtime > end), key=lambda p: p.name)
        newer_start = [p for p in files if start is not None and p.stat().st_mtime > start]
        newest = max((p.stat().st_mtime for p in files), default=None)
        out["n_files_checked"] = len(files)
        out["n_newer_than_end"] = len(newer_end)
        out["n_newer_than_start"] = len(newer_start)
        rep.say(f"  {len(files)} files checked; newest written {fmt_t(newest)}; "
                f"end of B's training {fmt_t(end)}")
        if newer_end:
            rep.stop("A3", f"{len(newer_end)} file(s) are newer than the end of B's training, e.g. "
                           + ", ".join(p.name for p in newer_end[:5]))
        else:
            rep.ok("no preprocessed array, plan, dataset.json or splits_final.json is newer than "
                   "the end of B's training")
        if newer_start and not newer_end:
            names = sorted(p.name for p in newer_start)
            rep.note("A3", f"{len(newer_start)} file(s) were written after B's training STARTED "
                           f"(and before it ended), e.g. {names[:3]}. A splits_final.json created "
                           f"by B's own start reads like this.")

    # the counts the manuscript states
    if tr or va:
        st = sample_statistics(tr, va)
        out["samples"] = st
        steps_all = sorted(set([3, 6, 9, 12]) | set(st["steps"]))
        rep.say("\n  Stage-2 samples (fold %d of splits_final.json):" % fold)
        rep.say(f"      samples: {st['n_samples']}   train {st['n_train']} / val {st['n_val']}")
        rep.say("      per step     " + "  ".join(f"step {s:>2d}" for s in steps_all))
        rep.say("      training     " + "  ".join(f"{st['train_per_step'].get(str(s), 0):>7d}" for s in steps_all))
        rep.say("      validation   " + "  ".join(f"{st['val_per_step'].get(str(s), 0):>7d}" for s in steps_all))
        rep.say(f"      source scans: {st['n_source_scans']}  "
                f"(in training {st['n_source_scans_train']}, in validation {st['n_source_scans_val']})")
        rep.say(f"      source scans with samples on BOTH sides of fold {fold}: "
                f"{st['n_source_scans_both_sides']}"
                + (f", e.g. {st['source_scans_both_sides_examples']}" if st["n_source_scans_both_sides"] else "")
                + "   (report only; the split stays B's)")
        if st["n_samples"] != expect["samples"]:
            rep.stop("A3", f"{st['n_samples']} stage-2 samples; the task text expects {expect['samples']}")
        if st["steps"] != expect["steps"]:
            rep.stop("A3", f"samples come from steps {st['steps']}; the task text expects {expect['steps']}")
        if (st["n_train"], st["n_val"]) != (expect["train"], expect["val"]):
            rep.stop("A3", f"{st['n_train']} train / {st['n_val']} val; the task text expects "
                           f"{expect['train']} / {expect['val']}")
        strata = b_run.get("strata")
        if b_run.get("stratified") and isinstance(strata, list):
            empty = [s for s in strata if st["train_per_step"].get(str(s), 0) == 0]
            if empty:
                rep.stop("A3", f"no training sample at step(s) {empty}: the stratified loader would fail")
            outside = [s for s in st["steps"] if s not in strata]
            if outside:
                rep.note("A3", f"samples at step(s) {outside} are outside B's strata {strata}: the "
                               f"stratified loader only draws them in the one unconstrained slot")
        try:
            from nnunetv2.training.nnUNetTrainer.corrector_stratified_loader import step_of
            bad = [c for c in tr + va if step_of(c) != ss.parse_case_id(c)[1]]
            if bad:
                rep.stop("A3", f"step parsed here differs from corrector_stratified_loader.step_of "
                               f"for {len(bad)} id(s), e.g. {bad[:3]}")
            else:
                rep.ok("steps read from the identifiers agree with corrector_stratified_loader.step_of")
        except Exception as e:  # noqa: BLE001
            rep.note("A3", f"corrector_stratified_loader not importable from nnunetv2 "
                           f"({type(e).__name__}); step parsing not cross-checked")

    # seg_prev of B (D1 does not read it)
    sp = b_run.get("seg_prev_folder")
    if sp and sp != "None" and Path(sp).is_dir():
        n_prev = len(list(Path(sp).glob("*.b2nd")))
        rep.say(f"  B's seg_prev folder (not read by D1): {sp}  ({n_prev} files)")
        out["seg_prev_files"] = n_prev
    return out


# ── A4 ───────────────────────────────────────────────────────────────
def a4_start_weights(rep: Report, ref_ckpt: Path, adapted: Path, start_epoch_s: Optional[float],
                     load_ckpt: Callable) -> Dict:
    rep.head("A4  Starting weights")
    out: Dict = {"ref_ckpt": str(ref_ckpt), "adapted_ckpt": str(adapted)}
    rep.say(f"  Dataset835 checkpoint: {ref_ckpt}")
    if not ref_ckpt.is_file():
        rep.stop("A4", f"the Dataset835 checkpoint does not exist: {ref_ckpt}")
        return out
    out["ref_ckpt_mtime"] = ref_ckpt.stat().st_mtime
    out["ref_ckpt_sha256"] = ss.sha256_file(ref_ckpt)
    rep.say(f"      written {fmt_t(out['ref_ckpt_mtime'])}   sha256 {out['ref_ckpt_sha256'][:12]}..")
    if start_epoch_s is not None and out["ref_ckpt_mtime"] >= start_epoch_s:
        rep.stop("A4", "the Dataset835 checkpoint is NEWER than the start of B's training: it is "
                       "not the file B started from")
    report_json = adapted.parent / f"adapt_report_{ss.B_CONTROL}.json"
    if report_json.is_file():
        rep.say(f"      {report_json.name} (written {fmt_t(report_json.stat().st_mtime)}): "
                f"{json.dumps(ss.load_json(report_json))[:300]}")
    rep.say(f"  adapted checkpoint B started from: {adapted}")
    if not adapted.is_file():
        out["adapted_exists"] = False
        rep.note("A4", f"the adapted checkpoint is GONE ({adapted}). That B started from the "
                       f"Dataset835 weights cannot be shown tensor by tensor. Dates: Dataset835 "
                       f"checkpoint written {fmt_t(out['ref_ckpt_mtime'])}; B's training started "
                       f"{fmt_t(start_epoch_s)}.")
        return out
    out["adapted_exists"] = True
    out["adapted_mtime"] = adapted.stat().st_mtime
    rep.say(f"      written {fmt_t(out['adapted_mtime'])}")
    if start_epoch_s is not None and out["adapted_mtime"] > start_epoch_s:
        rep.note("A4", "the adapted checkpoint was written AFTER B's training started "
                       "(run_train.sh rewrites it at every call); its content is compared anyway")
    ref = load_ckpt(ref_ckpt)["network_weights"]
    ada = load_ckpt(adapted)["network_weights"]
    cmp_ = compare_start_weights(ref, ada)
    out.update({k: cmp_[k] for k in ("n_ref_tensors", "n_equal", "mask_init")})
    out["first_conv_keys"] = [f["key"] for f in cmp_["first_conv"]]
    rep.say(f"      {cmp_['n_equal']} of {cmp_['n_ref_tensors']} tensors identical; "
            f"{len(cmp_['first_conv'])} widened first-conv tensor(s) whose channel 0 is identical:")
    for f in cmp_["first_conv"]:
        rep.say(f"          {f['key']}  {f['ref_shape']} -> {f['adapted_shape']}  "
                f"mask channels all zero: {f['mask_all_zero']}")
    rep.say(f"      mask channels were initialised: {cmp_['mask_init']}")
    if cmp_["bad"]:
        rep.stop("A4", f"{len(cmp_['bad'])} tensor(s) of the adapted checkpoint do not match the "
                       f"Dataset835 checkpoint: " + "; ".join(cmp_["bad"][:5]))
    elif not cmp_["first_conv"]:
        rep.stop("A4", "no widened first conv found in the adapted checkpoint")
    else:
        rep.ok("every tensor equals the Dataset835 checkpoint; the first conv does in channel 0")
    seg = [k for k in ref if ".seg_layers." in k]
    rep.say(f"      {len(seg)} tensors have '.seg_layers.' in their key: -pretrained_weights did "
            f"not copy them for B and will not for D1 (fact b)")
    out["n_seg_layer_tensors"] = len(seg)
    return out


# ── A5 (listing) ─────────────────────────────────────────────────────
def a5_listing(rep: Report, b_test_dir: Path, b_pred_dir: Path, fold_dir: Path,
               end_epoch_s: Optional[float], paper_pairs: List[Dict]) -> Dict:
    rep.head("A5  B's stored test inputs and predictions; RUNBOOK Stage 7")
    out: Dict = {"b_test_input_dir": str(b_test_dir), "b_pred_dir": str(b_pred_dir)}
    images, prevseg = b_test_dir / "imagesTs", b_test_dir / "prevsegTs"
    map_p = b_test_dir / "test_cases_map.json"
    out.update({"images_ts": str(images), "prevseg_ts": str(prevseg), "map": str(map_p)})
    rep.say(f"  test inputs: {b_test_dir}")
    rep.say(f"  predictions: {b_pred_dir}")
    if not map_p.is_file():
        rep.stop("A5", f"B's test_cases_map.json missing: {map_p}")
    else:
        out["map_sha256"] = ss.sha256_file(map_p)
    args_p = b_pred_dir / "predict_from_raw_data_args.json"
    if args_p.is_file():
        a = ss.load_json(args_p)
        src = a.get("list_of_lists_or_source_folder")
        prv = a.get("folder_with_segs_from_prev_stage")
        rep.say(f"  predict_from_raw_data_args.json (no checkpoint name in it): "
                f"input={src!r} prev_stage={prv!r} overwrite={a.get('overwrite')!r}")
        out["predict_args"] = {k: a.get(k) for k in (
            "list_of_lists_or_source_folder", "folder_with_segs_from_prev_stage", "overwrite",
            "num_parts", "part_id")}
        if isinstance(src, str) and Path(src).resolve() != images.resolve():
            rep.stop("A5", f"B's predictions were made from {src}, not from {images}")
        if isinstance(prv, str) and Path(prv).resolve() != prevseg.resolve():
            rep.stop("A5", f"B's predictions used prev-stage masks from {prv}, not {prevseg}")
    else:
        rep.note("A5", f"{args_p} not found")

    problems = {"no_pred": [], "no_image": [], "no_prevseg": [], "image_newer": [],
                "prevseg_newer": [], "pred_before_end": []}
    t_pred: List[float] = []
    for e in paper_pairs:
        cid = e.get("case_id")
        if not cid:
            continue
        pred = b_pred_dir / f"{cid}.nii.gz"
        img = images / f"{cid}_0000.nii.gz"
        prv = prevseg / f"{cid}.nii.gz"
        if not pred.is_file():
            problems["no_pred"].append(cid)
            continue
        tp = pred.stat().st_mtime
        t_pred.append(tp)
        if end_epoch_s is not None and tp < end_epoch_s:
            problems["pred_before_end"].append(cid)
        if not img.is_file():
            problems["no_image"].append(cid)
        elif img.stat().st_mtime > tp:
            problems["image_newer"].append(cid)
        if not prv.is_file():
            problems["no_prevseg"].append(cid)
        elif prv.stat().st_mtime > tp:
            problems["prevseg_newer"].append(cid)
    out["n_pairs_checked"] = len([e for e in paper_pairs if e.get("case_id")])
    if t_pred:
        out["pred_mtime_min"], out["pred_mtime_max"] = min(t_pred), max(t_pred)
        rep.say(f"  {len(t_pred)} stored predictions of the paper's pairs, written "
                f"{fmt_t(min(t_pred))[:23]} .. {fmt_t(max(t_pred))[:23]}")
    texts = {
        "no_pred": "stored prediction missing",
        "no_image": "stored imagesTs file missing (D1 predicts from it)",
        "no_prevseg": "stored prevsegTs file missing",
        "image_newer": "imagesTs file is NEWER than B's prediction of it: not the input B predicted from",
        "prevseg_newer": "prevsegTs file is NEWER than B's prediction made with it",
        "pred_before_end": "prediction is OLDER than the end of B's training: not made by the finished run",
    }
    for k, cids in problems.items():
        if cids:
            rep.stop("A5", f"{len(cids)} pair(s): {texts[k]}, e.g. {cids[:3]}")
    if t_pred and not any(problems.values()):
        rep.ok("every pair has its stored input, prior mask and prediction; no input is newer "
               "than its prediction; all predictions were written after B's training ended")

    # RUNBOOK Stage 7 (select_checkpoint.py): was a checkpoint chosen with the test inputs?
    pred_root = ss.NNUNET_C / "predictions"
    out["stage7"] = stage7_listing(rep, pred_root, fold_dir, images)
    if not out["stage7"]:
        rep.ok("no Stage-7 selection artefact: no sign that a checkpoint was chosen with the test inputs")
    else:
        rep.note("A5", "Stage-7 selection artefacts exist (listed above). No checkpoint is selected "
                       "with the test inputs: every stage-2 prediction uses checkpoint_best.pth of the "
                       "finished training.")
    return out


def stage7_listing(rep: Report, pred_root: Path, b_fold_dir: Path, b_images_ts: Path) -> List[Dict]:
    """What exists of RUNBOOK Stage 7: `_select_*` folders and `select*.csv` files
    under nnunet-c/predictions, and whether they concern B's fold folder."""
    import csv as _csv
    import re as _re
    if not pred_root.is_dir():
        rep.say(f"  RUNBOOK Stage 7 artefacts: {pred_root} does not exist")
        return []
    sel_dirs = sorted(p for p in pred_root.glob("_select_*") if p.is_dir())
    sel_csvs = sorted(set(pred_root.glob("select*.csv")) |
                      {c for d in sel_dirs for c in d.glob("select*.csv")})
    rep.say(f"  RUNBOOK Stage 7 artefacts under {pred_root}: "
            f"{len(sel_dirs)} _select_* folder(s), {len(sel_csvs)} select*.csv")
    b_fold = str(b_fold_dir.resolve())
    b_img = str(b_images_ts.resolve())
    listing: List[Dict] = []
    for c in sel_csvs:
        with open(c, newline="") as f:
            rows = list(_csv.DictReader(f))
        in_b = [r for r in rows if str(Path(r.get("path", "")).resolve().parent) == b_fold]
        best_b = [Path(r["path"]).name for r in in_b if str(r.get("is_best", "")).strip() == "1"]
        rep.say(f"      {c.relative_to(pred_root)}: {len(rows)} checkpoint(s) scored, {len(in_b)} of them "
                f"from B's fold folder; marked best among those: {best_b}")
        listing.append({"kind": "csv", "path": str(c), "mtime": c.stat().st_mtime,
                        "scored": [Path(r.get("path", r.get("checkpoint", ""))).name for r in rows],
                        "from_b_fold": [Path(r["path"]).name for r in in_b], "best_in_b_fold": best_b})
    for d in sel_dirs:
        name_says_b = bool(_re.match(rf"_select_{ss.B_CONTROL}($|[^A-Za-z0-9])", d.name))
        sources = set()
        for a in list(d.glob("*/predict_from_raw_data_args.json"))[:50]:
            try:
                src = ss.load_json(a).get("list_of_lists_or_source_folder")
                if isinstance(src, str):
                    sources.add(str(Path(src).resolve()))
            except Exception:  # noqa: BLE001
                pass
        uses_b = b_img in sources
        has_summary = any(str(Path(e["path"]).parent) == str(d) for e in listing if e["kind"] == "csv")
        rep.say(f"      folder {d.name}  (written {fmt_t(d.stat().st_mtime)[:23]}): "
                f"name says B: {name_says_b}; predicted from B's imagesTs: {uses_b}; "
                f"summary CSV inside: {has_summary}")
        listing.append({"kind": "dir", "path": str(d), "mtime": d.stat().st_mtime,
                        "name_says_b": name_says_b, "uses_b_inputs": uses_b,
                        "has_summary": has_summary, "sources": sorted(sources)})
    return listing


# ── A6 ───────────────────────────────────────────────────────────────
def a6_paper(rep: Report, mask_index: Path, metrics_csv: Path, b_test_dir: Path, b_pred_dir: Path,
             expect: Dict, recompute: Optional[Callable]) -> Dict:
    rep.head("A6  The paper's table")
    import pandas as pd
    out: Dict = {"mask_index": str(mask_index), "metrics_csv": str(metrics_csv)}
    for p in (mask_index, metrics_csv):
        if not p.is_file():
            rep.stop("A6", f"not found: {p}  (pass --mask-index / --metrics-csv if it lives elsewhere)")
    if not (mask_index.is_file() and metrics_csv.is_file()):
        return out
    out["mask_index_sha256"] = ss.sha256_file(mask_index)
    out["metrics_csv_sha256"] = ss.sha256_file(metrics_csv)
    out["mask_index_mtime"] = mask_index.stat().st_mtime
    out["metrics_csv_mtime"] = metrics_csv.stat().st_mtime
    rep.say(f"  mask_index.json : {mask_index}  (written {fmt_t(out['mask_index_mtime'])[:23]}, "
            f"sha256 {out['mask_index_sha256'][:12]}..)")
    rep.say(f"  metrics_long.csv: {metrics_csv}  (written {fmt_t(out['metrics_csv_mtime'])[:23]}, "
            f"sha256 {out['metrics_csv_sha256'][:12]}..)")
    index = ss.load_json(mask_index)
    df = pd.read_csv(metrics_csv)
    csv_pairs = {arm: {(str(c), int(s)) for c, s in zip(g["case"], g["step"])}
                 for arm, g in df.groupby("arm")}
    rep.say("  arms in metrics_long.csv: " + ", ".join(
        f"{a} ({len(p)} pairs)" for a, p in sorted(csv_pairs.items())))
    map_p = b_test_dir / "test_cases_map.json"
    b_map = ss.load_json(map_p)["cases"] if map_p.is_file() else {}
    chk = paper_checks(index, csv_pairs, b_map, b_pred_dir, expect["pairs"], expect["cases"])
    out.update({k: chk[k] for k in ("pairs", "n_pairs", "n_cases", "n_pairs_above_endpoint")})
    rep.say(f"  arm '{CASCADE_ARM}': {chk['n_pairs']} (case, step) pairs from {chk['n_cases']} cases; "
            f"{chk['n_pairs_above_endpoint']} pairs with slice spacing above {ENDPOINT_MM:g} mm")
    per_step: Dict[int, int] = {}
    for e in chk["pairs"]:
        per_step[e["step"]] = per_step.get(e["step"], 0) + 1
    rep.say("      pairs per step: " + ", ".join(f"step {s}: {n}" for s, n in sorted(per_step.items())))
    for p in chk["problems"]:
        rep.stop("A6", p)
    if not chk["problems"]:
        rep.ok("every pair points at B's stored fold predictions, is in B's test_cases_map.json, "
               "has a slice spacing, and each case has one manual label file")

    three = pick_three(chk["entries"])
    if recompute is None:
        rep.note("A6", "recomputation of three pairs skipped")
    elif three:
        rep.say("  recomputing three pairs with simulation/evaluation/build_metrics.py:")
        for e in three:
            rep.say(f"      {e['case']} step {e['step']}")
        try:
            re_df = recompute(three)
            diffs = compare_metric_rows(re_df, df, None)
            out["recomputed_pairs"] = [[e["case"], int(e["step"])] for e in three]
            out["recomputed_rows"] = int(len(re_df))
            if diffs:
                rep.stop("A6", f"{len(diffs)} recomputed value(s) differ from metrics_long.csv, e.g. "
                               + "; ".join(diffs[:4]))
            else:
                rep.ok(f"{len(re_df)} recomputed rows equal the rows in metrics_long.csv")
        except Exception as e:  # noqa: BLE001
            rep.stop("A6", f"recomputation failed: {type(e).__name__}: {e}")
    return out


def recompute_with_build_metrics(entries: List[Dict]):
    """Run simulation/evaluation/build_metrics.py's own run() on a 3-entry index in
    a fresh temporary folder (nothing of the paper is written)."""
    import pandas as pd
    bm = ss.import_evaluation("build_metrics")
    with tempfile.TemporaryDirectory(prefix="d1_a6_") as d:
        idx, csv = Path(d) / "index3.json", Path(d) / "metrics3.csv"
        fixed = []
        for e in entries:
            e = dict(e)
            for k in ("pred_path", "gt_path"):
                if not Path(e[k]).is_absolute():
                    e[k] = str(ss.REPO_ROOT / e[k])
            fixed.append(e)
        idx.write_text(json.dumps(fixed))
        ns = bm.build_parser().parse_args(["--mask-index", str(idx), "--out-csv", str(csv)])
        if bm.run(ns) != 0:
            raise RuntimeError("build_metrics.run returned non-zero")
        return pd.read_csv(csv)


# ── A7 ───────────────────────────────────────────────────────────────
def a7_resampling(rep: Report, ref_ckpt: Path, pp_dir: Path, configuration: str) -> Dict:
    rep.head("A7  How the degraded CT reaches plan spacing (for reading, no action)")
    out: Dict = {}
    keys = ("spacing", "resampling_fn_data", "resampling_fn_data_kwargs",
            "resampling_fn_seg", "resampling_fn_seg_kwargs")
    plans = [("baseline arm: plans.json of the Dataset835 model it predicts with",
              ref_ckpt.parent.parent / "plans.json"),
             (f"stage 2: {ss.B_PLAN_NAME}.json", pp_dir / f"{ss.B_PLAN_NAME}.json")]
    for label, p in plans:
        rep.say(f"  {label}\n      {p}")
        if not p.is_file():
            rep.note("A7", f"{p} not found")
            continue
        c = ss.load_json(p).get("configurations", {}).get(configuration, {})
        out[label.split(":")[0]] = {k: c.get(k) for k in keys}
        for k in keys:
            rep.say(f"      {k:28s} {c.get(k)!r}")
    try:
        from nnunetv2.configuration import ANISO_THRESHOLD
        out["ANISO_THRESHOLD"] = ANISO_THRESHOLD
    except Exception:  # noqa: BLE001
        ANISO_THRESHOLD = "?"
    rep.say(f"""
  Baseline arm: the degraded CT (thick slices) is resampled to plan spacing INSIDE
  nnU-Net by resampling_fn_data. With nnunetv2's default (resample_data_or_seg_to_shape,
  force_separate_z None) the slice axis is resampled separately with order_z (0 =
  nearest) once max(spacing)/min(spacing) exceeds ANISO_THRESHOLD = {ANISO_THRESHOLD}; in-plane
  uses 'order'.
  Stage 2 (B and D1): the degraded CT is brought to an isotropic grid at plan
  spacing BEFORE nnU-Net, by build_corrector_testset.py / build_corrector_dataset.py
  through lib/resample.py with order 3 in all axes; nnU-Net's own resampling is then
  (nearly) the identity. D1 predicts from B's stored imagesTs files, so it shares
  this with B and differs from the baseline arm in it.""")
    return out


# ── main ─────────────────────────────────────────────────────────────
REPORT_ONLY_TAGS = ("A5",)        # B's old test predictions: predicted again, so report only
COMPARISON_TAGS = ("A6",)         # the paper's table: needed by comparisons, not by training


def split_gates(stops: Sequence[str]) -> Dict:
    """The STOP lines by what they gate. Everything that is not A5 or A6 (facts,
    A1 to A4) is the training gate."""
    tag = lambda s: s.split(":", 1)[0]                                   # noqa: E731
    out = {"training": [s for s in stops if tag(s) not in REPORT_ONLY_TAGS + COMPARISON_TAGS],
           "comparison": [s for s in stops if tag(s) in COMPARISON_TAGS],
           "report_only": [s for s in stops if tag(s) in REPORT_ONLY_TAGS]}
    out["training_status"] = "STOP" if out["training"] else "PASS"
    out["comparison_status"] = "STOP" if out["comparison"] else "PASS"
    return out


REINSTALL_STATEMENT = (
    "The byte-identical check of A2 shows only that the installed copies equal the repository "
    "NOW. It does not show that they are the copies B and C ran with in July 2026: those were "
    "lost when nnunetv2 was installed again. Whether this environment reproduces what the July "
    "training exported is checked by the environment check (B0, check_env_reproduces.py).")
REINSTALL_REASON = (
    "The nnunetv2 package folder of the environment was installed again after the trainings of "
    "B and C ended (on masi-55: dated 2026-09-28 14:48; B ended 2026-07-17 11:05, C 2026-07-17 "
    "22:01), and the four runtime modules were no longer in it (inventory of 2026-12-18: A2, "
    "four times 'not installed').")


def module_reinstall_record(rep: Report, modules: Dict) -> Dict:
    """Decision 3 of the regeneration task: the reinstall of the four runtime
    modules, its date and its reason, written into inventory.json."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from lib import stage2_regen as rg
    rep.head("A2 (addendum)  the runtime modules were installed again")
    events = []
    for f in sorted(rg.STAGING.glob("module_install*.json")) if rg.STAGING.is_dir() else []:
        try:
            events.append(dict(ss.load_json(f), record=str(f)))
        except Exception as e:  # noqa: BLE001
            rep.note("A2", f"cannot read {f}: {e}")
    mt = [m.get("installed_mtime") for m in modules.get("modules", []) if m.get("installed_mtime")]
    out = {"statement": REINSTALL_STATEMENT, "reason": REINSTALL_REASON, "install_records": events,
           "installed_mtime_min": min(mt) if mt else None, "installed_mtime_max": max(mt) if mt else None,
           "nnunetv2_dir_mtime": modules.get("nnunetv2_dir_mtime")}
    for e in events:
        rep.say(f"  install record {e.get('record')}: {e.get('date')} on {e.get('host')}, "
                f"installed {e.get('installed')}")
    if mt:
        rep.say(f"  installed copies of the runtime modules are dated {fmt_t(min(mt))[:23]} .. {fmt_t(max(mt))[:23]}")
    if not events:
        rep.say("  no install record (module_install*.json): the date above is the files' own")
    rep.note("A2", REINSTALL_STATEMENT)
    rep.say(f"  reason: {REINSTALL_REASON}")
    return out


def torch_loader(path: Path):
    import torch
    return torch.load(str(path), map_location="cpu", weights_only=False)


def run(args) -> int:
    out_path = Path(args.out)
    ss.refuse_overwrite(out_path)
    rep = Report()
    env = ss.corrector_env(ss.B_CONTROL, args.config)
    ss.need_env("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results")
    fold = int(args.fold)
    cfg = env["CONFIGURATION"]
    expect = {"samples": args.expect_samples,
              "steps": sorted(int(s) for s in args.expect_steps.split(",") if s.strip()),
              "train": args.expect_train, "val": args.expect_val,
              "pairs": args.expect_pairs, "cases": args.expect_cases}

    rep.head("Single-stage control (D1): inventory of control B")
    rep.say(f"  host {platform.node()}   {fmt_t(time.time())}")
    rep.say(f"  checkout {ss.REPO_ROOT}   HEAD {ss.git_head()}   "
            f"branch {git('rev-parse', '--abbrev-ref', 'HEAD').strip()}")
    for k in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        rep.say(f"  {k} = {os.environ[k]}")
    rep.say("  identities (scripts/corrector_env.py --control B): "
            f"Dataset{int(env['CTRL_DATASET_ID']):03d}_{env['CTRL_DATASET_NAME']}  {cfg}  "
            f"trainer {env['CORRECTOR_TRAINER']}  plan {ss.B_PLAN_NAME}  fold {fold}")
    rep.say(f"  expectations of the task text: {expect}")

    model_dir = ss.b_model_dir(env)
    fold_dir = model_dir / f"fold_{fold}"
    pp_dir = ss.preprocessed_dataset_dir(env)
    b_test_dir = ss.b_test_input_dir(env)
    b_pred_dir = ss.b_prediction_dir(env, fold)
    mask_index, metrics_csv = Path(args.mask_index), Path(args.metrics_csv)

    plan_p, dj_p = pp_dir / f"{ss.B_PLAN_NAME}.json", pp_dir / "dataset.json"
    dataset_json = ss.load_json(dj_p) if dj_p.is_file() else {}
    plan = ss.load_json(plan_p) if plan_p.is_file() else {}
    facts = probe_facts(rep, env, plan, dataset_json) if plan and dataset_json else {}
    if not (plan and dataset_json):
        rep.stop("facts", f"{plan_p} or {dj_p} missing: facts not probed")
    n_fg = len([v for k, v in dataset_json.get("labels", {}).items() if v != 0]) or 4

    b_run = a1_b_run(rep, fold_dir, model_dir, fold, torch_loader,
                     env.get("CORRECTOR_EPOCHS"), env.get("CORRECTOR_LR"), n_foreground=n_fg)
    paper_mtime = metrics_csv.stat().st_mtime if metrics_csv.is_file() else None
    modules = a2_modules(rep, b_run.get("start_epoch_s"), paper_mtime,
                         plan.get("configurations", {}).get(cfg))
    data = a3_data(rep, pp_dir, model_dir, cfg, fold, b_run, expect)
    adapted = Path(args.adapted) if args.adapted else (
        ss.NNUNET_C / "staging" / "_finetune"
        / f"ckpt_{env['REF_DATASET_ID']}_to{env['N_CHANNELS']}ch_{ss.B_CONTROL}.pth")
    weights = a4_start_weights(rep, Path(env["REF_CKPT"]), adapted,
                               b_run.get("start_epoch_s"), torch_loader)
    paper = a6_paper(rep, mask_index, metrics_csv, b_test_dir, b_pred_dir, expect,
                     None if args.skip_recompute else recompute_with_build_metrics)
    tests = a5_listing(rep, b_test_dir, b_pred_dir, fold_dir, b_run.get("end_epoch_s"),
                       paper.get("pairs", []))
    resampling = a7_resampling(rep, Path(env["REF_CKPT"]), pp_dir, cfg)
    if args.skip_recompute:
        rep.stop("A6", "--skip-recompute was given: the paper's rows were not reproduced")

    reinstall = module_reinstall_record(rep, modules)
    gates = split_gates(rep.stops)
    status, cmp_status = gates["training_status"], gates["comparison_status"]
    rep.head(f"INVENTORY: training gate {status}; comparison gate {cmp_status}")
    for s in gates["training"]:
        rep.say(f"  STOP (training gate)    {s}")
    for s in gates["comparison"]:
        rep.say(f"  STOP (comparison gate)  {s}")
    for s in gates["report_only"]:
        rep.say(f"  REPORT ONLY             {s}")
    for n in rep.notes:
        rep.say(f"  NOTE  {n}")
    rep.say("  Training gate: facts and A1 to A4 (with the environment check and the smoke test, "
            "which are separate steps).")
    rep.say("  Comparison gate: A6, and the new predictions of B (checked by the steps that compare).")
    rep.say("  A5 describes B's OLD test predictions; they are predicted again, so it gates nothing.")
    # the files this inventory looked at; the launchers refuse to run when one of
    # them is no longer the same file (lib/single_stage.py check_pins)
    pins: List[Dict] = []

    def pin(what: str, path, sha: Optional[str] = None) -> None:
        p = Path(path)
        if p.is_file():
            pins.append({"what": what, "path": str(p), "sha256": sha or ss.sha256_file(p)})

    pin("plan", plan_p, data.get("plan_sha256"))
    pin("dataset_json", dj_p, data.get("dataset_json_sha256"))
    pin("splits", pp_dir / "splits_final.json", data.get("splits_sha256"))
    pin("ref_ckpt", env["REF_CKPT"], weights.get("ref_ckpt_sha256"))
    for m in modules.get("modules", []):
        pin("module", m["installed_path"], m.get("installed_sha256"))
    for r in modules.get("resampling", []):
        pin("resampling", r["file"], r["sha256"])
    pin("paper_mask_index", mask_index, paper.get("mask_index_sha256"))
    pin("paper_metrics_csv", metrics_csv, paper.get("metrics_csv_sha256"))
    pin("b_test_map", b_test_dir / "test_cases_map.json", tests.get("map_sha256"))

    inv = {
        "status": status, "stop_reasons": gates["training"],
        "comparison_status": cmp_status, "comparison_stop_reasons": gates["comparison"],
        "report_only": gates["report_only"], "module_reinstall": reinstall,
        "notes": rep.notes, "pins": pins,
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "created_epoch_s": time.time(),
        "host": platform.node(), "git_head": ss.git_head(),
        "identity": {k: env.get(k) for k in (
            "CONTROL", "CTRL_DATASET_ID", "CTRL_DATASET_NAME", "N_CHANNELS", "CONFIGURATION",
            "CORRECTOR_TRAINER", "CORRECTOR_EPOCHS", "CORRECTOR_LR", "REF_DATASET_ID",
            "REF_DATASET_NAME", "REF_PLAN", "REF_FOLD", "REF_CKPT")},
        "b_plan_name": ss.B_PLAN_NAME, "expect": expect, "facts": facts,
        "b_run": b_run, "modules": modules, "data": data, "start_weights": weights,
        "test_inputs": tests, "paper": paper, "resampling": resampling,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x") as f:
        json.dump(inv, f, indent=2, default=str)
    rep.say(f"\n  wrote {out_path}")
    return 0 if status == "PASS" else 2      # the training gate; the comparison gate is in the record


# ── self-test (no torch, no nnunetv2, no GPU box) ────────────────────
def _selftest() -> int:
    g = split_gates(["A2: x", "A5: old predictions", "A6: table", "fact d: y"])
    assert g["training"] == ["A2: x", "fact d: y"] and g["comparison"] == ["A6: table"]
    assert g["report_only"] == ["A5: old predictions"]
    assert g["training_status"] == "STOP" and g["comparison_status"] == "STOP"
    g = split_gates(["A5: old predictions"])
    assert g["training_status"] == "PASS" and g["comparison_status"] == "PASS" and g["report_only"]
    print("  ok    gates: facts and A1 to A4 gate training, A6 gates comparisons, A5 is report only")
    import pickle
    import numpy as np
    import pandas as pd

    # 1. snapshot arithmetic of fact (d)
    snaps = expected_snapshots(300, 50)
    assert snaps == {100: 50, 150: 100, 200: 150, 250: 200, 300: 250}, snaps
    assert 50 not in snaps and 350 not in snaps
    assert expected_snapshots(100, 50) == {100: 50}
    assert expected_snapshots(60, 50) == {}
    print(f"  ok    fact (d): 300 epochs, every 50 -> label: epoch stored {snaps}")

    # 2. a synthetic B fold folder, read by a1_b_run with a pickle loader
    def fake_log(num_epochs: int) -> str:
        lines = ["2026-07-16 12:25:31.100000: This split has 160 training and 40 validation cases. "]
        ema = None
        for e in range(num_epochs):
            d = [round(0.5 + 0.4 * (1 - 0.97 ** e) + 0.002 * ((e * 7) % 5), 4)] * 4
            m = sum(d) / 4
            new = m if ema is None else 0.9 * ema + 0.1 * m
            lines += [f"2026-07-16 12:30:{e % 60:02d}.000001: ",
                      f"2026-07-16 12:30:{e % 60:02d}.000002: Epoch {e} ",
                      f"2026-07-16 12:30:{e % 60:02d}.000003: Current learning rate: 0.01 ",
                      f"2026-07-16 12:31:{e % 60:02d}.000004: train_loss -0.5 ",
                      f"2026-07-16 12:31:{e % 60:02d}.000005: val_loss -0.4 ",
                      "2026-07-16 12:31:%02d.000006: Pseudo dice [%s] " % (
                          e % 60, ", ".join(f"np.float32({v})" for v in d)),
                      f"2026-07-16 12:31:{e % 60:02d}.000007: Epoch time: 271.3 s "]
            if ema is None or new > ema_best:
                ema_best = new
                lines.append(f"2026-07-16 12:31:{e % 60:02d}.000008: Yayy! New best EMA pseudo Dice: "
                             f"{round(new, 4)} ")
            ema = new
        lines.append("2026-07-17 11:05:02.000000: Training done. ")
        return "\n".join(lines) + "\n"

    with tempfile.TemporaryDirectory() as d:
        model = Path(d) / "nnUNetTrainer_OrbitalCascade__nnUNetPlansFinetune__3d_fullres"
        fold_dir = model / "fold_0"
        (fold_dir / "validation").mkdir(parents=True)
        (fold_dir / "validation" / "summary.json").write_text("{}")
        (model / "plans.json").write_text("{}")
        (model / "dataset.json").write_text("{}")
        (fold_dir / "training_log_2026_7_16_12_25_30.txt").write_text(fake_log(300))
        dbg = {"num_epochs": "300", "initial_lr": "0.01", "batch_size": "4",
               "oversample_foreground_percent": "0.75", "STRATA": "(3, 6, 9)",
               "_stratified": "True", "_prior_aug": "True", "_jitter_max": "(4, 2, 2)",
               "_drop_all": "0.1", "_drop_each": "0.25", "num_input_channels": "5",
               "is_cascaded": "True", "save_every": "50", "fold": "0",
               "configuration_name": "3d_fullres",
               "folder_with_segs_from_previous_stage": "/res/x__cnisp_prior/predicted_next_stage/3d_fullres",
               "dataloader_train.generator":
                   "<nnunetv2.training.nnUNetTrainer.corrector_stratified_loader."
                   "StepStratifiednnUNetDataLoader object at 0x7f00>",
               "network": "PlainConvUNet",
               "hostname": "masi-55", "torch_version": "2.6.0"}
        (fold_dir / "debug.json").write_text(json.dumps(dbg))
        rng = np.random.default_rng(0)
        w_final = {"encoder.stages.0.0.convs.0.conv.weight": rng.normal(size=(4, 5, 3, 3, 3)),
                   "decoder.seg_layers.0.weight": rng.normal(size=(5, 4, 1, 1, 1))}

        def save(name, epoch, weights):
            with open(fold_dir / name, "wb") as f:
                pickle.dump({"current_epoch": epoch, "_best_ema": 0.9, "network_weights": weights,
                             "trainer_name": "nnUNetTrainer_OrbitalCascade",
                             "init_args": {"fold": 0, "configuration": "3d_fullres"}}, f)

        save("checkpoint_final.pth", 300, w_final)
        save("checkpoint_best.pth", 300, w_final)
        for label, stored in snaps.items():
            save(f"checkpoint_epoch_{label:04d}.pth", stored,
                 {k: v + label for k, v in w_final.items()})

        def loader(p):
            return pickle.load(open(p, "rb"))

        rep = Report(quiet=True)
        b = a1_b_run(rep, fold_dir, model, 0, loader, "300", "0.01")
        assert not rep.stops, rep.stops
        assert b["num_epochs"] == 300 and b["strata"] == [3, 6, 9] and b["stratified"] is True
        assert b["split"] == [160, 40] and b["last_epoch_logged"] == 299
        assert b["best_equals_final"] is True
        assert b["snapshots_found"] == {str(k): v for k, v in snaps.items()}
        assert b["ema"]["best_ema_epoch"] is not None
        assert b["torch_compile"] is False and b["network_class"] == "PlainConvUNet"
        print("  ok    A1 reads a synthetic finished run: PASS, best == final, snapshots as fact (d)")

        # torch.compile on, seen in the log or in debug.json -> STOP
        log_p = fold_dir / "training_log_2026_7_16_12_25_30.txt"
        log_p.write_text("2026-07-16 12:25:30.900000: Using torch.compile... \n" + fake_log(300))
        rep = Report(quiet=True)
        assert a1_b_run(rep, fold_dir, model, 0, loader, "300", "0.01")["torch_compile"] is True
        assert sum("torch.compile ON" in s for s in rep.stops) == 1, rep.stops
        log_p.write_text(fake_log(300))
        (fold_dir / "debug.json").write_text(json.dumps({**dbg, "network": "OptimizedModule"}))
        rep = Report(quiet=True)
        assert a1_b_run(rep, fold_dir, model, 0, loader, "300", "0.01")["torch_compile"] is True
        assert sum("torch.compile ON" in s for s in rep.stops) == 1, rep.stops
        (fold_dir / "debug.json").write_text(json.dumps(dbg))
        rep = Report(quiet=True)
        assert a1_b_run(rep, fold_dir, model, 0, loader, "300", "0.01")["torch_compile"] is False
        assert not rep.stops, rep.stops
        print("  ok    A1: torch.compile off is read from B's log and debug.json; "
              "the log line or a compiled network class is a STOP")

        # a snapshot whose stored epoch equals its label breaks fact (d) -> STOP
        save("checkpoint_epoch_0300.pth", 300, w_final)
        rep = Report(quiet=True)
        a1_b_run(rep, fold_dir, model, 0, loader, "300", "0.01")
        assert any(s.startswith("fact d") for s in rep.stops), rep.stops
        print("  ok    A1 stops when a snapshot stores the epoch of its label (fact d would not hold)")
        save("checkpoint_epoch_0300.pth", 250, w_final)

        # an unfinished log -> STOP; a yaml that differs -> NOTE only
        (fold_dir / "training_log_2026_7_16_12_25_30.txt").write_text(
            fake_log(120).replace("2026-07-17 11:05:02.000000: Training done. \n", ""))
        rep = Report(quiet=True)
        a1_b_run(rep, fold_dir, model, 0, loader, "200", "0.005")
        assert any("finished training" in s for s in rep.stops), rep.stops
        assert sum("B's record wins" in n for n in rep.notes) == 2, rep.notes
        print("  ok    A1 stops on an unfinished log; corrector.yaml differing from debug.json is a note")

    # 3. sample counts
    tr = [ss.case_id(f"s{i:02d}", st) for i in range(40) for st in (3, 6, 9)] + \
         [ss.case_id(f"s{i:02d}", 3) for i in range(40, 80)]
    va = [ss.case_id(f"s{i:02d}", 6) for i in range(40, 80)]
    st = sample_statistics(tr, va)
    assert st["n_samples"] == 200 and (st["n_train"], st["n_val"]) == (160, 40)
    assert st["steps"] == [3, 6, 9] and st["n_source_scans"] == 80
    assert st["n_source_scans_both_sides"] == 40
    assert st["train_per_step"] == {"3": 80, "6": 40, "9": 40} and st["val_per_step"] == {"6": 40}
    assert ss.parse_case_id("corr_atlas_ab_c_step12") == ("atlas_ab_c", 12)
    print(f"  ok    sample counts: {st['n_samples']} samples, steps {st['steps']}, "
          f"{st['n_source_scans']} source scans, {st['n_source_scans_both_sides']} on both sides")

    # 4. starting weights
    ref = {"enc.stages.0.conv.weight": rng.normal(size=(8, 1, 3, 3, 3)),
           "enc.stages.1.conv.weight": rng.normal(size=(16, 8, 3, 3, 3)),
           "dec.seg_layers.0.weight": rng.normal(size=(5, 8, 1, 1, 1))}
    ada = {k: v.copy() for k, v in ref.items()}
    wide = np.zeros((8, 5, 3, 3, 3))
    wide[:, 0:1] = ref["enc.stages.0.conv.weight"]
    ada["enc.stages.0.conv.weight"] = wide
    c = compare_start_weights(ref, ada)
    assert not c["bad"] and c["n_equal"] == 2 and c["mask_init"] == "zero", c
    ada2 = dict(ada)
    w2 = wide.copy()
    w2[:, 1:] = rng.normal(scale=0.01, size=(8, 4, 3, 3, 3))
    ada2["enc.stages.0.conv.weight"] = w2
    assert compare_start_weights(ref, ada2)["mask_init"].startswith("non-zero")
    ada3 = dict(ada)
    w3 = wide.copy()
    w3[0, 0, 0, 0, 0] += 1.0
    ada3["enc.stages.0.conv.weight"] = w3
    assert compare_start_weights(ref, ada3)["bad"]
    ada4 = dict(ada)
    ada4["enc.stages.1.conv.weight"] = ada["enc.stages.1.conv.weight"] + 1e-6
    assert compare_start_weights(ref, ada4)["bad"]
    print("  ok    starting weights: zero-initialised mask channels recognised; a changed channel 0 "
          "or any other changed tensor is caught")

    # 5. the paper's table
    b_dir = Path("/x/nnunet-c/predictions/PHOTON_CT_CORR_B_stacked/fold_0")
    cases = [f"atlas_{i:03d}" for i in range(25)]
    index, b_map, rows = [], {}, []
    for i, cse in enumerate(cases):
        steps = (2, 3, 5, 7, 9) if i < 15 else (3, 6, 9, 12)
        for stp in steps:
            cid = ss.case_id(cse, stp)
            eff = 0.6 * stp + 0.001 * i
            gt = f"/gt/{cse}.nii.gz"
            b_map[cid] = {"source_id": cse, "step": stp, "gt_label_path": gt,
                          "pred_file": f"{cid}.nii.gz"}
            for arm, pdir in (("nnUNet", "/nn"), (CASCADE_ARM, str(b_dir))):
                index.append({"case": cse, "arm": arm, "step": stp, "mode": "thick", "eff_res": eff,
                              "pred_path": f"{pdir}/{cid}.nii.gz", "gt_path": gt})
                rows.append({"case": cse, "arm": arm, "step": stp})
    df = pd.DataFrame(rows)
    csv_pairs = {arm: {(str(c), int(s)) for c, s in zip(g["case"], g["step"])}
                 for arm, g in df.groupby("arm")}
    chk = paper_checks(index, csv_pairs, b_map, b_dir, 115, 25)
    assert not chk["problems"], chk["problems"]
    assert chk["n_pairs"] == 115 and chk["n_cases"] == 25
    print(f"  ok    paper table: {chk['n_pairs']} pairs / {chk['n_cases']} cases accepted; "
          f"{chk['n_pairs_above_endpoint']} above {ENDPOINT_MM:g} mm")
    assert paper_checks(index, csv_pairs, b_map, b_dir, 112, 25)["problems"]
    moved = [dict(e, pred_path=e["pred_path"].replace("fold_0", "fold_1"))
             if e["arm"] == CASCADE_ARM else e for e in index]
    assert any("do not point" in p for p in paper_checks(moved, csv_pairs, b_map, b_dir, 115, 25)["problems"])
    no_eff = [dict(e, eff_res=None) if (e["arm"] == CASCADE_ARM and e["step"] == 9) else e for e in index]
    assert any("without eff_res" in p for p in paper_checks(no_eff, csv_pairs, b_map, b_dir, 115, 25)["problems"])
    thin = [dict(e, eff_res=1.0) if (e["arm"] == CASCADE_ARM and e["case"] == "atlas_000") else e
            for e in index]
    assert any("no pair with slice spacing above" in p
               for p in paper_checks(thin, csv_pairs, b_map, b_dir, 115, 25)["problems"])
    shared = [dict(e, gt_path="/gt/atlas_000.nii.gz") if e["case"] == "atlas_001" else e for e in index]
    assert any("share one manual label" in p or "differs between" in p
               for p in paper_checks(shared, csv_pairs, b_map, b_dir, 115, 25)["problems"])
    print("  ok    paper table: wrong count, foreign prediction folder, missing slice spacing, a case "
          "without a pair above 3 mm and a shared label file are each a STOP")

    # 6. recomputed rows vs the paper's rows
    paper = pd.DataFrame([{"case": "a", "arm": CASCADE_ARM, "step": 3, "mode": "thick", "eff_res": 1.8,
                           "structure": s, "dice": 0.9, "vol_pred": 10.0, "vol_gt": 11.0,
                           "assd": float("nan"), "hd95": 1.0, "nsd": 0.99, "signed_pct": -9.0909}
                          for s in ("Globe", "Fat")])
    assert compare_metric_rows(paper.copy(), paper, None) == []
    off = paper.copy()
    off.loc[0, "dice"] = 0.9001
    assert len(compare_metric_rows(off, paper, None)) == 1
    print("  ok    recomputed rows: equal rows (NaN included) pass, a changed Dice is reported")

    # 7. times
    assert ss.log_name_time("training_log_2026_7_16_12_25_30.txt") == (2026, 7, 16, 12, 25, 30)
    e = ss.naive_local_to_epoch((2026, 7, 16, 12, 25, 30))
    assert time.localtime(e)[:6] == (2026, 7, 16, 12, 25, 30)
    print("SINGLE-STAGE INVENTORY SELF-TEST PASSED")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="corrector.yaml (default: the repo's)")
    ap.add_argument("--fold", type=int, default=0, help="B's fold (the reported run: 0)")
    ap.add_argument("--mask-index", default=str(ss.PAPER_MASK_INDEX))
    ap.add_argument("--metrics-csv", default=str(ss.PAPER_METRICS_CSV))
    ap.add_argument("--adapted", default=None,
                    help="the adapted checkpoint B started from (default: "
                         "nnunet-c/staging/_finetune/ckpt_<ref>_to<N>ch_B.pth, run_train.sh's path)")
    ap.add_argument("--out", default=str(ss.INVENTORY_JSON))
    ap.add_argument("--expect-samples", type=int, default=200)
    ap.add_argument("--expect-steps", default="3,6,9")
    ap.add_argument("--expect-train", type=int, default=160)
    ap.add_argument("--expect-val", type=int, default=40)
    ap.add_argument("--expect-pairs", type=int, default=115)
    ap.add_argument("--expect-cases", type=int, default=25)
    ap.add_argument("--skip-recompute", action="store_true",
                    help="skip the three-pair recomputation of A6 (the result is then STOP)")
    ap.add_argument("--self-test", action="store_true")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.self_test:
        return _selftest()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
