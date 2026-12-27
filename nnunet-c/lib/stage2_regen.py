"""Regenerated stage-2 predictions: names and helpers shared by its scripts.

The paper's table read stage-2 predictions (arms "Cascade UNet" = control B and
"Proposed" = control C) that were written while those models were still training.
Both are predicted again with ``checkpoint_best.pth`` of the finished training into NEW folders; the old
folders, the paper's ``mask_index.json`` and ``metrics_long.csv`` are read, never
written. The single-stage control (D1) is evaluated the same way.

Nothing that identifies a control is restated here: dataset id/name,
configuration and trainer come from ``scripts/corrector_env.py --control <B|C>``,
arm labels from ``simulation/evaluation/build_mask_index.py``. This module holds
the names the regeneration itself introduces, the check of the installed runtime
modules, and small pure helpers (pairs of an arm, mask comparison, log times).

Import cost: stdlib only. numpy and the evaluation code are imported by the
functions that need them.
"""

from __future__ import annotations

import ast
import os
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from lib import single_stage as ss

CONTROLS = ("B", "C")
FINAL_CHK = "checkpoint_final.pth"          # written once, when a training ends: the sign that it
                                             # ended; the validation export B0 reproduces is its output
EVAL_CHK = "checkpoint_best.pth"            # every prediction (B, C, D1) uses this one (decision of
                                             # 2026-12-19, replacing checkpoint_final.pth). It is
                                             # overwritten DURING a training, so it is read only after
                                             # the training has ended: frozen_best_problems() below
PLAN_NAME = ss.B_PLAN_NAME                   # PLAN_NAME default of run_train.sh / run_corrector_predict.sh
NEW_SUFFIX = "__best"                        # nnunet-c/{predictions,test_input}/<CTRL_DATASET_NAME>__best
RESAMPLER_FILE = "corrector_resampling.py"   # installed into nnunetv2/preprocessing/resampling/
NEAR_DICE = 0.999                            # B0 / B1: "every structure has Dice >= 0.999"

STAGING = ss.NNUNET_C / "staging" / "_stage2_regen"
CHECKS_JSON = STAGING / "checks.json"        # part A
ENV_CHECK_JSON = STAGING / "env_check.json"  # B0
INSTALL_JSON = STAGING / "module_install.json"   # decision 3: the reinstall, its date and reason


# ── arms and places ──────────────────────────────────────────────────
def arm_labels() -> Dict[str, str]:
    """Every ``ARM_* = "<label>"`` of simulation/evaluation/build_mask_index.py
    (parsed, not imported: importing it needs nibabel and the nnunet package)."""
    src = ss.REPO_ROOT / "simulation" / "evaluation" / "build_mask_index.py"
    out: Dict[str, str] = {}
    for node in ast.parse(src.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id.startswith("ARM_") \
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            out[node.targets[0].id] = node.value.value
    need = {"ARM_NNUNET", "ARM_CASCADE", "ARM_CNISP", "ARM_PROPOSED", "ARM_ORACLE"}
    if not need <= set(out):
        raise ss.Stop(f"{src} does not define {sorted(need - set(out))} as plain strings any more")
    return out


def arm_of(control: str) -> str:
    """The paper's arm of a stage-2 control: B -> "Cascade UNet", C -> "Proposed"."""
    arms = arm_labels()
    try:
        return {"B": arms["ARM_CASCADE"], "C": arms["ARM_PROPOSED"]}[control.upper()]
    except KeyError:
        raise ss.Stop(f"control must be one of {CONTROLS}, not {control!r}")


def model_dir(env: Dict[str, str]) -> Path:
    return (Path(ss.need_env("nnUNet_results")["nnUNet_results"]) / ss.dataset_dirname(env)
            / ss.model_dirname(env["CORRECTOR_TRAINER"], PLAN_NAME, env["CONFIGURATION"]))


def old_pred_dir(env: Dict[str, str], fold) -> Path:
    """run_corrector_predict.sh: $HERE/predictions/<CTRL_DATASET_NAME>/fold_<fold>."""
    return ss.NNUNET_C / "predictions" / env["CTRL_DATASET_NAME"] / f"fold_{fold}"


def stored_input_dir(env: Dict[str, str]) -> Path:
    """run_corrector_predict.sh: $HERE/test_input/<CTRL_DATASET_NAME>."""
    return ss.NNUNET_C / "test_input" / env["CTRL_DATASET_NAME"]


def new_pred_dir(env: Dict[str, str], fold, selection: str) -> Path:
    if selection not in ss.SELECTIONS:
        raise ss.Stop(f"selection must be one of {ss.SELECTIONS}, not {selection!r}")
    name = f"fold_{fold}" if selection == "all" else f"fold_{fold}_{selection}"
    return ss.NNUNET_C / "predictions" / (env["CTRL_DATASET_NAME"] + NEW_SUFFIX) / name


def new_input_dir(env: Dict[str, str], fold, selection: str) -> Path:
    """Links to the stored test inputs of the selected pairs, and the restricted map."""
    return ss.NNUNET_C / "test_input" / (env["CTRL_DATASET_NAME"] + NEW_SUFFIX) / f"fold_{fold}_{selection}"


def run_names(control: str, env: Dict[str, str], fold, selection: str) -> Dict[str, object]:
    """Every place one regeneration run (control, fold, selection) reads or writes."""
    control = control.upper()
    pred = new_pred_dir(env, fold, selection)
    inp = new_input_dir(env, fold, selection)
    return {
        "R_CONTROL": control, "R_ARM": arm_of(control), "R_CHK": EVAL_CHK, "R_PLAN_NAME": PLAN_NAME,
        "R_MODEL_DIR": model_dir(env), "R_FOLD_DIR": model_dir(env) / f"fold_{fold}",
        "R_OLD_PRED_DIR": old_pred_dir(env, fold),
        "R_STORED_IMAGES": stored_input_dir(env) / "imagesTs",
        "R_STORED_PREVSEG": stored_input_dir(env) / "prevsegTs",
        "R_STORED_MAP": stored_input_dir(env) / "test_cases_map.json",
        "R_INPUT_DIR": inp / "imagesTs", "R_PREVSEG_DIR": inp / "prevsegTs",
        "R_MAP": inp / "test_cases_map.json",
        "R_PRED_DIR": pred, "R_PROVENANCE": pred / "provenance.json",
        "R_ALIGNMENT_JSON": pred / "alignment.json",
        "R_EVAL_CSV": pred / f"eval_{control}_fold{fold}.csv",
    }


def table_names(paper_metrics_csv, fold, selection: str, with_single_stage: bool) -> Dict[str, Path]:
    """The derived index and the new CSV: beside the paper's metrics_long.csv,
    under names that are never the paper's."""
    if selection not in ss.SELECTIONS:
        raise ss.Stop(f"selection must be one of {ss.SELECTIONS}, not {selection!r}")
    beside = Path(paper_metrics_csv).parent
    # True: the table of the single-stage trainer in use (D1's unless ss.use_trainer named another);
    # a string: the table with that suffix (Task D2: the one whose rows are copied)
    tag = f"fold{fold}_{selection}" + (with_single_stage if isinstance(with_single_stage, str)
                                       else ss.S_TABLE if with_single_stage else "")
    return {"index": beside / f"mask_index_regenerated_{tag}.json",
            "csv": beside / f"metrics_long_regenerated_{tag}.csv",
            "record": beside / f"metrics_long_regenerated_{tag}.provenance.json",
            "summary": beside / f"metrics_long_regenerated_{tag}_summary.csv"}


# ── the pairs of an arm in the paper's index ─────────────────────────
def arm_pairs(index: Sequence[Dict], arm: str) -> List[Dict]:
    """[{case, step, slice_spacing, case_id, pred_path, gt_path, entry}] of one
    arm, sorted. ``case_id`` is the prediction's file stem (corr_<case>_step<XX>
    for the stage-2 arms)."""
    out, seen = [], set()
    for e in index:
        if e.get("arm") != arm:
            continue
        key = (str(e["case"]), int(e["step"]))
        if key in seen:
            raise ss.Stop(f"the paper's index has {key} twice for arm {arm!r}")
        seen.add(key)
        p = Path(e["pred_path"])
        p = p if p.is_absolute() else ss.REPO_ROOT / p
        name = p.name[:-7] if p.name.endswith(".nii.gz") else p.stem
        out.append({"case": key[0], "step": key[1], "slice_spacing": ss.slice_spacing(e.get("eff_res")),
                    "case_id": name, "pred_path": str(p), "gt_path": str(e.get("gt_path")), "entry": e})
    return sorted(out, key=lambda r: (r["case"], r["step"]))


def stage2_pairs(index: Sequence[Dict], control: str, env: Dict[str, str], fold) -> List[Dict]:
    """The pairs of a stage-2 arm. Stops unless every entry points into that
    control's OLD prediction folder under the file name corr_<case>_step<XX>."""
    arm = arm_of(control)
    pairs = arm_pairs(index, arm)
    if not pairs:
        raise ss.Stop(f"the paper's index has no entry of arm {arm!r}")
    old = old_pred_dir(env, fold).resolve()
    bad = [(p["case"], p["step"]) for p in pairs
           if Path(p["pred_path"]).resolve().parent != old or p["case_id"] != ss.case_id(p["case"], p["step"])]
    if bad:
        raise ss.Stop(f"{len(bad)} entr(ies) of arm {arm!r} do not point at {old}/corr_<case>_step<XX>.nii.gz, "
                      f"e.g. {bad[:3]}: the paper's table did not read this control's stored predictions")
    return pairs


# ── the installed runtime modules ────────────────────────────────────
def resampler_dir() -> Path:
    return ss.nnunet_trainer_dir().parents[1] / "preprocessing" / "resampling"


def functions_defined_in(py_file: Path) -> List[str]:
    return [n.name for n in ast.parse(Path(py_file).read_text()).body if isinstance(n, ast.FunctionDef)]


def plan_uses_repo_resampler(plan: Dict, configuration: str) -> List[str]:
    """The resampling functions a plan's configuration names that are defined in
    engine/corrector_resampling.py (empty: the plan needs only nnunetv2's own)."""
    mine = set(functions_defined_in(ss.ENGINE_DIR / RESAMPLER_FILE))
    cfg = plan.get("configurations", {}).get(configuration, {})
    seen = cfg
    while "inherits_from" in seen:                 # nnunetv2 resolves inherits_from first
        parent = plan["configurations"].get(seen["inherits_from"], {})
        cfg = {**parent, **cfg}
        seen = parent
    return sorted({str(cfg.get(k)) for k in ("resampling_fn_data", "resampling_fn_seg",
                                             "resampling_fn_probabilities")} & mine)


def module_rows(trainer_dir: Path, resampling_dir: Path, with_single_stage_trainer: bool) -> List[Dict]:
    """One row per repo file that nnunetv2 loads from an installed copy:
    {name, kind, repo, installed, repo_sha256, installed_sha256, state} with
    state 'identical' | 'missing' | 'different'."""
    names = [(n, "runtime", trainer_dir) for n in ss.RUNTIME_MODULES]
    names.append((RESAMPLER_FILE, "resampler", resampling_dir))
    if with_single_stage_trainer:
        names.append((ss.S_TRAINER_FILE, "single-stage trainer", trainer_dir))
    rows = []
    for name, kind, folder in names:
        repo, inst = ss.ENGINE_DIR / name, Path(folder) / name
        if not repo.is_file():
            raise ss.Stop(f"{repo} is missing from the checkout")
        row = {"name": name, "kind": kind, "repo": str(repo), "installed": str(inst),
               "repo_sha256": ss.sha256_file(repo),
               "installed_sha256": ss.sha256_file(inst) if inst.is_file() else None,
               "installed_mtime": inst.stat().st_mtime if inst.is_file() else None}
        row["state"] = ("missing" if row["installed_sha256"] is None else
                        "identical" if row["installed_sha256"] == row["repo_sha256"] else "different")
        rows.append(row)
    return rows


def module_problems(rows: Sequence[Dict], resampler_needed: Sequence[str]) -> List[str]:
    """Why a launcher must refuse. An installed copy that differs from the
    repository always refuses. A missing runtime module (or single-stage trainer)
    refuses. A missing corrector_resampling.py refuses only when the plan names a
    function it defines; otherwise it is not on the path and is recorded as absent."""
    out = []
    for r in rows:
        if r["state"] == "different":
            out.append(f"installed {r['name']} differs from the repository's ({r['installed']})")
        elif r["state"] == "missing" and (r["kind"] != "resampler" or resampler_needed):
            why = f": the plan names {list(resampler_needed)}" if r["kind"] == "resampler" else ""
            out.append(f"{r['name']} is not installed in nnunetv2 ({r['installed']}){why}")
    return out


def check_modules(plan: Dict, configuration: str, with_single_stage_trainer: bool = False,
                  quiet: bool = False) -> List[Dict]:
    """Refuse (Stop) unless the installed modules are the repository's. Returns
    the rows, which the caller records (SHA-256 of every installed module)."""
    rows = module_rows(ss.nnunet_trainer_dir(), resampler_dir(), with_single_stage_trainer)
    needed = plan_uses_repo_resampler(plan, configuration)
    if not quiet:
        for r in rows:
            sha = (r["installed_sha256"] or "-")[:12]
            extra = ""
            if r["kind"] == "resampler" and r["state"] == "missing":
                extra = ("  (not on the path: the plan names only nnunetv2's own resampling functions)"
                         if not needed else "")
            print(f"[modules] {r['state']:<9} {r['name']:<40} sha256 {sha}..{extra}")
    problems = module_problems(rows, needed)
    if problems:
        raise ss.Stop("the installed runtime modules are not the repository's:\n"
                      + "\n".join(f"      - {p}" for p in problems)
                      + "\n      Nothing is installed or replaced by this step (RUNBOOK.md, the reinstall block).")
    return rows


# ── what ran: host, GPU, versions (decision 5: recorded with every run) ──
def runtime_versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {"python": platform.python_version()}
    try:
        from importlib.metadata import version
        out["nnunetv2"] = version("nnunetv2")
    except Exception:  # noqa: BLE001
        out["nnunetv2"] = None
    try:
        import torch
        out["torch"] = torch.__version__
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        out["torch"], out["gpu"] = None, None
    out["host"] = platform.node()
    out["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    out["nnUNet_compile"] = os.environ.get("nnUNet_compile")
    return out


# ── comparing two label volumes (B0, B1) ─────────────────────────────
def compare_masks(stored, new, labels: Dict[str, int], stored_affine=None, new_affine=None,
                  atol: float = 1e-3) -> Dict:
    """Shape/affine, the number of differing voxels, Dice per structure (the rule
    of simulation/evaluation/metrics.py) and where the differences lie: the
    bounding box of the differing voxels and their count per structure."""
    import numpy as np
    compute_dice = ss.import_evaluation("metrics").compute_dice
    out: Dict = {"same_shape": tuple(stored.shape) == tuple(new.shape),
                 "shape_stored": [int(x) for x in stored.shape], "shape_new": [int(x) for x in new.shape]}
    out["same_affine"] = (None if stored_affine is None or new_affine is None else
                          bool(np.allclose(np.asarray(stored_affine, float), np.asarray(new_affine, float),
                                           atol=atol)))
    if not out["same_shape"]:
        return out
    diff = stored != new
    out["n_voxels"], out["n_diff"] = int(stored.size), int(np.count_nonzero(diff))
    out["dice"] = {n: float(compute_dice(new == lab, stored == lab)) for n, lab in labels.items()}
    out["n_stored"] = {n: int(np.count_nonzero(stored == lab)) for n, lab in labels.items()}
    out["n_new"] = {n: int(np.count_nonzero(new == lab)) for n, lab in labels.items()}
    out["n_diff_touching"] = {n: int(np.count_nonzero(diff & ((stored == lab) | (new == lab))))
                              for n, lab in labels.items()}
    if out["n_diff"]:
        idx = np.argwhere(diff)
        out["diff_bbox_min"], out["diff_bbox_max"] = idx.min(0).tolist(), idx.max(0).tolist()
    return out


def masks_verdict(cmp: Dict, near: float = NEAR_DICE) -> Tuple[bool, str]:
    """PASS when the masks are identical, or when every structure has Dice >= near."""
    if not cmp.get("same_shape"):
        return False, f"different shapes: stored {cmp['shape_stored']}, new {cmp['shape_new']}"
    if cmp.get("same_affine") is False:
        return False, "different affines"
    if cmp["n_diff"] == 0:
        return True, "identical: 0 differing voxels"
    low = {n: d for n, d in cmp["dice"].items() if not d >= near}
    if low:
        return False, (f"{cmp['n_diff']} differing voxels; Dice below {near} for "
                       + ", ".join(f"{n} {d:.5f}" for n, d in low.items()))
    return True, (f"{cmp['n_diff']} differing voxels of {cmp['n_voxels']}; every structure has "
                  f"Dice >= {near} (lowest {min(cmp['dice'].values()):.5f})")


def print_compare(cmp: Dict, tag: str = "") -> None:
    print(f"{tag}shape stored {cmp['shape_stored']}  new {cmp['shape_new']}  same affine: {cmp.get('same_affine')}")
    if not cmp.get("same_shape"):
        return
    print(f"{tag}differing voxels {cmp['n_diff']} of {cmp['n_voxels']}")
    print(f"{tag}{'structure':<14}{'Dice':>9}{'stored vox':>12}{'new vox':>12}{'differing':>11}")
    for n, d in cmp["dice"].items():
        print(f"{tag}{n:<14}{d:>9.5f}{cmp['n_stored'][n]:>12}{cmp['n_new'][n]:>12}{cmp['n_diff_touching'][n]:>11}")
    if cmp["n_diff"]:
        print(f"{tag}the differing voxels lie in the index box {cmp['diff_bbox_min']} .. {cmp['diff_bbox_max']}")


# ── training-log times ───────────────────────────────────────────────
_TS_FMT = "%Y-%m-%d %H:%M:%S"


def log_ts_to_epoch(ts: str) -> float:
    """A nnunetv2 log timestamp (naive, local time of the training host) as epoch
    seconds in the timezone of THIS machine."""
    return time.mktime(time.strptime(ts.split(".")[0], _TS_FMT))


def best_lines_with_time(text: str) -> List[Dict]:
    """Every 'New best EMA pseudo Dice' line: {epoch, value, ts, t}. nnunetv2
    writes checkpoint_best.pth at exactly these lines."""
    out, cur = [], None
    for line in text.splitlines():
        m = ss._RE_EPOCH.match(line)
        if m:
            cur = int(m.group(2))
            continue
        m = ss._RE_BEST.match(line)
        if m and cur is not None:
            out.append({"epoch": cur, "value": float(m.group(2)), "ts": m.group(1),
                        "t": log_ts_to_epoch(m.group(1))})
    return out


def epoch_starts_with_time(text: str) -> List[Tuple[int, float]]:
    return [(int(m.group(2)), log_ts_to_epoch(m.group(1)))
            for m in (ss._RE_EPOCH.match(line) for line in text.splitlines()) if m]


def weights_at(best: Sequence[Dict], starts: Sequence[Tuple[int, float]], t: float) -> Dict:
    """What checkpoint_best.pth held at time ``t`` and which epoch was running."""
    before = [b for b in best if b["t"] <= t]
    running = [e for e, ts in starts if ts <= t]
    return {"best": before[-1] if before else None, "n_best_before": len(before),
            "epoch_running": running[-1] if running else None}


def fmt_t(epoch_s: Optional[float]) -> str:
    if epoch_s is None:
        return "?"
    return time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(epoch_s))


_GREP_CKPT = re.compile(r"\[predict\] nnUNet-C ckpt=")


def grep_files(paths: Sequence[Path], pattern: "re.Pattern", max_bytes: int = 200 << 20) -> List[Dict]:
    """Lines of text files that match (file, line number, text). Unreadable or
    very large files are skipped and named under 'skipped'."""
    hits: List[Dict] = []
    for p in paths:
        try:
            if p.stat().st_size > max_bytes:
                hits.append({"file": str(p), "skipped": "larger than 200 MB"})
                continue
            with open(p, "r", errors="replace") as f:
                for i, line in enumerate(f, 1):
                    if pattern.search(line):
                        hits.append({"file": str(p), "line": i, "text": line.rstrip()[:300],
                                     "mtime": p.stat().st_mtime})
        except OSError as e:
            hits.append({"file": str(p), "skipped": str(e)})
    return hits


def log_like_files(*roots: Path, recursive: bool = True) -> List[Path]:
    out: List[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        it = root.rglob("*") if recursive else root.iterdir()
        out += [p for p in it if p.is_file() and (p.suffix in (".log", ".out", ".txt", ".err") or p.name == "nohup.out")]
    return sorted(set(out))


# ── checkpoint_best.pth is read only when it can no longer change ─────
def frozen_best_problems(best_exists: bool, final_exists: bool, final_epoch, num_epochs,
                         best_epoch, best_mtime: Optional[float], final_mtime: Optional[float]) -> List[str]:
    """Why checkpoint_best.pth must not be used for a prediction (empty: it may).
    nnU-Net overwrites it at every new best EMA pseudo Dice while a training
    runs; the paper's old 'Cascade UNet' and 'Proposed' files were predicted from
    it mid-training. It is frozen once checkpoint_final.pth of the full length
    exists and is not older than it."""
    bad: List[str] = []
    if not best_exists:
        bad.append(f"no {EVAL_CHK}")
    if not final_exists:
        bad.append(f"no {FINAL_CHK}: the training has not ended, {EVAL_CHK} can still be overwritten")
        return bad
    if final_epoch is None or num_epochs is None or int(final_epoch) != int(num_epochs):
        bad.append(f"{FINAL_CHK} stores epoch {final_epoch!r}, debug.json says num_epochs {num_epochs!r}: "
                   f"this is not a finished training of that length")
    if best_exists:
        if best_epoch is None or (num_epochs is not None and int(best_epoch) > int(num_epochs)):
            bad.append(f"{EVAL_CHK} stores epoch {best_epoch!r}, not an epoch of this training")
        if best_mtime is not None and final_mtime is not None and best_mtime > final_mtime:
            bad.append(f"{EVAL_CHK} was written after {FINAL_CHK}: something wrote it after the training ended")
    return bad


def checkpoint_state(fold_dir: Path) -> Dict:
    """Read both checkpoints of a fold (torch) and apply frozen_best_problems."""
    import torch
    fold_dir = Path(fold_dir)
    best, final = fold_dir / EVAL_CHK, fold_dir / FINAL_CHK
    dbg_p = fold_dir / "debug.json"
    num_epochs = ss.load_json(dbg_p).get("num_epochs") if dbg_p.is_file() else None

    def epoch(p):
        return torch.load(str(p), map_location="cpu", weights_only=False).get("current_epoch") if p.is_file() else None
    st = {"best": str(best), "final": str(final), "num_epochs_debug_json": num_epochs,
          "best_epoch": epoch(best), "final_epoch": epoch(final),
          "best_mtime": best.stat().st_mtime if best.is_file() else None,
          "final_mtime": final.stat().st_mtime if final.is_file() else None,
          "best_sha256": ss.sha256_file(best) if best.is_file() else None,
          "final_sha256": ss.sha256_file(final) if final.is_file() else None}
    st["problems"] = frozen_best_problems(best.is_file(), final.is_file(), st["final_epoch"], num_epochs,
                                          st["best_epoch"], st["best_mtime"], st["final_mtime"])
    return st
