"""Single-stage control arm (Task D1): names and helpers shared by its scripts.

D1 is the reported U-CRC run (control B) with ONE thing removed: the first-stage
mask as a network input (and with it the augmentations that act only on that
mask). It is a control, not a method: nothing here tunes it.

Everything that identifies B (dataset id/name, configuration, trainer, the
Dataset835 checkpoint) comes from ``scripts/corrector_env.py --control B`` and is
never restated here. This module only holds

  * the names D1 itself introduces (plan, trainer, arm label, folders),
  * B's plan name, which no config key carries (run_train.sh defaults it); the
    inventory verifies it against B's results folder before anything is built,
  * small helpers several D1 scripts share (identities, inventory gate, refusal
    to overwrite, training-log parsing, torch-free import of the evaluation code).

Import cost: stdlib only. Heavy dependencies are imported by the callers.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ── names ────────────────────────────────────────────────────────────
B_CONTROL = "B"
B_PLAN_NAME = "nnUNetPlansFinetune"            # run_train.sh PLAN_NAME default (verified by A1/A3)

S_PLAN_NAME = "nnUNetPlansFinetuneSingle"      # the ONE file D1 adds inside an nnU-Net folder
S_TRAINER = "nnUNetTrainer_OrbitalSingleStage"
S_TRAINER_FILE = S_TRAINER + ".py"
S_TAG = "PHOTON_CT_CORR_S_single"              # nnunet-c/{test_input,predictions}/<S_TAG>
S_CONTROL = "S"                                # eval_S_fold<fold>.csv, map["control"]
S_ARM = "Single-stage"                         # arm label in the D1 metrics CSV

# Task D2: D1's network trained from nnU-Net's own random initialisation. Trainer class (in D1's
# trainer file) -> arm label, tag of its folders under nnunet-c/{test_input,predictions}, suffix
# of its table (lib.stage2_regen.table_names), suffix of the table its other rows are copied from.
S_TABLE, S_BASE_TABLE = "_with_single_stage", ""        # D1's: its other rows come from the table without it
S_VARIANTS = {
    "nnUNetTrainer_OrbitalSingleStageScratch":
        ("Single-stage scratch", S_TAG + "_scratch", S_TABLE + "_scratch", S_TABLE),
    "nnUNetTrainer_OrbitalSingleStageScratch1000":
        ("Single-stage scratch 1000", S_TAG + "_scratch1000", S_TABLE + "_scratch1000", S_TABLE + "_scratch"),
}
S_ARMS = (S_ARM,) + tuple(v[0] for v in S_VARIANTS.values())     # every single-stage arm label


def use_trainer(name) -> None:
    """Point S_TRAINER, S_ARM, S_TAG and the table suffixes at one of D2's trainers; every path
    this module names follows. None or D1's own trainer changes nothing."""
    global S_TRAINER, S_ARM, S_TAG, S_TABLE, S_BASE_TABLE
    if name in (None, "", S_TRAINER):
        return
    if name not in S_VARIANTS:
        raise Stop(f"the trainer must be {S_TRAINER} or one of {sorted(S_VARIANTS)}, not {name!r}")
    S_TRAINER, (S_ARM, S_TAG, S_TABLE, S_BASE_TABLE) = name, S_VARIANTS[name]

# The four runtime modules run_train.sh step (6b) installs into nnunetv2.
RUNTIME_MODULES = (
    "nnUNetTrainer_corrector.py",
    "nnUNetTrainer_OrbitalCascade.py",
    "corrector_augment.py",
    "corrector_stratified_loader.py",
)

NNUNET_C = Path(__file__).resolve().parents[1]
REPO_ROOT = NNUNET_C.parent
ENGINE_DIR = NNUNET_C / "engine"
STAGING = NNUNET_C / "staging" / "_single_stage"
INVENTORY_JSON = STAGING / "inventory.json"
RUNS_DIR = STAGING / "runs"                     # one record per training / smoke run
SMOKE_JSON = STAGING / "smoke_pass.json"

# The paper's table (RUNBOOK.md section 7).
PAPER_DIR = REPO_ROOT / "comparison" / "viz" / "evaluation__thick"
PAPER_MASK_INDEX = PAPER_DIR / "mask_index.json"
PAPER_METRICS_CSV = PAPER_DIR / "metrics_long.csv"


class Stop(SystemExit):
    """Raised for a condition the task text says to stop on (exit code 2)."""

    def __init__(self, msg: str):
        print(f"\nSTOP: {msg}", file=sys.stderr)
        super().__init__(2)


def refuse_overwrite(path) -> Path:
    """D1 only ADDS files. Stop when ``path`` already exists."""
    p = Path(path)
    if p.exists() or p.is_symlink():
        raise Stop(f"refusing to overwrite an existing file: {p}\n"
                   f"      D1 only adds files. Move it away yourself if it is stale, e.g.\n"
                   f"      mv {p} {p}.{time.strftime('%Y%m%d_%H%M%S')}")
    return p


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_head(repo: Path = REPO_ROOT) -> Optional[str]:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


# ── key-by-key difference of two JSON-like trees ─────────────────────
def plan_diff(a, b, path: str = "") -> List[Tuple[str, str, object, object]]:
    """Key-by-key difference: (path, 'changed'|'removed'|'added', old, new).

    A key present on one side only is ONE entry (its whole subtree), so removing
    a configuration reads as one removal.
    """
    out: List[Tuple[str, str, object, object]] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            p = f"{path}.{k}" if path else str(k)
            if k not in b:
                out.append((p, "removed", a[k], None))
            else:
                out.extend(plan_diff(a[k], b[k], p))
        for k in b:
            if k not in a:
                out.append((f"{path}.{k}" if path else str(k), "added", None, b[k]))
    elif a != b or type(a) is not type(b):
        out.append((path, "changed", a, b))
    return out


# ── identities: the single source is scripts/corrector_env.py ────────
_ENV_LINE = re.compile(r'^([A-Za-z_][A-Za-z0-9_]*)="(.*)"$')


def corrector_env(control: str = B_CONTROL, config: Optional[str] = None) -> Dict[str, str]:
    """Run ``scripts/corrector_env.py --control <control>`` and parse its lines."""
    cmd = [sys.executable, str(NNUNET_C / "scripts" / "corrector_env.py"),
           "--control", control]
    if config:
        cmd += ["--config", str(config)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise Stop("scripts/corrector_env.py failed (are you on the GPU box, with the "
                   f"environment activated?):\n{res.stderr.strip()}")
    env: Dict[str, str] = {}
    for line in res.stdout.splitlines():
        m = _ENV_LINE.match(line.strip())
        if m:
            env[m.group(1)] = m.group(2)
    for k in ("CTRL_DATASET_ID", "CTRL_DATASET_NAME", "CONFIGURATION",
              "CORRECTOR_TRAINER", "REF_CKPT"):
        if k not in env:
            raise Stop(f"corrector_env.py did not print {k}")
    return env


def need_env(*names: str) -> Dict[str, str]:
    """The nnU-Net folders. Missing ones mean: not on the GPU box."""
    out = {}
    for n in names:
        v = os.environ.get(n)
        if not v:
            raise Stop(f"${n} is not set. This step runs on the GPU box "
                       f"(RUNBOOK.md, section 0 exports).")
        out[n] = v
    return out


def dataset_dirname(env: Dict[str, str]) -> str:
    return f"Dataset{int(env['CTRL_DATASET_ID']):03d}_{env['CTRL_DATASET_NAME']}"


def model_dirname(trainer: str, plans_name: str, configuration: str) -> str:
    """nnunetv2 results folder: <trainer class>__<plans_name>__<configuration>."""
    return f"{trainer}__{plans_name}__{configuration}"


def b_model_dir(env: Dict[str, str]) -> Path:
    return (Path(need_env("nnUNet_results")["nnUNet_results"]) / dataset_dirname(env)
            / model_dirname(env["CORRECTOR_TRAINER"], B_PLAN_NAME, env["CONFIGURATION"]))


def s_model_dir(env: Dict[str, str], results_root: Optional[str] = None) -> Path:
    root = results_root or need_env("nnUNet_results")["nnUNet_results"]
    return (Path(root) / dataset_dirname(env)
            / model_dirname(S_TRAINER, S_PLAN_NAME, env["CONFIGURATION"]))


def preprocessed_dataset_dir(env: Dict[str, str]) -> Path:
    return Path(need_env("nnUNet_preprocessed")["nnUNet_preprocessed"]) / dataset_dirname(env)


def b_test_input_dir(env: Dict[str, str]) -> Path:
    """run_corrector_predict.sh: $HERE/test_input/<CTRL_DATASET_NAME>."""
    return NNUNET_C / "test_input" / env["CTRL_DATASET_NAME"]


def b_prediction_dir(env: Dict[str, str], fold) -> Path:
    """run_corrector_predict.sh: $HERE/predictions/<CTRL_DATASET_NAME>/fold_<fold>."""
    return NNUNET_C / "predictions" / env["CTRL_DATASET_NAME"] / f"fold_{fold}"


def s_test_input_dir(selection: str) -> Path:
    return NNUNET_C / "test_input" / S_TAG / selection


def s_prediction_root() -> Path:
    return NNUNET_C / "predictions" / S_TAG


SELECTIONS = ("subset", "all")

# "Slice spacing: eff_res rounded to 3 decimals" (part H1) and "slice spacing above
# 3 mm" (the D2 subset and the primary endpoint of part H2). One copy, used by the
# inventory, the case selection, the alignment check and the comparison.
SLICE_SPACING_DECIMALS = 3
ENDPOINT_SPACING_MM = 3.0


def slice_spacing(eff_res) -> Optional[float]:
    """Slice spacing of a degraded scan: eff_res rounded to 3 decimals (None when
    eff_res is missing or NaN)."""
    if eff_res is None:
        return None
    v = float(eff_res)
    return None if v != v else round(v, SLICE_SPACING_DECIMALS)


def paper_arms() -> Dict[str, str]:
    """The arm labels of the paper's table, read from the single place that defines
    them (simulation/evaluation/build_mask_index.py: ARM_NNUNET, ARM_CASCADE). The
    file is parsed, not imported: importing it needs nibabel and the nnunet package."""
    import ast
    src = REPO_ROOT / "simulation" / "evaluation" / "build_mask_index.py"
    want = {"ARM_NNUNET", "ARM_CASCADE"}
    out: Dict[str, str] = {}
    for node in ast.parse(src.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in want \
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            out[node.targets[0].id] = node.value.value
    if set(out) != want:
        raise Stop(f"{src} does not define {sorted(want - set(out))} as plain strings any more")
    return out


S_CHK = "checkpoint_final.pth"                 # the weights at the end of training, as every other arm:
                                               # "nnUNet" was predicted with checkpoint_final.pth, and the
                                               # checkpoint_best.pth B and C are predicted with holds their
                                               # epoch-300 weights (decision of 2026-12-19)


def run_names(fold, selection: str) -> Dict[str, object]:
    """Every place one D1 test run (fold, selection) reads or writes. The
    checkpoint is always checkpoint_final.pth. The paper-style table of D1 is not
    here: it is the new CSV of lib.stage2_regen.table_names(with_single_stage=True)."""
    if selection not in SELECTIONS:
        raise Stop(f"selection must be one of {SELECTIONS}, not {selection!r}")
    root = s_prediction_root()
    eval_dir = root / selection
    return {
        "S_CHK": S_CHK,
        "S_INPUT_DIR": s_test_input_dir(selection) / "imagesTs",
        "S_MAP": s_test_input_dir(selection) / "test_cases_map.json",
        "S_PRED_DIR": root / f"fold_{fold}",
        "S_EVAL_DIR": eval_dir,
        "S_RUN_RECORD": root / f"fold_{fold}" / f"provenance_{selection}.json",
        "S_ALIGNMENT_JSON": eval_dir / f"alignment_fold{fold}.json",
        "S_EVAL_CSV": eval_dir / f"eval_{S_CONTROL}_fold{fold}.csv",
    }


def nnunet_trainer_dir() -> Path:
    """The nnunetv2 folder searched for trainer classes (-tr); where step (6b) of
    run_train.sh installs the runtime modules. Found without importing torch."""
    import importlib.util
    spec = importlib.util.find_spec("nnunetv2")
    if spec is None or not spec.submodule_search_locations:
        raise Stop("nnunetv2 is not importable here: this step runs on the GPU box, "
                   "in the activated environment.")
    d = Path(list(spec.submodule_search_locations)[0]) / "training" / "nnUNetTrainer"
    if not (d / "nnUNetTrainer.py").is_file():
        raise Stop(f"unexpected nnunetv2 layout: {d}/nnUNetTrainer.py not found")
    return d


# ── case identifiers ─────────────────────────────────────────────────
# build_corrector_dataset.py / build_corrector_testset.py: corr_{source}_step{XX}
_CID = re.compile(r"^corr_(?P<sid>.+)_step(?P<step>\d+)$")


def parse_case_id(cid: str) -> Tuple[str, int]:
    m = _CID.match(cid)
    if not m:
        raise ValueError(f"not a corrector case id (corr_<source>_step<XX>): {cid!r}")
    return m.group("sid"), int(m.group("step"))


def case_id(source_id: str, step: int) -> str:
    return f"corr_{source_id}_step{int(step):02d}"


# ── inventory gate ───────────────────────────────────────────────────
def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_inventory(path=INVENTORY_JSON, require_pass: bool = True, comparison: bool = False) -> Dict:
    """``status`` is the TRAINING gate (facts and A1 to A4). ``comparison`` also
    asks for the part of the inventory a comparison rests on (A6: the paper's
    table). A5 (B's old test predictions) is report only and gates nothing."""
    p = Path(path)
    if not p.is_file():
        raise Stop(f"no inventory at {p}. Run nnunet-c/diagnostics/single_stage_inventory.py "
                   f"first (RUNBOOK.md, 'Single-stage control (D1)').")
    inv = load_json(p)
    if "comparison_status" not in inv:
        raise Stop(f"inventory {p} was written before the training gate and the comparison gate "
                   f"were separated. Move it away and run the inventory again.")
    if require_pass and inv.get("status") != "PASS":
        reasons = "\n".join(f"      - {r}" for r in inv.get("stop_reasons", [])) or "      (none listed)"
        raise Stop(f"inventory {p} says {inv.get('status')!r} for the training gate, not PASS:\n{reasons}")
    if comparison and inv.get("comparison_status") != "PASS":
        reasons = "\n".join(f"      - {r}" for r in inv.get("comparison_stop_reasons", [])) or "      (none listed)"
        raise Stop(f"inventory {p} says {inv.get('comparison_status')!r} for the comparison gate:\n{reasons}")
    return inv


def check_pins(inv: Dict, whats=None) -> int:
    """The inventory recorded the files it looked at (path + sha256). Stop when one
    of them is missing or is no longer the same file. ``whats`` restricts the check
    to some kinds (e.g. ("plan", "splits", "ref_ckpt", "module", "resampling"))."""
    bad = []
    n = 0
    for pin in inv.get("pins", []):
        if whats is not None and pin["what"] not in whats:
            continue
        n += 1
        p = Path(pin["path"])
        if not p.is_file():
            bad.append(f"{pin['what']}: {p} is gone")
        elif sha256_file(p) != pin["sha256"]:
            bad.append(f"{pin['what']}: {p} changed since the inventory was written")
    if bad:
        raise Stop("files the inventory looked at are no longer the same:\n"
                   + "\n".join(f"      - {b}" for b in bad)
                   + "\n      Move the inventory away and run it again.")
    return n


def load_smoke(path=SMOKE_JSON) -> Dict:
    p = Path(path)
    if not p.is_file():
        raise Stop(f"no smoke-test record at {p}. Run nnunet-c/run_smoke_single_stage.sh first.")
    sm = load_json(p)
    if sm.get("status") != "PASS":
        raise Stop(f"the smoke test ({p}) did not pass: {sm.get('status')!r}")
    return sm


# ── training-log parsing (nnunetv2 nnUNetTrainer.print_to_log_file) ───
_TS = r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?)"
_RE_SPLIT = re.compile(r"This split has (\d+) training and (\d+) validation cases")
_RE_EPOCH = re.compile(rf"^{_TS}: Epoch (\d+)\s*$")
_RE_PSEUDO = re.compile(rf"^{_TS}: Pseudo dice (\[.*\])\s*$")
_RE_BEST = re.compile(rf"^{_TS}: Yayy! New best EMA pseudo Dice: ([0-9.eE+-]+)")
_RE_DONE = re.compile(rf"^{_TS}: Training done\.")
_RE_LR = re.compile(rf"^{_TS}: Current learning rate: (.+?)\s*$")
_RE_ANYTS = re.compile(rf"^{_TS}: ")
_RE_LOGNAME = re.compile(r"training_log_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)\.txt$")
_RE_FLOAT = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|nan")
_RE_NPWRAP = re.compile(r"np\.\w+\(")


def log_name_time(name: str) -> Optional[Tuple[int, int, int, int, int, int]]:
    """(Y, M, D, h, m, s) from training_log_Y_M_D_hh_mm_ss.txt (box-local, naive)."""
    m = _RE_LOGNAME.search(str(name))
    return tuple(int(x) for x in m.groups()) if m else None


def naive_local_to_epoch(ymdhms) -> float:
    """Naive local time -> epoch seconds in the timezone of THIS machine."""
    return time.mktime(tuple(ymdhms) + (0, 0, -1))


def parse_training_log(text: str) -> Dict:
    """What a nnunetv2 training log says, without re-deriving anything from weights.

    Returns: split (train, val) or None; epochs seen (list of epoch numbers that
    reached their 'Pseudo dice' line); per-epoch mean pseudo Dice as printed
    (rounded to 4 decimals by nnunetv2); the EMA recomputed from those printed
    values with nnunetv2's logger rule (ema = 0.9*ema + 0.1*mean, first = mean);
    every 'New best EMA' line with its epoch; first / last timestamps and the
    'Training done.' timestamp; the first epoch this log STARTED (its first
    'Epoch N' line, whether or not that epoch was finished) and the learning rate
    it printed per epoch (5 decimals in nnunetv2).
    """
    split = None
    cur_epoch = first_epoch = None
    epochs: List[int] = []
    mean_fg: List[float] = []
    best_lines: List[Tuple[int, float]] = []
    lr_printed: Dict[int, float] = {}
    first_ts = last_ts = done_ts = None
    for line in text.splitlines():
        m = _RE_ANYTS.match(line)
        if m:
            last_ts = m.group(1)
            if first_ts is None:
                first_ts = last_ts
        m = _RE_SPLIT.search(line)
        if m:
            split = (int(m.group(1)), int(m.group(2)))
        m = _RE_EPOCH.match(line)
        if m:
            cur_epoch = int(m.group(2))
            if first_epoch is None:
                first_epoch = cur_epoch
            continue
        m = _RE_LR.match(line)
        if m and cur_epoch is not None:
            vals = _RE_FLOAT.findall(_RE_NPWRAP.sub("", m.group(2)))
            if vals:
                lr_printed[cur_epoch] = float(vals[0])
            continue
        m = _RE_PSEUDO.match(line)
        if m and cur_epoch is not None:
            # numpy >= 2 prints scalars as np.float32(0.81); drop the wrappers first
            vals = [float(v) for v in _RE_FLOAT.findall(_RE_NPWRAP.sub("", m.group(2)))]
            if vals:
                # nnunetv2 logs mean_fg_dice = np.nanmean(per-class pseudo Dice)
                fin = [v for v in vals if v == v]
                epochs.append(cur_epoch)
                mean_fg.append(sum(fin) / len(fin) if fin else float("nan"))
            continue
        m = _RE_BEST.match(line)
        if m and cur_epoch is not None:
            best_lines.append((cur_epoch, float(m.group(2))))
            continue
        m = _RE_DONE.match(line)
        if m:
            done_ts = m.group(1)
    ema: List[float] = []
    for v in mean_fg:
        ema.append(v if not ema else 0.9 * ema[-1] + 0.1 * v)
    return {
        "split": split, "epochs": epochs, "mean_fg_dice_printed": mean_fg,
        "ema_recomputed": ema, "best_lines": best_lines,
        "first_ts": first_ts, "last_ts": last_ts, "done_ts": done_ts,
        "first_epoch": first_epoch, "lr_printed": lr_printed,
    }


def merge_logs(parsed: List[Dict]) -> Dict:
    """Several logs of ONE run (a training continued with --c), oldest first.

    A continued training starts again at the epoch after its last
    checkpoint_latest, so a later log can repeat epochs of the earlier one. The
    later log's lines replace the earlier log's from its first epoch on. Returns
    the same keys as ``parse_training_log`` (EMA recomputed over the merged run).
    """
    epochs: List[int] = []
    mean_fg: List[float] = []
    best: List[Tuple[int, float]] = []
    lr: Dict[int, float] = {}
    split = first_ts = last_ts = done_ts = first_epoch = None
    for p in parsed:
        split = p["split"] or split
        first_ts = first_ts or p["first_ts"]
        last_ts = p["last_ts"] or last_ts
        done_ts = p["done_ts"] or done_ts
        start = p.get("first_epoch")
        if start is None and p["epochs"]:
            start = p["epochs"][0]
        if start is None:           # this start began no epoch (e.g. validation only)
            continue
        if first_epoch is None:
            first_epoch = start
        keep = [i for i, e in enumerate(epochs) if e < start]
        epochs = [epochs[i] for i in keep] + list(p["epochs"])
        mean_fg = [mean_fg[i] for i in keep] + list(p["mean_fg_dice_printed"])
        best = [(e, v) for e, v in best if e < start] + list(p["best_lines"])
        lr = {e: v for e, v in lr.items() if e < start}
        lr.update(p.get("lr_printed", {}))
    ema: List[float] = []
    for v in mean_fg:
        ema.append(v if not ema else 0.9 * ema[-1] + 0.1 * v)
    return {"split": split, "epochs": epochs, "mean_fg_dice_printed": mean_fg,
            "ema_recomputed": ema, "best_lines": best,
            "first_ts": first_ts, "last_ts": last_ts, "done_ts": done_ts,
            "first_epoch": first_epoch, "lr_printed": lr}


def resume_record(log_names: Sequence[str], parsed: Sequence[Dict], debug_log_file: str) -> Optional[Dict]:
    """What the logs say about the start that wrote a fold's debug.json.

    nnunetv2 rewrites debug.json at EVERY start of run_training (also with --c),
    and debug.json names the log of the start that wrote it (``log_file``). When
    that log is not the oldest one of the fold folder, the training was
    continued, and three entries of debug.json describe the continuation instead
    of the first start: current_epoch, _best_ema and the optimizer's lr.

    Returns None when debug.json comes from the first start. Otherwise a dict:
    log (name), n_starts_before, epoch (N, the first epoch of that log; None if
    it began none), lr_before (the learning rate the earlier logs printed for
    epoch N-1, whose optimizer the checkpoint holds) and best_ema_before, a list
    of (epoch, value): the last 'New best EMA' line the earlier logs printed up
    to epoch N-2 and the last one up to epoch N-1. nnunetv2 2.6.3 writes
    checkpoint_latest BEFORE the best-EMA update of the epoch that writes it, so
    it stores the first of the two; the second is accepted as well, so that the
    order of those two statements in nnunetv2 is not relied on. Raises Stop if
    the log debug.json names is not among ``log_names``.
    """
    name = str(debug_log_file).replace("\\", "/").rsplit("/", 1)[-1]
    names = [str(n) for n in log_names]
    if name not in names:
        raise Stop(f"debug.json names the log {name}, which is not in the fold folder ({names})")
    i = names.index(name)
    if i == 0:
        return None
    epoch = parsed[i].get("first_epoch")
    before = merge_logs(list(parsed[:i]))
    out = {"log": name, "n_starts_before": i, "epoch": epoch, "best_ema_before": [], "lr_before": None}
    if epoch is not None:
        for last in (epoch - 2, epoch - 1):
            earlier = [(e, v) for e, v in before["best_lines"] if e <= last]
            if earlier and earlier[-1] not in out["best_ema_before"]:
                out["best_ema_before"].append(earlier[-1])
        out["lr_before"] = before["lr_printed"].get(epoch - 1)
    return out


def ema_summary(parsed: Dict) -> Dict:
    """Best EMA pseudo Dice with its epoch, and the value at the last epoch.

    'best' is taken from the log's own 'New best EMA pseudo Dice' lines (the
    value nnunetv2 printed, 4 decimals). 'last' is the EMA recomputed from the
    printed per-epoch pseudo Dice, so it carries their 4-decimal rounding.
    """
    out = {"n_epochs_logged": len(parsed["epochs"]),
           "last_epoch": parsed["epochs"][-1] if parsed["epochs"] else None,
           "best_ema_logged": None, "best_ema_epoch": None,
           "ema_last_recomputed": parsed["ema_recomputed"][-1] if parsed["ema_recomputed"] else None}
    if parsed["best_lines"]:
        ep, val = parsed["best_lines"][-1]      # the last 'new best' is the best
        out["best_ema_logged"], out["best_ema_epoch"] = val, ep
    return out


# ── the evaluation code, importable without torch ────────────────────
def import_evaluation(*names: str):
    """Import ``simulation.evaluation.<name>`` modules (the single copy of the
    metric / CoV rules).

    ``simulation/__init__`` imports torch for the degradation operators. The
    evaluation sub-package does not need it, so when torch is absent (a
    ``--self-test`` box) the parent package is registered as a bare namespace and
    only the requested evaluation modules are executed. Same files, same code.
    """
    import importlib
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        import simulation  # noqa: F401
    except ModuleNotFoundError as e:
        if e.name != "torch":
            raise
        import types
        for k in [k for k in sys.modules if k == "simulation" or k.startswith("simulation.")]:
            del sys.modules[k]
        pkg = types.ModuleType("simulation")
        pkg.__path__ = [str(REPO_ROOT / "simulation")]
        sys.modules["simulation"] = pkg
        print("[single-stage] torch not installed: importing simulation.evaluation "
              "without simulation/__init__ (same module files)", file=sys.stderr)
    mods = tuple(importlib.import_module(f"simulation.evaluation.{n}") for n in names)
    return mods[0] if len(mods) == 1 else mods


def nnunet_labels() -> Dict[str, int]:
    """The nnU-Net label ids ``{structure: id}`` from ``lib/labels.py``, which
    passes on the single copy in ``nnunet/data_prep/resolve_gt.py`` (the place
    ``eval_corrector.py`` takes them from, too). Needs numpy and pandas only."""
    for root in (str(NNUNET_C), str(REPO_ROOT)):
        if root not in sys.path:
            sys.path.insert(0, root)
    from lib.labels import NNUNET_LABELS
    return {str(k): int(v) for k, v in NNUNET_LABELS.items()}


def import_eval_corrector():
    """``diagnostics/eval_corrector.py`` as a module: the single copy of the Dice
    rule (``_dice``).

    That file imports ``lib/config.py``, which imports PyYAML at its top, so the
    Dice rule cannot be had without PyYAML. Where it is not installed this stops
    with that sentence instead of putting a second copy of the rule here.
    """
    import importlib.util
    name = "_d1_eval_corrector"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, NNUNET_C / "diagnostics" / "eval_corrector.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except ModuleNotFoundError as e:
        sys.modules.pop(name, None)
        if e.name != "yaml":
            raise
        raise Stop("PyYAML is not installed. nnunet-c/diagnostics/eval_corrector.py holds the "
                   "single copy of the Dice rule and imports nnunet-c/lib/config.py, which "
                   "imports yaml; the rule is not copied here to get around that. Run this "
                   "where the other nnunet-c diagnostics run (they need PyYAML too).")
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


__all__ = [
    "B_CONTROL", "B_PLAN_NAME", "S_PLAN_NAME", "S_TRAINER", "S_TRAINER_FILE", "S_TAG",
    "S_CONTROL", "S_ARM", "RUNTIME_MODULES", "NNUNET_C", "REPO_ROOT", "ENGINE_DIR",
    "STAGING", "INVENTORY_JSON", "RUNS_DIR", "S_CHK", "SMOKE_JSON",
    "PAPER_DIR", "PAPER_MASK_INDEX", "PAPER_METRICS_CSV",
    "Stop", "refuse_overwrite", "sha256_file", "git_head", "plan_diff", "corrector_env", "need_env",
    "dataset_dirname", "model_dirname", "b_model_dir", "s_model_dir",
    "preprocessed_dataset_dir", "b_test_input_dir", "b_prediction_dir",
    "s_test_input_dir", "s_prediction_root", "SELECTIONS", "SLICE_SPACING_DECIMALS",
    "ENDPOINT_SPACING_MM", "slice_spacing", "paper_arms", "run_names", "nnunet_trainer_dir",
    "parse_case_id", "case_id",
    "load_json", "load_inventory", "check_pins", "load_smoke",
    "log_name_time", "naive_local_to_epoch", "parse_training_log", "merge_logs", "ema_summary",
    "import_evaluation", "import_eval_corrector", "nnunet_labels",
]
