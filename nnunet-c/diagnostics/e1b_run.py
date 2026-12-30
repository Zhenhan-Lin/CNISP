#!/usr/bin/env python3
"""Task E1b: the five methods and the thin reference on real thick/thin pairs.

Writes only under nnunet-c/real_pairs/e1b/. Nothing under /nfs/masi, nothing of
the main table. Every model step is the code of the main test-set evaluation,
called with the real thick series where that code takes the simulated one:

  reference   nnUNetv2_predict of stage 1 (nnunet/run_predict_native.sh) on the
              thin series                                       -> ref/
  stage 1     nnunet/lib/predictor.py as nnunet/predict_sparse_iso.py uses it, on
              the thick series: nnU-Net's own export on the thick grid
              (stage1_thick_grid/) and the plan-spacing argmax placed by
              nnunet/lib/native_resample.py on the VIRTUAL FINE GRID of the
              series (pred/nnunet/: the "nnU-Net" mask, U-CRC's prior and the
              frame of CNISP). The fine grid stands where the main evaluation
              has the original dense grid: the thick series' in-plane grid, slice
              spacing s / k with k the integer nearest to s / 0.5 mm (a half
              rounds up), (N - 1) k + 1 slices, first and last slice centre on
              the thick series' own.
  CNISP       orbital_shape_prior_st1/scripts/03_infer.py with the arguments of
              nnunet-c/run_corrector_predict.sh, on patches written by
              scripts/align_corrector_data.py::_align_and_write from the two
              stage-1 masks, with a private paths.yaml (aligned_dir,
              output_basedir, casefiles_dir under e1b/work/)     -> pred/cnisp/
  stage-2     scripts/build_corrector_testset.py: build_reference_grid, the CT
  input       channel, the prior of B (the fine-grid stage-1 mask) and of C (the
              isotropic CNISP mask), on the PLAN's iso spacing (decision of
              2026-12-30: lib/resample.py::resolve_target_spacing, not the value
              run_corrector_predict.sh resolves)
  U-CRC, C-CRC, D1   nnUNetv2_predict as run_regenerate_stage2.sh and
              run_predict_single_stage.sh call it, checkpoint_final.pth
                                               -> pred/u_crc/, pred/c_crc/, pred/d1/

Every output has a record <file>.json (checkpoints with sha256, code commit,
input paths, k, the fine spacing). An existing output is never reused: the run
fails on one unless --force; --resume skips a pair only when every output of it
has a record that matches the current checkpoints and commit (with --force as
well: the other pairs are computed again instead of stopping the run). A series
is copied to its place only when all its outputs are finished.

    python3 nnunet-c/diagnostics/e1b_run.py --check --gpu <id>
    python3 nnunet-c/diagnostics/e1b_run.py --all --gpu <id> [--resume | --force]
    python3 nnunet-c/diagnostics/e1b_run.py --self-test

--check (outputs under e1b/check/) does three things and stops:
  1. the stored degraded CT of atlas_orbit0003 (source id
     atlas_orbit0003_ubMask_al2_fill), step 9, run as if it were a real thick
     series with k forced to 9 and the iso spacing of the stored test inputs of
     the main evaluation (a file can only equal one built on its own grid),
     compared with the files of the main evaluation; CNISP is run twice (it has
     no seed). The files of the main evaluation it reads are looked up first:
     the run stops before any model step when one is missing;
  2. the same case with the settings of the real pairs (k from the rule, the
     plan's iso spacing), against 1 (only when one of the two is not that of 1);
  3. the two real pairs of the task text with their printout and overlay PNGs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
NNUNET_C = HERE.parent
REPO_ROOT = NNUNET_C.parent
CNISP_DIR = REPO_ROOT / "orbital_shape_prior_st1"
for _p in (str(NNUNET_C), str(HERE), str(NNUNET_C / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from lib import single_stage as ss  # noqa: E402
from lib import stage2_regen as rg  # noqa: E402
from lib import real_pairs as rp  # noqa: E402
from lib import e1b  # noqa: E402

TAG = "[e1b]"
CHUNK = 8                            # pairs per pass of --all: a pass is finished and recorded before the next starts
# The simulated series of --check, "atlas_orbit0003 at step 9" of the decision text. SIM_CASE is that case's source
# id in the main evaluation: its files there are <SIM_CASE>_0000.nii.gz, corr_<SIM_CASE>_step09.nii.gz, ...
SIM_CASE, SIM_STEP, SIM_K = "atlas_orbit0003_ubMask_al2_fill", 9, 9
SIM_UID = "simorbit0003"             # its name here: no '_', no 'atlas_' prefix, no 'step'
STAGE1 = {"dataset_id": 835, "trainer": "nnUNetTrainer", "plan": "nnUNetPlans", "configuration": "3d_fullres",
          "folds": [2], "checkpoint": "checkpoint_final.pth"}          # the task text
STAGE2_FOLD = 0
STAGE2_CHK = "checkpoint_final.pth"
CNISP_CHK = "latest"                 # run_corrector_predict.sh CNISP_CHK; CNISP has no checkpoint_final
STEP_KEYS = {"target_eff_res_increment_mm": 0.5, "max_num_steps_per_case": 30}   # private test yaml: which steps run
ISO_TOL = 1e-5                       # mm: two iso spacings are one (the plan's and the launcher's are 0.023 mm apart)
EDGE_TOL = 1e-3                      # layers: a layer centre "on" a slice centre (NIfTI keeps an affine as float32)
PNG_HALF_MM, PNG_PIXEL_MM = 32.0, 0.25
COLOURS = {1: (0.2, 0.6, 1.0), 2: (1.0, 0.3, 0.3), 3: (0.3, 0.9, 0.3), 4: (1.0, 0.8, 0.2)}


# ── small helpers ────────────────────────────────────────────────────
def say(msg: str = "") -> None:
    print(f"{TAG} {msg}" if msg else "", flush=True)


def file_fact(path: Path) -> Dict:
    path = Path(path)
    if not path.is_file():
        raise ss.Stop(f"missing: {path}")
    return {"path": str(path), "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(path.stat().st_mtime)),
            "sha256": ss.sha256_file(path)}


def sh(cmd: Sequence[str], env: Dict[str, str], log: Path, what: str) -> float:
    """Run a command, its output into ``log``; stop when it fails. -> seconds."""
    log.parent.mkdir(parents=True, exist_ok=True)
    say(f"{what}: {' '.join(str(c) for c in cmd)}")
    say(f"    log: {log}")
    t0 = time.time()
    with open(log, "w") as f:
        res = subprocess.run([str(c) for c in cmd], env=env, stdout=f, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        tail = "".join(open(log, errors="replace").readlines()[-25:])
        raise ss.Stop(f"{what} failed (exit {res.returncode}); the end of {log}:\n{tail}")
    return time.time() - t0


def stage2_command(images: Path, out: Path, dataset_id, configuration: str, trainer: str, plan: str,
                   prevseg: Optional[Path]) -> List[str]:
    """run_regenerate_stage2.sh / run_predict_single_stage.sh, with checkpoint_final.pth."""
    cmd = ["nnUNetv2_predict", "-i", str(images), "-o", str(out), "-d", str(dataset_id), "-c", configuration,
           "-tr", trainer, "-p", plan, "-f", str(STAGE2_FOLD), "-chk", STAGE2_CHK]
    if prevseg is not None:
        cmd += ["-prev_stage_predictions", str(prevseg)]
    return cmd


def reference_command(images: Path, out: Path) -> List[str]:
    """nnunet/run_predict_native.sh (no -chk: nnU-Net's default, checkpoint_final.pth)."""
    return ["nnUNetv2_predict", "-d", str(STAGE1["dataset_id"]), "-c", STAGE1["configuration"], "-p", STAGE1["plan"],
            "-tr", STAGE1["trainer"], "-f", *[str(f) for f in STAGE1["folds"]], "-i", str(images), "-o", str(out)]


def cnisp_command(paths_yaml: Path, train_yaml: Path, test_yaml: Path, model: str, run_tag: str, experiment: str,
                  casefile: Path, iso_dir: Path, iso_mm: float) -> List[str]:
    """run_corrector_predict.sh step 1, with a private paths.yaml, casefile and run tag."""
    return [sys.executable, str(CNISP_DIR / "scripts" / "03_infer.py"), "-p", str(paths_yaml), "-t", str(train_yaml),
            "-c", str(test_yaml), "-m", model, "--checkpoint", CNISP_CHK, "--test-label-source", "nnunet_pred",
            "--run-tag", run_tag, "--experiment", experiment, "--test-casefile", str(casefile),
            "--emit-iso-prelabel-dir", str(iso_dir), "--emit-iso-mm", f"{iso_mm:.7f}"]


def private_test_yaml(main: Dict, world_axis: int) -> Dict:
    """The CNISP test yaml of the main run with the keys that choose WHICH steps
    are run changed, so that the step k of a 0.5 mm fine grid is among them, and
    the slice axis stated (it is ambiguous for 'auto' when the fine slice spacing
    is not above the in-plane voxel size). Nothing of the fit or the decode."""
    out = json.loads(json.dumps(main))
    sweep = dict(out.get("adaptive_step_sweep") or {})
    sweep.update(STEP_KEYS)
    out["adaptive_step_sweep"] = sweep
    out["slice_step_axis"] = int(world_axis)
    return out


def real_unit(pair: Dict, root: Path) -> Dict:
    """A real pair as a unit of work; stops when a series is missing or not .nii.gz."""
    pid = pair["pair_id"]
    u = {"uid": rp.safe_name(pid), "pair_id": pid, "thick": Path(pair["thick_path"]), "thin": Path(pair["thin_path"]),
         "marker": str(Path(pair["thick_path"]).parent) + "/", "root": root}
    for k in ("thick", "thin"):
        if not u[k].is_file():
            raise ss.Stop(f"{pid}: missing {u[k]}")
        if not u[k].name.endswith(".nii.gz"):
            raise ss.Stop(f"{pid}: {u[k]} is not a .nii.gz file; the steps of the main evaluation read .nii.gz")
    if u["uid"].startswith("atlas_"):
        raise ss.Stop(f"{pid}: CNISP reads a case named 'atlas_...' from the folders of the manual labels")
    return u


def unit_files(root: Path, uid: str, with_ref: bool) -> "OrderedDict[str, Path]":
    out = OrderedDict()
    if with_ref:
        out["ref"] = e1b.ref_path(root, uid)
    out["stage1_thick_grid"] = e1b.stage1_thick_path(root, uid)
    for m in e1b.METHODS:
        out[m] = e1b.pred_path(root, m, uid)
    return out


def record_of(path: Path) -> Path:
    return Path(str(path) + ".json")


def unit_decision(u: Dict, chk_sha: Dict[str, str], commit: str, resume: bool, force: bool) -> str:
    files = unit_files(u["root"], u["uid"], bool(u.get("thin")))
    exists, problems = [], []
    for p in files.values():
        exists.append(p.is_file() or record_of(p).is_file())
        rec = ss.load_json(record_of(p)) if record_of(p).is_file() else None
        problems.append(e1b.record_problems(rec, ss.sha256_file(p) if p.is_file() else None, chk_sha, commit))
    d = e1b.decide_unit(exists, problems, resume, force)
    if d == "fail":
        why = next((f"{p}: {'; '.join(w)}" for p, w in zip(files.values(), problems) if w), "")
        raise ss.Stop(f"{u['uid']}: outputs exist under {u['root']} and are not reused"
                      + (f" ({why})" if resume else "") + ". --resume skips a pair whose every output has a "
                      "record matching the current checkpoints and commit; --force computes it again.")
    if d == "run":
        for p in files.values():
            for q in (p, record_of(p)):
                if q.is_file():
                    q.unlink()
    return d


# ── resolution: everything that can fail before the GPU is used ──────
def iso_spacings(plan: Sequence[float], launcher: float, stored: Dict[str, Sequence[float]],
                 models: Dict[str, Sequence[float]]) -> Dict[str, float]:
    """The two iso spacings of a run (decision of 2026-12-30).

    ``iso``: the plan's, for every real pair. ``main``: the one the stored test
    inputs of the main evaluation were built with, for part 1 of --check alone.
    Stops when the plan's spacing is not one number, when a stage-2 model
    predicts with another one (nnU-Net would resample the input again), and
    when the stored inputs have neither the spacing the launcher resolves nor
    the plan's (how the main evaluation was built is then not known)."""
    plan = [float(x) for x in plan]
    if max(plan) - min(plan) > ISO_TOL:
        raise ss.Stop(f"the plan's spacing {plan} is not isotropic: 'the plan's iso spacing' is not one number")
    iso = plan[0]
    other = {k: [float(x) for x in v] for k, v in models.items() if any(abs(float(x) - iso) > ISO_TOL for x in v)}
    if other:
        raise ss.Stop(f"the plan of resolve_target_spacing has {iso:.7f} mm, the plan a stage-2 model predicts with "
                      f"has another spacing: {other}")
    sizes = [float(x) for v in stored.values() for x in v]
    main = next((float(c) for c in (launcher, iso) if sizes and all(abs(x - float(c)) <= ISO_TOL for x in sizes)), None)
    if main is None:
        raise ss.Stop(f"the stored test inputs of the main evaluation have voxel sizes {dict(stored)}: not all the "
                      f"spacing run_corrector_predict.sh resolves now ({float(launcher):.7f}) and not all the plan's "
                      f"({iso:.7f}). Part 1 of --check is compared with these files, so their spacing must be settled "
                      f"first")
    return {"iso": iso, "main": main}


def read_iso_spacings(cfg: Dict, env_b: Dict, env_c: Dict, d1_dir: Path) -> Dict[str, float]:
    """``iso_spacings`` of the files of this machine, printed."""
    import nibabel as nib
    from lib.resample import read_plan_target_spacing, resolve_target_spacing
    plan = [float(x) for x in resolve_target_spacing(cfg)]
    iso_txt = os.environ.get("ISO_MM") or env_c.get("PREDICT_ISO_MM") or ""
    launcher = float(iso_txt) if iso_txt else plan[0]
    models = OrderedDict()
    for name, d in (("C-CRC", rg.model_dir(env_c)), ("U-CRC", rg.model_dir(env_b)), ("D1", Path(d1_dir))):
        if not (d / "plans.json").is_file():
            raise ss.Stop(f"missing: {d / 'plans.json'} (the plan {name} predicts with)")
        try:
            models[name] = read_plan_target_spacing(d / "plans.json", env_b["CONFIGURATION"])
        except KeyError as e:
            raise ss.Stop(f"{e.args[0]}: the spacing {name} predicts with cannot be read")
    cid = ss.case_id(SIM_CASE, SIM_STEP)
    stored = OrderedDict()
    for name, env in (("B", env_b), ("C", env_c)):
        sp = rg.stored_input_dir(env) / "imagesTs" / f"{cid}_0000.nii.gz"
        if not sp.is_file():
            raise ss.Stop(f"no stored test input {sp}: the iso spacing the main evaluation used cannot be read")
        stored[name] = [round(float(v), 7) for v in np.linalg.norm(nib.load(str(sp)).affine[:3, :3], axis=0)]
    two = iso_spacings(plan, launcher, stored, models)
    say(f"iso spacing of the real pairs: {two['iso']:.7f} mm, the plan's (resolve_target_spacing; decision of "
        f"2026-12-30); the plans the stage-2 models predict with: " + ", ".join(f"{k} {v}" for k, v in models.items()))
    say(f"iso spacing of the main evaluation: the stored test inputs of {SIM_CASE} step {SIM_STEP} have "
        + ", ".join(f"{k} {v}" for k, v in stored.items()) + f"; run_corrector_predict.sh resolves {launcher:.7f} "
        f"now (ISO_MM, else predict.iso_mm of corrector.yaml, else the plan). Part 1 of --check runs with "
        f"{two['main']:.7f} mm")
    if abs(two["main"] - two["iso"]) > ISO_TOL:
        say(f"NOTE: the real pairs run with another iso spacing ({two['iso']:.7f}) than the main evaluation "
            f"({two['main']:.7f}); part 2 of --check shows what that changes on the simulated series")
    return two


def resolve(args) -> Dict:
    import yaml
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from lib.config import load_corrector_config
    from lib import prelabel as pre
    commit = ss.git_head()
    if not commit:
        raise ss.Stop(f"{REPO_ROOT} is not a git checkout: the records need the code commit")
    roots = ss.need_env("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results")
    if shutil.which("nnUNetv2_predict") is None:
        raise ss.Stop("nnUNetv2_predict is not on PATH: activate the environment")
    config = args.config or str(NNUNET_C / "configs" / "corrector.yaml")
    env_b, env_c = ss.corrector_env("B", args.config), ss.corrector_env("C", args.config)
    cfg = load_corrector_config(config, caller_file=__file__)
    with open(env_b["NNUNET_CONFIG_YAML"]) as f:
        ncfg = yaml.safe_load(f) or {}
    got = {"dataset_id": int(ncfg.get("dataset_id", -1)), "trainer": ncfg.get("trainer", "nnUNetTrainer"),
           "plan": ncfg.get("plan", "nnUNetPlans"), "configuration": ncfg.get("configuration", "3d_fullres"),
           "folds": [int(x) for x in ncfg["folds"]] if isinstance(ncfg.get("folds"), (list, tuple)) else ncfg.get("folds"),
           "checkpoint": ncfg.get("checkpoint_name", "checkpoint_final.pth")}
    if got != STAGE1:
        raise ss.Stop(f"stage 1 in {env_b['NNUNET_CONFIG_YAML']} is {got}, the task text says {STAGE1}")
    results = Path(roots["nnUNet_results"])
    s1_dir = results / f"Dataset{STAGE1['dataset_id']:03d}_{ncfg.get('dataset_name', '')}" \
        / ss.model_dirname(STAGE1["trainer"], STAGE1["plan"], STAGE1["configuration"])
    model = env_c["CNISP_MODEL_NAME"]
    cn_dir = Path(env_c["CNISP_MODEL_BASEDIR"]) / model
    cn = sorted(cn_dir.glob("checkpoint_*.pth"), key=lambda p: int(p.stem.split("_")[-1]))
    if not cn:
        raise ss.Stop(f"no checkpoint_*.pth in {cn_dir} (CNISP, --checkpoint {CNISP_CHK})")
    paths_yaml = CNISP_DIR / "configs" / "paths.yaml"
    with open(paths_yaml) as f:
        cn_paths = yaml.safe_load(f) or {}
    if Path(str(cn_paths.get("model_basedir", ""))).resolve() != Path(env_c["CNISP_MODEL_BASEDIR"]).resolve():
        raise ss.Stop(f"{paths_yaml} has model_basedir {cn_paths.get('model_basedir')!r}, corrector_env.py prints "
                      f"{env_c['CNISP_MODEL_BASEDIR']!r}: which CNISP model the main run used is not clear")
    test_yaml = CNISP_DIR / "configs" / env_c["CNISP_TEST_YAML"]
    with open(test_yaml) as f:
        test_cfg = yaml.safe_load(f) or {}
    d1_dir = results / ss.dataset_dirname(env_b) / ss.model_dirname(ss.S_TRAINER, ss.S_PLAN_NAME, env_b["CONFIGURATION"])
    say("checkpoints (path, mtime, sha256):")
    chk = OrderedDict()
    for name, p in (("stage1", s1_dir / f"fold_{STAGE1['folds'][0]}" / STAGE1["checkpoint"]),
                    ("cnisp", cn[-1]),
                    ("c_crc", rg.model_dir(env_c) / f"fold_{STAGE2_FOLD}" / STAGE2_CHK),
                    ("u_crc", rg.model_dir(env_b) / f"fold_{STAGE2_FOLD}" / STAGE2_CHK),
                    ("d1", d1_dir / f"fold_{STAGE2_FOLD}" / ss.S_CHK)):
        chk[name] = file_fact(p)
        say(f"    {name:<7} {chk[name]['path']}  {chk[name]['mtime']}  {chk[name]['sha256'][:16]}..")
    # the iso spacing (decision of 2026-12-30): the plan's for the real pairs; the one of the stored test inputs of
    # the main evaluation only for part 1 of --check, which is compared with those files
    two = read_iso_spacings(cfg, env_b, env_c, d1_dir)
    iso, main_iso = two["iso"], two["main"]
    sub_env = dict(os.environ)
    sub_env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sub_env["nnUNet_compile"] = "f"
    sub_env.pop("CNISP_BUGGY_NATIVE_MAPPING", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["nnUNet_compile"] = "f"
    return {"env_b": env_b, "env_c": env_c, "cfg": cfg, "ncfg": ncfg, "pre": pre, "iso": iso, "main_iso": main_iso,
            "checkpoints": chk, "chk_sha": {k: v["sha256"] for k, v in chk.items()}, "commit": commit,
            "labels": e1b.labels(), "sub_env": sub_env, "cnisp_model": model, "cnisp_paths": cn_paths,
            "cnisp_paths_yaml": paths_yaml, "cnisp_train_yaml": CNISP_DIR / "configs" / env_c["CNISP_TRAIN_YAML"],
            "cnisp_test_yaml": test_yaml, "cnisp_test_cfg": test_cfg, "experiment": cfg["experiment"],
            "d1_dataset": env_b["CTRL_DATASET_ID"], "times": OrderedDict(), "failed": OrderedDict()}


def main_files(R: Dict) -> Dict:
    """The files of the main evaluation that part 1 of --check reads for the
    simulated case, each named by the code that wrote or read it there. Stops
    with every missing one, before anything is computed.

    -> {degraded_ct, stage1_native, b_image, b_prior, u_crc, c_crc, d1, index:
    Path; cnisp_entry, b_entry: the entry of the paper's index for this case and
    step (lib.stage2_regen.arm_pairs), or None; cnisp_built_on: the CNISP mask
    control C is built on, or None with the reason in cnisp_built_on_why (the
    report names this file and compares with nothing in it: it does not stop
    the run)}."""
    pre, cfg = R["pre"], R["cfg"]
    cid = ss.case_id(SIM_CASE, SIM_STEP)
    sb = rg.stored_input_dir(R["env_b"])
    want = OrderedDict()                 # key -> (what it is, where it may be: the first that exists is read)
    want["degraded_ct"] = ("the stored degraded CT", [pre.degraded_ct_path(cfg, SIM_CASE, SIM_STEP)])
    want["stage1_native"] = ("the stage-1 mask on the native grid", [pre._b_prelabel_path(cfg, SIM_CASE, SIM_STEP)])
    want["b_image"] = ("control B's stored CT channel", [sb / "imagesTs" / f"{cid}_0000.nii.gz"])
    want["b_prior"] = ("control B's stored prior", [sb / "prevsegTs" / f"{cid}.nii.gz"])
    for m, env in (("u_crc", R["env_b"]), ("c_crc", R["env_c"])):
        want[m] = (f"the {e1b.METHODS[m]} prediction", [rg.new_pred_dir(env, STAGE2_FOLD, "all") / f"{cid}.nii.gz",
                                                        rg.old_pred_dir(env, STAGE2_FOLD) / f"{cid}.nii.gz"])
    want["d1"] = (f"the {e1b.METHODS['d1']} prediction",
                  [Path(ss.run_names(STAGE2_FOLD, "all")["S_PRED_DIR"]) / f"{cid}.nii.gz"])
    want["index"] = ("the paper's index", [ss.PAPER_MASK_INDEX])
    out: Dict = {"cnisp_built_on": None, "cnisp_built_on_why": None, "cnisp_entry": None, "b_entry": None}
    missing = []
    try:
        built_on = Path(pre._c_prelabel_path(cfg, SIM_CASE, SIM_STEP))
        out["cnisp_built_on"] = built_on if built_on.is_file() else None
        out["cnisp_built_on_why"] = None if built_on.is_file() else f"no file {built_on}"
    except (FileNotFoundError, KeyError) as e:      # no manifest of that step, or the case is not in it
        out["cnisp_built_on_why"] = str(e.args[0] if e.args else e)
    for key, (what, places) in want.items():
        out[key] = next((Path(p) for p in places if Path(p).is_file()), None)
        if out[key] is None:
            missing.append(f"{what}: " + ", nor ".join(str(p) for p in places))
    if out["index"] is not None:
        index = ss.load_json(out["index"])
        for key, arm in (("cnisp_entry", rg.arm_labels()["ARM_CNISP"]), ("b_entry", rg.arm_of("B"))):
            out[key] = {(p["case"], p["step"]): p for p in rg.arm_pairs(index, arm)}.get((SIM_CASE, SIM_STEP))
        e = out["cnisp_entry"]
        if e is not None and not Path(e["pred_path"]).is_file():
            missing.append(f"the file of the paper's {e['entry']['arm']!r} arm: {e['pred_path']}")
    if missing:
        raise ss.Stop(f"part 1 of --check compares with the files of the main evaluation of {SIM_CASE}, step "
                      f"{SIM_STEP}; {len(missing)} of them {'is' if len(missing) == 1 else 'are'} not there (nothing "
                      f"was computed):\n    " + "\n    ".join(missing))
    say(f"files of the main evaluation that part 1 of --check reads ({SIM_CASE}, step {SIM_STEP}):")
    for key, (what, _) in want.items():
        say(f"    {what}: {out[key]}")
    say(f"    the CNISP mask control C is built on (named in the report, compared with nothing): "
        f"{out['cnisp_built_on'] or 'not found: ' + out['cnisp_built_on_why']}")
    return out


def add_time(R: Dict, step: str, seconds: float) -> None:
    R["times"][step] = R["times"].get(step, 0.0) + seconds


def fail(R: Dict, u: Dict, why: str) -> None:
    R["failed"][u["uid"]] = why
    u["failed"] = why
    say(f"FAILED {u['uid']}: {why}")


def alive(units: Sequence[Dict]) -> List[Dict]:
    return [u for u in units if not u.get("failed")]


# ── the phases of one pass ───────────────────────────────────────────
def phase_reference(R: Dict, units: Sequence[Dict], work: Path) -> None:
    todo = [u for u in alive(units) if u.get("thin")]
    if not todo:
        return
    links, out = work / "ref_in", work / "ref_out"
    links.mkdir(parents=True)
    for u in todo:
        os.symlink(u["thin"], links / f"{u['uid']}_0000.nii.gz")
    add_time(R, "reference: stage 1 on the thin series",
             sh(reference_command(links, out), R["sub_env"], work / "logs" / "reference.log", "reference"))
    for u in todo:
        p = out / f"{u['uid']}.nii.gz"
        if not p.is_file():
            fail(R, u, f"nnUNetv2_predict wrote no {p}")
            continue
        u["tmp"]["ref"] = p


def phase_stage1(R: Dict, units: Sequence[Dict], work: Path) -> None:
    import nibabel as nib
    for u in units:
        u["tmp"]["stage1_thick_grid"] = work / "stage1" / "thick_grid" / f"{u['uid']}.nii.gz"
        u["tmp"]["nnunet"] = work / "stage1" / "fine_grid" / f"{u['uid']}.nii.gz"
    todo = [u for u in alive(units) if not u.get("stage1_from")]
    if todo:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from nnunet.lib import predictor as P
        from nnunet.lib.native_resample import resample_plan_to_native
        t0 = time.time()
        cfg = dict(R["ncfg"])
        predictor, torch, convert_fn, rw = P.init_predictor(cfg)
        tf = list(predictor.plans_manager.transpose_forward)
        add_time(R, "stage 1: loading the model", time.time() - t0)
        for u in todo:
            try:
                t0 = time.time()
                thick = nib.load(str(u["thick"]))
                g = e1b.fine_grid(thick.shape, thick.affine, u.get("forced_k"))
                logits, props = P.predict_logits(predictor, torch, Path(u["thick"]))
                seg = P.segmentation_from_logits(convert_fn, predictor, logits.clone(), props)
                if tuple(seg.shape) != tuple(int(x) for x in props["shape_before_cropping"]):
                    fail(R, u, f"the thick-grid mask has shape {seg.shape}, the series as read "
                               f"{props['shape_before_cropping']}")
                    continue
                dst_t, dst_f = u["tmp"]["stage1_thick_grid"], u["tmp"]["nnunet"]
                for d in (dst_t, dst_f):
                    d.parent.mkdir(parents=True, exist_ok=True)
                rw.write_seg(seg.astype(np.uint8), str(dst_t), props)
                t_img = nib.load(str(dst_t))
                if tuple(t_img.shape[:3]) != tuple(thick.shape[:3]) or not np.allclose(t_img.affine, thick.affine, atol=1e-3):
                    fail(R, u, "nnU-Net's export on the thick grid does not have the grid nibabel reads from the series")
                    continue
                plan = np.asarray(logits.argmax(0).cpu().numpy()).astype(np.uint8)
                fine = resample_plan_to_native(plan, tf, P.detect_io2nib(rw, u["thick"]), props["bbox_used_for_cropping"],
                                               np.asarray(thick.affine, dtype=np.float64), g["shape"], g["affine"])
                if tuple(fine.shape) != tuple(g["shape"]):
                    fail(R, u, f"the fine-grid mask has shape {fine.shape}, not {g['shape']}")
                    continue
                nib.save(nib.Nifti1Image(fine, g["affine"]), str(dst_f))
                u["grid"] = g
                u["times"]["stage 1 on the thick series (thick-grid export + fine-grid mask)"] = time.time() - t0
                say(f"stage 1 {u['uid']}: slice spacing {g['thick_mm']:.4f} mm, k {g['k']}, fine spacing "
                    f"{g['fine_mm']:.4f} mm, fine grid {g['shape']}  ({time.time() - t0:.0f} s)")
            except ss.Stop:
                raise
            except (Exception, SystemExit) as e:  # noqa: BLE001   (this series' failure; the others go on)
                fail(R, u, f"stage 1: {type(e).__name__}: {e}")
        del predictor
        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    by_uid = {u["uid"]: u for u in units}
    for u in alive(units):
        src = by_uid.get(u.get("stage1_from") or "")
        if src is None:
            continue
        if src.get("failed"):
            fail(R, u, f"its stage-1 masks are those of {src['uid']}, which failed")
            continue
        for key in ("stage1_thick_grid", "nnunet"):
            u["tmp"][key].parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src["tmp"][key], u["tmp"][key])
        u["grid"] = src["grid"]


def cnisp_group(sim: bool, k: int, main_steps: Sequence[int], world_axis: int) -> str:
    """Which CNISP test yaml a series runs with: the main one unchanged when the
    series is the simulated one and its step is in the main step list."""
    return "main_yaml" if (sim and int(k) in [int(x) for x in main_steps]) else f"private_yaml_axis{int(world_axis)}"


SWEEP_KEYS = ("target_eff_res_increment_mm", "max_num_steps_per_case", "max_eff_resolution_mm")


def align_job(job_path: str) -> int:
    """A process of its own (CNISP's ``engine`` package and nnunet-c's have one
    name, so the patch writer and the test-set builder cannot share a process):
    the canonical per-eye patches of the two stage-1 masks of every series, by
    scripts/align_corrector_data.py::_align_and_write (align_single_case and the
    save of nnunet/build_dataset835_{canonical,sparse}_patches.py), with the
    source strings of those two builders."""
    import align_corrector_data as acd
    from data_prep.canonical_align import infer_patch_size_mm
    from diagnostics.resolution_sweep import adaptive_steps_for_case
    job = ss.load_json(job_path)
    paths, exp = job["cnisp_paths"], job["experiment"]
    patch_mm = float(infer_patch_size_mm(Path(paths["aligned_dir"]) / "metadata"))
    dense_l = paths.get("labels_dataset835_dirname", "labels_dataset835")
    dense_m = paths.get("metadata_dataset835_dirname", "metadata_dataset835")
    step_l = acd.exp_step_prefix(paths.get("labels_dataset835_step_prefix", "labels_dataset835_step_"), exp)
    step_m = step_l.replace("labels_dataset835", "metadata_dataset835", 1)
    out = {"patch_size_mm": patch_mm, "units": {}}
    for u in job["units"]:
        res = {}
        out["units"][u["uid"]] = res
        main_steps = adaptive_steps_for_case(u["fine_mm"], **{k: job["main_sweep"][k] for k in SWEEP_KEYS
                                                                if k in job["main_sweep"]})
        res["group"] = cnisp_group(u["sim"], u["k"], main_steps, u["world_axis"])
        sweep = job["main_sweep"] if res["group"] == "main_yaml" else job["private_sweep"]
        res["steps"] = [int(x) for x in adaptive_steps_for_case(u["fine_mm"], **{k: sweep[k] for k in SWEEP_KEYS
                                                                                   if k in sweep})]
        if int(u["k"]) not in res["steps"]:
            res["error"] = f"CNISP's step list for a fine spacing of {u['fine_mm']:.4f} mm is {res['steps']}: no step {u['k']}"
            continue
        tag = f"{int(u['k']):02d}"
        aligned = Path(job["root"]) / res["group"] / "aligned"
        try:
            dense = acd._align_and_write(Path(u["fine"]), u["uid"], "dataset835", patch_mm,
                                         aligned / dense_l, aligned / dense_m)
            obs = acd._align_and_write(Path(u["thick_grid"]), u["uid"], f"dataset835_step_{tag}", patch_mm,
                                       aligned / f"{step_l}{tag}", aligned / f"{step_m}{tag}")
        except Exception as e:  # noqa: BLE001   (recorded as this series' failure, printed by the caller)
            res["error"] = f"CNISP's canonical alignment of a stage-1 mask: {type(e).__name__}: {e}"
            continue
        eyes = sorted(set(dense) & set(obs))
        res.update({"dense": sorted(dense), "obs": sorted(obs), "eyes": eyes})
        if not eyes:
            res["error"] = f"no eye in both stage-1 masks (fine grid: {sorted(dense)}, thick grid: {sorted(obs)})"
            continue
        for cn in eyes:
            for f in (aligned / dense_l / f"{cn}.nii.gz", aligned / dense_m / f"{cn}.json",
                      aligned / f"{step_l}{tag}" / f"{cn}.nii.gz", aligned / f"{step_m}{tag}" / f"{cn}.json"):
                if not f.is_file():
                    raise ss.Stop(f"{f} was not written (without the observed metadata the mask is placed by "
                                  f"the wrong crop without an error)")
    with open(job["result"], "w") as f:
        json.dump(out, f, indent=1)
    return 0


def phase_cnisp(R: Dict, units: Sequence[Dict], work: Path) -> None:
    import nibabel as nib
    import yaml
    us_all = alive(units)
    if not us_all:
        return
    base = work / "cnisp"
    base.mkdir(parents=True)
    main_sweep = R["cnisp_test_cfg"].get("adaptive_step_sweep") or {}
    private_sweep = private_test_yaml(R["cnisp_test_cfg"], 2)["adaptive_step_sweep"]
    job = {"cnisp_paths": R["cnisp_paths"], "experiment": R["experiment"], "main_sweep": main_sweep,
           "private_sweep": private_sweep, "root": str(base), "result": str(base / "align_result.json"),
           "units": [{"uid": u["uid"], "fine": str(u["tmp"]["nnunet"]), "thick_grid": str(u["tmp"]["stage1_thick_grid"]),
                      "k": u["grid"]["k"], "fine_mm": u["grid"]["fine_mm"], "world_axis": u["grid"]["world_axis"],
                      "sim": bool(u.get("sim"))} for u in us_all]}
    with open(base / "align_job.json", "w") as f:
        json.dump(job, f, indent=1)
    add_time(R, "CNISP: canonical patches of the stage-1 masks",
             sh([sys.executable, str(Path(__file__).resolve()), "--align-job", str(base / "align_job.json")],
                R["sub_env"], work / "logs" / "cnisp_align.log", "CNISP patches"))
    ar = ss.load_json(base / "align_result.json")
    say(f"CNISP patch size {ar['patch_size_mm']:g} mm (from the metadata of the trained model's patches)")
    groups: "OrderedDict[str, List[Dict]]" = OrderedDict()
    for u in us_all:
        res = ar["units"][u["uid"]]
        u["cnisp_yaml"] = res["group"]
        u["cnisp_eyes"] = {"fine-grid mask": res.get("dense"), "thick-grid mask": res.get("obs"), "run": res.get("eyes")}
        if res.get("error"):
            fail(R, u, res["error"])
            continue
        groups.setdefault(res["group"], []).append(u)
    for name, us in groups.items():
        root = base / name
        aligned, out_base, iso_dir = root / "aligned", root / "out", root / "iso"
        if name == "main_yaml":
            test_yaml = R["cnisp_test_yaml"]
        else:
            test_yaml = root / "test.yaml"
            with open(test_yaml, "w") as f:
                yaml.safe_dump(private_test_yaml(R["cnisp_test_cfg"], us[0]["grid"]["world_axis"]), f, sort_keys=False)
        paths = dict(R["cnisp_paths"])
        paths.update({"aligned_dir": str(aligned), "output_basedir": str(out_base), "casefiles_dir": str(root)})
        with open(root / "paths.yaml", "w") as f:
            yaml.safe_dump(paths, f, sort_keys=False)
        cases = [cn for u in us for cn in ar["units"][u["uid"]]["eyes"]]
        casefile = root / "cases.txt"
        casefile.write_text("".join(c + "\n" for c in cases))
        run_tag = f"e1b_{name}"
        env = dict(R["sub_env"])
        env["PYTHONPATH"] = f"{CNISP_DIR}:{REPO_ROOT}:" + env.get("PYTHONPATH", "")
        log = work / "logs" / f"cnisp_{name}.log"
        dt = sh(cnisp_command(root / "paths.yaml", R["cnisp_train_yaml"], test_yaml, R["cnisp_model"], run_tag,
                              R["experiment"], casefile, iso_dir, us[0]["iso"]), env, log, f"CNISP ({name})")
        add_time(R, f"CNISP 03_infer ({name}, {len(us)} series, {len(cases)} eyes)", dt)
        text = open(log, errors="replace").read()
        loaded = [ln.split("Loading checkpoint:", 1)[1].strip() for ln in text.splitlines() if "Loading checkpoint:" in ln]
        if loaded and any(Path(x).resolve() != Path(R["checkpoints"]["cnisp"]["path"]).resolve() for x in loaded):
            raise ss.Stop(f"CNISP loaded {sorted(set(loaded))}, the record names {R['checkpoints']['cnisp']['path']}")
        R["cnisp_checkpoint_in_log"] = bool(loaded) or R.get("cnisp_checkpoint_in_log", False)
        if "Device: cpu" in text or "device: cpu" in text:
            raise ss.Stop(f"CNISP ran on the CPU ({log})")
        run_dir = out_base / R["cnisp_model"] / "runs" / R["experiment"] / run_tag
        for u in us:
            tag = f"{u['grid']['k']:02d}"
            masks = {}
            for what, d in (("native", run_dir / f"native_space_step_{tag}"), ("iso", iso_dir / f"native_space_step_{tag}")):
                mf = d / "manifest.json"
                name_ = (ss.load_json(mf).get("by_source_id") or {}).get(u["uid"]) if mf.is_file() else None
                if not name_ or not (d / name_).is_file():
                    fail(R, u, f"CNISP wrote no {what} mask for step {tag} ({mf}); see {log}")
                    break
                masks[what] = d / name_
            if u.get("failed"):
                continue
            img = nib.load(str(masks["native"]))
            g = u["grid"]
            if tuple(img.shape[:3]) != tuple(g["shape"]) or not np.allclose(img.affine, g["affine"], atol=1e-3):
                fail(R, u, "the CNISP mask of the dense path is not on the fine grid")
                continue
            u["tmp"]["cnisp"], u["tmp"]["cnisp_iso"] = masks["native"], masks["iso"]
            u["times"]["CNISP (shared 03_infer call)"] = dt


def phase_stage2_inputs(R: Dict, units: Sequence[Dict], work: Path) -> None:
    import nibabel as nib
    import build_corrector_testset as bt
    images, pb, pc, stage = work / "s2" / "imagesTs", work / "s2" / "prevsegTs_B", work / "s2" / "prevsegTs_C", \
        work / "s2" / "remapped"
    for d in (images, pb, pc):
        d.mkdir(parents=True, exist_ok=True)
    for u in alive(units):
        try:
            t0 = time.time()
            uid = u["uid"]
            thick = nib.load(str(u["thick"]))
            ref_grid = bt.build_reference_grid(thick, [u["iso"]] * 3)
            bt._ch.assemble_inference_case(
                case_id=uid, ct_path=Path(u["thick"]), target_spacing=None, n_channels=1, structures=bt.STRUCTS,
                images_dir=images, experiment=R["experiment"], ref_grid=ref_grid,
                degraded_marker=u.get("marker"), allow_dense_ct=False)
            tgt_shape, tgt_aff = ref_grid
            for prior_dir, info in ((pb, {"path": u["tmp"]["nnunet"], "scheme": "nnunet"}),
                                    (pc, {"path": u["tmp"]["cnisp_iso"], "scheme": None})):
                pre_nn = bt._nn_prelabel(info, uid, stage)
                # the four lines of build_corrector_testset.py (cascade branch): the prior, order 0, on the CT's grid
                pre_rs = bt._rs.resample_to_grid(nib.load(str(pre_nn)), tgt_shape, tgt_aff, order=0)
                pre_arr = np.asanyarray(pre_rs.dataobj).astype(np.uint8)
                e1b.assert_scheme(pre_arr, f"the prior of {uid} from {info['path']}", R["labels"])
                nib.save(nib.Nifti1Image(pre_arr, np.asarray(tgt_aff)), str(prior_dir / f"{uid}.nii.gz"))
            u["s2"] = {"image": images / f"{uid}_0000.nii.gz", "prior_b": pb / f"{uid}.nii.gz",
                       "prior_c": pc / f"{uid}.nii.gz"}
            u["ends"] = e1b.grid_ends(thick.shape, thick.affine, tgt_shape, np.asarray(tgt_aff))
            u["times"]["stage-2 input (CT channel, priors of B and C)"] = time.time() - t0
        except Exception as e:  # noqa: BLE001   (this series' failure; the others go on)
            fail(R, u, f"stage-2 input: {type(e).__name__}: {e}")
            for q in (images / f"{u['uid']}_0000.nii.gz", pb / f"{u['uid']}.nii.gz", pc / f"{u['uid']}.nii.gz"):
                if q.is_file():             # nnUNetv2_predict takes every image of the folder: none of a failed series
                    q.unlink()
    R["s2_dirs"] = {"images": images, "pb": pb, "pc": pc}


def phase_stage2_predict(R: Dict, units: Sequence[Dict], work: Path) -> None:
    us = alive(units)
    if not us:
        return
    d = R["s2_dirs"]
    eb, ec = R["env_b"], R["env_c"]
    for method, cmd in (
            ("c_crc", stage2_command(d["images"], work / "out_c_crc", ec["CTRL_DATASET_ID"], ec["CONFIGURATION"],
                                     ec["CORRECTOR_TRAINER"], rg.PLAN_NAME, d["pc"])),
            ("u_crc", stage2_command(d["images"], work / "out_u_crc", eb["CTRL_DATASET_ID"], eb["CONFIGURATION"],
                                     eb["CORRECTOR_TRAINER"], rg.PLAN_NAME, d["pb"])),
            ("d1", stage2_command(d["images"], work / "out_d1", R["d1_dataset"], eb["CONFIGURATION"],
                                  ss.S_TRAINER, ss.S_PLAN_NAME, None))):
        dt = sh(cmd, R["sub_env"], work / "logs" / f"{method}.log", e1b.METHODS[method])
        add_time(R, f"{e1b.METHODS[method]}: nnUNetv2_predict ({len(us)} series)", dt)
        for u in us:
            p = work / f"out_{method}" / f"{u['uid']}.nii.gz"
            if not p.is_file():
                fail(R, u, f"nnUNetv2_predict wrote no {p}")
            else:
                u["tmp"][method] = p


def finalize(R: Dict, units: Sequence[Dict]) -> None:
    """Copy the outputs of a finished series to their places (bytes, no re-save)
    and write the records. Until here nothing of a series is outside the work
    folder: an interrupted or failed series leaves no output."""
    import nibabel as nib
    for u in alive(units):
        g = u["grid"]
        for key in u["files"]:
            u["files"][key].parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(u["tmp"][key], u["files"][key])
        for key, path in u["files"].items():
            arr = np.asanyarray(nib.load(str(path)).dataobj)
            e1b.assert_scheme(arr, str(path), R["labels"])
            used = {"ref": ["stage1"], "stage1_thick_grid": ["stage1"], "nnunet": ["stage1"], "cnisp": ["stage1", "cnisp"],
                    "c_crc": ["stage1", "cnisp", "c_crc"], "u_crc": ["stage1", "u_crc"], "d1": ["d1"]}[key]
            rec = {"file": str(path), "sha256": ss.sha256_file(path), "output": key, "uid": u["uid"],
                   "code_commit": R["commit"], "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                   "checkpoints": R["checkpoints"], "checkpoints_used": used,
                   "inputs": {"thick_series": str(u["thick"]), "thin_series": str(u.get("thin") or ""),
                              "stage1_thick_grid": str(u["files"]["stage1_thick_grid"]),
                              "stage1_fine_grid": str(u["files"]["nnunet"])},
                   "labels": dict(R["labels"]), "iso_mm": u["iso"],
                   "fine_grid": {"k": g["k"], "forced_k": u.get("forced_k"), "thick_slice_mm": g["thick_mm"],
                                 "virtual_slice_mm": g["fine_mm"], "shape": list(g["shape"]),
                                 "rule": f"k = the integer nearest to slice spacing / {e1b.FINE_TARGET_MM} mm, a half "
                                         f"rounds up; (N - 1) k + 1 slices; first and last centre on the thick series'"},
                   "expected_prior_offset_mm": e1b.expected_prior_offset(g["fine_mm"], u["iso"]),
                   "stage2_grid": u["ends"], "cnisp": {"checkpoint": CNISP_CHK, "test_yaml": u.get("cnisp_yaml"),
                                                       "eyes": u.get("cnisp_eyes"), "seed": None},
                   "nnUNet_compile": "f"}
            with open(record_of(path), "w") as f:
                json.dump(rec, f, indent=1)


def run_pass(R: Dict, units: List[Dict], work: Path, iso: Optional[float] = None) -> None:
    """``iso``: the iso spacing of every series of this pass (one 03_infer call
    emits one); the real pairs' unless given."""
    work.mkdir(parents=True)
    R["work"] = work
    for u in units:
        u["files"] = unit_files(u["root"], u["uid"], bool(u.get("thin")))
        u["tmp"], u["times"] = {}, OrderedDict()
        u["iso"] = float(R["iso"] if iso is None else iso)
    phase_reference(R, units, work)
    phase_stage1(R, units, work)
    phase_cnisp(R, units, work)
    phase_stage2_inputs(R, units, work)
    phase_stage2_predict(R, units, work)
    finalize(R, units)


# ── reading the outputs: volumes, centroids, B6 ──────────────────────
def load(path):
    import nibabel as nib
    img = nib.load(str(path))
    return np.asanyarray(img.dataobj), np.asarray(img.affine, dtype=float)


def centroid_check(R: Dict, u: Dict) -> List[List]:
    """Globe centroid of every method against the stage-1 thick-grid prediction."""
    lab = R["labels"]
    t_arr, t_aff = load(u["files"]["stage1_thick_grid"])
    base = e1b.globe_centroids(t_arr, t_aff, lab["Globe"])
    rows, worst = [], 0.0
    for m in e1b.METHODS:
        arr, aff = load(u["files"][m])
        got = e1b.match_globes(base, e1b.globe_centroids(arr, aff, lab["Globe"]))
        d = [x["distance_mm"] for x in got]
        ok = bool(d) and all(v == v and v <= e1b.CENTROID_MAX_MM for v in d)
        worst = max([worst] + [v for v in d if v == v])
        rows.append([e1b.METHODS[m], len(base), ", ".join(f"{v:.3f}" for v in d) or "-", "ok" if ok else "FAIL"])
    u["centroid_ok"] = all(r[3] == "ok" for r in rows)
    u["centroid_worst_mm"] = worst
    return rows


def volume_rows(R: Dict, u: Dict) -> List[List]:
    lab = R["labels"]
    ref = e1b.volumes_ml(*load(u["files"]["ref"]), lab) if "ref" in u["files"] else None
    rows = []
    for key in (["ref"] if ref else []) + ["stage1_thick_grid"] + list(e1b.METHODS):
        v = e1b.volumes_ml(*load(u["files"][key]), lab)
        name = {"ref": "reference (thin)", "stage1_thick_grid": "stage 1, thick grid"}.get(key) or e1b.METHODS[key]
        rows.append([name] + [f"{v[s]:.3f}" for s in lab])
    return rows


def b6_check(R: Dict, u: Dict, out_dir: Path) -> Optional[Dict]:
    """A moved pair: reference against the stage-1 thick-grid prediction, before and after B6's move."""
    import nibabel as nib
    import e1b_metrics as em
    import real_pairs_alignment as alignment
    rec_p = alignment.record_path(u["pair_id"], out_dir / rp.ALIGN_DIR.name)
    if not rec_p.is_file():
        raise ss.Stop(f"{u['pair_id']}: no B6 record {rec_p}")
    rec = ss.load_json(rec_p)
    u["moved"] = e1b.b6_moved(rec)
    if u["moved"] is None:
        raise ss.Stop(f"{u['pair_id']}: its B6 record {rec_p} holds no reading ({rec.get('error') or rec.get('status')})")
    u["M"] = e1b.b6_matrix(rec) if u["moved"] else None
    if not u["moved"]:
        return None
    lab = R["labels"]
    ref_img = nib.load(str(u["files"]["ref"]))
    t_arr, t_aff = load(u["files"]["stage1_thick_grid"])
    gt = e1b.globe_centroids(t_arr, t_aff, lab["Globe"])
    gr = e1b.globe_centroids(np.asanyarray(ref_img.dataobj), ref_img.affine, lab["Globe"])
    out = {}
    tmp = R["work"]
    for name, M in (("before", None), ("after", u["M"])):
        d = [x["distance_mm"] for x in e1b.match_globes(gt, gr, M)]
        dice = em.dice_of(u["files"]["stage1_thick_grid"], ref_img, M, tmp, f"{u['uid']}__b6_{name}")
        out[name] = {"centroid_mm": d, "dice": dice, "macro": float(np.mean(list(dice.values())))}
    da, db = out["after"]["centroid_mm"], out["before"]["centroid_mm"]      # empty when stage 1 found no globe
    out["improves"] = bool(da and db and out["after"]["macro"] > out["before"]["macro"] and np.nanmax(da) < np.nanmax(db))
    return out


def prior_offset(R: Dict, u: Dict) -> Dict:
    import cnisp_prior_offset as cpo
    c, ca = load(u["s2"]["prior_c"])
    n, na = load(u["files"]["cnisp"])
    b, ba = load(u["s2"]["prior_b"])
    return cpo.measure((c > 0, ca), (n > 0, na), (b > 0, ba), u["grid"]["world_axis"])


def fmt_mm(v: Optional[float]) -> str:
    """An offset of prior_offset: None when one of its two masks is empty."""
    return "not measured (a mask is empty)" if v is None else f"{v:+.3f} mm"


# ── overlay PNGs (display only: nearest-neighbour samples on world-aligned planes) ──
def plane_points(centre, fixed_axis: int, half: float = PNG_HALF_MM, pixel: float = PNG_PIXEL_MM):
    n = int(round(2 * half / pixel)) + 1
    t = np.linspace(-half, half, n)
    a, b = [ax for ax in range(3) if ax != fixed_axis]
    pts = np.zeros((n, n, 3)) + np.asarray(centre, dtype=float)
    pts[..., a] += t[None, :]
    pts[..., b] += t[::-1, None]                    # up on the page = +world
    return pts


def sample(arr, affine, pts, fill=0.0):
    """Value of the voxel that holds each world point (nearest centre); ``fill`` outside the image."""
    ijk = np.rint((pts - affine[:3, 3]) @ np.linalg.inv(affine[:3, :3]).T).astype(int)
    inside = np.all((ijk >= 0) & (ijk < np.array(arr.shape[:3])), axis=-1)
    out = np.full(pts.shape[:2], fill, dtype=float)
    idx = ijk[inside]
    out[inside] = arr[idx[:, 0], idx[:, 1], idx[:, 2]]
    return out


def overlay_png(R: Dict, u: Dict, png_dir: Path) -> List[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lab = R["labels"]
    ct, ct_aff = load(u["thick"])
    ref, ref_aff = load(u["files"]["ref"])
    if u.get("M") is not None:
        ref_aff = e1b.moved_affine(ref_aff, u["M"])
    t_arr, t_aff = load(u["files"]["stage1_thick_grid"])
    rows = [("thick series", None)] + [(e1b.METHODS[m], load(u["files"][m])) for m in e1b.METHODS]
    out = []
    names = {0: "sagittal", 1: "coronal", 2: "axial"}
    for gi, g in enumerate(e1b.globe_centroids(t_arr, t_aff, lab["Globe"]), 1):
        fig, axes = plt.subplots(len(rows), 3, figsize=(12, 4 * len(rows)))
        for ri, (title, mask) in enumerate(rows):
            for ci, fixed in enumerate((2, 1, 0)):
                pts = plane_points(g["centroid"], fixed)
                ax = axes[ri][ci]
                ax.imshow(np.clip(sample(ct, ct_aff, pts, -1000.0), -200, 400), cmap="gray", vmin=-200, vmax=400)
                if mask is not None:
                    m = sample(mask[0], mask[1], pts)
                    rgba = np.zeros(m.shape + (4,))
                    for v, col in COLOURS.items():
                        rgba[m == v] = (*col, 0.45)
                    ax.imshow(rgba)
                r = sample(ref, ref_aff, pts)
                for v in lab.values():
                    if np.any(r == v):
                        ax.contour((r == v).astype(float), levels=[0.5], colors=[COLOURS[v]], linewidths=1.0)
                ax.set_title(f"{title} | {names[fixed]}", fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(f"{u['pair_id']} globe {gi}: reference outline (lines"
                     + (", moved by B6" if u.get("M") is not None else "") + ") over the thick series and over each "
                     f"method's mask (filled); {2 * PNG_HALF_MM:.0f} mm, slice spacing {u['grid']['thick_mm']:.2f} mm",
                     fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        p = png_dir / f"{u['uid']}_globe{gi}.png"
        png_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(p), dpi=110)
        plt.close(fig)
        out.append(p)
    return out


# ── --check ──────────────────────────────────────────────────────────
def weights_equal(a: Path, b: Path) -> Optional[bool]:
    import torch
    if not (a.is_file() and b.is_file()):
        return None
    x = torch.load(str(a), map_location="cpu", weights_only=False)["network_weights"]
    y = torch.load(str(b), map_location="cpu", weights_only=False)["network_weights"]
    return set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x)


def dice_files(pred: Path, other: Path, other_scheme: str = "nnunet", other_offset: int = 0) -> "OrderedDict[str, float]":
    """Dice per structure, ``pred`` (nnU-Net scheme) mapped onto the grid of ``other`` by the main evaluation's code."""
    metrics = ss.import_evaluation("metrics")
    rows = metrics.compute_case_metrics(str(pred), str(other), "nnunet", other_scheme, offset_gt=other_offset)
    return OrderedDict((r["structure"], float(r["dice"])) for r in rows)


def fmt_dice(d: Dict[str, float]) -> str:
    return "  ".join(f"{s} {v:.4f}" for s, v in d.items())


def common_layers(n_layers: int, beyond_last_mm: float, iso_mm: float) -> Tuple[int, Optional[int]]:
    """Where the prior built from the fine grid can equal the one the main
    evaluation built from the dense grid, which goes on after the last slice of
    the series. -> (n, edge): the first ``n`` layers of the stage-2 grid have
    their centre before the last slice centre of the series; ``edge`` is the
    layer whose centre lies on it (None: there is none).

    build_corrector_testset.py places a prior with lib/resample.py::
    resample_to_grid (order 0), and scipy gives the fill value to every position
    beyond the last voxel centre of its source, however little: after the last
    slice centre the prior of a real series is empty, and on it rounding
    decides."""
    x = ((n_layers - 1) * iso_mm - beyond_last_mm) / iso_mm  # the last slice centre, in layers from the first centre
    on = abs(x - round(x)) <= EDGE_TOL and 0 <= int(round(x)) < int(n_layers)
    return max(0, min(int(n_layers), int(math.ceil(x - EDGE_TOL)))), (int(round(x)) if on else None)


def where_differ(a, b, ends: Dict, iso_mm: float) -> Dict:
    """The voxels in which two arrays on one stage-2 grid differ, by where they
    are. ``inside``: before the last slice centre of the series and not an
    outermost voxel of any axis. ``faces``: the outermost voxels (the first
    layer, the first and last voxel of both in-plane axes) and the layer on the
    last slice centre: a position on the first or last voxel centre of its
    source, where rounding decides whether resample_to_grid takes a voxel or
    the fill value. ``after``: after the last slice centre."""
    ax = int(ends["grid_axis"])
    d = np.asarray(a) != np.asarray(b)
    keep, edge = common_layers(d.shape[ax], ends["beyond_last_mm"], iso_mm)
    sl = [slice(1, -1)] * 3
    sl[ax] = slice(1, keep)
    inside = int(d[tuple(sl)].sum())
    sl = [slice(None)] * 3
    sl[ax] = slice(keep + (edge is not None), None)
    after = int(d[tuple(sl)].sum())
    return {"inside": inside, "faces": int(d.sum()) - inside - after, "after": after, "layers": int(d.shape[ax]),
            "before_last": keep, "edge": edge}


def fmt_where(w: Dict) -> str:
    return (f"{w['inside']} voxels differ inside (before the last slice centre of the series, the first {w['before_last']} "
            f"of {w['layers']} layers, without the outermost voxel of every axis); {w['faces']} on the faces left out "
            f"(the outermost voxels" + ("" if w["edge"] is None else " and the layer on the last slice centre")
            + f": on the first or last voxel centre of its source rounding decides whether the order-0 placement of "
              f"the builder takes a voxel); {w['after']} after the last slice centre (there a real series has no "
              f"slice, the dense grid of the simulated one goes on)")


def check_sim(R: Dict, sim: Dict, run2: Dict, rule: Optional[Dict], work: Path) -> List[str]:
    """Part 1 (and 2) of --check. -> failures."""
    main = R["main"]
    lab = R["labels"]
    fails: List[str] = []
    say("=" * 100)
    say(f"1. EQUIVALENCE on a simulated series: {SIM_CASE}, step {SIM_STEP}, k forced to {SIM_K}, iso spacing "
        f"{R['main_iso']:.7f} mm (that of the stored test inputs of the main evaluation)")
    if sim.get("failed"):
        return [f"the simulated series failed: {sim['failed']}"]
    g = sim["grid"]
    say(f"   degraded CT {sim['thick']}: slice spacing {g['thick_mm']:.4f} mm, fine spacing {g['fine_mm']:.4f} mm, "
        f"fine grid {g['shape']}; CNISP test yaml: {sim.get('cnisp_yaml')}")

    def verdict(name: str, ok: bool, text: str) -> None:
        say(f"   {'ok  ' if ok else 'FAIL'}  {name}: {text}")
        if not ok:
            fails.append(f"{name}: {text}")

    # a. the stage-1 mask on the fine grid against sparse_step_09_native
    main_native = main["stage1_native"]
    fa, faff = load(sim["files"]["nnunet"])
    ma, maff = load(main_native)
    c = e1b.compare_on_common(fa, faff, ma, maff)
    cs = tuple(slice(0, n) for n in c["common_shape"])
    verdict("stage-1 mask on the fine grid", c["same_grid"] and c["n_differ"] == 0,
            f"{main_native}: affine {'equal' if c['same_grid'] else 'DIFFERS'}, shapes {c['shape_a']} / {c['shape_b']}, "
            f"{c['n_differ']} voxels differ on the common extent {c['common_shape']}"
            + ("" if c["n_differ"] == 0 else f"; Dice there {fmt_dice(e1b.dice_arrays(fa[cs], ma[cs], lab))}"))
    # b. the stage-2 grid and the CT channel
    mine, mine_aff = load(sim["s2"]["image"])
    st, st_aff = load(main["b_image"])
    same_grid = mine.shape == st.shape and np.allclose(mine_aff, st_aff, atol=1e-5)
    verdict("stage-2 grid", same_grid, f"shape {mine.shape} / {st.shape}, affine "
                                       f"{'equal' if np.allclose(mine_aff, st_aff, atol=1e-5) else 'DIFFERS'}")
    if same_grid:
        d = float(np.abs(mine.astype(np.float64) - st.astype(np.float64)).max())
        verdict("CT channel", d == 0.0, f"largest absolute difference {d:g}")
        # c. B's prior, on the common extent: before the last slice centre of the series
        pm, _ = load(sim["s2"]["prior_b"])
        ps, _ = load(main["b_prior"])
        w = where_differ(pm, ps, sim["ends"], sim["iso"])
        verdict("control B's prior", w["inside"] == 0, fmt_where(w))
    # d, e. U-CRC and D1 against the files of the main evaluation
    for m in ("u_crc", "d1"):
        main_p = main[m]
        same_w = True
        if m == "u_crc":
            fold = rg.model_dir(R["env_b"]) / f"fold_{STAGE2_FOLD}"
            same_w = weights_equal(fold / STAGE2_CHK, fold / rg.EVAL_CHK)
        a, aa = load(sim["files"][m])
        b, ba = load(main_p)
        one_grid = a.shape == b.shape and np.allclose(aa, ba, atol=1e-5)
        bit = one_grid and bool(np.array_equal(a, b))
        dice = dice_files(sim["files"][m], main_p)
        ok = bit or all(v >= e1b.DICE_EQUAL for v in dice.values() if v == v)
        verdict(e1b.METHODS[m], ok and same_w is not False,
                f"{main_p}: {'bit-identical' if bit else 'not bit-identical; Dice ' + fmt_dice(dice)}"
                + (f"; {fmt_where(where_differ(a, b, sim['ends'], sim['iso']))}" if one_grid and not bit else "")
                + ("" if m == "d1" else f"; {STAGE2_CHK} and {rg.EVAL_CHK} hold "
                   + {True: "the same weights", False: "DIFFERENT weights", None: "(one is missing)"}[same_w]))
    # f. CNISP and C-CRC: report only
    arm = rg.arm_labels()["ARM_CNISP"]
    found, built_on = main["cnisp_entry"], main["cnisp_built_on"]
    built_txt = str(built_on) if built_on is not None else f"not found ({main['cnisp_built_on_why']})"
    if found is None:
        say(f"   CNISP (report only): the paper's index has no {arm!r} entry for this case and step; the file control C "
            f"is built on is {built_txt}, its label scheme is not recorded: no Dice")
    else:
        main_cn, entry = Path(found["pred_path"]), found["entry"]
        off = int(entry.get("offset_pred", 0))                  # as simulation/evaluation/metrics.py reads the index
        say(f"   CNISP (report only; the file of the paper's {arm!r} arm, on the grid of the manual label, scheme "
            f"{entry['pred_scheme']}, offset {off}; "
            + ("the file control C is built on" if built_on is not None and main_cn.resolve() == built_on.resolve()
               else f"NOT the file control C is built on, which is {built_txt}") + "):")
        say(f"       here against the main evaluation ({main_cn}): Dice "
            f"{fmt_dice(dice_files(sim['files']['cnisp'], main_cn, entry['pred_scheme'], off))}")
    main_c = main["c_crc"]
    say(f"   C-CRC (report only): here against the main evaluation ({main_c}): Dice "
        f"{fmt_dice(dice_files(sim['files']['c_crc'], main_c))}")
    if run2.get("failed"):
        fails.append(f"the second CNISP run failed: {run2['failed']}")
    else:
        say(f"       yardstick, two fits here (same inputs, same 03_infer call, two case names): CNISP Dice {fmt_dice(dice_files(sim['files']['cnisp'], run2['files']['cnisp']))}")
        say(f"                                 C-CRC Dice {fmt_dice(dice_files(sim['files']['c_crc'], run2['files']['c_crc']))}")
    po = prior_offset(R, sim)
    say(f"   control C's prior against the CNISP mask of the dense path, along the slice axis: "
        f"{fmt_mm(po['a_b'])} (expected (fine - iso) / 2 = {po['expected']:+.3f} mm)")
    say("=" * 100)
    rule_k = e1b.fine_k(g["thick_mm"])
    say(f"2. THE SAME CASE with the settings of the real pairs: k from the rule (slice spacing {g['thick_mm']:.4f} mm "
        f"gives k = {rule_k}), iso spacing {R['iso']:.7f} mm (the plan's)")
    if rule is None:
        say(f"   the rule gives the forced k ({SIM_K}) and the plan's iso spacing is that of 1: the outputs of 1 are "
            f"those of 2, nothing more is run")
    elif rule.get("failed"):
        fails.append(f"the simulated series with the rule's k failed: {rule['failed']}")
    else:
        say("   CNISP is fitted again for 2 (it has no seed): for CNISP and C-CRC read the Dice against the yardstick "
            "of 1")
        if abs(rule["iso"] - sim["iso"]) > ISO_TOL:
            say(f"   the stage-2 masks of 2 are on a {rule['iso']:.7f} mm grid, those of 1 on a {sim['iso']:.7f} mm one: "
                f"the Dice maps 2 onto the grid of 1 (nearest voxel, the code of the main evaluation), which by "
                f"itself moves voxels at the borders")
        body = []
        for m in e1b.METHODS:
            a = e1b.globe_centroids(*load(sim["files"][m]), lab["Globe"])
            b = e1b.globe_centroids(*load(rule["files"][m]), lab["Globe"])
            body.append([e1b.METHODS[m], fmt_dice(dice_files(rule["files"][m], sim["files"][m])),
                         ", ".join(f"{x['distance_mm']:.3f}" for x in e1b.match_globes(a, b))])
        print(rp.table(["method", "Dice against the output of 1", "globe centroid distance (mm)"], body))
        # report only: 1 and 2 each against the ground truth of this case and step, by the metric code of the main table
        gt = main["b_entry"]
        if gt is None or not Path(gt["gt_path"]).is_file():
            say("   the paper's index names no ground-truth file on disk for this case and step: 1 and 2 are not "
                "compared against it")
        else:
            e = gt["entry"]
            off = int(e.get("offset_gt", 0))                    # as simulation/evaluation/metrics.py reads the index
            say(f"   1 and 2 against the ground truth of the main evaluation ({gt['gt_path']}, scheme {e['gt_scheme']}, "
                f"offset {off}): Dice per structure, their mean, and 2 - 1 of the mean")
            body = []
            for m in e1b.METHODS:
                da, db = (dice_files(u["files"][m], gt["gt_path"], e["gt_scheme"], off) for u in (sim, rule))
                ma, mb = (float(np.mean(list(d.values()))) for d in (da, db))
                body.append([e1b.METHODS[m], fmt_dice(da), fmt_dice(db), f"{ma:.4f}", f"{mb:.4f}", f"{mb - ma:+.4f}"])
            print(rp.table(["method", f"1 (iso {sim['iso']:.7f}, k {sim['grid']['k']})",
                            f"2 (iso {rule['iso']:.7f}, k {rule['grid']['k']})", "mean 1", "mean 2", "2 - 1"], body))
    return fails


def report_pair(R: Dict, u: Dict, out_dir: Path, png_dir: Path) -> List[str]:
    """Part 3 of --check for one real pair. -> failures."""
    lab = R["labels"]
    fails: List[str] = []
    say("=" * 100)
    say(f"3. PAIR {u['pair_id']} ({u['expect']})")
    if u.get("failed"):
        return [f"{u['pair_id']} failed: {u['failed']}"]
    g, ends = u["grid"], u["ends"]
    say(f"   thick series {u['thick']}")
    say(f"   thin series  {u['thin']}")
    say(f"   label mapping of every mask (0 = background): {dict(lab)}; CNISP writes the scheme of its fine-grid "
        f"frame (this one), control C's prior is remapped by name by build_corrector_testset.py::_nn_prelabel")
    say(f"   fine grid: slice spacing {g['thick_mm']:.4f} mm, k {g['k']}, virtual spacing {g['fine_mm']:.4f} mm, shape "
        f"{g['shape']}; CNISP eyes {u.get('cnisp_eyes')}; test yaml {u.get('cnisp_yaml')}")
    say(f"   stage-2 grid ({u['iso']:.7f} mm): first centre {np.round(ends['grid_first'], 3).tolist()} (thick series "
        f"{np.round(ends['thick_first'], 3).tolist()}, {ends['first_offset_mm']:+.4f} mm along the slice axis); last "
        f"centre {np.round(ends['grid_last'], 3).tolist()} (thick series {np.round(ends['thick_last'], 3).tolist()}); "
        f"{ends['beyond_last_mm']:+.3f} mm beyond the last slice centre")
    b6 = b6_check(R, u, out_dir)
    say("   volumes (mL), each on its own grid:")
    print(rp.table(["mask"] + list(lab), volume_rows(R, u)))
    say(f"   globe centroid against the stage-1 prediction on the thick grid (rule: within {e1b.CENTROID_MAX_MM} mm):")
    print(rp.table(["method", "globes", "distance per globe (mm)", ""], centroid_check(R, u)))
    if not u["centroid_ok"]:
        fails.append(f"{u['pair_id']}: a globe centroid is further than {e1b.CENTROID_MAX_MM} mm from the stage-1 one")
    po = prior_offset(R, u)
    say(f"   control C's prior against the CNISP mask of the dense path, along the slice axis: {fmt_mm(po['a_b'])} "
        f"(expected (fine - iso) / 2 = {po['expected']:+.3f} mm); against control B's prior {fmt_mm(po['a_c'])}")
    if u["moved"] != (u["expect"] == "moved"):
        fails.append(f"{u['pair_id']}: its B6 record says moved = {u['moved']}")
    if b6 is not None:
        for name in ("before", "after"):
            say(f"   reference against the stage-1 thick-grid prediction, {name} B6's move: globe centroid distance "
                f"{', '.join(f'{v:.3f}' for v in b6[name]['centroid_mm'])} mm; Dice {fmt_dice(b6[name]['dice'])}; "
                f"macro {b6[name]['macro']:.4f}")
        say(f"   {'ok  ' if b6['improves'] else 'FAIL'}  the move improves both the centroid distance and the Dice")
        if not b6["improves"]:
            fails.append(f"{u['pair_id']}: B6's move does not improve both the centroid distance and the Dice")
    for k, v in u["times"].items():
        say(f"   time  {k}: {v:.0f} s")
    for p in overlay_png(R, u, png_dir):
        say(f"   overlay -> {p}")
    return fails


def run_check(args) -> int:
    import real_pairs_alignment as alignment
    out_dir, e1b_dir = Path(args.out_dir), Path(args.e1b_dir)
    rp.refuse_under_read_only_root(e1b_dir)
    rows = e1b.load_checked_selection(out_dir, Path(args.csv))
    pairs = {p["pair_id"]: p for p in rp.read_pairs(Path(args.csv))}
    moved = {}
    for r in rows:                      # every pair of the list; a pair whose alignment was not computed reads None
        p = alignment.record_path(r["pair_id"], out_dir / rp.ALIGN_DIR.name)
        moved[r["pair_id"]] = e1b.b6_moved(ss.load_json(p)) if p.is_file() else None
    chosen, notes = e1b.check_pairs(rows, moved)
    for n in notes:
        say(f"check pairs: {n}")
    R = resolve(args)
    root = e1b_dir / "check"
    R["main"] = main_files(R)
    sim_ct = R["main"]["degraded_ct"]
    import nibabel as nib
    sim = {"uid": SIM_UID, "thick": Path(sim_ct), "forced_k": SIM_K, "sim": True, "root": root / "sim_k_forced"}
    run2 = {"uid": SIM_UID + "b", "thick": Path(sim_ct), "forced_k": SIM_K, "sim": True, "root": root / "sim_run2",
            "stage1_from": SIM_UID}
    units = [sim, run2]
    rule = None
    if e1b.fine_k(e1b.slice_axis_of(nib.load(str(sim_ct)).affine)[1]) != SIM_K or abs(R["main_iso"] - R["iso"]) > ISO_TOL:
        rule = {"uid": SIM_UID + "r", "thick": Path(sim_ct), "sim": True, "root": root / "sim_pair_settings"}
        units.append(rule)
    real = []
    for pid, expect in chosen:
        u = real_unit(pairs[pid], root / "pairs")
        u["expect"] = expect
        real.append(u)
    units += real
    for u in units:
        unit_decision(u, R["chk_sha"], R["commit"], resume=False, force=args.force)
    work = root / "work" / time.strftime("%Y%m%d_%H%M%S")
    write_provenance(R, root / "provenance.json", args, [u["uid"] for u in units], args.force)
    say(f"check run: {[u['uid'] for u in units]}; work folder {work}")
    if abs(R["main_iso"] - R["iso"]) > ISO_TOL:                 # one 03_infer call emits one iso spacing: two passes
        run_pass(R, units[:2], work / "part1", R["main_iso"])   # the two fits of the simulated series, as the main evaluation
        run_pass(R, units[2:], work / "parts2_3")               # the settings of the real pairs
    else:
        run_pass(R, units, work)
    fails = check_sim(R, sim, run2, rule, work)
    for u in real:
        fails += report_pair(R, u, out_dir, root / "png")
    say("=" * 100)
    say("time per step (all series of the check run together):")
    for k, v in R["times"].items():
        say(f"   {k}: {v:.0f} s")
    say(f"CNISP checkpoint named in its log: {'yes' if R.get('cnisp_checkpoint_in_log') else 'no (the record holds the highest-numbered checkpoint_*.pth, the rule of --checkpoint latest)'}")
    for f in fails:
        say(f"FAIL  {f}")
    say(f"CHECK RUN: {'no failure' if not fails else str(len(fails)) + ' failure(s)'}. Look at the PNGs under "
        f"{root / 'png'} and send them. The full run waits for the go.")
    return 0 if not fails else 2


def write_provenance(R: Dict, path: Path, args, uids: Sequence[str], overwrite: bool) -> None:
    rec = {"code_commit": R["commit"], "checkpoints": R["checkpoints"], "iso_mm": R["iso"],
           "iso_rule": "the plan's spacing (lib/resample.py::resolve_target_spacing; decision of 2026-12-30)",
           "main_evaluation_iso_mm": R["main_iso"],
           "stage1": STAGE1, "stage2": {"fold": STAGE2_FOLD, "checkpoint": STAGE2_CHK}, "cnisp_checkpoint": CNISP_CHK,
           "cnisp_model": R["cnisp_model"], "nnUNet_compile": "f", "labels": dict(R["labels"]),
           "fine_grid_target_mm": e1b.FINE_TARGET_MM, "gpu": str(args.gpu), "argv": sys.argv[1:],
           "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "series": list(uids)}
    if path.is_file() and not overwrite:
        old = ss.load_json(path)
        same = old.get("code_commit") == rec["code_commit"] and \
            {k: v["sha256"] for k, v in old.get("checkpoints", {}).items()} == R["chk_sha"]
        if not same:
            raise ss.Stop(f"{path} was written for another commit or other checkpoints; its outputs are not mixed "
                          f"with new ones (--force computes everything again)")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(rec, f, indent=1)
    say(f"provenance -> {path}")


# ── --all ────────────────────────────────────────────────────────────
def run_all(args) -> int:
    out_dir, e1b_dir = Path(args.out_dir), Path(args.e1b_dir)
    rp.refuse_under_read_only_root(e1b_dir)
    rows = [r for r in e1b.load_checked_selection(out_dir, Path(args.csv)) if e1b.in_set(r, "volume_set")]
    pairs = {p["pair_id"]: p for p in rp.read_pairs(Path(args.csv))}
    R = resolve(args)
    units, skipped = [], []
    for r in rows:
        p = pairs.get(r["pair_id"])
        if p is None:
            raise ss.Stop(f"{r['pair_id']} of selection.csv is not in the pair list")
        u = real_unit(p, e1b_dir)
        (skipped if unit_decision(u, R["chk_sha"], R["commit"], args.resume, args.force) == "skip" else units).append(u)
    write_provenance(R, e1b_dir / "provenance.json", args, [rp.safe_name(r["pair_id"]) for r in rows], args.force)
    say(f"full run: {len(rows)} pairs of the volume set; {len(skipped)} skipped (--resume, records match), "
        f"{len(units)} to run, {CHUNK} per pass")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    bad_centroid = []
    for i in range(0, len(units), CHUNK):
        chunk = units[i:i + CHUNK]
        work = e1b_dir / "work" / f"{stamp}_pass{i // CHUNK + 1:03d}"
        say(f"pass {i // CHUNK + 1}: {[u['uid'] for u in chunk]}")
        run_pass(R, chunk, work)
        for u in alive(chunk):
            centroid_check(R, u)
            say(f"done {u['uid']}: k {u['grid']['k']}, globe centroids within {u['centroid_worst_mm']:.3f} mm of "
                f"stage 1" + ("" if u["centroid_ok"] else f"  ABOVE {e1b.CENTROID_MAX_MM} mm"))
            if not u["centroid_ok"]:
                bad_centroid.append(u["uid"])
        if all(not u.get("failed") for u in chunk):
            for d in ("stage1", "s2", "cnisp", "ref_in", "ref_out", "out_c_crc", "out_u_crc", "out_d1"):
                shutil.rmtree(work / d, ignore_errors=True)      # intermediate files of this pass; the logs stay
        else:
            say(f"a series of this pass failed: its intermediate files stay under {work}")
    say("time per step:")
    for k, v in R["times"].items():
        say(f"   {k}: {v:.0f} s")
    for uid, why in R["failed"].items():
        say(f"FAILED {uid}: {why}")
    if bad_centroid:
        say(f"globe centroid further than {e1b.CENTROID_MAX_MM} mm from the stage-1 prediction: {bad_centroid}")
    ok = not R["failed"] and not bad_centroid
    say(f"FULL RUN: {len(units) - len(R['failed'])} of {len(units)} pairs written"
        + ("" if ok else "; see the lines above: nothing was dropped or corrected here"))
    return 0 if ok else 2


# ── self-test (no GPU, no nnunetv2: arithmetic and decisions) ────────
def self_test() -> int:
    for s, k in ((5.0, 10), (4.5, 9), (4.0, 8), (3.0, 6), (2.5, 5), (3.75, 8), (4.25, 9), (3.2, 6), (0.2, 1)):
        assert e1b.fine_k(s) == k, (s, e1b.fine_k(s))
    assert e1b.fine_k(4.5, forced=9) == 9 and e1b.fine_k(5.0, forced=9) == 9
    print("  ok    k = the integer nearest to s / 0.5 mm, a half rounds up: 5 -> 10, 4.5 -> 9, 4 -> 8, 3 -> 6, "
          "3.75 -> 8, 4.25 -> 9; a forced k is taken as given")
    aff = np.array([[-0.4, 0.0, 0.0, 100.0], [0.0, 0.4, 0.0, -80.0], [0.0, 0.0, -5.0, 60.0], [0.0, 0.0, 0.0, 1.0]])
    g = e1b.fine_grid((512, 512, 30), aff)
    assert g["k"] == 10 and g["axis"] == 2 and g["world_axis"] == 2 and g["shape"] == (512, 512, 291)
    assert abs(g["fine_mm"] - 0.5) < 1e-12 and np.allclose(g["affine"][:3, :2], aff[:3, :2])
    for (a, n), (b, m) in zip(((aff, (512, 512, 30)),) * 1, ((g["affine"], g["shape"]),)):
        f0, f1 = e1b.first_last_centres(a, n, 2)
        g0, g1 = e1b.first_last_centres(b, m, 2)
        assert np.allclose(f0, g0) and np.allclose(f1, g1)
    centres_thick = [(aff @ [0, 0, i, 1])[2] for i in range(30)]
    centres_fine = [(g["affine"] @ [0, 0, j, 1])[2] for j in range(291)]
    assert np.allclose(centres_thick, centres_fine[::10])
    tilt = aff.copy()
    tilt[:3, 2] = [0.0, -5.0 * np.sin(0.1), -5.0 * np.cos(0.1)]
    gt = e1b.fine_grid((512, 512, 30), tilt, forced_k=9)
    assert gt["k"] == 9 and gt["shape"][2] == 262 and np.allclose(gt["affine"][:3, 2] * 9, tilt[:3, 2])
    for bad in (np.diag([0.5, 0.5, 0.5, 1.0]), np.diag([5.0, 5.0, 0.5, 1.0])):
        try:
            e1b.fine_grid((10, 10, 10), bad)
            raise AssertionError("accepted a grid without one thick axis")
        except SystemExit:
            pass
    assert abs(e1b.expected_prior_offset(0.5, 0.5)) < 1e-12 and abs(e1b.expected_prior_offset(5.0, 0.5) - 2.25) < 1e-12
    print("  ok    the fine grid: the in-plane columns of the thick series, slice column / k, (N - 1) k + 1 slices, "
          "first and last centre equal, every thick slice centre on a fine one (also stored top-down and tilted); "
          "stop when no axis is the thick one; expected prior offset (fine - iso) / 2")

    iso = 0.5
    ga = np.eye(4)
    ga[:3, :3] = aff[:3, :3] / np.linalg.norm(aff[:3, :3], axis=0) * iso
    ga[:3, 3] = aff[:3, 3]
    ends = e1b.grid_ends((512, 512, 30), aff, (410, 410, 300), ga)
    assert abs(ends["first_offset_mm"]) < 1e-9 and abs(ends["beyond_last_mm"] - 4.5) < 1e-9 and ends["grid_axis"] == 2
    print("  ok    the stage-2 grid of build_reference_grid (30 slices of 5 mm -> 300 of 0.5 mm): first centre on the "
          "series', last centre 4.5 mm beyond its last slice centre")

    a = np.zeros((6, 6, 10), np.uint8)
    a[2:4, 2:4, 2:6] = 3
    b = np.zeros((6, 6, 14), np.uint8)
    b[2:4, 2:4, 2:6] = 3
    b[2, 2, 12] = 1                                  # beyond the common extent
    c = e1b.compare_on_common(a, np.eye(4), b, np.eye(4))
    assert c["same_grid"] and c["n_differ"] == 0 and c["common_shape"] == (6, 6, 10)
    b[2, 2, 3] = 0
    c = e1b.compare_on_common(a, np.eye(4), b, np.eye(4))
    assert c["n_differ"] == 1 and c["max_abs"] == 3.0
    assert not e1b.compare_on_common(a, np.eye(4), b, np.diag([1, 1, 1.01, 1]))["same_grid"]
    d = e1b.dice_arrays(a, b[:, :, :10], {"Globe": 3, "Fat": 4})
    assert abs(d["Globe"] - 2 * 15 / 31) < 1e-12 and d["Fat"] != d["Fat"]
    print("  ok    'equal on the common extent': same affine, the leading index range both arrays have; a voxel "
          "beyond it does not count, one inside does")

    sha = {"stage1": "a", "d1": "b"}
    rec = {"sha256": "f", "code_commit": "c1", "checkpoints": {"stage1": {"sha256": "a"}, "d1": {"sha256": "b"}}}
    assert e1b.record_problems(rec, "f", sha, "c1") == []
    assert e1b.record_problems(rec, "g", sha, "c1") and e1b.record_problems(rec, "f", sha, "c2")
    assert e1b.record_problems(rec, "f", dict(sha, d1="x"), "c1") and e1b.record_problems(None, "f", sha, "c1")
    assert e1b.record_problems(rec, None, sha, "c1") == ["the file is missing"]
    none, ok, bad = [[]] * 3, [[], [], []], [[], ["x"], []]
    assert e1b.decide_unit([False] * 3, none, False, False) == "run"
    assert e1b.decide_unit([True] * 3, ok, False, False) == "fail"          # never reused without --resume
    assert e1b.decide_unit([True] * 3, ok, True, False) == "skip"
    assert e1b.decide_unit([True] * 3, bad, True, False) == "fail"          # a record that does not match
    assert e1b.decide_unit([True, False, True], ok, True, False) == "fail"  # a part is missing
    assert e1b.decide_unit([True] * 3, bad, True, True) == "run" and e1b.decide_unit([True] * 3, ok, False, True) == "run"
    assert e1b.decide_unit([True] * 3, ok, True, True) == "skip"            # --resume --force: only the others again
    print("  ok    an existing output: fail without --resume or --force; --resume skips only a complete pair whose "
          "records match the file, the commit and every checkpoint; --force runs again")

    cmd = stage2_command(Path("/i"), Path("/o"), "855", "3d_fullres", "nnUNetTrainer_OrbitalCascade",
                         "nnUNetPlansFinetune", Path("/p"))
    assert cmd == ["nnUNetv2_predict", "-i", "/i", "-o", "/o", "-d", "855", "-c", "3d_fullres", "-tr",
                   "nnUNetTrainer_OrbitalCascade", "-p", "nnUNetPlansFinetune", "-f", "0", "-chk",
                   "checkpoint_final.pth", "-prev_stage_predictions", "/p"]
    assert "-prev_stage_predictions" not in stage2_command(Path("/i"), Path("/o"), "855", "3d_fullres", ss.S_TRAINER,
                                                           ss.S_PLAN_NAME, None)
    assert reference_command(Path("/i"), Path("/o")) == [
        "nnUNetv2_predict", "-d", "835", "-c", "3d_fullres", "-p", "nnUNetPlans", "-tr", "nnUNetTrainer", "-f", "2",
        "-i", "/i", "-o", "/o"]
    cn = cnisp_command(Path("/p.yaml"), Path("/t.yaml"), Path("/c.yaml"), "m", "tag", "thick", Path("/cases.txt"),
                       Path("/iso"), 0.5)
    assert cn[2:] == ["-p", "/p.yaml", "-t", "/t.yaml", "-c", "/c.yaml", "-m", "m", "--checkpoint", "latest",
                      "--test-label-source", "nnunet_pred", "--run-tag", "tag", "--experiment", "thick",
                      "--test-casefile", "/cases.txt", "--emit-iso-prelabel-dir", "/iso", "--emit-iso-mm", "0.5000000"]
    main = {"adaptive_step_sweep": {"target_eff_res_increment_mm": 1.0, "max_num_steps_per_case": 5,
                                    "max_eff_resolution_mm": 12.0, "start_offsets": [0]},
            "slice_step_axis": "auto", "latent_num_iters": 3000, "checkpoint": "best"}
    priv = private_test_yaml(main, 2)
    changed = {k for k in priv if priv[k] != main[k]}
    assert changed == {"adaptive_step_sweep", "slice_step_axis"} and priv["slice_step_axis"] == 2
    assert {k for k in priv["adaptive_step_sweep"] if priv["adaptive_step_sweep"][k] != main["adaptive_step_sweep"][k]} \
        == set(STEP_KEYS) and main["slice_step_axis"] == "auto"
    print("  ok    the commands: nnUNetv2_predict of stage 2 (checkpoint_final.pth, the prior folder only for B and "
          "C), of the reference, and 03_infer.py as run_corrector_predict.sh calls it; the private CNISP test yaml "
          "changes only the two keys that choose the steps and names the slice axis")

    # the overlay sampling: a ball seen through two grids lands on the same pixels
    def ball(shape, affine, centre, r):
        idx = np.indices(shape, dtype=float).reshape(3, -1)
        w = affine[:3, :3] @ idx + affine[:3, 3:4]
        return (((w - np.asarray(centre)[:, None]) ** 2).sum(0) <= r * r).reshape(shape).astype(np.uint8)
    fine_aff = np.diag([0.5, 0.5, 0.5, 1.0])
    fine_aff[:3, 3] = [-20.0, -20.0, -20.0]
    flip = fine_aff.copy()
    flip[2, 2], flip[2, 3] = -0.5, 20.0
    pts = plane_points([0.0, 0.0, 0.0], 1, half=15.0, pixel=0.5)
    s1 = sample(ball((81, 81, 81), fine_aff, [0, 0, 3.0], 8.0), fine_aff, pts)
    s2 = sample(ball((81, 81, 81), flip, [0, 0, 3.0], 8.0), flip, pts)
    assert np.array_equal(s1, s2) and s1.sum() > 0
    rows_with = np.nonzero(s1.sum(axis=1))[0]
    assert abs((pts[rows_with, 0, 2]).mean() - 3.0) < 0.26          # the ball sits 3 mm up on the page
    assert sample(np.ones((4, 4, 4)), np.eye(4), plane_points([50.0, 50.0, 50.0], 2, 2.0, 1.0), fill=-7.0).max() == -7.0
    print("  ok    overlay planes: world-aligned, a mask stored top-down lands on the same pixels, a point outside "
          "an image shows the fill value")
    assert common_layers(300, 4.5, 0.5) == (290, 290)        # centres 0 .. 144.5 mm are before the last one, 145 is on it
    assert common_layers(10, 0.0, 0.5) == (9, 9) and common_layers(10, 0.5 - 1e-9, 0.5) == (8, 8)
    assert common_layers(81, 4.0 + 1.3e-6, 0.5) == (72, 72)  # an affine kept as float32: 1.3e-6 mm off is still "on"
    assert common_layers(85, 84 * 0.4765625 - 36.0, 0.4765625) == (76, None)   # 35.74 mm is before the centre (36), 36.22 after
    x, y = np.zeros((6, 6, 10), np.uint8), np.zeros((6, 6, 10), np.uint8)
    for ijk in ((2, 2, 3), (3, 4, 5),                         # inside
                (0, 2, 3), (5, 2, 3), (2, 0, 4), (2, 5, 4), (2, 2, 0), (2, 2, 6),    # four in-plane faces, first layer, edge layer
                (2, 2, 7), (0, 0, 9)):                        # after the last slice centre
        y[ijk] = 1
    w = where_differ(x, y, {"grid_axis": 2, "beyond_last_mm": 1.5}, 0.5)     # 10 layers: the last slice centre is on layer 6
    assert (w["inside"], w["faces"], w["after"], w["before_last"], w["edge"]) == (2, 6, 2, 6, 6), w
    w = where_differ(x, y, {"grid_axis": 2, "beyond_last_mm": 1.25}, 0.5)    # ... between layers 6 and 7: no edge layer
    assert (w["inside"], w["faces"], w["after"], w["before_last"], w["edge"]) == (3, 5, 2, 7, None), w
    assert "and the layer on the last slice centre" not in fmt_where(w)
    assert cnisp_group(True, 9, [1, 3, 5, 7, 9, 11], 2) == "main_yaml"
    assert cnisp_group(True, 10, [1, 3, 5, 7, 9, 11], 2) == cnisp_group(False, 9, [1, 3, 5, 7, 9, 11], 2) \
        == "private_yaml_axis2"
    print("  ok    the layers of a stage-2 grid before the last slice centre of the series and the layer on it "
          "(0.5 mm and the plan's 0.4765625 mm, an affine kept as float32); differing voxels counted inside, on the "
          "faces and after the last slice centre; the main CNISP test yaml only for the simulated series when its step "
          "is in the main step list")

    P, L = [0.4765625] * 3, 0.5
    plans = {"C-CRC": P, "U-CRC": P, "D1": P}
    assert iso_spacings(P, L, {"B": [0.5] * 3, "C": [0.5] * 3}, plans) == {"iso": 0.4765625, "main": 0.5}
    assert iso_spacings(P, L, {"B": P, "C": P}, plans) == {"iso": 0.4765625, "main": 0.4765625}
    assert iso_spacings(P, L, {"B": [0.5, 0.4999999, 0.5000001], "C": [0.5] * 3}, plans)["main"] == 0.5
    assert iso_spacings(P, 0.4765625, {"B": P, "C": P}, plans)["main"] == 0.4765625
    for bad in ((P, L, {"B": [0.5] * 3, "C": P}, plans),                    # B and C were built with two spacings
                (P, L, {"B": [0.45] * 3, "C": [0.45] * 3}, plans),          # neither the launcher's nor the plan's
                (P, L, {"B": [0.5, 0.5, 4.5], "C": [0.5] * 3}, plans),      # not an iso grid
                ([1.25, 0.482421875, 0.482421875], L, {"B": [0.5] * 3, "C": [0.5] * 3}, plans),
                (P, L, {"B": [0.5] * 3, "C": [0.5] * 3}, dict(plans, D1=[0.5] * 3))):
        try:
            iso_spacings(*bad)
            raise AssertionError(f"accepted {bad}")
        except SystemExit:
            pass
    print("  ok    the iso spacing: the plan's for the real pairs whatever the launcher resolves; part 1 of --check "
          "takes the spacing of the stored test inputs (the launcher's 0.5 or the plan's); stop when the plan is not "
          "isotropic, when a stage-2 model predicts with another spacing, when the stored inputs of B and C differ or "
          "have neither spacing")

    # a pass without models: fabricated masks through the records, the resume rule, the checks and the PNG
    import tempfile
    import nibabel as nib
    lab = e1b.labels()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        thick_aff = np.array([[0.5, 0, 0, -30.0], [0, 0.5, 0, -30.0], [0, 0, 5.0, -20.0], [0, 0, 0, 1.0]])
        thick_shape = (121, 121, 9)
        g = e1b.fine_grid(thick_shape, thick_aff)
        centres = ([-12.0, 0.0, 0.0], [12.0, 0.0, 0.0])

        def eyes(shape, affine, shift=0.0):
            m = np.zeros(shape, np.uint8)
            for c in centres:
                c = [c[0], c[1], c[2] + shift]
                m[ball(shape, affine, c, 9.0) > 0] = lab["Fat"]
                m[ball(shape, affine, c, 6.0) > 0] = lab["Globe"]
            return m
        rng = np.random.default_rng(0)
        thick = tmp / "series" / "thick.nii.gz"
        thick.parent.mkdir()
        nib.save(nib.Nifti1Image(rng.normal(40, 20, thick_shape).astype(np.float32), thick_aff), str(thick))
        thin_aff = thick_aff.copy()
        thin_aff[2, 2] = 0.5
        u = {"uid": "TT0000", "pair_id": "TT0000", "thick": thick, "thin": thick, "root": tmp / "e1b", "grid": g,
             "tmp": {}, "times": OrderedDict(), "cnisp_yaml": "private_yaml_axis2", "cnisp_eyes": None, "iso": 0.5}
        u["files"] = unit_files(u["root"], u["uid"], True)
        u["ends"] = e1b.grid_ends(thick_shape, thick_aff, (121, 121, 90), thin_aff)
        assert unit_decision(dict(u), {}, "abc", False, False) == "run"            # nothing exists yet
        made = {"ref": (eyes((121, 121, 81), thin_aff), thin_aff), "stage1_thick_grid": (eyes(thick_shape, thick_aff), thick_aff),
                "nnunet": (eyes(g["shape"], g["affine"]), g["affine"]), "cnisp": (eyes(g["shape"], g["affine"]), g["affine"]),
                "c_crc": (eyes((121, 121, 90), thin_aff), thin_aff), "u_crc": (eyes((121, 121, 90), thin_aff), thin_aff),
                "d1": (eyes((121, 121, 90), thin_aff, shift=2.25), thin_aff)}       # D1 planted 2.25 mm off
        for key, (arr, aff) in made.items():
            dst = tmp / "work" / f"{key}.nii.gz"
            dst.parent.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(arr, aff), str(dst))
            u["tmp"][key] = dst
        chk = OrderedDict((k, {"path": f"/m/{k}", "mtime": "t", "sha256": k * 4}) for k in ("stage1", "cnisp", "c_crc", "u_crc", "d1"))
        R = {"labels": lab, "commit": "abc", "checkpoints": chk, "chk_sha": {k: v["sha256"] for k, v in chk.items()},
             "iso": 0.4765625, "work": tmp / "work"}
        finalize(R, [u])
        rec = ss.load_json(record_of(u["files"]["cnisp"]))
        assert rec["fine_grid"]["k"] == 10 and rec["fine_grid"]["virtual_slice_mm"] == 0.5 and rec["iso_mm"] == 0.5 \
            and rec["expected_prior_offset_mm"] == 0.0 and rec["code_commit"] == "abc" \
            and rec["checkpoints"]["cnisp"]["sha256"] == "cnispcnispcnispcnisp" and rec["inputs"]["thick_series"] == str(thick)
        assert all(p.is_file() and record_of(p).is_file() for p in u["files"].values())
        assert unit_decision(dict(u), R["chk_sha"], "abc", True, False) == "skip"
        for kw in ({"commit": "other"}, {"chk": dict(R["chk_sha"], d1="x")}):
            try:
                unit_decision(dict(u), kw.get("chk", R["chk_sha"]), kw.get("commit", "abc"), True, False)
                raise AssertionError("resumed over a record that does not match")
            except SystemExit:
                pass
        try:
            unit_decision(dict(u), R["chk_sha"], "abc", False, False)
            raise AssertionError("reused an existing output")
        except SystemExit:
            pass
        rows = centroid_check(R, u)
        verdicts = {r[0]: r[3] for r in rows}
        assert verdicts == {"nnU-Net": "ok", "CNISP": "ok", "C-CRC": "ok", "U-CRC": "ok", "D1": "FAIL"}, verdicts
        assert not u["centroid_ok"] and abs(u["centroid_worst_mm"] - 2.25) < 0.3
        vr = volume_rows(R, u)
        assert vr[0][0] == "reference (thin)" and len(vr) == 2 + len(e1b.METHODS)
        ref_globe = float(vr[0][1 + list(lab).index("Globe")])
        assert abs(ref_globe - 2 * 4 / 3 * np.pi * 6.0 ** 3 / 1000) < 0.05, ref_globe
        u["M"] = None
        pngs = overlay_png(R, u, tmp / "png")
        assert len(pngs) == 2 and all(p.stat().st_size > 20_000 for p in pngs)
        assert unit_decision(dict(u), R["chk_sha"], "abc", True, True) == "skip"
        assert unit_decision(dict(u), R["chk_sha"], "other", True, True) == "run" \
            and not any(p.is_file() or record_of(p).is_file() for p in u["files"].values())
    print("  ok    a pass without models (fabricated masks): the records carry k, the virtual spacing, the iso "
          "spacing of their own series, the expected offset, the commit and every checkpoint; --resume skips it, another commit or checkpoint stops, no flag "
          "stops, --force removes the outputs first; a mask planted 2.25 mm off fails the centroid rule, the others "
          "pass; volumes of two 6 mm balls; two overlay PNGs written")
    ok_rec = {"pair_id": "TT0074", "status": "ok", "moved": False, "reg_translation_mm": 0.2, "reg_rotation_deg": 0.1}
    err_rec = {"pair_id": "TT0018", "status": "error", "error": "no common coverage"}
    assert e1b.b6_moved(ok_rec) is False and e1b.b6_moved(dict(ok_rec, moved=True)) is True and e1b.b6_moved(err_rec) is None
    sel = [{"pair_id": p, "patient": "P" + p, "bin": b, "dice_set": d, "volume_set": v, "dice_set_C": d, "volume_set_C": v}
           for p, b, d, v in (("TT0018", "4-5 mm", "no", "no"), ("TT0050", "4-5 mm", "yes", "yes"),
                              ("TT0060", "3 mm", "yes", "yes"), ("TT0074", "4-5 mm", "yes", "yes"),
                              ("TT0100", "4-5 mm", "no", "yes"), ("TT0162", "4-5 mm", "yes", "yes"),
                              ("TT0170", "4-5 mm", "yes", "yes"))]
    readings = {"TT0018": None, "TT0050": False, "TT0060": True, "TT0074": False, "TT0100": None, "TT0162": True,
                "TT0170": True}
    assert e1b.check_pairs(sel, readings) == ([("TT0074", "not moved"), ("TT0162", "moved")], [])
    got, notes = e1b.check_pairs(sel, dict(readings, TT0162=False))
    assert got == [("TT0050", "not moved"), ("TT0170", "moved")] and "TT0162 is not moved" in notes[0], (got, notes)
    got, notes = e1b.check_pairs(sel, dict(readings, TT0074=None))
    assert got == [("TT0050", "not moved"), ("TT0162", "moved")] and "TT0074 has no B6 reading" in notes[0], (got, notes)
    got, notes = e1b.check_pairs([r for r in sel if r["pair_id"] != "TT0074"], readings)
    assert got == [("TT0050", "not moved"), ("TT0162", "moved")] and "TT0074 is not in the Dice set" in notes[0], (got, notes)
    try:
        e1b.check_pairs(sel, {k: (None if v is None else False) for k, v in readings.items()})
        raise AssertionError("a check run without a moved pair")
    except SystemExit:
        pass
    print("  ok    the B6 reading of a record: 'moved' of a computed alignment, none for one that was not computed "
          "(status 'error', no 'moved' key); the check pairs with such pairs in selection.csv: TT0074 and TT0162, "
          "else the first not-moved and the first moved pair of the 4-5 mm Dice set, with the reason")
    print("E1B RUN SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="the check run; outputs under e1b/check/")
    ap.add_argument("--all", action="store_true", help="every pair of the volume set; outputs under e1b/")
    ap.add_argument("--resume", action="store_true", help="with --all: skip a pair whose records match")
    ap.add_argument("--force", action="store_true",
                    help="compute again what exists (with --resume: only the pairs whose records do not match)")
    ap.add_argument("--gpu", default=None, help="the GPU id (CUDA_VISIBLE_DEVICES) for every model step")
    ap.add_argument("--csv", default=str(rp.PAIR_CSV), help="the pair list (default: %(default)s)")
    ap.add_argument("--out-dir", default=str(rp.OUT_DIR), help="where selection.csv and alignment/ are")
    ap.add_argument("--e1b-dir", default=str(e1b.E1B_DIR), help="default: %(default)s")
    ap.add_argument("--config", default=None, help="corrector.yaml (default: the one corrector_env.py uses)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--align-job", default=None, help=argparse.SUPPRESS)      # called by this script itself
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.align_job:
        return align_job(args.align_job)
    if args.check == args.all:
        ap.error("say --check or --all")
    if args.gpu is None:
        ap.error("--gpu <id> is required")
    if args.resume and args.check:
        ap.error("--resume goes with --all")
    say(f"code commit {ss.git_head() or 'unknown (no git checkout)'}")
    return run_check(args) if args.check else run_all(args)


if __name__ == "__main__":
    sys.exit(main())
