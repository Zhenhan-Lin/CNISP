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
              isotropic CNISP mask), on the iso spacing the main evaluation used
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
  1. the stored degraded CT of atlas_orbit0003, step 9, run as if it were a real
     thick series with k forced to 9, compared with the files of the main
     evaluation; CNISP is run twice (it has no seed);
  2. the same case with k from the rule, against 1 (only when the rule gives
     another k);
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
from typing import Dict, List, Optional, Sequence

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
SIM_CASE, SIM_STEP, SIM_K = "atlas_orbit0003", 9, 9
STAGE1 = {"dataset_id": 835, "trainer": "nnUNetTrainer", "plan": "nnUNetPlans", "configuration": "3d_fullres",
          "folds": [2], "checkpoint": "checkpoint_final.pth"}          # the task text
STAGE2_FOLD = 0
STAGE2_CHK = "checkpoint_final.pth"
CNISP_CHK = "latest"                 # run_corrector_predict.sh CNISP_CHK; CNISP has no checkpoint_final
STEP_KEYS = {"target_eff_res_increment_mm": 0.5, "max_num_steps_per_case": 30}   # private test yaml: which steps run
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
def resolve(args) -> Dict:
    import nibabel as nib
    import yaml
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from lib.config import load_corrector_config
    from lib import prelabel as pre
    from lib.resample import resolve_target_spacing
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
    # the iso spacing: the launcher's resolution, and what the stored inputs of the main evaluation have
    iso_txt = os.environ.get("ISO_MM") or env_c.get("PREDICT_ISO_MM") or ""
    plan_iso = float(resolve_target_spacing(cfg)[0])
    iso = float(iso_txt) if iso_txt else plan_iso
    stored = sorted((rg.stored_input_dir(env_c) / "imagesTs").glob("*_0000.nii.gz"))
    if not stored:
        raise ss.Stop(f"no stored test input of control C under {rg.stored_input_dir(env_c)}: the iso spacing the "
                      f"main evaluation used cannot be read")
    stored_iso = sorted({round(float(v), 7) for p in (stored[0], stored[-1])
                         for v in np.linalg.norm(nib.load(str(p)).affine[:3, :3], axis=0)})
    say(f"iso spacing: run_corrector_predict.sh resolves {iso:.7f} mm (ISO_MM, else predict.iso_mm of corrector.yaml, "
        f"else the plan); the 835 plan has {plan_iso:.7f}; the stored test inputs of C have {stored_iso}")
    if any(abs(v - iso) > 1e-6 for v in stored_iso):
        raise ss.Stop(f"the stored test inputs of the main evaluation have voxel sizes {stored_iso}, the launcher "
                      f"resolves {iso:.7f} now: which iso spacing the main evaluation used must be settled first")
    if abs(plan_iso - iso) > 1e-6:
        say(f"NOTE: the main evaluation's iso spacing ({iso:.7f}) is not the plan's ({plan_iso:.7f}); "
            f"E1b uses the main evaluation's")
    sub_env = dict(os.environ)
    sub_env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    sub_env["nnUNet_compile"] = "f"
    sub_env.pop("CNISP_BUGGY_NATIVE_MAPPING", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["nnUNet_compile"] = "f"
    return {"env_b": env_b, "env_c": env_c, "cfg": cfg, "ncfg": ncfg, "pre": pre, "iso": iso, "plan_iso": plan_iso,
            "checkpoints": chk, "chk_sha": {k: v["sha256"] for k, v in chk.items()}, "commit": commit,
            "labels": e1b.labels(), "sub_env": sub_env, "cnisp_model": model, "cnisp_paths": cn_paths,
            "cnisp_paths_yaml": paths_yaml, "cnisp_train_yaml": CNISP_DIR / "configs" / env_c["CNISP_TRAIN_YAML"],
            "cnisp_test_yaml": test_yaml, "cnisp_test_cfg": test_cfg, "experiment": cfg["experiment"],
            "d1_dataset": env_b["CTRL_DATASET_ID"], "times": OrderedDict(), "failed": OrderedDict()}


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
                              R["experiment"], casefile, iso_dir, R["iso"]), env, log, f"CNISP ({name})")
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
        t0 = time.time()
        uid = u["uid"]
        thick = nib.load(str(u["thick"]))
        ref_grid = bt.build_reference_grid(thick, [R["iso"]] * 3)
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
                   "labels": dict(R["labels"]), "iso_mm": R["iso"],
                   "fine_grid": {"k": g["k"], "forced_k": u.get("forced_k"), "thick_slice_mm": g["thick_mm"],
                                 "virtual_slice_mm": g["fine_mm"], "shape": list(g["shape"]),
                                 "rule": f"k = the integer nearest to slice spacing / {e1b.FINE_TARGET_MM} mm, a half "
                                         f"rounds up; (N - 1) k + 1 slices; first and last centre on the thick series'"},
                   "expected_prior_offset_mm": e1b.expected_prior_offset(g["fine_mm"], R["iso"]),
                   "stage2_grid": u["ends"], "cnisp": {"checkpoint": CNISP_CHK, "test_yaml": u.get("cnisp_yaml"),
                                                       "eyes": u.get("cnisp_eyes"), "seed": None},
                   "nnUNet_compile": "f"}
            with open(record_of(path), "w") as f:
                json.dump(rec, f, indent=1)


def run_pass(R: Dict, units: List[Dict], work: Path) -> None:
    work.mkdir(parents=True)
    R["work"] = work
    for u in units:
        u["files"] = unit_files(u["root"], u["uid"], bool(u.get("thin")))
        u["tmp"], u["times"] = {}, OrderedDict()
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
    u["moved"] = bool(rec["moved"])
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
    out["improves"] = bool(out["after"]["macro"] > out["before"]["macro"]
                           and np.nanmax(out["after"]["centroid_mm"]) < np.nanmax(out["before"]["centroid_mm"]))
    return out


def prior_offset(R: Dict, u: Dict) -> Dict:
    import cnisp_prior_offset as cpo
    c, ca = load(u["s2"]["prior_c"])
    n, na = load(u["files"]["cnisp"])
    b, ba = load(u["s2"]["prior_b"])
    return cpo.measure((c > 0, ca), (n > 0, na), (b > 0, ba), u["grid"]["world_axis"])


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


def common_layers(n_layers: int, beyond_last_mm: float, fine_mm: float, iso_mm: float) -> int:
    """How many leading layers of a stage-2 grid have their centre inside the
    fine grid (closer than half a fine slice to its last slice centre): there the
    prior built from the fine grid and the one built from the dense grid of the
    main evaluation take the same voxels."""
    last = (n_layers - 1) * iso_mm - beyond_last_mm          # the last fine centre, from the first grid centre
    return max(0, min(int(n_layers), int(math.ceil((last + fine_mm / 2.0 - 1e-6) / iso_mm))))


def check_sim(R: Dict, sim: Dict, run2: Dict, rule: Optional[Dict], work: Path) -> List[str]:
    """Part 1 (and 2) of --check. -> failures."""
    pre, cfg = R["pre"], R["cfg"]
    lab = R["labels"]
    cid = ss.case_id(SIM_CASE, SIM_STEP)
    fails: List[str] = []
    say("=" * 100)
    say(f"1. EQUIVALENCE on a simulated series: {SIM_CASE}, step {SIM_STEP}, k forced to {SIM_K}")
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
    main_native = pre._b_prelabel_path(cfg, SIM_CASE, SIM_STEP)
    fa, faff = load(sim["files"]["nnunet"])
    ma, maff = load(main_native)
    c = e1b.compare_on_common(fa, faff, ma, maff)
    cs = tuple(slice(0, n) for n in c["common_shape"])
    verdict("stage-1 mask on the fine grid", c["same_grid"] and c["n_differ"] == 0,
            f"{main_native}: affine {'equal' if c['same_grid'] else 'DIFFERS'}, shapes {c['shape_a']} / {c['shape_b']}, "
            f"{c['n_differ']} voxels differ on the common extent {c['common_shape']}"
            + ("" if c["n_differ"] == 0 else f"; Dice there {fmt_dice(e1b.dice_arrays(fa[cs], ma[cs], lab))}"))
    # b. the stage-2 grid and the CT channel
    sb = rg.stored_input_dir(R["env_b"])
    mine, mine_aff = load(sim["s2"]["image"])
    st, st_aff = load(sb / "imagesTs" / f"{cid}_0000.nii.gz")
    same_grid = mine.shape == st.shape and np.allclose(mine_aff, st_aff, atol=1e-5)
    verdict("stage-2 grid", same_grid, f"shape {mine.shape} / {st.shape}, affine "
                                       f"{'equal' if np.allclose(mine_aff, st_aff, atol=1e-5) else 'DIFFERS'}")
    if same_grid:
        d = float(np.abs(mine.astype(np.float64) - st.astype(np.float64)).max())
        verdict("CT channel", d == 0.0, f"largest absolute difference {d:g}")
        # c. B's prior, on the common extent: up to half a fine slice beyond the last slice centre of the series
        pm, _ = load(sim["s2"]["prior_b"])
        ps, _ = load(sb / "prevsegTs" / f"{cid}.nii.gz")
        ends = sim["ends"]
        n_ax = mine.shape[ends["grid_axis"]]
        keep = common_layers(n_ax, ends["beyond_last_mm"], g["fine_mm"], R["iso"])
        sl = [slice(None)] * 3
        sl[ends["grid_axis"]] = slice(0, keep)
        inside = int((pm[tuple(sl)] != ps[tuple(sl)]).sum())
        total = int((pm != ps).sum())
        verdict("control B's prior", inside == 0, f"{inside} voxels differ on the common extent (the first {keep} of "
                                                  f"{n_ax} layers), {total - inside} beyond it")
    # d, e. U-CRC and D1 against the files of the main evaluation
    for m, env, ctrl in (("u_crc", R["env_b"], "B"), ("d1", None, None)):
        if m == "d1":
            main_p = Path(ss.run_names(STAGE2_FOLD, "all")["S_PRED_DIR"]) / f"{cid}.nii.gz"
            same_w = True
        else:
            new_p = rg.new_pred_dir(env, STAGE2_FOLD, "all") / f"{cid}.nii.gz"
            main_p = new_p if new_p.is_file() else rg.old_pred_dir(env, STAGE2_FOLD) / f"{cid}.nii.gz"
            fold = rg.model_dir(env) / f"fold_{STAGE2_FOLD}"
            same_w = weights_equal(fold / STAGE2_CHK, fold / rg.EVAL_CHK)
        if not main_p.is_file():
            verdict(e1b.METHODS[m], False, f"no file of the main evaluation: {main_p}")
            continue
        a, aa = load(sim["files"][m])
        b, ba = load(main_p)
        bit = a.shape == b.shape and np.allclose(aa, ba, atol=1e-5) and bool(np.array_equal(a, b))
        dice = dice_files(sim["files"][m], main_p)
        ok = bit or all(v >= e1b.DICE_EQUAL for v in dice.values() if v == v)
        verdict(e1b.METHODS[m], ok and same_w is not False,
                f"{main_p}: {'bit-identical' if bit else 'not bit-identical; Dice ' + fmt_dice(dice)}"
                + ("" if m == "d1" else f"; {STAGE2_CHK} and {rg.EVAL_CHK} hold "
                   + {True: "the same weights", False: "DIFFERENT weights", None: "(one is missing)"}[same_w]))
    # f. CNISP and C-CRC: report only
    arm = rg.arm_labels()["ARM_CNISP"]
    found = {(p["case"], p["step"]): p for p in rg.arm_pairs(ss.load_json(ss.PAPER_MASK_INDEX), arm)}.get((SIM_CASE, SIM_STEP))
    built_on = Path(pre._c_prelabel_path(cfg, SIM_CASE, SIM_STEP))
    if found is None:
        say(f"   CNISP (report only): the paper's index has no {arm!r} entry for this case and step; the file control C "
            f"is built on is {built_on}, its label scheme is not recorded: no Dice")
    else:
        main_cn, entry = Path(found["pred_path"]), found["entry"]
        say(f"   CNISP (report only; the file of the paper's {arm!r} arm, on the grid of the manual label, scheme "
            f"{entry['pred_scheme']}, offset {entry['offset_pred']}; "
            + ("the file control C is built on" if main_cn.resolve() == built_on.resolve()
               else f"NOT the file control C is built on, which is {built_on}") + "):")
        say(f"       here against the main evaluation ({main_cn}): Dice "
            f"{fmt_dice(dice_files(sim['files']['cnisp'], main_cn, entry['pred_scheme'], int(entry['offset_pred'])))}")
    new_c = rg.new_pred_dir(R["env_c"], STAGE2_FOLD, "all") / f"{cid}.nii.gz"
    main_c = new_c if new_c.is_file() else rg.old_pred_dir(R["env_c"], STAGE2_FOLD) / f"{cid}.nii.gz"
    say(f"   C-CRC (report only): here against the main evaluation ({main_c}): Dice "
        f"{fmt_dice(dice_files(sim['files']['c_crc'], main_c))}")
    if run2.get("failed"):
        fails.append(f"the second CNISP run failed: {run2['failed']}")
    else:
        say(f"       yardstick, two fits here (same inputs, same 03_infer call, two case names): CNISP Dice {fmt_dice(dice_files(sim['files']['cnisp'], run2['files']['cnisp']))}")
        say(f"                                 C-CRC Dice {fmt_dice(dice_files(sim['files']['c_crc'], run2['files']['c_crc']))}")
    po = prior_offset(R, sim)
    say(f"   control C's prior against the CNISP mask of the dense path, along the slice axis: "
        f"{po['a_b']:+.3f} mm (expected (fine - iso) / 2 = {po['expected']:+.3f} mm)")
    say("=" * 100)
    rule_k = e1b.fine_k(g["thick_mm"])
    say(f"2. THE SAME CASE with k from the rule: slice spacing {g['thick_mm']:.4f} mm gives k = {rule_k}")
    if rule is None:
        say(f"   the rule gives the forced k ({SIM_K}): the outputs of 1 are those of 2, nothing more is run")
    elif rule.get("failed"):
        fails.append(f"the simulated series with the rule's k failed: {rule['failed']}")
    else:
        body = []
        for m in e1b.METHODS:
            a = e1b.globe_centroids(*load(sim["files"][m]), lab["Globe"])
            b = e1b.globe_centroids(*load(rule["files"][m]), lab["Globe"])
            body.append([e1b.METHODS[m], fmt_dice(dice_files(rule["files"][m], sim["files"][m])),
                         ", ".join(f"{x['distance_mm']:.3f}" for x in e1b.match_globes(a, b))])
        print(rp.table(["method", "Dice against the output of 1", "globe centroid distance (mm)"], body))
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
    say(f"   stage-2 grid ({R['iso']:.7f} mm): first centre {np.round(ends['grid_first'], 3).tolist()} (thick series "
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
    say(f"   control C's prior against the CNISP mask of the dense path, along the slice axis: {po['a_b']:+.3f} mm "
        f"(expected (fine - iso) / 2 = {po['expected']:+.3f} mm); against control B's prior {po['a_c']:+.3f} mm")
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
    for r in rows:
        p = alignment.record_path(r["pair_id"], out_dir / rp.ALIGN_DIR.name)
        moved[r["pair_id"]] = bool(ss.load_json(p)["moved"]) if p.is_file() else None
    chosen, notes = e1b.check_pairs(rows, moved)
    for n in notes:
        say(f"check pairs: {n}")
    R = resolve(args)
    root = e1b_dir / "check"
    sim_ct = R["pre"].degraded_ct_path(R["cfg"], SIM_CASE, SIM_STEP)
    if not Path(sim_ct).is_file():
        raise ss.Stop(f"no stored degraded CT of {SIM_CASE} step {SIM_STEP}: {sim_ct}")
    import nibabel as nib
    sim_uid = "sim" + SIM_CASE.replace("atlas_", "").replace("_", "")     # no '_', no 'atlas_' prefix, no 'step'
    sim = {"uid": sim_uid, "thick": Path(sim_ct), "forced_k": SIM_K, "sim": True, "root": root / "sim_k_forced"}
    run2 = {"uid": sim_uid + "b", "thick": Path(sim_ct), "forced_k": SIM_K, "sim": True, "root": root / "sim_run2",
            "stage1_from": sim_uid}
    units = [sim, run2]
    rule = None
    if e1b.fine_k(e1b.slice_axis_of(nib.load(str(sim_ct)).affine)[1]) != SIM_K:
        rule = {"uid": sim_uid + "r", "thick": Path(sim_ct), "sim": True, "root": root / "sim_k_rule"}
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
    rec = {"code_commit": R["commit"], "checkpoints": R["checkpoints"], "iso_mm": R["iso"], "plan_iso_mm": R["plan_iso"],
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
    assert common_layers(300, 4.5, 0.5, 0.5) == 291          # centres 0 .. 145 mm are inside, 145.5 mm is not
    assert common_layers(300, 4.5, 4.5 / 9, 0.5) == 291 and common_layers(10, 0.0, 0.5, 0.5) == 10
    assert cnisp_group(True, 9, [1, 3, 5, 7, 9, 11], 2) == "main_yaml"
    assert cnisp_group(True, 10, [1, 3, 5, 7, 9, 11], 2) == cnisp_group(False, 9, [1, 3, 5, 7, 9, 11], 2) \
        == "private_yaml_axis2"
    print("  ok    the layers of a stage-2 grid inside the fine grid; the main CNISP test yaml only for the "
          "simulated series when its step is in the main step list")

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
             "tmp": {}, "times": OrderedDict(), "cnisp_yaml": "private_yaml_axis2", "cnisp_eyes": None}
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
             "iso": 0.5, "work": tmp / "work"}
        finalize(R, [u])
        rec = ss.load_json(record_of(u["files"]["cnisp"]))
        assert rec["fine_grid"]["k"] == 10 and rec["fine_grid"]["virtual_slice_mm"] == 0.5 \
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
    print("  ok    a pass without models (fabricated masks): the records carry k, the virtual spacing, the expected "
          "offset, the commit and every checkpoint; --resume skips it, another commit or checkpoint stops, no flag "
          "stops, --force removes the outputs first; a mask planted 2.25 mm off fails the centroid rule, the others "
          "pass; volumes of two 6 mm balls; two overlay PNGs written")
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
    return run_check(args) if args.check else run_all(args)


if __name__ == "__main__":
    sys.exit(main())
