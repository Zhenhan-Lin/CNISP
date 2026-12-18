#!/usr/bin/env python3
"""Read-only checks before the stage-2 predictions are made again (part A).

Reads the disk and prints; it predicts nothing and writes one record,
``nnunet-c/staging/_stage2_regen/checks.json``, which the regeneration launcher
and the alignment check read. Controls B ("Cascade UNet") and C ("Proposed").

A1  The weights behind the OLD prediction files. run_corrector_predict.sh uses
    checkpoint_best.pth by default, and nnunetv2 writes that file at every
    "New best EMA pseudo Dice" line. So: the last such line of the training log
    before the first old file was written, with its epoch; the epoch that was
    running; and every "[predict] nnUNet-C ckpt=" line found in nnunet-c/logs or
    in nohup output, which would say otherwise.

A2  The inputs of the NEW predictions: test_input/<name>/{imagesTs, prevsegTs,
    test_cases_map.json}. Whether they cover the arm's pairs of the paper's
    index; whether a file was written after the old prediction made from it.
    For C: which CNISP model, run and checkpoint the test priors come from,
    beside the prelabels C was trained on and the "CNISP" arm.
    STOP when the inputs do not cover the pairs, or when C's test priors and its
    training prelabels are shown to come from different CNISP models or
    checkpoints. What the disk does not record is printed as NOT SHOWN, never
    guessed. A difference from the "CNISP" arm is reported, not a STOP.

A3  Report only: log lines that name the checkpoint of the "nnUNet" arm; the
    entries of the old fold folders that are not one of the arm's predictions.

    python3 nnunet-c/diagnostics/stage2_checks.py
    python3 nnunet-c/diagnostics/stage2_checks.py --self-test
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import stage2_regen as rg  # noqa: E402

fmt_t = rg.fmt_t
_RE_032_MODEL = re.compile(r"model\s+:\s+(\S+)\s+\((best|latest)\)")
_RE_LOAD_BEST = re.compile(r"Loading best checkpoint: (\S+)")
_RE_LOAD_LATEST = re.compile(r"Loading checkpoint: (\S+)")
_RE_PREDICT = re.compile(r"\[predict\] nnUNet-C ckpt=(\S+)\s+CNISP ckpt=(\S+)")
_RE_NNUNET_CHK = re.compile(r"checkpoint_(final|best|latest)\.pth|-chk\s+\S+|checkpoint_name")

REBUILD_COVER = (
    "Rebuilding them: nnunet-c/scripts/build_corrector_testset.py --control <X> --layout cascade "
    "(the existing builder; it resamples the degraded CT and the prior to the iso grid, so its "
    "output must go to a NEW test_input folder and be compared with the stored files before use). "
    "That is a decision for you: the regeneration predicts only from stored inputs.")
REBUILD_CNISP = (
    "Rebuilding C's test priors from the checkpoint of its training prelabels: CNISP test inference "
    "(orbital_shape_prior_st1/scripts/03_infer.py --checkpoint <that one>, with "
    "--emit-iso-prelabel-dir into a NEW folder), then build_corrector_testset.py --control C "
    "--layout cascade into a NEW test_input folder. Both are existing code; both write images, so "
    "they are not started or built here.")


# ── pure logic (self-tested) ─────────────────────────────────────────
def input_report(pairs: Sequence[Dict], mt_image: Dict[str, Optional[float]],
                 mt_prev: Dict[str, Optional[float]], map_cases: Dict[str, Dict],
                 mt_old: Dict[str, Optional[float]]) -> Dict[str, List[str]]:
    """Coverage of the pairs and files newer than the old prediction made from them."""
    rep: Dict[str, List[str]] = {k: [] for k in (
        "no_image", "no_prevseg", "not_in_map", "map_differs", "no_old_pred", "image_newer", "prevseg_newer")}
    for p in pairs:
        cid = p["case_id"]
        if mt_image.get(cid) is None:
            rep["no_image"].append(cid)
        if mt_prev.get(cid) is None:
            rep["no_prevseg"].append(cid)
        m = map_cases.get(cid)
        if m is None:
            rep["not_in_map"].append(cid)
        elif (str(m.get("source_id")), int(m.get("step", -1))) != (p["case"], p["step"]) \
                or str(m.get("gt_label_path")) != str(p["gt_path"]) or m.get("pred_file") != f"{cid}.nii.gz":
            rep["map_differs"].append(cid)
        t_old = mt_old.get(cid)
        if t_old is None:
            rep["no_old_pred"].append(cid)
            continue
        if mt_image.get(cid) is not None and mt_image[cid] > t_old:
            rep["image_newer"].append(cid)
        if mt_prev.get(cid) is not None and mt_prev[cid] > t_old:
            rep["prevseg_newer"].append(cid)
    return rep


def inputs_verdict(rep: Dict[str, List[str]]) -> Tuple[bool, bool]:
    """(the inputs cover the pairs, no input is newer than its old prediction)."""
    cover = not (rep["no_image"] or rep["no_prevseg"] or rep["not_in_map"] or rep["map_differs"])
    unchanged = cover and not (rep["image_newer"] or rep["prevseg_newer"] or rep["no_old_pred"])
    return cover, unchanged


def cnisp_verdict(train: Dict, test: Dict) -> Tuple[str, List[str]]:
    """train/test: {'models': set of model names, 'checkpoints': set of 'best'/'latest'
    or checkpoint file names found on disk}. -> ('SAME' | 'DIFFERENT' | 'NOT SHOWN', lines)."""
    lines: List[str] = []
    status = "SAME"
    tm, sm = set(train.get("models") or ()), set(test.get("models") or ())
    if not tm or not sm:
        status = "NOT SHOWN"
        lines.append(f"CNISP model: training prelabels {sorted(tm) or 'not recorded'}, "
                     f"test priors {sorted(sm) or 'not recorded'}")
    elif tm != sm or len(tm) != 1:
        status = "DIFFERENT"
        lines.append(f"CNISP model differs: training prelabels {sorted(tm)}, test priors {sorted(sm)}")
    else:
        lines.append(f"CNISP model: {sorted(tm)[0]} for both")
    tc, sc = set(train.get("checkpoints") or ()), set(test.get("checkpoints") or ())
    if not tc or not sc:
        if status == "SAME":
            status = "NOT SHOWN"
        lines.append(f"CNISP checkpoint: training prelabels {sorted(tc) or 'not recorded on disk'}, "
                     f"test priors {sorted(sc) or 'not recorded on disk'}")
    elif tc != sc or len(tc) != 1:
        status = "DIFFERENT"
        lines.append(f"CNISP checkpoint differs: training prelabels {sorted(tc)}, test priors {sorted(sc)}")
    else:
        lines.append(f"CNISP checkpoint: {sorted(tc)[0]} for both")
    return status, lines


def extra_entries(names_with_mtime: Sequence[Tuple[str, float]], pair_files: Sequence[str]) -> List[Tuple[str, float]]:
    want = set(pair_files)
    return sorted((n, t) for n, t in names_with_mtime if n not in want)


# ── the disk ─────────────────────────────────────────────────────────
class Report:
    def __init__(self) -> None:
        self.stops: Dict[str, List[str]] = {}
        self.notes: List[str] = []

    def head(self, title: str) -> None:
        print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)

    def stop(self, control: str, msg: str) -> None:
        print(f"  STOP  {msg}")
        self.stops.setdefault(control, []).append(msg)

    def note(self, msg: str) -> None:
        print(f"  NOTE  {msg}")
        self.notes.append(msg)


def mtime(p: Path) -> Optional[float]:
    return p.stat().st_mtime if p.exists() else None


def span(ts: Sequence[float]) -> str:
    ts = [t for t in ts if t is not None]
    return f"{fmt_t(min(ts))} .. {fmt_t(max(ts))} ({len(ts)} files)" if ts else "no file"


def a1_weights(rep: Report, control: str, fold_dir: Path, t_first: Optional[float],
               t_last: Optional[float], predict_lines: Sequence[Dict]) -> Dict:
    out: Dict = {}
    logs = sorted(fold_dir.glob("training_log_*.txt"), key=lambda p: ss.log_name_time(p.name) or ())
    print(f"  fold folder: {fold_dir}")
    print(f"  old predictions written: {fmt_t(t_first)} .. {fmt_t(t_last)}")
    if not logs or t_first is None:
        rep.note(f"{control}: no training log or no old prediction; the weights behind the old files are not read")
        return out
    text = "\n".join(p.read_text(errors="replace") for p in logs)
    parsed = ss.merge_logs([ss.parse_training_log(p.read_text(errors="replace")) for p in logs])
    best, starts = rg.best_lines_with_time(text), rg.epoch_starts_with_time(text)
    done = rg.log_ts_to_epoch(parsed["done_ts"]) if parsed["done_ts"] else None
    w = rg.weights_at(best, starts, t_first)
    out = {"logs": [p.name for p in logs], "training_done": done, "at_first_old_file": w,
           "last_epoch_logged": parsed["epochs"][-1] if parsed["epochs"] else None}
    print(f"  training log(s): {[p.name for p in logs]}; 'Training done.' at {fmt_t(done)}; "
          f"last epoch logged {out['last_epoch_logged']}")
    if done is not None and t_first < done:
        print(f"  the first old file was written {(done - t_first) / 3600:.1f} h BEFORE the training ended")
    elif done is not None:
        print(f"  the first old file was written {(t_first - done) / 3600:.1f} h after the training ended")
    if w["best"] is None:
        print("  no 'New best EMA pseudo Dice' line before the first old file")
    else:
        b = w["best"]
        print(f"  last 'New best EMA pseudo Dice' before the first old file: epoch {b['epoch']} "
              f"(EMA {b['value']}), logged {b['ts']}; epoch running then: {w['epoch_running']}")
        print(f"  -> with the default CHK=checkpoint_best.pth the old files came from the weights of "
              f"epoch {b['epoch']} of {out['last_epoch_logged']} (0-based, as logged)")
    snaps = sorted((p.name, p.stat().st_mtime) for p in fold_dir.glob("checkpoint_epoch_*.pth"))
    earlier = [n for n, t in snaps if t <= t_first]
    print(f"  snapshot files that existed then: {earlier or 'none'}")
    mine = [h for h in predict_lines if "text" in h]
    if mine:
        print("  '[predict] nnUNet-C ckpt=' lines found (which control each belongs to is in the lines above it):")
        for h in mine:
            print(f"      {h['file']}:{h['line']}  (file written {fmt_t(h['mtime'])})  {h['text']}")
    else:
        print("  no '[predict] nnUNet-C ckpt=' line in nnunet-c/logs or nohup output: nothing says otherwise")
    out["snapshots_before_first_old_file"] = earlier
    return out


def a2_inputs(rep: Report, control: str, names: Dict, pairs: Sequence[Dict]) -> Dict:
    images, prevseg, map_p = Path(names["R_STORED_IMAGES"]), Path(names["R_STORED_PREVSEG"]), Path(names["R_STORED_MAP"])
    old = Path(names["R_OLD_PRED_DIR"])
    print(f"  imagesTs  {images}\n  prevsegTs {prevseg}\n  map       {map_p}")
    out: Dict = {"images_ts": str(images), "prevseg_ts": str(prevseg), "map": str(map_p)}
    if not map_p.is_file():
        rep.stop(control, f"test_cases_map.json is missing: {map_p}. {REBUILD_COVER}")
        out.update({"cover": False, "inputs_unchanged": False})
        return out
    cases = ss.load_json(map_p)["cases"]
    mt_i = {p["case_id"]: mtime(images / f"{p['case_id']}_0000.nii.gz") for p in pairs}
    mt_p = {p["case_id"]: mtime(prevseg / f"{p['case_id']}.nii.gz") for p in pairs}
    mt_o = {p["case_id"]: mtime(old / f"{p['case_id']}.nii.gz") for p in pairs}
    r = input_report(pairs, mt_i, mt_p, cases, mt_o)
    cover, unchanged = inputs_verdict(r)
    texts = {"no_image": "imagesTs file missing", "no_prevseg": "prevsegTs file missing",
             "not_in_map": "pair not in test_cases_map.json",
             "map_differs": "map entry differs from the paper's index (source, step, manual label or file name)",
             "no_old_pred": "old prediction missing",
             "image_newer": "imagesTs file written AFTER the old prediction made from it",
             "prevseg_newer": "prevsegTs file written AFTER the old prediction made with it"}
    print(f"  {len(pairs)} pairs of the paper's index; images {span(list(mt_i.values()))}")
    print(f"  prior masks {span(list(mt_p.values()))}")
    print(f"  map written {fmt_t(mtime(map_p))}; it lists {len(cases)} case(s)")
    for k in ("no_image", "no_prevseg", "not_in_map", "map_differs"):
        if r[k]:
            rep.stop(control, f"{len(r[k])} pair(s): {texts[k]}, e.g. {r[k][:3]}. {REBUILD_COVER}")
    for k in ("no_old_pred", "image_newer", "prevseg_newer"):
        if r[k]:
            rep.note(f"{control}: {len(r[k])} pair(s): {texts[k]}, e.g. {r[k][:3]}")
    t_first_old = min((t for t in mt_o.values() if t is not None), default=None)
    if t_first_old is not None and mtime(map_p) > t_first_old:
        print(f"  the map was written after the first old prediction ({fmt_t(t_first_old)}); "
              f"build_corrector_testset.py rewrites it at every run, also when it reuses the images")
    if cover:
        print(f"  ok    the stored inputs cover all {len(pairs)} pairs")
    print(f"  {'ok   ' if unchanged else 'NOTE '} inputs unchanged since the old predictions: "
          f"{'YES' if unchanged else 'NO'} (new vs old is compared pair by pair only when YES)")
    extra_i = sorted(p.name for p in images.glob("*.nii.gz")
                     if p.name not in {f"{q['case_id']}_0000.nii.gz" for q in pairs}) if images.is_dir() else []
    if extra_i:
        print(f"  {len(extra_i)} more file(s) in imagesTs that are not a pair of the table, e.g. {extra_i[:3]} "
              f"(the regeneration links only the pairs)")
    out.update({"cover": cover, "inputs_unchanged": unchanged, "report": r, "n_pairs": len(pairs),
                "map_sha256": ss.sha256_file(map_p), "t_first_old": t_first_old,
                "t_last_old": max((t for t in mt_o.values() if t is not None), default=None),
                "prevseg_mtime": [min((t for t in mt_p.values() if t), default=None),
                                  max((t for t in mt_p.values() if t), default=None)]})
    return out


def a2_cnisp(rep: Report, config: Optional[str], index: Sequence[Dict], c_pairs: Sequence[Dict],
             c_inputs: Dict, log_files: Sequence[Path]) -> Dict:
    """Where C's test priors and its training prelabels come from."""
    from lib.config import load_corrector_config
    if str(ss.REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(ss.REPO_ROOT))     # lib/prelabel.py imports the repo's nnunet package
    from lib import prelabel as pre
    cfg = load_corrector_config(config or str(ss.NNUNET_C / "configs" / "corrector.yaml"), caller_file=__file__)
    model = str(cfg["cnisp_model_name"])
    run_dir, test_iso, train_iso = pre._cnisp_run_dir(cfg), pre._cnisp_iso_root(cfg), pre._cnisp_train_iso_root(cfg)
    model_dir = Path(cfg["_resolved"]["cnisp_model_basedir"]) / model      # the weights (paths.yaml model_basedir)
    out: Dict = {"config_model": model, "run_dir": str(run_dir), "test_iso_root": str(test_iso),
                 "train_iso_root": str(train_iso)}
    print(f"  corrector.yaml: cnisp_model_name {model}, experiment {cfg['experiment']}, run_tag {cfg['run_tag']}")

    # the model folder
    ckpts = sorted((p.stat().st_mtime, p.name) for p in model_dir.glob("*.pth")) if model_dir.is_dir() else []
    print(f"  model folder {model_dir}:")
    best = [c for c in ckpts if c[1] == "best_checkpoint.pth"]
    periodic = [c for c in ckpts if c[1].startswith("checkpoint")]
    for t, n in (best + periodic[-2:]):
        print(f"      {n:<28} {fmt_t(t)}")
    out["model_checkpoints"] = [{"name": n, "mtime": t} for t, n in ckpts]
    newest_model = max((t for t, _ in ckpts), default=None)

    # test priors: prevsegTs <- cnisp_pred_test_iso <- the CNISP test run
    test_models, test_files, manifests = set(), [], []
    for step in sorted({p["step"] for p in c_pairs}):
        d = test_iso / f"native_space_step_{step:02d}"
        mf = d / "manifest.json"
        if not mf.is_file():
            continue
        m = ss.load_json(mf)
        manifests.append({k: m.get(k) for k in ("iso_mm", "step_size", "run_tag", "test_label_source", "experiment")})
        for p in c_pairs:
            name = m.get("by_source_id", {}).get(p["case"]) if p["step"] == step else None
            if name and (d / name).is_file():
                test_files.append(((d / name).stat().st_mtime, p["case_id"]))
    tags = sorted({(m["run_tag"], m["experiment"], m["test_label_source"]) for m in manifests})
    print(f"  test priors: prevsegTs {span(c_inputs.get('prevseg_mtime') or [])}")
    print(f"      built from {test_iso}: {span([t for t, _ in test_files])}; "
          f"manifests name (run_tag, experiment, label source) {tags}")
    if (cfg["run_tag"], cfg["experiment"]) in {(a, b) for a, b, _ in tags} or not tags:
        test_models.add(model)        # that run lives under the model folder corrector.yaml names
    by_cid = dict((c, t) for t, c in test_files)
    prev_lo = (c_inputs.get("prevseg_mtime") or [None])[0]
    later_iso = sorted(c for c, t in by_cid.items() if prev_lo is not None and t > (c_inputs.get("prevseg_mtime") or [0, 0])[1])
    if later_iso:
        rep.note(f"C: {len(later_iso)} iso test prelabel(s) on disk were written AFTER the prevsegTs files "
                 f"(e.g. {later_iso[:3]}): the stored prevsegTs are from an earlier CNISP emission than the "
                 f"iso prelabels that are on disk now")
    out["test"] = {"manifest_tags": [list(t) for t in tags], "iso_mtime": [min((t for t, _ in test_files), default=None),
                                                                           max((t for t, _ in test_files), default=None)],
                   "iso_newer_than_prevseg": later_iso}

    # training prelabels
    train_files = [p.stat().st_mtime for p in train_iso.glob("native_space_step_*/*.nii.gz")] if train_iso.is_dir() else []
    train_models = set()
    data_dir = pre._corrector_data_root(cfg) / (cfg.get("corrector_data", {}) or {}).get("cnisp_pred_dirname", "cnisp_pred")
    mfs = sorted(data_dir.glob("cnisp_pred_manifest*.json")) if data_dir.is_dir() else []
    for mf in mfs:
        try:
            train_models.add(str(ss.load_json(mf).get("model")))
        except Exception:  # noqa: BLE001
            pass
    print(f"  training prelabels: {train_iso}: {span(train_files)}")
    print(f"      {len(mfs)} cnisp_pred_manifest*.json in {data_dir} name model(s) {sorted(train_models) or 'none'}")
    out["train"] = {"iso_mtime": [min(train_files, default=None), max(train_files, default=None)],
                    "manifest_models": sorted(train_models)}

    # which checkpoint: only log lines can say
    train_ck, test_ck = set(), set()
    hits = (rg.grep_files(log_files, _RE_032_MODEL) + rg.grep_files(log_files, _RE_LOAD_BEST)
            + rg.grep_files(log_files, _RE_LOAD_LATEST) + rg.grep_files(log_files, _RE_PREDICT))
    shown = [h for h in hits if "text" in h and (model in h["text"] or _RE_PREDICT.search(h["text"]))]
    print(f"  log lines that name a CNISP checkpoint ({len(shown)} for this model, in {len(log_files)} log files):")
    t_train = out["train"]["iso_mtime"]
    for h in shown[:40]:
        print(f"      {h['file']}:{h['line']}  (file written {fmt_t(h['mtime'])})  {h['text']}")
        m = _RE_032_MODEL.search(h["text"])
        # a 032 worker log belongs to the training prelabels when it was written while they were
        if m and m.group(1) == model and t_train[0] is not None \
                and t_train[0] - 86400 <= h["mtime"] <= t_train[1] + 86400:
            train_ck.add(m.group(2))
        m = _RE_PREDICT.search(h["text"])
        if m and prev_lo is not None and abs(h["mtime"] - prev_lo) <= 86400:
            test_ck.add(m.group(2))
    if not shown:
        print("      none")
    print("  launcher defaults (what an unlogged run used unless overridden): run_corrector_cnisp.sh "
          "CHECKPOINT=latest (training prelabels); run_corrector_predict.sh CNISP_CHK=latest (test priors)")
    for name, ts in (("the training prelabels", t_train[0]), ("the test priors", out["test"]["iso_mtime"][0])):
        if newest_model is not None and ts is not None:
            print(f"      the newest file of the model folder is {'older' if newest_model < ts else 'NEWER'} "
                  f"than {name}" + ("" if newest_model < ts else ": 'latest' may have been another file then"))
    if newest_model is not None and t_train[0] is not None and out["test"]["iso_mtime"][0] is not None \
            and newest_model < min(t_train[0], out["test"]["iso_mtime"][0]):
        print("      so 'latest' named the same file at both times, and 'best' too; what the disk does not "
              "record is WHICH of the two each run was started with")
    status, lines = cnisp_verdict({"models": train_models, "checkpoints": train_ck},
                                  {"models": test_models, "checkpoints": test_ck})
    for ln in lines:
        print(f"  {ln}")
    print(f"  C's test priors and training prelabels, same CNISP model and checkpoint: {status}")
    if status == "DIFFERENT":
        rep.stop("C", "C's test priors and its training prelabels come from different CNISP models or "
                      "checkpoints (lines above). " + REBUILD_CNISP)
    elif status == "NOT SHOWN":
        rep.note("C: the disk does not record which CNISP checkpoint made the training prelabels or the test "
                 "priors (no manifest carries it, no log line was found); it is not shown that they are the "
                 "same, and not shown that they differ")
    out.update({"status": status, "lines": lines})

    # beside the "CNISP" arm of the table (reported, not a STOP)
    arms = rg.arm_labels()
    cn = rg.arm_pairs(index, arms["ARM_CNISP"])
    dirs = sorted({str(Path(p["pred_path"]).parent.parent) for p in cn})
    t_cn = [mtime(Path(p["pred_path"])) for p in cn]
    print(f"  the \"{arms['ARM_CNISP']}\" arm of the table reads {len(cn)} files under {dirs}: {span(t_cn)}")
    same_run = all(Path(d).resolve() == run_dir.resolve() for d in dirs) if dirs else False
    print(f"      same CNISP run folder as corrector.yaml names for C's priors: {'yes' if same_run else 'NO'}")
    t_cn_ok = [t for t in t_cn if t is not None]
    prev_hi = (c_inputs.get("prevseg_mtime") or [None, None])[1]
    if t_cn_ok and prev_hi is not None and min(t_cn_ok) > prev_hi:
        rep.note(f"C: the files of the \"{arms['ARM_CNISP']}\" arm were written "
                 f"({fmt_t(min(t_cn_ok))}) AFTER C's test priors ({fmt_t(prev_hi)}): the table's CNISP masks "
                 f"are a later write of that run than the priors C predicts from. Whether their content "
                 f"differs is not read here (the priors are on another grid).")
    out["cnisp_arm"] = {"dirs": dirs, "mtime": [min(t_cn_ok, default=None), max(t_cn_ok, default=None)],
                        "same_run_dir": same_run}
    return out


def run(args) -> int:
    out_path = Path(args.out)
    ss.refuse_overwrite(out_path)
    ss.need_env("nnUNet_results")
    rep = Report()
    index_p = Path(args.mask_index)
    index = ss.load_json(index_p)
    arms = rg.arm_labels()
    fold = args.fold
    rep.head("Stage-2 predictions: read-only checks (part A)")
    print(f"  host {platform.node()}   {fmt_t(time.time())}   HEAD {ss.git_head()}")
    print(f"  paper's index: {index_p}  (sha256 {ss.sha256_file(index_p)[:12]}..)")
    counts: Dict[str, int] = {}
    for e in index:
        counts[e.get("arm")] = counts.get(e.get("arm"), 0) + 1
    print("  arms: " + ", ".join(f"{a} ({n})" for a, n in sorted(counts.items(), key=lambda x: str(x[0]))))

    log_files = rg.log_like_files(ss.NNUNET_C / "logs") + rg.log_like_files(ss.REPO_ROOT, ss.NNUNET_C, recursive=False)
    predict_lines = rg.grep_files(log_files, rg._GREP_CKPT)
    record: Dict = {"controls": {}, "fold": str(fold), "mask_index": str(index_p),
                    "mask_index_sha256": ss.sha256_file(index_p)}
    per: Dict[str, Dict] = {}
    for control in rg.CONTROLS:
        env = ss.corrector_env(control, args.config)
        names = rg.run_names(control, env, fold, "all")
        pairs = rg.stage2_pairs(index, control, env, fold)
        old = Path(names["R_OLD_PRED_DIR"])
        t_old = [mtime(old / f"{p['case_id']}.nii.gz") for p in pairs]
        t_ok = [t for t in t_old if t is not None]
        rep.head(f"A1  {control} (\"{names['R_ARM']}\"): the weights behind the old files")
        w = a1_weights(rep, control, Path(names["R_FOLD_DIR"]), min(t_ok, default=None),
                       max(t_ok, default=None), predict_lines)
        rep.head(f"A2  {control} (\"{names['R_ARM']}\"): the inputs of the new predictions")
        inp = a2_inputs(rep, control, names, pairs)
        per[control] = {"env": env, "names": names, "pairs": pairs, "inputs": inp}
        record["controls"][control] = {"arm": names["R_ARM"], "weights": w, "inputs": inp,
                                       "dataset": ss.dataset_dirname(env)}

    rep.head("A2  C: the CNISP model, run and checkpoint behind the priors")
    record["cnisp"] = a2_cnisp(rep, args.config, index, per["C"]["pairs"], per["C"]["inputs"], log_files)

    rep.head("A3  Report only")
    nn_logs = rg.log_like_files(ss.REPO_ROOT / "nnunet")
    hits = [h for h in rg.grep_files(nn_logs, _RE_NNUNET_CHK) if "text" in h]
    print(f"  \"{arms['ARM_NNUNET']}\" arm: log lines under nnunet/ that name a checkpoint "
          f"({len(hits)} in {len(nn_logs)} log files):")
    for h in hits[:20]:
        print(f"      {h['file']}:{h['line']}  (file written {fmt_t(h['mtime'])})  {h['text']}")
    if not hits:
        print("      none: no log shows which checkpoint that arm was predicted with")
    record["nnunet_arm_log_lines"] = hits[:20]
    for control in rg.CONTROLS:
        old = Path(per[control]["names"]["R_OLD_PRED_DIR"])
        ent = [(p.name, p.stat().st_mtime) for p in old.iterdir()] if old.is_dir() else []
        extra = extra_entries(ent, [f"{p['case_id']}.nii.gz" for p in per[control]["pairs"]])
        print(f"  {old}: {len(extra)} entr(ies) that are not one of the arm's {len(per[control]['pairs'])} predictions")
        for n, t in sorted(extra, key=lambda x: x[1]):
            print(f"      {fmt_t(t)}  {n}")
        record["controls"][control]["extra_entries"] = [{"name": n, "mtime": t} for n, t in extra]

    status = "STOP" if rep.stops else "PASS"
    rep.head(f"PART A: {status}")
    for c, msgs in rep.stops.items():
        for m in msgs:
            print(f"  STOP  {c}: {m}")
    for n in rep.notes:
        print(f"  NOTE  {n}")
    for c in rg.CONTROLS:
        record["controls"][c]["status"] = "STOP" if c in rep.stops else "PASS"
        record["controls"][c]["stops"] = rep.stops.get(c, [])
    record.update({"status": status, "notes": rep.notes, "host": platform.node(),
                   "git_head": ss.git_head(), "created": time.strftime("%Y-%m-%d %H:%M:%S %Z")})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x") as f:
        json.dump(record, f, indent=1, default=str)
    print(f"\n  wrote {out_path}")
    return 0 if status == "PASS" else 2


def _selftest() -> int:
    # A1: which weights checkpoint_best.pth held at a time
    log = "\n".join([
        "2026-07-16 12:25:32.350363: This split has 160 training and 40 validation cases.",
        "2026-07-16 12:30:00.000000: Epoch 0",
        "2026-07-16 12:34:00.000000: Pseudo dice [np.float32(0.5), np.float32(0.5)]",
        "2026-07-16 12:34:01.000000: Yayy! New best EMA pseudo Dice: 0.5",
        "2026-07-16 12:35:00.000000: Epoch 1",
        "2026-07-16 12:39:00.000000: Pseudo dice [0.7, 0.7]",
        "2026-07-16 12:39:01.000000: Yayy! New best EMA pseudo Dice: 0.52",
        "2026-07-16 12:40:00.000000: Epoch 2",
        "2026-07-16 12:44:00.000000: Pseudo dice [0.1, 0.1]",
        "2026-07-16 12:45:00.000000: Epoch 3",
        "2026-07-16 12:49:00.000000: Pseudo dice [0.9, 0.9]",
        "2026-07-16 12:49:01.000000: Yayy! New best EMA pseudo Dice: 0.56",
        "2026-07-16 12:49:30.000000: Training done.",
    ])
    best, starts = rg.best_lines_with_time(log), rg.epoch_starts_with_time(log)
    assert [b["epoch"] for b in best] == [0, 1, 3] and [e for e, _ in starts] == [0, 1, 2, 3]
    t = rg.log_ts_to_epoch("2026-07-16 12:47:00")
    w = rg.weights_at(best, starts, t)
    assert w["best"]["epoch"] == 1 and w["epoch_running"] == 3 and w["n_best_before"] == 2
    assert rg.weights_at(best, starts, rg.log_ts_to_epoch("2026-07-16 12:00:00"))["best"] is None
    assert rg.weights_at(best, starts, rg.log_ts_to_epoch("2026-07-16 13:00:00"))["best"]["epoch"] == 3
    print("  ok    A1: files written during epoch 3 came from the best of epoch 1; after the end, from epoch 3; "
          "before the first best line, from none")

    # A2: coverage and files newer than the old prediction
    pairs = [{"case": "a", "step": 3, "case_id": "corr_a_step03", "gt_path": "/g/a.nii.gz"},
             {"case": "b", "step": 6, "case_id": "corr_b_step06", "gt_path": "/g/b.nii.gz"}]
    cases = {"corr_a_step03": {"source_id": "a", "step": 3, "gt_label_path": "/g/a.nii.gz", "pred_file": "corr_a_step03.nii.gz"},
             "corr_b_step06": {"source_id": "b", "step": 6, "gt_label_path": "/g/b.nii.gz", "pred_file": "corr_b_step06.nii.gz"}}
    both = {"corr_a_step03": 10.0, "corr_b_step06": 10.0}
    old = {"corr_a_step03": 20.0, "corr_b_step06": 20.0}
    assert inputs_verdict(input_report(pairs, both, both, cases, old)) == (True, True)
    r = input_report(pairs, dict(both, corr_b_step06=30.0), both, cases, old)
    assert r["image_newer"] == ["corr_b_step06"] and inputs_verdict(r) == (True, False)
    r = input_report(pairs, both, dict(both, corr_a_step03=25.0), cases, old)
    assert r["prevseg_newer"] == ["corr_a_step03"] and inputs_verdict(r) == (True, False)
    r = input_report(pairs, dict(both, corr_a_step03=None), both, cases, old)
    assert r["no_image"] == ["corr_a_step03"] and inputs_verdict(r) == (False, False)
    r = input_report(pairs, both, dict(both, corr_b_step06=None), cases, old)
    assert r["no_prevseg"] == ["corr_b_step06"] and inputs_verdict(r)[0] is False
    r = input_report(pairs, both, both, {"corr_a_step03": cases["corr_a_step03"]}, old)
    assert r["not_in_map"] == ["corr_b_step06"] and inputs_verdict(r)[0] is False
    wrong = dict(cases, corr_b_step06=dict(cases["corr_b_step06"], gt_label_path="/g/other.nii.gz"))
    assert input_report(pairs, both, both, wrong, old)["map_differs"] == ["corr_b_step06"]
    r = input_report(pairs, both, both, cases, dict(old, corr_a_step03=None))
    assert r["no_old_pred"] == ["corr_a_step03"] and inputs_verdict(r) == (True, False)
    print("  ok    A2: a missing image, prior or map entry, or a map entry with another label, is not covered; "
          "an input newer than its old prediction is 'changed'")

    # A2, C: same model and checkpoint?
    s, _ = cnisp_verdict({"models": {"m"}, "checkpoints": {"latest"}}, {"models": {"m"}, "checkpoints": {"latest"}})
    assert s == "SAME"
    assert cnisp_verdict({"models": {"m"}, "checkpoints": {"latest"}}, {"models": {"m"}, "checkpoints": {"best"}})[0] == "DIFFERENT"
    assert cnisp_verdict({"models": {"m"}, "checkpoints": {"latest"}}, {"models": {"n"}, "checkpoints": {"latest"}})[0] == "DIFFERENT"
    assert cnisp_verdict({"models": {"m"}, "checkpoints": set()}, {"models": {"m"}, "checkpoints": {"latest"}})[0] == "NOT SHOWN"
    assert cnisp_verdict({"models": set(), "checkpoints": {"latest"}}, {"models": {"m"}, "checkpoints": {"latest"}})[0] == "NOT SHOWN"
    assert cnisp_verdict({"models": {"m"}, "checkpoints": {"latest", "best"}}, {"models": {"m"}, "checkpoints": {"latest"}})[0] == "DIFFERENT"
    assert cnisp_verdict({"models": {"m"}, "checkpoints": set()}, {"models": {"n"}, "checkpoints": set()})[0] == "DIFFERENT"
    print("  ok    A2 (C): SAME only when model and checkpoint are recorded and equal; a recorded difference is "
          "DIFFERENT; an unrecorded one is NOT SHOWN, never SAME")

    # A3: entries that are not the arm's predictions
    ent = [("corr_a_step03.nii.gz", 1.0), ("eval_B.csv", 9.0), ("plans.json", 2.0)]
    assert extra_entries(ent, ["corr_a_step03.nii.gz"]) == [("eval_B.csv", 9.0), ("plans.json", 2.0)]
    print("  ok    A3: entries of a fold folder that are not one of the arm's predictions are listed")

    # the log greps
    assert _RE_PREDICT.search("[predict] nnUNet-C ckpt=checkpoint_best.pth   CNISP ckpt=latest").groups() == \
        ("checkpoint_best.pth", "latest")
    assert _RE_032_MODEL.search("  model        : orbital_ad_v6_5_gt (latest)").groups() == ("orbital_ad_v6_5_gt", "latest")
    assert rg._GREP_CKPT.search("[predict] nnUNet-C ckpt=checkpoint_final.pth   CNISP ckpt=latest")
    print("  ok    the lines of run_corrector_predict.sh and of 032_cnisp_infer_corrector.py are recognised")
    print("STAGE-2 CHECKS SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", default="0")
    ap.add_argument("--config", default=None, help="corrector.yaml (default: the repo's)")
    ap.add_argument("--mask-index", default=str(ss.PAPER_MASK_INDEX))
    ap.add_argument("--out", default=str(rg.CHECKS_JSON))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    return _selftest() if args.self_test else run(args)


if __name__ == "__main__":
    sys.exit(main())
