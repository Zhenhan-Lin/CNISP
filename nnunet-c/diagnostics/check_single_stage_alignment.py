#!/usr/bin/env python3
"""Grid alignment of the single-stage predictions (Task D1, part G).

Runs on every D1 prediction of a test run BEFORE any metric is read (the
evaluation launcher refuses to start without its PASS record). It reads images
and headers; it resamples nothing, changes no grid and writes no image.

(i)  Grid. Shape and affine (within 1e-3) of each D1 prediction equal those of
     its input CT and of B's stored prediction of the same (case, step).

(ii) Centre of mass along the slice axis. For each structure: the centre of mass
     of the D1 prediction, of B's prediction and of the manual label, each on its
     own grid, taken to world mm through its own affine (no resampling). The
     slice axis is the world axis ``cnisp_slice_step_axis`` of the nnunet config
     that corrector.yaml names (0 = R-L, 1 = A-P, 2 = S-I). Reported per step as
     the signed offsets D1-B, D1-label and B-label, in mm and as a fraction of the
     slice spacing of the degraded scan (eff_res of the paper's index rounded to
     3 decimals, per case; the mean is the mean of the per-case fractions).

It FAILS when
  R1  at a step with at least 5 cases, |mean(D1-B)| is more than 0.1 of the slice
      spacing for any structure; or
  R2  at a step >= 3, all four structures are offset from the label in the same
      direction by more than 0.25 of the slice spacing. That is what a shift of
      half a slice spacing, or of (step-1)/2 native slices, looks like. R2 is
      evaluated for D1-label and for B-label. An offset that B shares is
      reported, not corrected: this check stops and says so.

    python3 nnunet-c/diagnostics/check_single_stage_alignment.py --fold 0 --selection subset
    python3 nnunet-c/diagnostics/check_single_stage_alignment.py --fold 0 --selection subset --verify
    python3 nnunet-c/diagnostics/check_single_stage_alignment.py --self-test

``--verify`` writes nothing: exit 0 only when the PASS record exists and was made
for exactly the prediction files that are in the folder now.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402

AFFINE_ATOL = 1e-3          # (i)  "within 1e-3"
R1_MIN_CASES = 5            # R1   a step with at least 5 cases
R1_MAX_FRACTION = 0.10      # R1   |mean(D1-B)| above this fraction of the slice spacing
R2_MIN_STEP = 3             # R2   at a step >= 3
R2_MAX_FRACTION = 0.25      # R2   all four structures beyond this, same direction
OFFSETS = ("d1_b", "d1_label", "b_label")
OFFSET_NAMES = {"d1_b": "D1-B", "d1_label": "D1-label", "b_label": "B-label"}


# ── arithmetic (numpy only) ──────────────────────────────────────────
def com_voxel(mask: np.ndarray) -> Optional[np.ndarray]:
    """Centre of mass of a binary mask in voxel coordinates (None when empty)."""
    mask = np.asarray(mask, dtype=bool)
    n = int(mask.sum())
    if n == 0:
        return None
    out = []
    for ax in range(3):
        other = tuple(a for a in range(3) if a != ax)
        profile = mask.sum(axis=other, dtype=np.int64)
        out.append(float((profile * np.arange(mask.shape[ax], dtype=np.float64)).sum()) / n)
    return np.asarray(out, dtype=np.float64)


def com_world_axis(mask: np.ndarray, affine: np.ndarray, ras_axis: int) -> Optional[float]:
    """World coordinate (mm) of the centre of mass along one RAS axis.

    The affine is linear, so the world centre of mass is the affine applied to the
    voxel centre of mass: nothing is resampled."""
    c = com_voxel(mask)
    if c is None:
        return None
    affine = np.asarray(affine, dtype=np.float64)
    return float(affine[ras_axis, :3] @ c + affine[ras_axis, 3])


def same_grid(shape_a, affine_a, shape_b, affine_b, atol: float = AFFINE_ATOL) -> bool:
    return (tuple(int(x) for x in shape_a[:3]) == tuple(int(x) for x in shape_b[:3])
            and bool(np.allclose(np.asarray(affine_a, dtype=float),
                                 np.asarray(affine_b, dtype=float), atol=atol)))


def measure_case(d1: Tuple[np.ndarray, np.ndarray], b: Tuple[np.ndarray, np.ndarray],
                 label: Tuple[np.ndarray, np.ndarray], ct_shape, ct_affine,
                 labels: Dict[str, int], ras_axis: int) -> Tuple[List[str], Dict[str, Dict]]:
    """One (case, step). ``d1``, ``b``, ``label`` are (label array in the nnU-Net
    scheme, affine), each on its own grid. Returns (grid problems, per structure
    {'d1', 'b', 'label'} world coordinates along the slice axis, None when empty)."""
    problems = []
    if not same_grid(d1[0].shape, d1[1], ct_shape, ct_affine):
        problems.append("D1 prediction is not on the grid of its input CT")
    if not same_grid(d1[0].shape, d1[1], b[0].shape, b[1]):
        problems.append("D1 prediction is not on the grid of B's prediction")
    coms: Dict[str, Dict] = {}
    for name, lab in labels.items():
        coms[name] = {
            "d1": com_world_axis(d1[0] == lab, d1[1], ras_axis),
            "b": com_world_axis(b[0] == lab, b[1], ras_axis),
            "label": com_world_axis(label[0] == lab, label[1], ras_axis),
        }
    return problems, coms


def offsets_of(coms: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    def diff(a, b_):
        return None if (a is None or b_ is None) else float(a - b_)
    return {"d1_b": diff(coms["d1"], coms["b"]),
            "d1_label": diff(coms["d1"], coms["label"]),
            "b_label": diff(coms["b"], coms["label"])}


def summarise(rows: Sequence[Dict], structures: Sequence[str]) -> List[Dict]:
    """rows: one per (case, structure) with step, slice_spacing and the three
    offsets in mm (None when a mask is empty). -> one entry per (step, structure)
    with, for each offset, n, mean mm and the mean of the per-case fractions."""
    out = []
    for step in sorted({int(r["step"]) for r in rows}):
        at = [r for r in rows if int(r["step"]) == step]
        n_cases = len({r["case_id"] for r in at})
        for s in structures:
            e = {"step": step, "n_cases": n_cases, "structure": s}
            for o in OFFSETS:
                mm = [r[o] for r in at if r["structure"] == s and r[o] is not None]
                fr = [r[o] / float(r["slice_spacing"]) for r in at
                      if r["structure"] == s and r[o] is not None]
                e[f"n_{o}"] = len(mm)
                e[f"mean_{o}_mm"] = float(np.mean(mm)) if mm else None
                e[f"mean_{o}_frac"] = float(np.mean(fr)) if fr else None
            out.append(e)
    return out


def evaluate(summary: Sequence[Dict], structures: Sequence[str]) -> Tuple[List[str], List[str]]:
    """The two rules. Returns (failures, notes)."""
    failures: List[str] = []
    notes: List[str] = []
    for step in sorted({e["step"] for e in summary}):
        at = {e["structure"]: e for e in summary if e["step"] == step}
        # R1
        for s in structures:
            e = at[s]
            n, m = e["n_d1_b"], e["mean_d1_b_frac"]
            if n < R1_MIN_CASES:
                continue
            if abs(m) > R1_MAX_FRACTION:
                failures.append(
                    f"R1 step {step}, {s}: mean(D1-B) = {m:+.3f} of the slice spacing "
                    f"({e['mean_d1_b_mm']:+.3f} mm, n={n}); limit {R1_MAX_FRACTION}")
        if any(at[s]["n_d1_b"] < R1_MIN_CASES for s in structures):
            notes.append(f"step {step}: fewer than {R1_MIN_CASES} cases "
                         f"({min(at[s]['n_d1_b'] for s in structures)}); R1 not applied")
        # R2
        if step < R2_MIN_STEP:
            continue
        tripped = {}
        for o in ("d1_label", "b_label"):
            m = [at[s][f"mean_{o}_frac"] for s in structures]
            if any(v is None for v in m):
                notes.append(f"step {step}: {OFFSET_NAMES[o]} undefined for a structure "
                             f"(empty mask); R2 not applied to it")
                tripped[o] = False
                continue
            tripped[o] = (all(v > R2_MAX_FRACTION for v in m) or all(v < -R2_MAX_FRACTION for v in m))
            if tripped[o]:
                tripped[o + "_text"] = ", ".join(f"{s} {v:+.3f}" for s, v in zip(structures, m))
        if tripped.get("d1_label"):
            shared = ("B's predictions show the same offset (B-label: "
                      f"{tripped['b_label_text']}): reported, not corrected"
                      if tripped.get("b_label") else "B's predictions do not show it")
            failures.append(
                f"R2 step {step}: all {len(structures)} structures of D1 are offset from the label in "
                f"the same direction by more than {R2_MAX_FRACTION} of the slice spacing "
                f"({tripped['d1_label_text']}). {shared}.")
        elif tripped.get("b_label"):
            failures.append(
                f"R2 step {step}: all {len(structures)} structures of B's stored predictions are offset "
                f"from the label in the same direction by more than {R2_MAX_FRACTION} of the slice "
                f"spacing ({tripped['b_label_text']}); D1's are not. This is an offset in the paper's "
                f"arm: reported, not corrected.")
    return failures, notes


def print_summary(summary: Sequence[Dict], structures: Sequence[str]) -> None:
    def cell(e, o):
        if e[f"mean_{o}_mm"] is None:
            return f"{'-':>9} {'-':>7} {e[f'n_{o}']:>3}"
        return f"{e[f'mean_{o}_mm']:>+9.3f} {e[f'mean_{o}_frac']:>+7.3f} {e[f'n_{o}']:>3}"
    print("  mean signed offset along the slice axis: mm, fraction of the slice spacing, n")
    print(f"  {'step':>4} {'cases':>5}  {'structure':<9} "
          + "  ".join(f"{OFFSET_NAMES[o]:>21}" for o in OFFSETS))
    for e in summary:
        print(f"  {e['step']:>4} {e['n_cases']:>5}  {e['structure']:<9} "
              + "  ".join(cell(e, o) for o in OFFSETS))


# ── the real run ─────────────────────────────────────────────────────
def native_slice_spacing(label_affine: np.ndarray, ras_axis: int) -> float:
    """Voxel size of the label grid along the voxel axis closest to the world slice axis."""
    a = np.asarray(label_affine, dtype=float)
    vox_ax = int(np.argmax(np.abs(a[ras_axis, :3])))
    return float(np.linalg.norm(a[:3, vox_ax]))


def run(args) -> int:
    import nibabel as nib
    import yaml
    sys.path.insert(0, str(ss.NNUNET_C / "scripts"))
    import single_stage_env as sse
    nn_labels = ss.nnunet_labels()                  # label ids (single copy, via lib/labels.py)
    from lib.labels import remap_to_nnunet          # manual label -> nnU-Net scheme (single copy)

    inv_path = Path(args.inventory)
    inv = ss.load_inventory(inv_path)
    env = ss.corrector_env(ss.B_CONTROL, args.config)
    sse.check_identity(inv, env)
    ss.check_pins(inv, whats=("b_test_map", "paper_mask_index"))
    chk = sse.gate_checkpoint(inv_path)
    fold = inv["b_run"]["fold"]
    if str(args.fold) != str(fold):
        raise ss.Stop(f"fold {args.fold} is not the fold B was trained on ({fold})")
    names = ss.run_names(fold, args.selection, args.chk, chk["checkpoint_rule"],
                         inv["paper"]["metrics_csv"])
    record_path = Path(names["S_ALIGNMENT_JSON"])
    pred_dir = Path(names["S_PRED_DIR"])
    s_map = ss.load_json(names["S_MAP"])
    cases = s_map["cases"]
    structures = list(s_map.get("structures", list(nn_labels)))
    labels = {s: int(nn_labels[s]) for s in structures}
    spacing_of = {p["case_id"]: p["slice_spacing"] for p in inv["paper"]["pairs"]}

    if args.verify:
        return verify(record_path, pred_dir, cases, inv_path)
    ss.refuse_overwrite(record_path)

    cfg_yaml = env.get("NNUNET_CONFIG_YAML")
    if not cfg_yaml or not Path(cfg_yaml).is_file():
        raise ss.Stop(f"the nnunet config that corrector.yaml names is not there: {cfg_yaml!r}")
    with open(cfg_yaml) as f:
        ncfg = yaml.safe_load(f) or {}
    if "cnisp_slice_step_axis" not in ncfg:
        raise ss.Stop(f"{cfg_yaml} has no cnisp_slice_step_axis: the slice axis is not stated")
    ras_axis = int(ncfg["cnisp_slice_step_axis"])
    b_pred_dir = Path(inv["test_inputs"]["b_pred_dir"])
    in_dir = Path(names["S_INPUT_DIR"])

    print("=" * 78)
    print(f"[align] fold {fold}, {args.selection}, checkpoint {names['S_CHK']}: {len(cases)} predictions")
    print(f"[align] D1 predictions: {pred_dir}")
    print(f"[align] B predictions:  {b_pred_dir}")
    print(f"[align] slice axis: world axis {ras_axis} (cnisp_slice_step_axis in {cfg_yaml})")
    print("=" * 78)

    missing = [c for c, e in cases.items() if not (pred_dir / e["pred_file"]).is_file()]
    if missing:
        raise ss.Stop(f"{len(missing)} of {len(cases)} D1 predictions are missing in {pred_dir}, "
                      f"e.g. {missing[:3]}. The check runs on every prediction of the run.")

    rows: List[Dict] = []
    grid_failures: List[str] = []
    files: Dict[str, str] = {}
    ratios: List[float] = []
    for i, (cid, c) in enumerate(sorted(cases.items()), 1):
        sp = ss.slice_spacing(spacing_of.get(cid))
        if sp is None:
            raise ss.Stop(f"{cid}: no slice spacing (eff_res) in the paper's index")
        p_d1, p_b = pred_dir / c["pred_file"], b_pred_dir / c["pred_file"]
        p_ct, p_gt = in_dir / f"{cid}_0000.nii.gz", Path(c["gt_label_path"])
        for p in (p_b, p_ct, p_gt):
            if not p.exists():
                raise ss.Stop(f"{cid}: missing {p}")
        d1_img, b_img, ct_img, gt_img = (nib.load(str(p)) for p in (p_d1, p_b, p_ct, p_gt))
        stv = {k: int(v) for k, v in c["gt_struct_to_value"].items()}
        gt_nn = remap_to_nnunet(np.asanyarray(gt_img.dataobj), stv, structures)
        problems, coms = measure_case(
            (np.asanyarray(d1_img.dataobj), d1_img.affine),
            (np.asanyarray(b_img.dataobj), b_img.affine),
            (gt_nn, gt_img.affine), ct_img.shape, ct_img.affine, labels, ras_axis)
        grid_failures += [f"(i) {cid}: {p}" for p in problems]
        geo = int(c["step"]) * native_slice_spacing(gt_img.affine, ras_axis)
        ratios.append(sp / geo if geo > 0 else float("nan"))
        for s in structures:
            rows.append({"case_id": cid, "source_id": c.get("source_id"), "step": int(c["step"]),
                         "slice_spacing": sp, "structure": s, **coms[s], **offsets_of(coms[s])})
        files[cid] = ss.sha256_file(p_d1)
        print(f"  [{i}/{len(cases)}] {cid}  slice spacing {sp:.3f} mm  "
              + ("grid ok" if not problems else "GRID DIFFERS"), flush=True)

    summary = summarise(rows, structures)
    failures, notes = evaluate(summary, structures)
    failures = grid_failures + failures
    n_empty = sum(1 for r in rows if r["d1"] is None or r["b"] is None or r["label"] is None)
    if n_empty:
        notes.append(f"{n_empty} (case, structure) entries have an empty mask in D1, B or the label; "
                     f"their offsets are undefined and not in the means")
    fin = [r for r in ratios if math.isfinite(r)]
    if fin:
        notes.append(f"slice spacing used (eff_res) / (step x label voxel size along the slice axis): "
                     f"{min(fin):.3f} .. {max(fin):.3f} over {len(fin)} cases (for reading)")

    print("-" * 78)
    print(f"(i) grid: {len(cases) - len({f.split(':')[0] for f in grid_failures})} of {len(cases)} D1 "
          f"predictions on the grid of their input CT and of B's prediction")
    print("(ii) centre of mass along the slice axis")
    print_summary(summary, structures)
    print(f"  for scale: half a slice spacing is 0.500; (step-1)/2 native slices is "
          + ", ".join(f"{(s - 1) / (2 * s):.3f} at step {s}"
                      for s in sorted({e['step'] for e in summary})))
    for n in notes:
        print(f"  note  {n}")
    status = "PASS" if not failures else "FAIL"
    for f in failures:
        print(f"  FAIL  {f}")
    print("-" * 78)
    print(f"ALIGNMENT: {status}")
    if failures:
        print("Nothing is corrected here. No metric of this run is to be read; tell the person "
              "who owns the comparison.")

    record_path.parent.mkdir(parents=True, exist_ok=True)
    with open(record_path, "x") as f:
        json.dump({
            "status": status, "failures": failures, "notes": notes,
            "fold": fold, "selection": args.selection, "checkpoint": names["S_CHK"],
            "pred_dir": str(pred_dir), "b_pred_dir": str(b_pred_dir),
            "ras_axis": ras_axis, "nnunet_config": str(cfg_yaml),
            "rules": {"affine_atol": AFFINE_ATOL, "r1_min_cases": R1_MIN_CASES,
                      "r1_max_fraction": R1_MAX_FRACTION, "r2_min_step": R2_MIN_STEP,
                      "r2_max_fraction": R2_MAX_FRACTION},
            "n_cases": len(cases), "per_step": summary, "per_case": rows, "files": files,
            "inventory_sha256": ss.sha256_file(inv_path),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "git_head": ss.git_head(),
        }, f, indent=1)
    print(f"[align] record -> {record_path}")
    return 0 if status == "PASS" else 2


def verify(record_path: Path, pred_dir: Path, cases: Dict, inv_path: Path) -> int:
    """Exit 0 only when the PASS record covers exactly the predictions that are there now."""
    if not record_path.is_file():
        raise ss.Stop(f"no alignment record at {record_path}. Run the alignment check first: "
                      f"no metric is read before it.")
    rec = ss.load_json(record_path)
    if rec.get("status") != "PASS":
        raise ss.Stop(f"the alignment check did not pass ({record_path}):\n"
                      + "\n".join(f"      - {f}" for f in rec.get("failures", [])))
    if rec.get("inventory_sha256") != ss.sha256_file(inv_path):
        raise ss.Stop(f"{record_path} was made for another inventory")
    files = rec.get("files", {})
    if set(files) != set(cases):
        raise ss.Stop(f"{record_path} covers {len(files)} predictions, the run has {len(cases)}: "
                      f"the check runs on every prediction. Move the record away and run it again.")
    changed = [c for c, e in cases.items()
               if not (pred_dir / e["pred_file"]).is_file()
               or ss.sha256_file(pred_dir / e["pred_file"]) != files[c]]
    if changed:
        raise ss.Stop(f"{len(changed)} prediction(s) are not the files the alignment check read, "
                      f"e.g. {changed[:3]}. Move the record away and run the check again.")
    print(f"[align] PASS record verified for {len(cases)} predictions: {record_path}")
    return 0


# ── self-test: synthetic masks, in memory only ───────────────────────
def _blob(shape, affine, centre_mm, radius_mm) -> np.ndarray:
    """A ball given in WORLD mm, rasterised on a grid (an array, not an image)."""
    idx = np.indices(shape, dtype=np.float64).reshape(3, -1)
    world = (np.asarray(affine)[:3, :3] @ idx) + np.asarray(affine)[:3, 3:4]
    d2 = ((world - np.asarray(centre_mm, dtype=np.float64)[:, None]) ** 2).sum(0)
    return (d2 <= radius_mm ** 2).reshape(shape)


def _synthetic(step: int, dz: float, shift_d1: Sequence[float], shift_b: Sequence[float],
               rng, labels: Dict[str, int], grid_d1=None):
    """One synthetic (case, step): a label on a native grid (slice thickness dz),
    D1 and B predictions on an isotropic 1 mm grid. ``shift_*`` are world shifts
    (mm) along S-I, one per structure, applied to the blob CENTRES (the masks are
    generated at the shifted place; no array is moved or resampled)."""
    lab_aff = np.diag([1.0, 1.0, dz, 1.0]); lab_aff[:3, 3] = [-10.0, -12.0, 5.0]
    iso_aff = np.diag([1.0, 1.0, 1.0, 1.0]); iso_aff[:3, 3] = [-10.0, -12.0, 5.0]
    lab_shape = (40, 40, int(round(60.0 / dz)))
    iso_shape = (40, 40, 60)
    base = {"ON": (10.0, 8.0, 38.0, 5.0), "Recti": (20.0, 12.0, 33.0, 6.0),
            "Globe": (12.0, 20.0, 30.0, 8.0), "Fat": (22.0, 24.0, 36.0, 7.0)}
    jit = rng.normal(0.0, 0.3, size=3)
    lab = np.zeros(lab_shape, np.uint8)
    d1 = np.zeros(iso_shape, np.uint8)
    b = np.zeros(iso_shape, np.uint8)
    for k, (name, v) in enumerate(labels.items()):
        x, y, z, r = base[name]
        c = np.array([x - 10.0, y - 12.0, z + 5.0]) + jit
        lab[_blob(lab_shape, lab_aff, c, r)] = v
        d1[_blob(iso_shape, iso_aff, c + [0, 0, shift_d1[k]], r)] = v
        b[_blob(iso_shape, iso_aff, c + [0, 0, shift_b[k]], r)] = v
    d1_aff = iso_aff if grid_d1 is None else grid_d1
    return (d1, d1_aff), (b, iso_aff), (lab, lab_aff), iso_shape, iso_aff


def _scenario(labels, cases_per_step: Dict[int, int], shift_d1, shift_b, seed=0, dz=0.6):
    """shift_*: function (step, slice spacing, native dz) -> 4 shifts in mm."""
    rng = np.random.default_rng(seed)
    rows, problems = [], []
    for step, n in cases_per_step.items():
        for i in range(n):
            sp = round(step * dz, 3)
            d1, b, lab, ct_shape, ct_aff = _synthetic(step, dz, shift_d1(step, sp, dz),
                                                      shift_b(step, sp, dz), rng, labels)
            pr, coms = measure_case(d1, b, lab, ct_shape, ct_aff, labels, ras_axis=2)
            problems += pr
            for s in labels:
                rows.append({"case_id": f"corr_c{i:02d}_step{step:02d}", "step": step,
                             "slice_spacing": sp, "structure": s, **coms[s], **offsets_of(coms[s])})
    summary = summarise(rows, list(labels))
    failures, notes = evaluate(summary, list(labels))
    return problems + failures, notes, summary


def _selftest() -> int:
    labels = ss.nnunet_labels()
    assert len(labels) == 4
    struct = list(labels)
    none = lambda step, sp, dz: [0.0] * 4                                   # noqa: E731
    half = lambda step, sp, dz: [0.5 * sp] * 4                              # noqa: E731
    native = lambda step, sp, dz: [0.5 * (step - 1) * dz] * 4               # noqa: E731
    counts = {2: 6, 3: 6, 6: 6, 9: 6}

    # arithmetic: the world centre of mass is the affine applied to the voxel one
    aff = np.array([[0.0, -0.5, 0.0, 12.0], [0.7, 0.0, 0.0, -3.0], [0.0, 0.0, -2.5, 80.0], [0, 0, 0, 1.0]])
    m = np.zeros((8, 9, 10), bool); m[2:5, 3:7, 4:6] = True
    assert np.allclose(com_voxel(m), [3.0, 4.5, 4.5])
    assert abs(com_world_axis(m, aff, 2) - (80.0 - 2.5 * 4.5)) < 1e-9       # flipped slice axis
    assert abs(com_world_axis(m, aff, 0) - (12.0 - 0.5 * 4.5)) < 1e-9       # permuted axes
    assert com_voxel(np.zeros((3, 3, 3), bool)) is None
    print("  ok    centre of mass: voxel -> world through the affine (flipped and permuted axes); "
          "an empty mask has none")

    f, notes, summ = _scenario(labels, counts, none, none)
    assert f == [], f
    worst = max(abs(e[f"mean_{o}_frac"]) for e in summ for o in OFFSETS)
    print(f"  ok    unmoved masks                      -> PASS (largest mean offset {worst:.3f} of the slice spacing)")

    f, _, summ = _scenario(labels, counts, half, none)
    assert any(x.startswith("R1 step 3") for x in f) and any(x.startswith("R2 step 3") for x in f)
    assert all(any(x.startswith(f"R1 step {s},") for x in f) for s in counts)
    assert not any(x.startswith("R2 step 2") for x in f), "R2 applied below step 3"
    e = next(x for x in summ if x["step"] == 6 and x["structure"] == "Globe")
    assert abs(e["mean_d1_b_frac"] - 0.5) < 0.03, e["mean_d1_b_frac"]
    print(f"  ok    D1 moved by half a slice spacing   -> FAIL by R1 at every step and by R2 at "
          f"steps >= 3 (measured {e['mean_d1_b_frac']:+.3f} at step 6)")

    f, _, summ = _scenario(labels, counts, native, none)
    for s in (3, 6, 9):
        e = next(x for x in summ if x["step"] == s and x["structure"] == "ON")
        assert abs(e["mean_d1_label_frac"] - (s - 1) / (2 * s)) < 0.03, (s, e["mean_d1_label_frac"])
        assert any(x.startswith(f"R2 step {s}:") for x in f), (s, f)
        assert any(x.startswith(f"R1 step {s},") for x in f), (s, f)
    got = ", ".join(f"{next(x for x in summ if x['step'] == s and x['structure'] == 'ON')['mean_d1_label_frac']:+.3f}"
                    f" at step {s}" for s in (3, 6, 9))
    print(f"  ok    D1 moved by (step-1)/2 native slices -> FAIL by R1 and R2 ({got}; "
          f"expected 0.333, 0.417, 0.444)")

    f, _, _ = _scenario(labels, counts, half, half)
    assert not any(x.startswith("R1") for x in f), f
    r2 = [x for x in f if x.startswith("R2")]
    assert len(r2) == 3 and all("B's predictions show the same offset" in x for x in r2), f
    print("  ok    D1 and B moved alike               -> FAIL by R2, 'B's predictions show the same offset'; "
          "R1 silent")

    f, _, _ = _scenario(labels, counts, none, half)
    assert any("B's stored predictions are offset" in x for x in f), f
    print("  ok    only B moved                       -> FAIL (R1, and R2 names B's stored predictions)")

    mixed = lambda step, sp, dz: [0.4 * sp, -0.4 * sp, 0.4 * sp, -0.4 * sp]   # noqa: E731
    f, _, _ = _scenario(labels, counts, mixed, mixed)
    assert f == [], f
    print("  ok    structures off in opposite directions, in D1 and B alike -> PASS (not a grid shift)")

    small = lambda step, sp, dz: [0.2 * sp] * 4                              # noqa: E731
    f, notes, _ = _scenario(labels, {3: 4, 6: 4}, small, none)
    assert f == [] and any("R1 not applied" in n for n in notes), (f, notes)
    f, _, _ = _scenario(labels, {3: 5, 6: 5}, small, none)
    assert len([x for x in f if x.startswith("R1")]) == 8 and not any(x.startswith("R2") for x in f), f
    print("  ok    D1 off by 0.2 of the slice spacing: R1 fails with 5 cases at a step, is not applied "
          "with 4 (said in a note); R2 (limit 0.25) silent")

    f, _, _ = _scenario(labels, {2: 6}, half, half)
    assert f == [], f
    print("  ok    step 2: an offset shared by D1 and B is below the R2 step limit -> not flagged by R2")

    # (i): another grid for D1 is caught, whatever the masks are
    rng = np.random.default_rng(1)
    shifted_aff = np.diag([1.0, 1.0, 1.0, 1.0]); shifted_aff[:3, 3] = [-10.0, -12.0, 5.0 + 0.5]
    d1, b, lab, ct_shape, ct_aff = _synthetic(6, 0.6, [0] * 4, [0] * 4, rng, labels, grid_d1=shifted_aff)
    pr, _ = measure_case(d1, b, lab, ct_shape, ct_aff, labels, 2)
    assert len(pr) == 2, pr
    d1, b, lab, ct_shape, ct_aff = _synthetic(6, 0.6, [0] * 4, [0] * 4, rng, labels)
    pr, _ = measure_case((d1[0][:, :, :-1], d1[1]), b, lab, ct_shape, ct_aff, labels, 2)
    assert len(pr) == 2, pr
    tiny = np.diag([1.0, 1.0, 1.0, 1.0]); tiny[:3, 3] = [-10.0, -12.0, 5.0 + 5e-4]
    assert same_grid(ct_shape, ct_aff, ct_shape, tiny) and not same_grid(ct_shape, ct_aff, ct_shape, shifted_aff)
    print("  ok    (i): an affine moved by 0.5 mm or another slice count is caught; 0.0005 mm is within 1e-3")

    # an empty structure is undefined, not zero
    rows = [{"case_id": "a", "step": 6, "slice_spacing": 3.6, "structure": s, "d1": None, "b": 1.0,
             "label": 1.0, **offsets_of({"d1": None, "b": 1.0, "label": 1.0})} for s in struct]
    sm = summarise(rows, struct)
    assert all(e["n_d1_b"] == 0 and e["mean_d1_b_frac"] is None and e["n_b_label"] == 1 for e in sm)
    ff, nn = evaluate(sm, struct)
    assert ff == [] and any("undefined" in n for n in nn)
    print("  ok    an empty mask gives an undefined offset (not 0); the rules skip it and say so")
    print("SINGLE-STAGE ALIGNMENT SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold")
    ap.add_argument("--selection", choices=ss.SELECTIONS)
    ap.add_argument("--chk", default=None, help="checkpoint of the run (default: B's checkpoint rule)")
    ap.add_argument("--verify", action="store_true",
                    help="write nothing; exit 0 only when the PASS record matches the predictions")
    ap.add_argument("--config", default=None, help="corrector.yaml (default: the repo's)")
    ap.add_argument("--inventory", default=str(ss.INVENTORY_JSON))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _selftest()
    if args.fold is None or not args.selection:
        ap.error("--fold and --selection are required")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
