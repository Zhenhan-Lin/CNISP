#!/usr/bin/env python3
"""Where does control C's prior sit along the slice axis, in the main evaluation?

A reading of orbital_shape_prior_st1/engine/native_mapping.py
(map_iso_results_to_native) says that the isotropic CNISP mask, from which
control C's prior is built, is placed (native slice spacing - iso spacing) / 2
further along the slice axis (towards higher slice indices of the native grid)
than the dense path (map_results_to_native, native_space_step_XX) places the
same reconstruction. This script measures it on the stored files of the main
evaluation. It reads images and headers and prints; it writes nothing.

For every (case, step) of control C's stored test input:
  (a) the foreground of control C's prior as stored in its test input
      (prevsegTs/<case>.nii.gz; the channels <case>_0001.. of a stacked input)
  (b) the foreground of the CNISP mask of the same case and step placed by the
      dense path: native_space_step_XX/ of the CNISP run that control C is
      built on (lib/prelabel.py::_c_prelabel_path, the run the iso prior was
      emitted by). Whether the paper's index names the same file for its CNISP
      arm is counted and printed.
  (c) the foreground of control B's prior as stored in its test input
The centroid is the mean world position of the foreground voxels. A difference
is its component along the slice axis of the native grid of (b), positive
towards higher slice indices, in mm.

Printed: per case and step the native slice spacing, the iso spacing of the
prior, (native - iso) / 2, (a) - (b) and (a) - (c); the mean of (a) - (b) by
native slice spacing; and the slice spacing of the scans the stage-2 models
were trained on (min, median, max).

    python3 nnunet-c/diagnostics/cnisp_prior_offset.py
    python3 nnunet-c/diagnostics/cnisp_prior_offset.py --self-test
"""

from __future__ import annotations

import argparse
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import single_stage as ss  # noqa: E402
from lib import stage2_regen as rg  # noqa: E402
from lib import real_pairs as rp  # noqa: E402

STAGE2_FOLD = 0
N_PRIOR_CHANNELS = 4


# ── arithmetic (no file) ─────────────────────────────────────────────
def slice_direction(affine, ras_axis: int) -> Tuple[int, np.ndarray, float]:
    """(voxel axis, unit world direction of increasing index, voxel size) of the
    voxel axis of a grid that is closest to the world axis ``ras_axis``."""
    a = np.asarray(affine, dtype=float)
    ax = int(np.argmax(np.abs(a[ras_axis, :3])))
    col = a[:3, ax]
    n = float(np.linalg.norm(col))
    return ax, col / n, n


def foreground_centroid(fg, affine) -> Optional[np.ndarray]:
    """Mean world position of the True voxels (None when there are none)."""
    idx = np.nonzero(np.asarray(fg))
    if idx[0].size == 0:
        return None
    c = np.array([float(i.mean()) for i in idx] + [1.0])
    return (np.asarray(affine, dtype=float) @ c)[:3]


def along(a: Optional[np.ndarray], b: Optional[np.ndarray], u: np.ndarray) -> Optional[float]:
    return None if a is None or b is None else float(np.dot(a - b, u))


def expected_offset(native_mm: float, iso_mm: float) -> float:
    return (float(native_mm) - float(iso_mm)) / 2.0


def measure(prior_c, cnisp_dense, prior_b, ras_axis: int) -> Dict:
    """Each argument: (foreground bool array, affine) or None."""
    _, u, native = slice_direction(cnisp_dense[1], ras_axis)
    _, _, iso = slice_direction(prior_c[1], ras_axis)
    ca, cb = foreground_centroid(*prior_c), foreground_centroid(*cnisp_dense)
    cc = foreground_centroid(*prior_b) if prior_b is not None else None
    return {"native": native, "iso": iso, "expected": expected_offset(native, iso),
            "a_b": along(ca, cb, u), "a_c": along(ca, cc, u)}


def by_spacing(rows: Sequence[Dict], decimals: int = 3) -> List[Dict]:
    groups: "OrderedDict[float, List[Dict]]" = OrderedDict()
    for r in sorted(rows, key=lambda r: r["native"]):
        groups.setdefault(round(r["native"], decimals), []).append(r)
    out = []
    for sp, rs in groups.items():
        e = {"native": sp, "cases": len({r["case"] for r in rs}), "n": len(rs),
             "expected": float(np.mean([r["expected"] for r in rs]))}
        for k in ("a_b", "a_c"):
            v = np.array([r[k] for r in rs if r[k] is not None], dtype=float)
            e[k] = None if v.size == 0 else {"n": int(v.size), "mean": float(v.mean()),
                                               "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
                                               "min": float(v.min()), "max": float(v.max())}
        out.append(e)
    return out


# ── files ────────────────────────────────────────────────────────────
def load_prior(input_dir: Path, cid: str):
    """(foreground, affine, which layout) of a stored stage-2 prior, or None."""
    import nibabel as nib
    p = input_dir / "prevsegTs" / f"{cid}.nii.gz"
    if p.is_file():
        img = nib.load(str(p))
        return np.asanyarray(img.dataobj) > 0, img.affine, "prevsegTs"
    chans = [input_dir / "imagesTs" / f"{cid}_{c:04d}.nii.gz" for c in range(1, N_PRIOR_CHANNELS + 1)]
    if all(c.is_file() for c in chans):
        fg, aff = None, None
        for c in chans:
            img = nib.load(str(c))
            m = np.asanyarray(img.dataobj) > 0.5
            fg, aff = (m if fg is None else (fg | m)), img.affine
        return fg, aff, "channels 1-4"
    return None


def f(v, spec="+.3f") -> str:
    return "-" if v is None or (isinstance(v, float) and v != v) else format(v, spec)


def stage2_training_spacing(env_b, env_c, ras_axis: int, fold: int) -> None:
    import nibabel as nib
    import real_pairs_overlap as ov
    print(f"\nSlice spacing of the scans behind the stage-2 training data (fold {fold})")
    roots = ss.need_env("nnUNet_preprocessed")
    S = ov.load_stage2([env_b, env_c], roots["nnUNet_preprocessed"], fold)
    for k, v in S["facts"].items():
        print(f"  {k}: {v}")
    for w in S["why"]:
        print(f"  STOP of the scan list: {w}")
    sp, missing = [], []
    for sid, r in S["scans"].items():
        src = r.get("file") or ""
        if not src or not Path(src).is_file():
            missing.append(sid)
            continue
        sp.append(slice_direction(nib.load(src).affine, ras_axis)[2])
    if missing:
        print(f"  {len(missing)} scan(s) without a readable source image (corrector_data_manifest.json), e.g. "
              f"{missing[:3]}")
    if not sp:
        print("  no source image could be read: no spacing to print")
        return
    v = np.array(sp)
    print(f"  {v.size} scans: min {v.min():.4f} mm, median {float(np.median(v)):.4f} mm, max {v.max():.4f} mm")
    vals, counts = np.unique(np.round(v, 3), return_counts=True)
    print(rp.table(["slice spacing (mm)", "scans"], [[f"{a:.3f}", int(c)] for a, c in zip(vals, counts)]))


def run(args) -> int:
    import nibabel as nib
    import yaml
    env_b, env_c = ss.corrector_env("B", args.config), ss.corrector_env("C", args.config)
    cfg_yaml = env_c.get("NNUNET_CONFIG_YAML")
    if not cfg_yaml or not Path(cfg_yaml).is_file():
        raise ss.Stop(f"the nnunet config that corrector.yaml names is not there: {cfg_yaml!r}")
    with open(cfg_yaml) as fh:
        ncfg = yaml.safe_load(fh) or {}
    if "cnisp_slice_step_axis" not in ncfg:
        raise ss.Stop(f"{cfg_yaml} has no cnisp_slice_step_axis: the slice axis is not stated")
    ras_axis = int(ncfg["cnisp_slice_step_axis"])
    dir_c, dir_b = rg.stored_input_dir(env_c), rg.stored_input_dir(env_b)
    map_c = dir_c / "test_cases_map.json"
    if not map_c.is_file():
        raise ss.Stop(f"no {map_c}: control C's stored test input is not there")
    cases = ss.load_json(map_c)["cases"]
    arm = rg.arm_labels()["ARM_CNISP"]
    cnisp = {(p["case"], p["step"]): p for p in rg.arm_pairs(ss.load_json(args.mask_index), arm)}
    from lib.config import load_corrector_config
    from lib import prelabel as pre
    cfg = load_corrector_config(args.config or str(ss.NNUNET_C / "configs" / "corrector.yaml"), caller_file=__file__)
    run_dir = pre._cnisp_run_dir(cfg)
    print(f"[prior-offset] code {ss.git_head()}; nothing is written")
    print(f"[prior-offset] (a) control C's stored prior: {dir_c}")
    print(f"[prior-offset] (b) the dense-path masks of the CNISP run control C is built on: "
          f"{run_dir}/native_space_step_XX/")
    print(f"[prior-offset] (c) control B's stored prior: {dir_b}")
    print(f"[prior-offset] slice axis: world axis {ras_axis} (cnisp_slice_step_axis in {cfg_yaml}); a difference "
          f"is positive towards higher slice indices of the native grid of (b)")
    print(f"[prior-offset] iso spacing in the config (PREDICT_ISO_MM): {env_c.get('PREDICT_ISO_MM', '-')}\n")

    rows, skipped, layouts = [], [], set()
    in_index = {"same file": 0, "another file": 0, "no entry": 0}
    for cid in sorted(cases, key=lambda c: (cases[c]["source_id"], int(cases[c]["step"]))):
        sid, step = str(cases[cid]["source_id"]), int(cases[cid]["step"])
        a = load_prior(dir_c, cid)
        try:
            b_path = Path(pre._c_prelabel_path(cfg, sid, step))
        except (FileNotFoundError, KeyError) as e:
            b_path, why_b = None, str(e)
        if a is None or b_path is None or not b_path.is_file():
            skipped.append((cid, "control C's prior is not stored" if a is None else
                            why_b if b_path is None else f"missing {b_path}"))
            continue
        entry = cnisp.get((sid, step))
        in_index["same file" if entry and Path(entry["pred_path"]).resolve() == b_path.resolve() else
                 "another file" if entry else "no entry"] += 1
        layouts.add(a[2])
        b_img = nib.load(str(b_path))
        c = load_prior(dir_b, cid)
        m = measure(a[:2], (np.asanyarray(b_img.dataobj) > 0, b_img.affine), None if c is None else c[:2], ras_axis)
        rows.append({"case": sid, "step": step, **m})
        print(f"  {len(rows):>3} {sid} step {step:02d}: native {m['native']:.3f}  iso {m['iso']:.4f}  "
              f"(native-iso)/2 {m['expected']:+.3f}  (a)-(b) {f(m['a_b'])}  (a)-(c) {f(m['a_c'])}", flush=True)

    print(f"\nPer case and step, mm along the slice axis ({len(rows)} measured, {len(skipped)} skipped; "
          f"prior read from: {', '.join(sorted(layouts)) or '-'})")
    print(rp.table(["case", "step", "native slice spacing", "iso spacing", "(native - iso) / 2", "(a) - (b)",
                    "(a) - (c)"],
                   [[r["case"], r["step"], f"{r['native']:.3f}", f"{r['iso']:.4f}", f(r["expected"]),
                     f(r["a_b"]), f(r["a_c"])] for r in rows]))
    for cid, why in skipped:
        print(f"  skipped {cid}: {why}")
    print(f"  the paper's index ({args.mask_index}), arm {arm!r}, for these case-steps: "
          + ", ".join(f"{k} {v}" for k, v in in_index.items()))
    print("\nMean by native slice spacing, mm")
    body = []
    for e in by_spacing(rows):
        ab, ac = e["a_b"], e["a_c"]
        body.append([f"{e['native']:.3f}", e["cases"], e["n"], f(e["expected"]),
                     f(ab and ab["mean"]), f(ab and ab["sd"], ".3f"), f(ab and ab["min"]), f(ab and ab["max"]),
                     f(ac and ac["mean"]), f(ac and ac["sd"], ".3f")])
    print(rp.table(["native slice spacing", "cases", "case-steps", "(native - iso) / 2", "mean (a)-(b)", "SD",
                    "min", "max", "mean (a)-(c)", "SD"], body))
    print("  reading: (a) and (b) are the same CNISP reconstruction decoded on two grids, so (a) - (b) near "
          "(native - iso) / 2 means the prior carries that offset, and near 0 that it does not. (a) - (c) compares "
          "two different masks (CNISP and stage 1) and is wider.")
    try:
        stage2_training_spacing(env_b, env_c, ras_axis, args.stage2_fold)
    except ss.Stop:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"  the stage-2 training scans could not be read: {type(e).__name__}: {e}")
    return 0


# ── self-test: synthetic masks, in memory ────────────────────────────
def _ball(shape, affine, centre, radius) -> np.ndarray:
    idx = np.indices(shape, dtype=np.float64).reshape(3, -1)
    world = (np.asarray(affine)[:3, :3] @ idx) + np.asarray(affine)[:3, 3:4]
    return (((world - np.asarray(centre, dtype=float)[:, None]) ** 2).sum(0) <= radius ** 2).reshape(shape)


def self_test() -> int:
    iso = np.diag([0.5, 0.5, 0.5, 1.0])
    iso[:3, 3] = [-30.0, -30.0, -30.0]
    centre = np.array([1.0, -2.0, 0.0])       # on a slice centre of every grid below: the masks are symmetric about it
    for native_mm, flip in ((2.5, False), (0.5, False), (2.5, True), (5.0, False)):
        nat = np.diag([0.5, 0.5, native_mm, 1.0])
        nat[:3, 3] = [-30.0, -30.0, -30.0]
        if flip:                                   # slices stored from the top down
            nat[2, 2], nat[2, 3] = -native_mm, 30.0
        shape_n = (120, 120, int(round(60 / native_mm)) + 1)
        dense = (_ball(shape_n, nat, centre, 12.0), nat)
        u = slice_direction(nat, 2)[1]
        for planted in (0.0, 1.0, (native_mm - 0.5) / 2):
            prior = (_ball((121, 121, 121), iso, centre + planted * u, 12.0), iso)
            m = measure(prior, dense, prior, 2)
            assert abs(m["native"] - native_mm) < 1e-12 and abs(m["iso"] - 0.5) < 1e-12
            assert abs(m["expected"] - (native_mm - 0.5) / 2) < 1e-12
            assert abs(m["a_b"] - planted) < 1e-9, (native_mm, flip, planted, m["a_b"])
            assert abs(m["a_c"]) < 1e-9
    print("  ok    a planted offset of 1 mm along the slice axis is reported as 1 mm, none as 0, and "
          "(native - iso) / 2 as itself: native slices of 0.5, 2.5 and 5 mm, also stored from the top down "
          "(positive = towards higher slice indices)")
    obl = np.array([[0.5, 0.0, 0.0, -30.0], [0.0, 0.5 * np.cos(0.2), -2.5 * np.sin(0.2), -30.0],
                    [0.0, 0.5 * np.sin(0.2), 2.5 * np.cos(0.2), -30.0], [0.0, 0.0, 0.0, 1.0]])
    ax, u, n = slice_direction(obl, 2)
    assert ax == 2 and abs(n - 2.5) < 1e-12 and abs(np.linalg.norm(u) - 1) < 1e-12
    dense = (_ball((120, 140, 30), obl, [0.0, 0.0, 5.0], 10.0), obl)
    prior = (_ball((121, 121, 121), iso, np.array([0.0, 0.0, 5.0]) + 1.0 * u, 10.0), iso)
    assert abs(measure(prior, dense, None, 2)["a_b"] - 1.0) < 0.15    # a ball rasterised on tilted 2.5 mm slices
    assert measure(prior, dense, None, 2)["a_c"] is None
    empty = (np.zeros((4, 4, 4), bool), np.eye(4))
    assert measure(empty, dense, None, 2)["a_b"] is None
    print("  ok    a tilted native grid: the offset is taken along its own slice direction; an empty mask or a "
          "missing prior of B gives no number")
    rows = [{"case": c, "step": s, "native": n_, "expected": (n_ - 0.5) / 2, "a_b": v, "a_c": None}
            for c, s, n_, v in (("x", 2, 2.5, 1.0), ("x", 3, 2.5, 1.2), ("y", 2, 2.5004, 0.8), ("z", 3, 0.5, 0.0))]
    g = by_spacing(rows)
    assert [e["native"] for e in g] == [0.5, 2.5] and g[1]["n"] == 3 and g[1]["cases"] == 2
    assert abs(g[1]["a_b"]["mean"] - 1.0) < 1e-12 and abs(g[1]["a_b"]["sd"] - 0.2) < 1e-12 and g[1]["a_c"] is None
    print("  ok    the mean by native slice spacing groups spacings equal to 3 decimals and counts cases and "
          "case-steps")
    print("CNISP PRIOR OFFSET SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="corrector.yaml (default: the one corrector_env.py uses)")
    ap.add_argument("--mask-index", default=str(ss.PAPER_MASK_INDEX), help="default: %(default)s")
    ap.add_argument("--stage2-fold", type=int, default=STAGE2_FOLD, help="default: %(default)s")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
