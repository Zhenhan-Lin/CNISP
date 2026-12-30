#!/usr/bin/env python3
"""E1b metrics: e1b/metrics_long.csv, per pair, method and structure.

For every pair of the volume set of selection.csv and every method:

  volume   mL, on the mask's own grid (voxel count x voxel volume of its
           affine); the reference volume on the reference's own grid; the
           signed difference method - reference in mL and in % of the
           reference; the absolute %. A structure whose reference volume is 0
           has no %.
  Dice     pairs of the Dice set only, on the grid of the reference. The
           prediction is mapped onto it by the code of the main evaluation,
           simulation/evaluation/metrics.py::compute_case_metrics: world
           coordinates, nibabel resample_from_to, order 0, outside the
           prediction's image = background; the reference is never resampled.
           For a pair that B6 calls moved, the reference is first given the
           affine M @ affine (M = the pair's B6 transform, x_thick = M x_thin):
           its voxels are untouched, the file is a temporary copy that is
           deleted, and e1b/ref/ is not changed.
  macro    one more row per pair and method (structure = "macro"): the macro
           Dice (unweighted mean of the four structures) and the mean absolute
           % over the four structures (blank when a structure has no %).

Needs e1b/volume_set_final.csv (e1b_volume_set.py): it is run before any
comparison of methods, and its value is carried in every row. Writes
e1b/metrics_long.csv and refuses to overwrite it. Nothing else is written.

    python3 nnunet-c/diagnostics/e1b_metrics.py
    python3 nnunet-c/diagnostics/e1b_metrics.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import real_pairs as rp  # noqa: E402
from lib import e1b  # noqa: E402
import e1b_volume_set as volume_set  # noqa: E402

SCHEME = "nnunet"                    # simulation/evaluation/metrics.py SCHEMES key of every E1b mask


def load_mask(path: Path, what: str, lab: Dict[str, int]):
    import nibabel as nib
    import numpy as np
    if not path.is_file():
        raise ss.Stop(f"no {what}: {path}")
    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj)
    e1b.assert_scheme(arr, str(path), lab)
    return img, arr


def dice_of(pred: Path, ref_img, M, tmp: Path, name: str) -> Dict[str, float]:
    """Dice per structure by the main evaluation's compute_case_metrics; ``M``
    (4x4 or None) moves the reference first (affine only)."""
    import nibabel as nib
    import numpy as np
    metrics = ss.import_evaluation("metrics")
    ref_file = Path(ref_img.get_filename())
    if M is not None:
        ref_file = tmp / f"{name}__ref_moved.nii.gz"
        nib.save(nib.Nifti1Image(np.asanyarray(ref_img.dataobj), e1b.moved_affine(ref_img.affine, M)), str(ref_file))
    out = {r["structure"]: float(r["dice"])
           for r in metrics.compute_case_metrics(str(pred), str(ref_file), SCHEME, SCHEME)}
    if M is not None:
        ref_file.unlink()
    return out


def pair_rows(sel: Dict, final: str, moved: Optional[bool], M, e1b_dir: Path, lab: Dict[str, int],
              tmp: Path) -> List[Dict]:
    import numpy as np
    pid = sel["pair_id"]
    ref_img, ref_arr = load_mask(e1b.ref_path(e1b_dir, pid), "reference", lab)
    ref_vol = e1b.volumes_ml(ref_arr, ref_img.affine, lab)
    in_dice = e1b.in_set(sel, "dice_set") or e1b.in_set(sel, "dice_set_C")
    base = {"pair_id": pid, "patient": sel["patient"], "bin": sel["bin"],
            "moved": "" if moved is None else (rp.YES if moved else rp.NO),
            "volume_set_final": final, **{s: sel[s] for s in e1b.SETS}}
    rows = []
    for m in e1b.METHODS:
        path = e1b.pred_path(e1b_dir, m, pid)
        img, arr = load_mask(path, f"prediction of {e1b.METHODS[m]}", lab)
        vol = e1b.volumes_ml(arr, img.affine, lab)
        dice = dice_of(path, ref_img, M, tmp, f"{rp.safe_name(pid)}__{m}") if in_dice else {}
        pcts = []
        for s in lab:
            diff = vol[s] - ref_vol[s]
            pct = 100.0 * diff / ref_vol[s] if ref_vol[s] > 0 else None
            pcts.append(None if pct is None else abs(pct))
            rows.append({**base, "method": m, "structure": s, "dice": dice.get(s, ""), "vol_ml": vol[s],
                         "ref_vol_ml": ref_vol[s], "diff_ml": diff, "diff_pct": "" if pct is None else pct,
                         "abs_pct": "" if pct is None else abs(pct)})
        rows.append({**base, "method": m, "structure": e1b.MACRO,
                     "dice": float(np.mean([dice[s] for s in lab])) if dice else "",
                     "vol_ml": "", "ref_vol_ml": "", "diff_ml": "", "diff_pct": "",
                     "abs_pct": "" if any(p is None for p in pcts) else float(np.mean(pcts))})
    return rows


def run(out_dir: Path, pair_csv: Path, e1b_dir: Path) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import real_pairs_alignment as alignment
    rows = e1b.load_checked_selection(out_dir, pair_csv)
    out = rp.refuse_overwrite(e1b_dir / e1b.METRICS_CSV)
    final = {r["pair_id"]: r for r in volume_set.read_final(e1b_dir / e1b.VOLUME_SET_FINAL)}
    vol = [r for r in rows if e1b.in_set(r, "volume_set")]
    if set(final) != {r["pair_id"] for r in vol}:
        raise ss.Stop(f"{e1b_dir / e1b.VOLUME_SET_FINAL} does not hold the pairs of the volume set of selection.csv")
    lab = e1b.labels()
    print(f"[e1b-metrics] labels {dict(lab)}; methods {list(e1b.METHODS.values())}; {len(vol)} pairs of the volume set")
    print("[e1b-metrics] Dice: simulation/evaluation/metrics.py::compute_case_metrics (prediction onto the reference "
          "grid, world coordinates, order 0); a moved pair: the reference affine is M @ affine first, M of its B6 record")
    recs: List[Dict] = []
    no_pct = []
    with tempfile.TemporaryDirectory(dir=str(e1b_dir), prefix="tmp_metrics_") as tmp:
        for i, r in enumerate(vol, 1):
            pid = r["pair_id"]
            moved, M = None, None
            if e1b.in_set(r, "dice_set") or e1b.in_set(r, "dice_set_C"):
                p = alignment.record_path(pid, out_dir / rp.ALIGN_DIR.name)
                if not p.is_file():
                    raise ss.Stop(f"{pid} is in a Dice set and has no B6 record: {p}")
                rec = ss.load_json(p)
                moved = e1b.b6_moved(rec)
                if moved is None:
                    raise ss.Stop(f"{pid} is in a Dice set and its B6 record {p} holds no reading "
                                  f"({rec.get('error') or rec.get('status')})")
                M = e1b.b6_matrix(rec) if moved else None
            got = pair_rows(r, final[pid]["volume_set_final"], moved, M, e1b_dir, lab, Path(tmp))
            if any(x["structure"] == e1b.MACRO and x["abs_pct"] == "" for x in got):
                no_pct.append(pid)
            recs += got
            print(f"  {i}/{len(vol)} {pid}" + ("" if moved is None else f"  {'moved' if moved else 'not moved'}"),
                  flush=True)
    with open(out, "x", newline="") as f:
        f.write(f"# code {ss.git_head()}; selection.csv sha256 {ss.sha256_file(out_dir / e1b.SELECTION_CSV.name)}; "
                f"volume_set_final.csv sha256 {ss.sha256_file(e1b_dir / e1b.VOLUME_SET_FINAL)}\n")
        w = csv.DictWriter(f, fieldnames=e1b.METRIC_COLUMNS)
        w.writeheader()
        w.writerows(recs)
    if no_pct:
        print(f"[e1b-metrics] a reference structure with volume 0 (no %, no mean absolute %): {', '.join(no_pct)}")
    print(f"[e1b-metrics] wrote {out} ({len(recs)} rows)")
    return 0


# ── self-test ────────────────────────────────────────────────────────
def self_test() -> int:
    import nibabel as nib
    import numpy as np
    lab = e1b.labels()

    def block(shape, boxes):
        a = np.zeros(shape, np.uint8)
        for v, (x, y, z) in boxes:
            a[x[0]:x[1], y[0]:y[1], z[0]:z[1]] = v
        return a

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "e1b"
        # reference: 1 mm grid; predictions: 1 x 1 x 5 mm grid whose slice k is centred on reference slice 5 k + 2
        ref = block((40, 40, 40), [(3, ((10, 20), (10, 20), (10, 20))), (1, ((22, 26), (10, 14), (10, 20))),
                                   (2, ((10, 14), (22, 26), (10, 20))), (4, ((22, 30), (22, 30), (10, 20)))])
        thick_aff = np.diag([1.0, 1.0, 5.0, 1.0])
        thick_aff[2, 3] = 2.0
        pred = ref[:, :, 2::5].copy()                        # the same anatomy on 5 mm slices: 2 slices per structure
        shifted = np.roll(pred, 2, axis=0)                   # moved by 2 mm along x

        def save(path, arr, aff):
            path.parent.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(arr, aff), str(path))
        sel = {"pair_id": "TT1", "patient": "p", "bin": "4-5 mm", "dice_set": rp.YES, "volume_set": rp.YES,
               "dice_set_C": rp.NO, "volume_set_C": rp.NO}
        save(e1b.ref_path(d, "TT1"), ref, np.eye(4))
        for m in e1b.METHODS:
            save(e1b.pred_path(d, m, "TT1"), shifted if m == "d1" else pred, thick_aff)
        rows = pair_rows(sel, rp.YES, False, None, d, lab, Path(tmp))
        get = lambda m, s: [r for r in rows if r["method"] == m and r["structure"] == s][0]   # noqa: E731
        g = get("nnunet", "Globe")
        assert abs(g["ref_vol_ml"] - 1.0) < 1e-12 and abs(g["vol_ml"] - 1.0) < 1e-12 and abs(g["diff_pct"]) < 1e-9
        assert abs(g["dice"] - 1.0) < 1e-12, g               # 5 mm slabs centred on the slices: the same voxels
        f = get("nnunet", "Fat")
        assert abs(f["ref_vol_ml"] - 0.64) < 1e-12
        m_ = get("nnunet", e1b.MACRO)
        assert abs(m_["dice"] - 1.0) < 1e-12 and abs(m_["abs_pct"]) < 1e-9 and m_["vol_ml"] == ""
        gs = get("d1", "Globe")
        assert abs(gs["dice"] - 0.8) < 1e-12 and abs(gs["vol_ml"] - 1.0) < 1e-12     # 8 of 10 mm overlap along x
        print("  ok    volumes on each mask's own grid (a 10 mm cube = 1 mL on the 1 mm and on the 5 mm grid); Dice "
              "on the reference grid through compute_case_metrics (the same anatomy -> 1; shifted by 2 mm -> 0.8)")

        # a moved pair: the thin reference was acquired 3 mm further along x than the thick series shows it
        save(e1b.ref_path(d, "TT2"), np.roll(ref, 3, axis=0), np.eye(4))
        for m in e1b.METHODS:
            save(e1b.pred_path(d, m, "TT2"), pred, thick_aff)
        rec = {"reg_convention": e1b.B6_CONVENTION, "reg_matrix": np.eye(3).tolist(), "reg_tx": -3.0, "reg_ty": 0.0,
               "reg_tz": 0.0, "reg_centre": [20.0, 20.0, 20.0]}
        M = e1b.b6_matrix(rec)
        sel2 = dict(sel, pair_id="TT2")
        before = [r for r in pair_rows(sel2, rp.YES, True, None, d, lab, Path(tmp))
                  if r["method"] == "nnunet" and r["structure"] == "Globe"][0]
        after = [r for r in pair_rows(sel2, rp.YES, True, M, d, lab, Path(tmp))
                 if r["method"] == "nnunet" and r["structure"] == "Globe"][0]
        assert abs(before["dice"] - 0.7) < 1e-12 and abs(after["dice"] - 1.0) < 1e-12, (before["dice"], after["dice"])
        assert not list(Path(tmp).glob("*ref_moved*")) and after["vol_ml"] == before["vol_ml"]
        R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        M2 = e1b.b6_matrix(dict(rec, reg_matrix=R.tolist(), reg_tx=1.0, reg_ty=2.0, reg_tz=3.0))
        c, x = np.array([20.0, 20.0, 20.0]), np.array([25.0, 20.0, 20.0])
        assert np.allclose((M2 @ np.append(x, 1.0))[:3], R @ (x - c) + c + [1.0, 2.0, 3.0])
        for bad in (dict(rec, reg_convention="x_thin = ..."), dict(rec, reg_matrix=(2 * np.eye(3)).tolist())):
            try:
                e1b.b6_matrix(bad)
                raise AssertionError("accepted")
            except SystemExit:
                pass
        print("  ok    a moved pair: the reference affine becomes M @ affine (x_thick = R (x_thin - centre) + centre "
              "+ t), Dice 0.7 before and 1.0 after, the volume unchanged, no file left; stops: another convention, "
              "a matrix that is not a rotation")

        # no Dice outside the Dice sets; a reference structure of volume 0 has no %
        ref0 = ref.copy()
        ref0[ref0 == 1] = 0
        save(e1b.ref_path(d, "TT3"), ref0, np.eye(4))
        for m in e1b.METHODS:
            save(e1b.pred_path(d, m, "TT3"), pred, thick_aff)
        rows = pair_rows(dict(sel, pair_id="TT3", dice_set=rp.NO), rp.NO, None, None, d, lab, Path(tmp))
        on = [r for r in rows if r["method"] == "cnisp" and r["structure"] == "Optic nerve"][0]
        mac = [r for r in rows if r["method"] == "cnisp" and r["structure"] == e1b.MACRO][0]
        assert on["dice"] == "" and on["diff_pct"] == "" and abs(on["diff_ml"] - 0.16) < 1e-12
        assert mac["dice"] == "" and mac["abs_pct"] == "" and mac["volume_set_final"] == rp.NO and mac["moved"] == ""
        assert set(rows[0]) == set(e1b.METRIC_COLUMNS)
        (e1b.pred_path(d, "u_crc", "TT3")).unlink()
        try:
            pair_rows(dict(sel, pair_id="TT3"), rp.YES, False, None, d, lab, Path(tmp))
            raise AssertionError("accepted a missing prediction")
        except SystemExit:
            pass
        print("  ok    no Dice for a pair outside the Dice sets; a reference structure of volume 0: no %, no mean "
              "absolute %; the columns are those e1b_stats.py reads; stop on a missing prediction")
    print("E1B METRICS SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(rp.PAIR_CSV), help="the pair list (default: %(default)s)")
    ap.add_argument("--out-dir", default=str(rp.OUT_DIR), help="where selection.csv and alignment/ are (default: %(default)s)")
    ap.add_argument("--e1b-dir", default=str(e1b.E1B_DIR), help="default: %(default)s")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return run(Path(args.out_dir), Path(args.csv), Path(args.e1b_dir))


if __name__ == "__main__":
    sys.exit(main())
