#!/usr/bin/env python3
"""E1b: the volume set after the border rule. Run before any method is compared.

Rule (selection_rules.txt): a pair leaves the volume set if a structure of the
thin reference, or of the stage-1 prediction (Dataset835 fold 2,
checkpoint_final) on the thick series, has a voxel on the outermost layer of
its image. "Its image" is the grid the mask was predicted for: the thin series
for the reference (e1b/ref/), the thick series for the stage-1 prediction
(e1b/stage1_thick_grid/, nnU-Net's export on the thick series' own grid).

Reads the masks of every pair of the volume set of selection.csv; no method's
output is read. Writes e1b/volume_set_final.csv (one row per pair of the volume
set: pair_id, patient, bin, volume_set_final = yes | no, why) and refuses to
overwrite it.

    python3 nnunet-c/diagnostics/e1b_volume_set.py
    python3 nnunet-c/diagnostics/e1b_volume_set.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import real_pairs as rp  # noqa: E402
from lib import e1b  # noqa: E402


def decide(pair_id: str, e1b_dir: Path, lab: Dict[str, int]) -> str:
    """'' when the pair stays, else why it leaves."""
    import nibabel as nib
    import numpy as np
    why = []
    for what, path in (("reference", e1b.ref_path(e1b_dir, pair_id)),
                       ("stage-1 prediction on the thick series", e1b.stage1_thick_path(e1b_dir, pair_id))):
        if not path.is_file():
            raise ss.Stop(f"{pair_id}: no {what}: {path}\n      the full run (e1b_run.py --all) has not written it")
        arr = np.asanyarray(nib.load(str(path)).dataobj)
        e1b.assert_scheme(arr, str(path), lab)
        hit = e1b.on_border(arr, lab)
        if hit:
            why.append(f"{what}: " + ", ".join(hit))
    return "; ".join(why)


def read_final(path) -> List[Dict]:
    path = Path(path)
    if not path.is_file():
        raise ss.Stop(f"no {path}\n      it is written by nnunet-c/diagnostics/e1b_volume_set.py")
    with open(path, newline="") as f:
        reader = csv.DictReader(ln for ln in f if not ln.startswith("#"))
        if list(reader.fieldnames or []) != list(e1b.VOLUME_SET_COLUMNS):
            raise ss.Stop(f"{path}: columns {reader.fieldnames} are not {list(e1b.VOLUME_SET_COLUMNS)}")
        return [dict(r) for r in reader]


def run(out_dir: Path, pair_csv: Path, e1b_dir: Path) -> int:
    rows = e1b.load_checked_selection(out_dir, pair_csv)
    out = rp.refuse_overwrite(e1b_dir / e1b.VOLUME_SET_FINAL)
    lab = e1b.labels()
    vol = [r for r in rows if e1b.in_set(r, "volume_set")]
    print(f"[e1b-volume-set] rule: a pair leaves if a structure of the reference or of the stage-1 prediction on "
          f"the thick series has a voxel on the outermost layer of its image; labels {dict(lab)}")
    recs = []
    for r in vol:
        why = decide(r["pair_id"], e1b_dir, lab)
        recs.append({"pair_id": r["pair_id"], "patient": r["patient"], "bin": r["bin"],
                     "volume_set_final": rp.NO if why else rp.YES, "why": why})
    report(recs, rows)
    e1b_dir.mkdir(parents=True, exist_ok=True)
    with open(out, "x", newline="") as f:
        f.write(f"# code {ss.git_head()}; selection.csv sha256 {ss.sha256_file(out_dir / e1b.SELECTION_CSV.name)}\n")
        w = csv.DictWriter(f, fieldnames=e1b.VOLUME_SET_COLUMNS)
        w.writeheader()
        w.writerows(recs)
    print(f"\n[e1b-volume-set] wrote {out} ({len(recs)} rows)")
    return 0


def report(recs: Sequence[Dict], rows: Sequence[Dict]) -> None:
    sel = {r["pair_id"]: r for r in rows}
    left = [r for r in recs if r["volume_set_final"] == rp.NO]
    print(f"\n pairs that left the volume set: {len(left)} of {len(recs)}")
    if left:
        print(rp.table(["pair_id", "patient", "bin", "also in the Dice set", "why"],
                       [[r["pair_id"], r["patient"], r["bin"], sel[r["pair_id"]]["dice_set"], r["why"]] for r in left]))
    body = []
    for b in e1b.BINS:
        for name, keep in (("volume_set", lambda r: True),
                           ("volume_set_C", lambda r: e1b.in_set(sel[r["pair_id"]], "volume_set_C"))):
            before = [r for r in recs if r["bin"] == b and keep(r)]
            after = [r for r in before if r["volume_set_final"] == rp.YES]
            body.append([b, name, len(before), len({r["patient"] for r in before}), len(after),
                         len({r["patient"] for r in after})])
    print("\n pairs and patients per bin, before and after the rule")
    print(rp.table(["bin", "set", "pairs before", "patients before", "pairs after", "patients after"], body))
    n = sum(1 for r in left if e1b.in_set(sel[r["pair_id"]], "dice_set"))
    print(f"\n note: {n} pair(s) that left are in the Dice set. The rule is for the volume set only; in the Dice "
          f"set they stay, and a structure cut by an image border counts there as it is.")


# ── self-test ────────────────────────────────────────────────────────
def self_test() -> int:
    import tempfile
    import nibabel as nib
    import numpy as np
    lab = e1b.labels()
    assert dict(lab) == {"Globe": 3, "Optic nerve": 1, "Recti": 2, "Fat": 4}, dict(lab)
    a = np.zeros((10, 12, 8), np.uint8)
    a[3:6, 3:6, 3:6] = 3
    assert e1b.on_border(a, lab) == []
    a[4, 4, 7] = 4
    a[0, 5, 5] = 4
    a[5, 11, 2] = 1
    assert e1b.on_border(a, lab) == ["Optic nerve (axis 1 last)", "Fat (axis 0 first, axis 2 last)"], e1b.on_border(a, lab)
    print("  ok    border rule: a voxel on the first or last layer of any axis; inner voxels do not count; "
          "the faces are named")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        d = tmp / "e1b"
        inner = np.zeros((10, 12, 8), np.uint8)
        inner[3:6, 3:6, 3:6] = 3
        edge = inner.copy()
        edge[5, 5, 0] = 4

        def save(path, arr):
            path.parent.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(arr, np.eye(4)), str(path))
        for pid, ref, s1 in (("TT1", inner, inner), ("TT2", edge, inner), ("TT3", inner, edge)):
            save(e1b.ref_path(d, pid), ref)
            save(e1b.stage1_thick_path(d, pid), s1)
        assert decide("TT1", d, lab) == ""
        assert decide("TT2", d, lab) == "reference: Fat (axis 2 first)"
        assert decide("TT3", d, lab) == "stage-1 prediction on the thick series: Fat (axis 2 first)"
        bad = inner.copy()
        bad[4, 4, 4] = 7
        save(e1b.ref_path(d, "TT4"), bad)
        save(e1b.stage1_thick_path(d, "TT4"), inner)
        for pid in ("TT4", "TT5"):                          # a value outside the scheme; a missing mask
            try:
                decide(pid, d, lab)
                raise AssertionError(pid)
            except SystemExit:
                pass
        recs = [{"pair_id": p, "patient": q, "bin": "4-5 mm", "volume_set_final": v, "why": w}
                for p, q, v, w in (("TT1", "a", rp.YES, ""), ("TT2", "a", rp.NO, "x"), ("TT3", "b", rp.NO, "y"))]
        rows = [{"pair_id": p, "patient": q, "bin": "4-5 mm", "dice_set": ds, "volume_set": rp.YES,
                 "dice_set_C": rp.NO, "volume_set_C": c}
                for p, q, ds, c in (("TT1", "a", rp.YES, rp.YES), ("TT2", "a", rp.YES, rp.NO), ("TT3", "b", rp.NO, rp.YES))]
        report(recs, rows)
        out = d / e1b.VOLUME_SET_FINAL
        with open(out, "x", newline="") as f:
            f.write("# header\n")
            w = csv.DictWriter(f, fieldnames=e1b.VOLUME_SET_COLUMNS)
            w.writeheader()
            w.writerows(recs)
        assert read_final(out) == recs
        try:
            rp.refuse_overwrite(out)
            raise AssertionError("overwrote")
        except SystemExit:
            pass
    print("  ok    a pair leaves for its reference or for its stage-1 thick prediction, with the reason; stops: a "
          "label outside the scheme, a missing mask, an existing volume_set_final.csv")
    print("E1B VOLUME SET SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(rp.PAIR_CSV), help="the pair list (default: %(default)s)")
    ap.add_argument("--out-dir", default=str(rp.OUT_DIR), help="where selection.csv is (default: %(default)s)")
    ap.add_argument("--e1b-dir", default=str(e1b.E1B_DIR), help="default: %(default)s")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return run(Path(args.out_dir), Path(args.csv), Path(args.e1b_dir))


if __name__ == "__main__":
    sys.exit(main())
