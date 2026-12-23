#!/usr/bin/env python3
"""E1a, part C: overlap of the pair list with training and test data (read only).

For the patients of the pair list and, where the identifiers allow it, for each
series of a pair:

  C1  stage 1, Dataset835: does the patient have a scan among its cases, is that
      scan in the training or the validation split of the fold the paper uses
      (fold 2 of splits_final.json), is it the thick or the thin series of a pair;
  C2  stage 2: the same for the thin scans behind Dataset855 and Dataset845
      (fold 0 of each, the fold the stage-2 models were trained on);
  C3  CNISP: the same for the pool of orbital_ad_v6_5_gt (train_cases and
      val_cases of its training YAML, split by the training code's own function);
  C4  the test subjects (the atlas_orbit cases of metrics_long.csv): reported
      only. No model is trained on them, so they mark no pair and stop nothing.

How a case identifier becomes a PHOTON patient and series
---------------------------------------------------------
The repository holds no mapping file. It holds naming conventions, and this
script reads identifiers with the repository's own parsers only:

  statistics/stat_nnunet.py   parse_835       {subj}_{subj}_{date}_CT_{img}_{na}__{index}
                              parse_corrector corr_{case}_step{XX}
  statistics/stat_cnisp.py    parse_casename  chk_{subject}_{OD|OS} (session and image
                              from original_nifti_path of the metadata JSON),
                              atlas_*, {subject}_{date}_CT_{img}
  run_predict_photon_ct_aniso.sh   a case name is session_label + '_' + image_label
                              of the image table (INFO_CSV), which also holds image_path

A scan is the series ``{subject}_{date}_CT_{img}``. The conventions are checked
against the files on disk before they are used; where a check fails the set is
marked STOP and its overlap is "undetermined", never "no overlap":

  G1  every series of the pair list has a file name (or a row of the image
      table) that the parsers read, and it gives the patient and the session of
      the CSV;
  G2  every case of a set is read by the parser of its convention;
  the stage-2 manifest (case id -> source_image) and the image files a set
  names are compared with the pair list as further evidence (same file, same
  grid), and reported.

No function or file of the repository maps an atlas case (atlas_<file stem>) to
a PHOTON patient. The atlas cases of a training set (the CNISP pool) are counted,
listed and recorded as not overlapping on the statement of 2026-12-22 that the
atlas cases are not PHOTON patients (``rp.ATLAS_STATEMENT``), which every output
cites. The overlap of the test subjects is not determined; that is a note.

Written (results, git ignores the folder): overlap.json, overlap_patients.csv,
overlap_series.csv in nnunet-c/real_pairs/. Nothing is written elsewhere.

    python3 nnunet-c/diagnostics/real_pairs_overlap.py
    python3 nnunet-c/diagnostics/real_pairs_overlap.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import real_pairs as rp  # noqa: E402

STAGE2_FOLD = 0                  # the stage-2 models B and C are fold_0
# The task text said "the 67 thin scans of 46 subjects" (the paper's number). Stated 2026-12-22, after
# this step found 68: "Stage 2 is built on 68 scans of 46 subjects ... use 68 and drop that STOP."
STAGE2_EXPECT = (68, 46)
STAGE2_SOURCE = "your statement of 2026-12-22; the task text had the paper's 67 scans"
TEST_EXPECT = 25                 # task text: "the 25 test subjects"
TEST_PREFIX = "atlas_orbit"
CNISP_MODEL = "orbital_ad_v6_5_gt"
OK, STOP = "ok", "stop"
GRID_FACT = "test images on the grid of a series of the pair list (same shape and affine)"
GRID_TOL = 1e-3                  # two files are on the same grid: same shape, affines within this

LOOKED = (
    "statistics/stat_nnunet.py (parse_835, parse_corrector): Dataset835 and Dataset845/855 case names",
    "statistics/stat_cnisp.py (parse_casename): chk_, atlas_ and PHOTON case names of the CNISP case files",
    "run_predict_photon_ct_aniso.sh: case name = session_label + '_' + image_label of the image table",
    "nnunet-c/scripts/build_corrector_data.py: corrector_data_manifest.json (case id -> source_image)",
    "nnunet/data_prep/resolve_gt.py: atlas_<stem> -> atlas_images/<stem>.nii.gz; chk_<subject> -> the pivot "
    "table's row of that subject",
    "orbital_shape_prior_st1 (data_prep/canonical_align.py, scripts/011_build_addon_list.py, configs/paths.yaml): "
    "chk_<subject> from the review checklist of Dataset805; atlas cases from atlas_label_dir",
    "nnunet/prepare_inputs.py: source_to_path.json (source id -> ct_image_path, gt_source)",
)
ATLAS_NOTE = ("no file or function of the repository maps an atlas case (atlas_<file stem>) to a PHOTON "
              "patient or series")


# ── the image table (optional second route for G1) ───────────────────
def info_csv_default() -> str:
    """INFO_CSV of run_predict_photon_ct_aniso.sh (the table its case names come from)."""
    try:
        text = (rp.REPO_ROOT / "run_predict_photon_ct_aniso.sh").read_text()
    except OSError:
        return ""
    m = re.search(r'^INFO_CSV="\$\{INFO_CSV:-([^}"]+)\}"', text, re.M)
    return m.group(1) if m else ""


def read_info(path) -> Tuple[Dict[str, str], str]:
    """image_path -> case name. run_predict_photon_ct_aniso.sh: "A case name is
    session_label + '_' + image_label"."""
    out: Dict[str, str] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = [c.strip() for c in (reader.fieldnames or [])]
        need = ("session_label", "image_label", "image_path")
        if any(c not in cols for c in need):
            return {}, f"columns {need} not all present (found {cols[:12]})"
        n = clash = 0
        for row in reader:
            src = (row.get("image_path") or "").strip()
            if not src:
                continue
            n += 1
            case = f"{(row.get('session_label') or '').strip()}_{(row.get('image_label') or '').strip()}"
            clash += src in out and out[src] != case
            out[src] = case
    return out, f"{n} rows with an image_path, {len(out)} distinct paths" + (
        f", {clash} paths with more than one case name" if clash else "")


# ── G1: the PHOTON identifiers of every series of the pair list ──────
def pair_keys(pairs: Sequence[Dict], info: Optional[Dict[str, str]] = None,
              realpath: Callable[[str], str] = os.path.realpath) -> Dict:
    """For every (pair, role): subject, session, image label and key of the
    series, from its file name and, where the image table holds its path, from
    that table. Both must give the CSV's patient and session; where both do,
    they must give the same series."""
    info = info or {}
    keys: Dict[Tuple[str, str], Optional[Dict]] = {}
    how: Counter = Counter()
    bad: List[str] = []
    for p in pairs:
        def valid(ids):
            return bool(ids and ids["subject"] == p["patient"]
                        and rp.session_matches(p["patient"], p["session"], ids["session"]))

        for role in rp.ROLES:
            path = p[f"{role}_path"]
            stem = rp.strip_nii(os.path.basename(path))
            a = rp.photon_ids(stem)
            case = (info.get(path) or info.get(realpath(path))) if info else None
            b = rp.photon_ids(case) if case else None
            va, vb = valid(a), valid(b)
            if va and vb and a["key"] != b["key"]:
                keys[(p["pair_id"], role)] = None
                how["file name and image table disagree"] += 1
                bad.append(f"{p['pair_id']} {role}: file name gives {a['key']}, the image table {b['key']}")
            elif va or vb:
                ids = dict(a if va else b)
                ids["how"] = "file name and image table" if va and vb else "file name" if va else "image table"
                keys[(p["pair_id"], role)] = ids
                how[ids["how"]] += 1
            else:
                keys[(p["pair_id"], role)] = None
                how["not read"] += 1
                bad.append(f"{p['pair_id']} {role}: file {stem!r}"
                           + (f", image table {case!r}" if case else "")
                           + f"; CSV patient {p['patient']!r}, session {p['session']!r}; parsed "
                           + (f"{a['subject']}/{a['session']}" if a else "nothing"))
    n = len(keys)
    ok = sum(v is not None for v in keys.values())
    return {"keys": keys, "n": n, "ok": ok, "passed": n > 0 and ok == n, "how": dict(how), "bad": bad}


# ── a set of scans ───────────────────────────────────────────────────
def new_set(name: str, title: str) -> Dict:
    return OrderedDict(name=name, title=title, status=OK, why=[], notes=[], where=[],
                       facts=OrderedDict(), scans=OrderedDict(), unmapped=OrderedDict(),
                       patients=OrderedDict())


def stop(S: Dict, msg: str) -> None:
    S["status"] = STOP
    S["why"].append(msg)


def add_case(S: Dict, scan_id: str, ids: Optional[Dict], split: str, dataset: str = "", case: str = "",
             kind: str = "photon", file: str = "") -> None:
    """One case of a set; cases of the same scan are gathered."""
    r = S["scans"].get(scan_id)
    if r is None:
        ids = ids or {}
        r = S["scans"][scan_id] = OrderedDict(
            scan=scan_id, kind=kind, subject=ids.get("subject"), session=ids.get("session"),
            img_label=ids.get("img_label"), key=ids.get("key"), splits=OrderedDict(), split="",
            n_cases=0, cases=[], file=file or "")
    r["splits"].setdefault(dataset, [])
    if split and split not in r["splits"][dataset]:
        r["splits"][dataset].append(split)
    r["split"] = rp.split_of(s for v in r["splits"].values() for s in v)
    r["n_cases"] += 1
    if case and len(r["cases"]) < 3:
        r["cases"].append(case)
    if file and not r["file"]:
        r["file"] = file


def scan_counts(scans) -> str:
    scans = list(scans)
    by = Counter(r["split"] or "no split" for r in scans)
    return (f"{len(scans)} scans of {len({r['subject'] for r in scans if r['subject']})} subjects ("
            + ", ".join(f"{k} {by[k]}" for k in ("train", "val", "train+val", "no split") if by[k]) + ")")


def unparsed_stop(S: Dict, unparsed: Sequence[str], n: int, what: str) -> None:
    if unparsed:
        stop(S, f"{len(unparsed)} of {n} {what} are not read as PHOTON identifiers by the repository's "
                f"parsers (e.g. {list(unparsed[:5])}): no mapping to patients is shown for this set")


# ── matching (pure) ──────────────────────────────────────────────────
def match_set(S: Dict, pairs: Sequence[Dict], keys: Dict[Tuple[str, str], Optional[Dict]]) -> None:
    """Fill S['patients']: for every patient of the pair list with a scan in the
    set, the scans, their split, and the pairs whose thick or thin series a scan
    is. Patient = the parsed subject; series = the parsed key."""
    by_patient: "OrderedDict[str, List[Dict]]" = OrderedDict()
    for p in pairs:
        by_patient.setdefault(p["patient"], []).append(p)
    S["patients"] = OrderedDict()
    for r in S["scans"].values():
        pat = r["subject"]
        if pat not in by_patient:
            continue
        hit = OrderedDict(scan=r["scan"], key=r["key"], session=r["session"], split=r["split"],
                          splits=r["splits"], n_cases=r["n_cases"], kind=r["kind"], file=r["file"],
                          thick_of=[], thin_of=[], same_session_pairs=[], same_file_as=[], same_grid_as=[],
                          grid_differs_from=[], series_not_by_name=[])
        for p in by_patient[pat]:
            same_session = False
            for role in rp.ROLES:
                ids = keys.get((p["pair_id"], role))
                if not ids:
                    continue
                same_session |= bool(r["session"]) and ids["session"] == r["session"]
                if r["key"] and ids["key"] == r["key"]:
                    hit[f"{role}_of"].append(p["pair_id"])
            if same_session:
                hit["same_session_pairs"].append(p["pair_id"])
        rec = S["patients"].setdefault(pat, OrderedDict(split="", scans=[]))
        rec["scans"].append(hit)
    for rec in S["patients"].values():
        rec["split"] = rp.split_of(s for h in rec["scans"] for s in h["split"].split("+") if s)


def file_evidence(S: Dict, pairs: Sequence[Dict], grid_of: Callable[[str], Optional[Tuple]],
                  realpath: Callable[[str], str] = os.path.realpath) -> Dict[str, int]:
    """Compare the image file a set names for a scan with the series of the same
    patient's pairs: the same file, the same grid (shape and affine).

    A scan whose image is the file of a series of a pair (same real path), or is
    on its grid (same shape and affine), is that series, whatever the two are
    called (stated 2026-12-22: "match series by file and grid as well as by
    name"): the pair is added to the scan's thick_of / thin_of and listed in
    series_not_by_name with the evidence. Another reconstruction of the same
    acquisition can lie on the same grid: 'grid' without 'file' says so."""
    by_patient: Dict[str, List[Dict]] = {}
    for p in pairs:
        by_patient.setdefault(p["patient"], []).append(p)
    n = Counter()
    for pat, rec in S["patients"].items():
        for h in rec["scans"]:
            named = set(h["thick_of"]) | set(h["thin_of"])          # by name, before the files are compared
            if not h["file"]:
                n["scans without an image file named by the set"] += 1
                continue
            g = grid_of(h["file"])
            if g is None:
                n["scans whose image file cannot be read"] += 1
            for p in by_patient[pat]:
                for role in rp.ROLES:
                    path = p[f"{role}_path"]
                    label = f"{role} of {p['pair_id']}"
                    is_key = p["pair_id"] in h[f"{role}_of"]
                    same_file = realpath(h["file"]) == realpath(path)
                    if same_file:
                        h["same_file_as"].append(label)
                    g2 = grid_of(path) if g is not None else None
                    same_grid = (g is not None and g2 is not None and g[0] == g2[0]
                                 and max(abs(a - b) for a, b in zip(g[1], g2[1])) <= GRID_TOL)
                    if same_grid:
                        h["same_grid_as"].append(label)
                    elif is_key and g is not None and g2 is not None:
                        h["grid_differs_from"].append(label)
                    if (same_file or same_grid) and not is_key:
                        h[f"{role}_of"].append(p["pair_id"])
                        h["series_not_by_name"].append(
                            f"{label} ({' and '.join(w for w, on in (('file', same_file), ('grid', same_grid)) if on)})")
            if named:
                if h["grid_differs_from"]:
                    n["scans named as a series of a pair whose image is on another grid"] += 1
                elif h["same_file_as"] or h["same_grid_as"]:
                    n["scans named as a series of a pair, confirmed by file or grid"] += 1
            elif h["same_file_as"]:
                n["scans that are the file of a series of a pair, under another name"] += 1
            elif h["same_grid_as"]:
                n["scans on the grid of a series of a pair, another file under another name"] += 1
    n["pairs with a series found by file or grid only"] = len({
        x.split(" of ")[1].split(" ")[0] for rec in S["patients"].values() for h in rec["scans"]
        for x in h["series_not_by_name"]})
    return dict(n)


def nifti_grid(path: str) -> Optional[Tuple]:
    """(shape, affine as 12 numbers) from the header; None when it cannot be read."""
    try:
        import nibabel as nib
        img = nib.load(path)
        return tuple(int(v) for v in img.shape[:3]), tuple(float(v) for v in img.affine[:3].ravel())
    except Exception:  # noqa: BLE001
        return None


def cached(fn: Callable) -> Callable:
    memo: Dict = {}

    def wrapper(x):
        if x not in memo:
            memo[x] = fn(x)
        return memo[x]
    return wrapper


# ── what the tables need for one pair ────────────────────────────────
def atlas_of(S: Dict) -> Optional[Dict]:
    """The atlas cases of a set that was read, or None."""
    return (S.get("unmapped") or {}).get("atlas") if S.get("status") == OK else None


def atlas_note(S: Dict) -> str:
    """Training sets: the atlas cases are not PHOTON patients by statement."""
    atlas = atlas_of(S)
    return (f"{atlas['cases']} atlas cases ({atlas['scans']} scans): {rp.ATLAS_RECORD}") if atlas else ""


def test_note(T: Dict) -> str:
    """The test subjects: not determined, and a note (no model is trained on them)."""
    atlas = atlas_of(T)
    if not atlas:
        return ""
    if "images_read" in atlas:
        grid = (f"{atlas['on_pair_grid']} of {atlas['images_read']} test images are on the grid of a pair "
                f"series")
    else:                                                 # a record without the two numbers
        grid = f"{GRID_FACT}: {(T.get('facts') or {}).get(GRID_FACT, 'not compared')}"
    return (f"not determined: no mapping from the {atlas['cases']} {TEST_PREFIX} cases to PHOTON patients; "
            f"{grid}. No model is trained on the test subjects: this marks no pair")


def overlap_of_pair(ov: Dict, p: Dict) -> Dict:
    """``pair_record``'s overlap argument for one pair: status, split of the
    patient, and what this pair's own series are in each set. The atlas cases
    of a training set are not PHOTON patients by ``rp.ATLAS_STATEMENT``: a
    patient not found by name in a set that was read is not in it."""
    out = {"status": {}, "why": {}, "splits": {}, "series": {}, "test": ""}
    for s in rp.OVERLAP_SETS:
        S = ov["sets"][s]
        out["status"][s], out["why"][s] = S["status"], "; ".join(S["why"])
        rec = (S.get("patients") or {}).get(p["patient"])
        out["splits"][s] = rec["split"] if rec else ""
        parts = []
        if rec:
            own = set()
            for role in rp.ROLES:
                hits = [h for h in rec["scans"] if p["pair_id"] in h[f"{role}_of"]]
                own |= {h["scan"] for h in hits}
                if hits:
                    parts.append(rp.own_series_text(
                        role, rp.split_of(x for h in hits for x in h['split'].split('+') if x)))
            other = [h for h in rec["scans"] if h["scan"] not in own]
            if other:
                same = sum(p["pair_id"] in h["same_session_pairs"] for h in other)
                parts.append(f"{len(other)} other scan(s) of the patient"
                             + (f", {same} of the same session" if same else ""))
        out["series"][s] = "; ".join(parts)
    T = ov["sets"].get("test") or {}
    if T.get("status") != OK:
        out["test"] = "undetermined"
    elif atlas_of(T):
        out["test"] = f"not determined (no mapping from the {TEST_PREFIX} cases to PHOTON patients)"
    else:
        rec = (T.get("patients") or {}).get(p["patient"])
        out["test"] = "yes" if rec else "no"
    return out


# ── the sets on disk ─────────────────────────────────────────────────
def dataset_dir(root, ds_id, name: str) -> Path:
    return Path(root) / f"Dataset{int(ds_id):03d}_{name}"


def read_fold(S: Dict, pp_dir: Path, fold: int) -> Optional[Tuple[List[str], List[str]]]:
    sp = pp_dir / "splits_final.json"
    S["where"].append(str(sp))
    if not sp.is_file():
        stop(S, f"{sp} does not exist")
        return None
    try:
        splits = ss.load_json(sp)
    except Exception as e:  # noqa: BLE001
        stop(S, f"{sp} cannot be read: {type(e).__name__}: {e}")
        return None
    if (not isinstance(splits, list) or fold >= len(splits) or not isinstance(splits[fold], dict)
            or not all(k in splits[fold] for k in ("train", "val"))):
        stop(S, f"{sp} has no fold {fold} with 'train' and 'val'")
        return None
    tr, va = [str(c) for c in splits[fold]["train"]], [str(c) for c in splits[fold]["val"]]
    if set(tr) & set(va):
        stop(S, f"{len(set(tr) & set(va))} case(s) are in train AND val of fold {fold} of {sp}")
    return tr, va


def images_tr(raw_dir: Path) -> Dict[str, str]:
    """case -> its channel-0 image in imagesTr ({} when the folder is not there)."""
    d = raw_dir / "imagesTr"
    out: Dict[str, str] = {}
    if d.is_dir():
        for name in sorted(os.listdir(d)):
            m = re.match(r"^(.*)_0000\.(?:nii\.gz|nii)$", name)
            if m:
                out[m.group(1)] = str(d / name)
    return out


def load_835(env: Dict[str, str], raw_root: str, pp_root: str) -> Dict:
    name, fold = env["REF_DATASET_NAME"], int(env["REF_FOLD"])
    S = new_set("835", f"C1 stage 1: Dataset{int(env['REF_DATASET_ID']):03d}_{name}, fold {fold}")
    got = read_fold(S, dataset_dir(pp_root, env["REF_DATASET_ID"], name), fold)
    if got is None:
        return S
    tr, va = got
    raw_dir = dataset_dir(raw_root, env["REF_DATASET_ID"], name)
    images = images_tr(raw_dir)
    S["where"].append(f"{raw_dir / 'imagesTr'}" + ("" if images else " (no channel-0 images found)"))
    unparsed = []
    for split, cases in (("train", tr), ("val", va)):
        for c in cases:
            ids = rp.photon_ids(c)
            if ids is None:
                unparsed.append(c)
            else:
                add_case(S, ids["key"], ids, split, dataset=name, case=c, file=images.get(c, ""))
    S["facts"]["cases of the fold (train / val)"] = f"{len(tr)} / {len(va)}"
    S["facts"]["scans"] = scan_counts(S["scans"].values())
    S["facts"]["shapes of the case names"] = shapes(tr + va)
    if images:
        cases = set(tr) | set(va)
        S["facts"]["cases without an image in imagesTr / images that are in no split"] = \
            f"{len(cases - set(images))} / {len(set(images) - cases)}"
    unparsed_stop(S, unparsed, len(tr) + len(va), f"case names of Dataset{int(env['REF_DATASET_ID']):03d}")
    return S


def shapes(names: Sequence[str], k: int = 4) -> str:
    c = Counter(rp.signature(n) for n in names)
    return "; ".join(f"{sig} x{n}" for sig, n in c.most_common(k)) + (f"; ... {len(c) - k} more" if len(c) > k else "")


def stage2_count_stop(ds: str, n_scans: int, n_subjects: int) -> str:
    """'' when the dataset is built on the expected scans and subjects; else the STOP line."""
    if (n_scans, n_subjects) == STAGE2_EXPECT:
        return ""
    return (f"{ds} is built on {n_scans} scans of {n_subjects} subjects; expected are {STAGE2_EXPECT[0]} scans "
            f"of {STAGE2_EXPECT[1]} subjects ({STAGE2_SOURCE})")


def load_stage2(envs: Sequence[Dict[str, str]], pp_root: str, fold: int) -> Dict:
    names = [f"Dataset{int(e['CTRL_DATASET_ID']):03d}_{e['CTRL_DATASET_NAME']}" for e in envs]
    S = new_set("stage2", f"C2 stage 2: the scans behind {' and '.join(names)}, fold {fold}")
    per_ds: "OrderedDict[str, set]" = OrderedDict()
    unparsed, n_all = [], 0
    for env, ds in zip(envs, names):
        got = read_fold(S, dataset_dir(pp_root, env["CTRL_DATASET_ID"], env["CTRL_DATASET_NAME"]), fold)
        if got is None:
            continue
        tr, va = got
        n_all += len(tr) + len(va)
        mine = set()
        for split, cases in (("train", tr), ("val", va)):
            for c in cases:
                ids = rp.corrector_ids(c)
                try:
                    source_id = ss.parse_case_id(c)[0]
                except ValueError:
                    source_id = None
                if ids is None or source_id is None:
                    unparsed.append(c)
                    continue
                add_case(S, source_id, ids, split, dataset=env["CTRL_DATASET_NAME"], case=c)
                mine.add(source_id)
        per_ds[ds] = mine
        subjects = {S["scans"][s]["subject"] for s in mine}
        S["facts"][f"{ds}: samples (train / val), scans, subjects"] = \
            f"{len(tr)} / {len(va)}, {len(mine)}, {len(subjects)}"
        why = stage2_count_stop(ds, len(mine), len(subjects))
        if why:
            stop(S, why)
    S["facts"]["expected"] = f"{STAGE2_EXPECT[0]} scans of {STAGE2_EXPECT[1]} subjects ({STAGE2_SOURCE})"
    if len(per_ds) == len(names) > 1 and len({frozenset(v) for v in per_ds.values()}) > 1:
        a, b = list(per_ds.values())[:2]
        stop(S, f"the stage-2 datasets are not built on the same scans ({len(a - b)} only in the first, "
                f"{len(b - a)} only in the second)")
    S["facts"]["scans"] = scan_counts(S["scans"].values())
    unparsed_stop(S, unparsed, n_all, "stage-2 case names")

    root = envs[0].get("DATA_ROOT") if envs else None
    if root:
        mf = Path(root) / "corrector_data_manifest.json"
        S["where"].append(str(mf) + ("" if mf.is_file() else " (not found: no source images to compare)"))
        if mf.is_file():
            try:
                cases = ss.load_json(mf).get("cases") or {}
            except Exception as e:  # noqa: BLE001
                cases = {}
                S["notes"].append(f"{mf} cannot be read: {type(e).__name__}: {e}")
            same = differ = unread = under = 0
            examples = []
            for sid, r in S["scans"].items():
                src = str((cases.get(sid) or {}).get("source_image") or "")
                r["file"] = src
                if not src:
                    continue
                under += src.startswith(rp.PHOTON_ROOT.rstrip("/") + "/")
                ids = rp.photon_ids(rp.strip_nii(os.path.basename(src)))
                if ids is None:
                    unread += 1
                elif ids["key"] == r["key"]:
                    same += 1
                else:
                    differ += 1
                    if len(examples) < 3:
                        examples.append(f"{sid}: source_image {os.path.basename(src)}")
            have = sum(bool(r["file"]) for r in S["scans"].values())
            S["facts"]["scans with a source_image in the manifest"] = f"{have} of {len(S['scans'])}"
            S["facts"]["source_image file names: same series as the case id / another / not read"] = \
                f"{same} / {differ} / {unread}"
            S["facts"][f"source images under {rp.PHOTON_ROOT}"] = f"{under} of {have}"
            if differ:
                stop(S, f"the manifest names source images whose file name is another series than the case "
                        f"id ({differ} scans, e.g. {examples}): the naming does not identify a series")
    return S


def cnisp_split(pool: Sequence[str], val_fraction: float, seed: int) -> Tuple[List[str], List[str]]:
    """The training code's own split, orbital_shape_prior_st1/engine/dataset.py
    ``_scan_disjoint_split``. It needs torch, so it runs in a subprocess. The
    file is loaded by its path: importing the package ``engine`` would also
    import the training loop and everything that one needs."""
    code = ("import importlib.util, json, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "spec = importlib.util.spec_from_file_location('e1a_cnisp_dataset', sys.argv[1] + '/engine/dataset.py')\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "sys.modules[spec.name] = mod\n"
            "spec.loader.exec_module(mod)\n"
            "d = json.load(sys.stdin)\n"
            "tr, va = mod._scan_disjoint_split(d['pool'], d['val_fraction'], d['seed'])\n"
            "print('E1A_SPLIT=' + json.dumps({'train': tr, 'val': va}))\n")
    res = subprocess.run([sys.executable, "-c", code, str(rp.REPO_ROOT / "orbital_shape_prior_st1")],
                         input=json.dumps({"pool": list(pool), "val_fraction": val_fraction, "seed": seed}),
                         capture_output=True, text=True,
                         env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    lines = [ln for ln in res.stdout.splitlines() if ln.startswith("E1A_SPLIT=")]
    if res.returncode != 0 or not lines:
        raise RuntimeError("engine.dataset._scan_disjoint_split could not be run (torch is needed): "
                           + " | ".join(res.stderr.strip().splitlines()[-3:]))
    d = json.loads(lines[-1][len("E1A_SPLIT="):])
    return list(d["train"]), list(d["val"])


_LOG_SPLIT = re.compile(r"\[bank\] pool split \(seed=(\d+)\): (\d+) train / (\d+) valid casenames")


def load_cnisp(env: Dict[str, str], split_fn: Callable = cnisp_split) -> Dict:
    S = new_set("cnisp", f"C3 CNISP: the pool of {env.get('CNISP_MODEL_NAME')}")
    if env.get("CNISP_MODEL_NAME") != CNISP_MODEL:
        stop(S, f"corrector.yaml names the CNISP model {env.get('CNISP_MODEL_NAME')!r}; the task text names "
                f"{CNISP_MODEL!r}")
        return S
    from lib.config import load_yaml                      # needs PyYAML (as corrector_env.py does)

    _, _, parse_casename = rp.stat_parsers()
    yaml_path = Path(env["CNISP_PATHS_YAML"]).parent / env["CNISP_TRAIN_YAML"]
    S["where"].append(str(yaml_path))
    if not yaml_path.is_file():
        stop(S, f"{yaml_path} does not exist")
        return S
    cfg = load_yaml(yaml_path)
    if cfg.get("model_name") != CNISP_MODEL:
        stop(S, f"{yaml_path.name} is the configuration of {cfg.get('model_name')!r}, not of {CNISP_MODEL!r}")
        return S
    split_cfg = (cfg.get("degradation_bank") or {}).get("split") or {}
    if "split_seed" not in split_cfg or "val_fraction" not in split_cfg:
        stop(S, f"{yaml_path.name} has no degradation_bank.split with split_seed and val_fraction: the "
                f"split of this configuration is not the pool split this script reads")
        return S
    casefiles = Path(env["CASEFILES_DIR"])
    pool: List[str] = []
    for key in ("train_casefile", "val_casefile"):
        if not cfg.get(key):
            continue
        f = casefiles / cfg[key]
        S["where"].append(str(f))
        if not f.is_file():
            stop(S, f"{f} does not exist")
            return S
        names = [ln.strip() for ln in f.read_text().splitlines() if ln.strip()]
        S["facts"][f"{cfg[key]}"] = f"{len(names)} case names"
        pool += names
    pool = sorted(set(pool))                              # engine/dataset.py create_data_loader: one pool
    try:
        tr, va = split_fn(pool, split_cfg["val_fraction"], split_cfg["split_seed"])
    except Exception as e:  # noqa: BLE001
        stop(S, f"the split of the pool could not be computed: {e}")
        return S
    split_of_case = {c: "train" for c in tr}
    split_of_case.update({c: "val" for c in va})
    S["facts"]["pool, split by engine/dataset.py _scan_disjoint_split"] = (
        f"{len(pool)} case names: {len(tr)} train / {len(va)} valid "
        f"(seed {split_cfg['split_seed']}, val_fraction {split_cfg['val_fraction']})")
    if set(tr) & set(va) or set(tr) | set(va) != set(pool):
        stop(S, "the split is not a partition of the pool")

    log = Path(env["CNISP_MODEL_BASEDIR"]) / env["CNISP_MODEL_NAME"] / "log.txt"
    S["where"].append(str(log))
    if not log.is_file():
        S["notes"].append(f"{log} not found: the split is the one the code gives for today's case files; "
                          f"it was not compared with the training log")
    else:
        found = _LOG_SPLIT.findall(log.read_text(errors="replace"))
        if not found:
            S["notes"].append(f"{log} has no '[bank] pool split' line: the split was not compared with the "
                              f"training log")
        else:
            seen = sorted({(int(a), int(b), int(c)) for a, b, c in found})
            last = tuple(int(v) for v in found[-1])
            S["facts"]["training log, pool split (seed, train, valid)"] = "; ".join(map(str, seen))
            if last != (int(split_cfg["split_seed"]), len(tr), len(va)):
                stop(S, f"the training log says seed {last[0]}: {last[1]} train / {last[2]} valid case names; "
                        f"today's case files give {len(tr)} / {len(va)}: the case files are not those of "
                        f"the training")

    meta_dir = Path(env["ALIGNED_DIR"]) / "metadata"
    S["where"].append(str(meta_dir))
    kinds: Counter = Counter()
    unparsed, mismatch, no_meta, meta_unread = [], [], 0, 0
    atlas_scans = set()
    for c in pool:
        info = parse_casename(c)                          # the naming alone
        kind, sid = info["source_type"], info["source_id"]
        kinds[kind] += 1
        if kind == "atlas":
            atlas_scans.add(sid)
        elif kind == "photon":
            add_case(S, sid, rp.photon_ids(sid), split_of_case[c], case=c)
        elif kind == "checklist":
            ids = {"subject": info["subject"], "session": None, "img_label": None, "key": None}
            mp = meta_dir / f"{c}.json"
            if not mp.is_file():
                no_meta += 1
            else:
                try:
                    stem = rp.strip_nii(os.path.basename(ss.load_json(mp)["original_nifti_path"]))
                    got = rp.photon_ids(stem)
                except Exception:  # noqa: BLE001
                    got = None
                if got is None:
                    meta_unread += 1
                elif got["subject"] != info["subject"]:
                    mismatch.append(f"{c}: original_nifti_path is of subject {got['subject']}")
                else:
                    ids = got
            add_case(S, sid, ids, split_of_case[c], case=c, kind="checklist")
        else:
            unparsed.append(c)
    S["facts"]["case names by convention"] = ", ".join(f"{k} {v}" for k, v in sorted(kinds.items()))
    S["facts"]["chk_ cases: without a metadata JSON / with one whose original_nifti_path is not read"] = \
        f"{no_meta} / {meta_unread}"
    S["facts"]["scans"] = scan_counts(S["scans"].values())
    if atlas_scans:
        S["unmapped"]["atlas"] = {"cases": kinds["atlas"], "scans": len(atlas_scans),
                                  "examples": sorted(atlas_scans)[:5]}
    if mismatch:
        stop(S, f"{len(mismatch)} chk_ case(s) whose metadata names another subject than the case name "
                f"(e.g. {mismatch[:3]})")
    unparsed_stop(S, unparsed, len(pool), "case names of the CNISP pool")
    return S


def load_test(metrics_csv) -> Dict:
    S = new_set("test", f"C4 test subjects: the {TEST_PREFIX} cases of {Path(metrics_csv).name}")
    S["where"].append(str(metrics_csv))
    if not Path(metrics_csv).is_file():
        stop(S, f"{metrics_csv} does not exist")
        return S
    _, _, parse_casename = rp.stat_parsers()
    cases, other = set(), Counter()
    with open(metrics_csv, newline="") as f:
        reader = csv.DictReader(f)
        if "case" not in (reader.fieldnames or []):
            stop(S, f"{metrics_csv} has no column 'case'")
            return S
        for row in reader:
            c = (row.get("case") or "").strip()
            if c.startswith(TEST_PREFIX):
                cases.add(c)
            elif c:
                other[re.split(r"[_\d]", c, maxsplit=1)[0] or c] += 1
    sources = sorted({parse_casename(c)["source_id"] for c in cases})
    stems = sorted({s[len("atlas_"):].split("_")[0] for s in sources})   # resolve_gt.py: the image is <stem>.nii.gz
    S["facts"][f"{TEST_PREFIX} cases / source ids / image stems"] = f"{len(cases)} / {len(sources)} / {len(stems)}"
    if other:
        S["facts"]["other cases of the file (by prefix)"] = ", ".join(f"{k} x{v} rows" for k, v in other.most_common(5))
    if len(stems) != TEST_EXPECT:
        stop(S, f"{len(stems)} test subjects among the {TEST_PREFIX} cases; the task text says {TEST_EXPECT}")
    if sources:
        S["unmapped"]["atlas"] = {"cases": len(cases), "scans": len(sources), "examples": sources[:5],
                                  "stems": stems}
    return S


def atlas_probe(S: Dict, env: Dict[str, str], pairs: Sequence[Dict], grid_of: Callable) -> None:
    """What is on disk about the atlas: files that could hold a mapping (listed,
    not read) and atlas images on the grid of a series of the pair list."""
    try:
        from lib.config import load_yaml
        label_dir = Path(load_yaml(env["CNISP_PATHS_YAML"])["atlas_label_dir"])
    except Exception as e:  # noqa: BLE001
        S["notes"].append(f"atlas_label_dir could not be read from the CNISP paths.yaml ({type(e).__name__})")
        return
    root = label_dir.parent
    S["where"].append(f"{root} (listed for tables; atlas_images compared by grid)")
    if not root.is_dir():
        S["notes"].append(f"{root} is not a folder here")
        return
    tables = []
    for d in [root] + sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        tables += [str(d / n) for n in names
                   if n.lower().endswith((".csv", ".tsv", ".json", ".txt", ".xlsx", ".xls", ".yaml", ".yml"))]
    S["facts"]["tables in the atlas folder (not read; a mapping would have to be one of them)"] = \
        "; ".join(tables[:30]) + (f"; ... {len(tables) - 30} more" if len(tables) > 30 else "") or "none"
    stems = (S["unmapped"].get("atlas") or {}).get("stems") or []
    series = OrderedDict((p[f"{role}_path"], f"{role} of {p['pair_id']}") for p in pairs for role in rp.ROLES)
    twins, read = [], 0
    for stem in stems:
        img = root / "atlas_images" / f"{stem}.nii.gz"
        g = grid_of(str(img)) if img.is_file() else None
        if g is None:
            continue
        read += 1
        for path, label in series.items():
            g2 = grid_of(path)
            if g2 and g[0] == g2[0] and max(abs(a - b) for a, b in zip(g[1], g2[1])) <= GRID_TOL:
                twins.append(f"{stem} = {label}")
    S["facts"][GRID_FACT] = f"{len(twins)} (of {read} atlas images read, {len(stems)} test subjects)" + (
        ": " + "; ".join(twins[:10]) if twins else "")
    S["twins"] = twins
    if S["unmapped"].get("atlas"):
        S["unmapped"]["atlas"].update(on_pair_grid=len({t.split(" = ")[0] for t in twins}), images_read=read)


# ── report and files ─────────────────────────────────────────────────
def summary_rows(sets: Sequence[Dict], pairs: Sequence[Dict]) -> List[List[str]]:
    rows = []
    n_pat = len({p["patient"] for p in pairs})
    for S in sets:
        pats = S["patients"]
        by = Counter(r["split"] or "no split" for r in pats.values())
        thick = {pid for r in pats.values() for h in r["scans"] for pid in h["thick_of"]}
        thin = {pid for r in pats.values() for h in r["scans"] for pid in h["thin_of"]}
        atlas = (S["unmapped"].get("atlas") or {})
        rows.append([S["name"], S["status"].upper() if S["status"] != OK else OK,
                     f"{len(pats)} of {n_pat}", by["train"], by["val"], by["train+val"],
                     len(thick), len(thin), f"{atlas.get('cases', 0)} cases" if atlas else "-"])
    return rows


def report(G1: Dict, sets: Sequence[Dict], pairs: Sequence[Dict]) -> List[str]:
    """Print everything; return the STOP lines. Atlas cases are notes: by
    statement for a training set, "not determined" for the test subjects."""
    stops: List[str] = []
    print("Where a mapping from case identifiers to PHOTON patients and series was looked for (repository):")
    for line in LOOKED:
        print(f"  - {line}")
    print(f"  result: naming conventions, no mapping file; {ATLAS_NOTE}\n")

    print(f"G1  the series of the pair list are read as PHOTON identifiers: {G1['ok']} of {G1['n']} "
          f"({', '.join(f'{k} {v}' for k, v in sorted(G1['how'].items()))})")
    if not G1["passed"]:
        for b in G1["bad"][:10]:
            print(f"      {b}")
        if len(G1["bad"]) > 10:
            print(f"      ... {len(G1['bad']) - 10} more")
        stops.append(f"G1: {G1['n'] - G1['ok']} of {G1['n']} series of the pair list are not read as the "
                     f"patient and session of the CSV: no overlap can be decided (S5)")
    for S in sets:
        print(f"\n{S['title']}")
        for w in S["where"]:
            print(f"    read: {w}")
        for k, v in S["facts"].items():
            print(f"    {k}: {v}")
        for nline in S["notes"] + [test_note(S) if S["name"] == "test" else atlas_note(S)]:
            if nline:
                print(f"    note: {nline}")
        atlas = S["unmapped"].get("atlas")
        if atlas:
            print(f"    atlas cases without a mapping to PHOTON patients: {atlas['cases']} cases, "
                  f"{atlas['scans']} scans (e.g. {atlas['examples'][:3]})")
        for w in S["why"]:
            stops.append(f"{S['name']}: {w} (S5)")
        if S["status"] != OK:
            print("    STOP: " + "\n    STOP: ".join(S["why"]))
            continue
        pats = S["patients"]
        if S["name"] != "test":
            print(f"    patients of the pair list with a scan in this set: {len(pats)}")
            rows = []
            for pat, rec in pats.items():
                for h in rec["scans"]:
                    rows.append([pat, h["scan"], h["split"] or "-", h["n_cases"],
                                 ", ".join(h["thick_of"]) or "-", ", ".join(h["thin_of"]) or "-",
                                 "yes" if h["same_session_pairs"] else "no",
                                 "; ".join(x for x in (
                                     "same file" if h["same_file_as"] else "",
                                     "same grid" if h["same_grid_as"] else "",
                                     "ANOTHER GRID" if h["grid_differs_from"] else "",
                                     "another name" if h["series_not_by_name"] else "") if x) or "-"])
            if rows:
                print(rp.table(["patient", "scan", "split", "cases", "thick series of", "thin series of",
                                "session of a pair", "file check"], rows, indent="    "))
    print("\nSummary:")
    print(rp.table(["set", "status", "patients with a scan", "train", "val", "train+val",
                    "pairs: thick series in the set", "pairs: thin series in the set", "atlas cases, unmapped"],
                   summary_rows(sets, pairs)))
    return stops


PATIENT_COLUMNS = ["patient", "n_pairs"] + [f"C_{s}{suffix}" for s in rp.OVERLAP_SETS
                                            for suffix in ("", "_scans", "_detail")] + ["C_test_subject"]
SERIES_COLUMNS = ["set", "patient", "scan", "key", "session", "split", "splits_by_dataset", "n_cases", "kind",
                  "thick_series_of", "thin_series_of", "series_not_by_name", "same_session_as", "same_file_as",
                  "same_grid_as",
                  "grid_differs_from", "file"]


def patient_rows(ov: Dict, pairs: Sequence[Dict]) -> List[Dict]:
    rows = []
    n_pairs = Counter(p["patient"] for p in pairs)
    first = OrderedDict((p["patient"], p) for p in reversed(list(pairs)))
    for pat in sorted(n_pairs):
        row = {"patient": pat, "n_pairs": n_pairs[pat]}
        o = overlap_of_pair(ov, first[pat])
        for s in rp.OVERLAP_SETS:
            S = ov["sets"][s]
            rec = (S.get("patients") or {}).get(pat)
            found = o["splits"][s] if o["status"][s] != STOP else ""       # as rp.pair_record reads it
            row[f"C_{s}"] = found or ("none" if o["status"][s] == OK else "undetermined")
            row[f"C_{s}_scans"] = len(rec["scans"]) if rec else 0
            row[f"C_{s}_detail"] = "; ".join(
                f"{h['scan']} [{h['split'] or '-'}]"
                + "".join(f" {role} of {', '.join(h[f'{role}_of'])}" for role in rp.ROLES if h[f"{role}_of"])
                for h in rec["scans"]) if rec else ""
        row["C_test_subject"] = o["test"]
        rows.append(row)
    return rows


def series_rows(ov: Dict) -> List[Dict]:
    rows = []
    for s, S in ov["sets"].items():
        for pat, rec in (S.get("patients") or {}).items():
            for h in rec["scans"]:
                rows.append({
                    "set": s, "patient": pat, "scan": h["scan"], "key": h["key"] or "",
                    "session": h["session"] or "", "split": h["split"],
                    "splits_by_dataset": "; ".join(f"{k or '-'}: {'+'.join(v)}" for k, v in h["splits"].items()),
                    "n_cases": h["n_cases"], "kind": h["kind"],
                    "thick_series_of": ", ".join(h["thick_of"]), "thin_series_of": ", ".join(h["thin_of"]),
                    "series_not_by_name": ", ".join(h.get("series_not_by_name", [])),
                    "same_session_as": ", ".join(h["same_session_pairs"]),
                    "same_file_as": ", ".join(h["same_file_as"]), "same_grid_as": ", ".join(h["same_grid_as"]),
                    "grid_differs_from": ", ".join(h["grid_differs_from"]), "file": h["file"]})
    return rows


def csv_text(columns: Sequence[str], rows: Sequence[Dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(columns), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in columns})
    return buf.getvalue()


def to_json(G1: Dict, sets: Sequence[Dict], extra: Dict) -> Dict:
    ov = OrderedDict(extra)
    ov["G1"] = {k: G1[k] for k in ("n", "ok", "passed", "how")}
    ov["G1"]["bad"] = G1["bad"][:50]
    ov["looked"] = list(LOOKED)
    ov["atlas_note"] = ATLAS_NOTE
    ov["sets"] = OrderedDict()
    for S in sets:
        d = OrderedDict((k, S[k]) for k in ("title", "status", "why", "notes", "where", "facts", "unmapped",
                                           "patients"))
        d["n_scans"] = len(S["scans"])
        if "twins" in S:
            d["twins"] = S["twins"]
        ov["sets"][S["name"]] = d
    return ov


def apply_g1(G1: Dict, sets: Sequence[Dict]) -> None:
    if not G1["passed"]:
        for S in sets:
            if S["name"] != "test":
                stop(S, "G1 failed: the series of the pair list are not all read as the patient and session "
                        "of the CSV")


def load_overlap(path=rp.OVERLAP_JSON) -> Dict:
    path = Path(path)
    if not path.is_file():
        raise ss.Stop(f"no overlap record at {path}. Run\n"
                      f"      python3 nnunet-c/diagnostics/real_pairs_overlap.py")
    ov = ss.load_json(path)
    missing = [s for s in rp.OVERLAP_SETS + ("test",) if s not in ov.get("sets", {})]
    if missing:
        raise ss.Stop(f"{path} has no record of the set(s) {missing}")
    return ov


def run(csv_path: Path, out_dir: Path, info_csv: str, stage2_fold: int) -> int:
    pairs = rp.read_pairs(csv_path)
    text, ok = rp.check_csv(pairs, with_d5=False)
    if not ok:
        print(text)
        raise ss.Stop("the pair list does not reproduce the counts of the task text; "
                      "run nnunet-c/diagnostics/real_pairs_csv_check.py and tell me before going on")
    outs = [rp.refuse_overwrite(out_dir / name) for name in
            (rp.OVERLAP_JSON.name, rp.OVERLAP_PATIENTS_CSV.name, rp.OVERLAP_SERIES_CSV.name)]
    roots = ss.need_env("nnUNet_raw", "nnUNet_preprocessed")
    env_b, env_c = ss.corrector_env("B"), ss.corrector_env("C")
    head = ss.git_head()
    print(f"[overlap] pair list {csv_path} (sha256 {ss.sha256_file(csv_path)[:16]}), code {head}")
    print(f"[overlap] rule C: {rp.RULES['C'][1]}")
    print(f"[overlap] {rp.STOP_RULES['S5']}\n")

    info: Dict[str, str] = {}
    if info_csv and Path(info_csv).is_file():
        info, note = read_info(info_csv)
        print(f"[overlap] image table {info_csv}: {note}")
    else:
        print(f"[overlap] image table not read ({info_csv or 'none named'}): G1 rests on the file names alone")
    G1 = pair_keys(pairs, info)

    def guarded(name, title, fn):
        try:
            return fn()
        except ss.Stop:
            raise
        except Exception as e:  # noqa: BLE001
            S = new_set(name, title)
            stop(S, f"could not be read: {type(e).__name__}: {e}")
            return S

    sets = [
        guarded("835", "C1 stage 1", lambda: load_835(env_b, roots["nnUNet_raw"], roots["nnUNet_preprocessed"])),
        guarded("stage2", "C2 stage 2", lambda: load_stage2([env_b, env_c], roots["nnUNet_preprocessed"], stage2_fold)),
        guarded("cnisp", "C3 CNISP", lambda: load_cnisp(env_c)),
        guarded("test", "C4 test subjects", lambda: load_test(ss.PAPER_METRICS_CSV)),
    ]
    apply_g1(G1, sets)
    grid_of = cached(nifti_grid)
    for S in sets:
        if S["name"] == "test":
            atlas_probe(S, env_c, pairs, grid_of)
            continue
        match_set(S, pairs, G1["keys"])
        if S["status"] == OK:
            counts = file_evidence(S, pairs, grid_of)
            for k, v in counts.items():
                S["facts"][k] = str(v)

    stops = report(G1, sets, pairs)
    ov = to_json(G1, sets, {"pair_csv": str(csv_path), "pair_csv_sha256": ss.sha256_file(csv_path),
                            "code": head, "date": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                            "stage2_fold": stage2_fold, "image_table": info_csv if info else ""})
    out_dir.mkdir(parents=True, exist_ok=True)
    outs[0].write_text(json.dumps(ov, indent=1))
    outs[1].write_text(csv_text(PATIENT_COLUMNS, patient_rows(ov, pairs)))
    outs[2].write_text(csv_text(SERIES_COLUMNS, series_rows(ov)))
    print(f"\n[overlap] wrote {outs[0]}\n[overlap] wrote {outs[1]}\n[overlap] wrote {outs[2]}")
    if stops:
        print()
        for line in stops:
            print(f"STOP: {line}")
        print("OVERLAP: written, with STOP items")
        return 2
    print("OVERLAP: written; every set was read (atlas cases: the notes of C3 and C4)")
    return 0


# ── self-test ────────────────────────────────────────────────────────
def self_test() -> int:
    import real_pairs_csv_check as cc

    pairs = rp.parse_pairs(cc.synthetic_rows())
    # ── G1 ────────────────────────────────────────────────────────────
    G1 = pair_keys(pairs)
    assert G1["passed"] and G1["ok"] == G1["n"] == 24, (G1["ok"], G1["n"], G1["bad"][:3])
    k = G1["keys"][("p01", "thick")]
    assert k["subject"] == "100" and k["how"] == "file name", k
    info = {pairs[0]["thick_path"]: k["key"], pairs[0]["thin_path"]: "100_20300101_CT_99"}
    g = pair_keys(pairs, info, realpath=lambda x: x)
    assert g["keys"][("p01", "thick")]["how"] == "file name and image table"
    assert g["keys"][("p01", "thin")] is None and not g["passed"] and "disagree" in " ".join(g["how"]), g["how"]
    renamed = [dict(p) for p in pairs]
    renamed[0]["thick_path"] = "/data/unnamed/image.nii.gz"
    g = pair_keys(renamed)
    assert not g["passed"] and g["ok"] == 23 and "p01 thick" in g["bad"][0]
    g = pair_keys(renamed, {"/data/unnamed/image.nii.gz": k["key"]}, realpath=lambda x: x)
    assert g["passed"] and g["keys"][("p01", "thick")]["how"] == "image table"
    other = [dict(p) for p in pairs]
    other[0]["patient"] = "999"                           # the CSV names another patient than the file
    assert not pair_keys(rp.parse_pairs(other))["passed"]
    print("[self-test] G1: file names and image table give the patient and session of the CSV; a file that "
          "is not read, one of another patient and two sources that disagree fail it: OK")

    # ── a set, matched by subject and key ─────────────────────────────
    thick01, thin01 = G1["keys"][("p01", "thick")], G1["keys"][("p01", "thin")]
    thin03 = G1["keys"][("p03", "thin")]
    S = new_set("835", "test set")
    raw = f"{thick01['subject']}_{thick01['subject']}_{thick01['session']}_CT_{thick01['img_label']}_na__0"
    assert rp.photon_ids(raw)["key"] == thick01["key"]
    add_case(S, thick01["key"], rp.photon_ids(raw), "train", dataset="D", case=raw, file="/img/a.nii.gz")
    add_case(S, thick01["key"], rp.photon_ids(raw), "val", dataset="D", case=raw.replace("__0", "__1"))
    add_case(S, thin03["key"], thin03, "val", dataset="D", case="x")
    add_case(S, "100_20290909_CT_7", rp.photon_ids("100_20290909_CT_7"), "train", dataset="D", case="y")
    add_case(S, "555_20300101_CT_1", rp.photon_ids("555_20300101_CT_1"), "train", dataset="D", case="z")
    match_set(S, pairs, G1["keys"])
    assert sorted(S["patients"]) == ["100", "101"], list(S["patients"])
    r100 = S["patients"]["100"]
    assert r100["split"] == "train+val" and len(r100["scans"]) == 2
    h = r100["scans"][0]
    # p01 and p02 are two pairs of patient 100 in one session; each has its own series
    assert h["thick_of"] == ["p01"] and h["thin_of"] == [] and h["split"] == "train+val" and h["n_cases"] == 2
    assert h["same_session_pairs"] == ["p01", "p02"], h["same_session_pairs"]
    assert r100["scans"][1]["thick_of"] == [] and r100["scans"][1]["same_session_pairs"] == []
    assert S["patients"]["101"]["split"] == "val" and S["patients"]["101"]["scans"][0]["thin_of"] == ["p03"]
    print("[self-test] a set is matched to the pair list by subject and by series key; cases of one scan "
          "are gathered, splits are united: OK")

    # ── file evidence ─────────────────────────────────────────────────
    grids = {"/img/a.nii.gz": ((4, 4, 4), tuple(range(12))),
             pairs[0]["thick_path"]: ((4, 4, 4), tuple(range(12))),
             pairs[0]["thin_path"]: ((9, 9, 9), tuple(range(12))),
             pairs[1]["thick_path"]: ((4, 4, 4), tuple(v + 0.01 for v in range(12))),
             pairs[1]["thin_path"]: None}
    n = file_evidence(S, pairs, lambda x: grids.get(x), realpath=lambda x: x)
    assert h["same_grid_as"] == ["thick of p01"] and not h["grid_differs_from"] and not h["same_file_as"], h
    assert n["scans named as a series of a pair, confirmed by file or grid"] == 1, n
    assert n["scans without an image file named by the set"] == 2, n
    grids[pairs[0]["thick_path"]] = ((5, 4, 4), tuple(range(12)))
    for hh in (x for r in S["patients"].values() for x in r["scans"]):
        hh["same_grid_as"], hh["grid_differs_from"], hh["same_file_as"] = [], [], []
    n = file_evidence(S, pairs, lambda x: grids.get(x), realpath=lambda x: x)
    assert h["grid_differs_from"] == ["thick of p01"] and \
        n["scans named as a series of a pair whose image is on another grid"] == 1, (h, n)
    print("[self-test] the image file of a scan is compared with the pair's series: same grid confirms, "
          "another grid is reported: OK")

    # ── the same file under another name (Dataset835: <...>_CT_img<k>_<description>) ──
    F = new_set("835", "test set")
    other_name = "100_20300101_CT_img9"
    assert rp.photon_ids(other_name)["key"] not in (thick01["key"], thin01["key"])
    add_case(F, other_name, rp.photon_ids(other_name), "train", dataset="D", case="f",
             file="/link/to/thin01.nii.gz")
    add_case(F, "100_20300101_CT_img8", rp.photon_ids("100_20300101_CT_img8"), "val", dataset="D", case="g",
             file="/img/b.nii.gz")
    match_set(F, pairs, G1["keys"])
    f0, f1 = F["patients"]["100"]["scans"]
    assert f0["thin_of"] == [] and f0["thick_of"] == []                  # not found by name
    link = {"/link/to/thin01.nii.gz": pairs[0]["thin_path"]}
    grids = {"/link/to/thin01.nii.gz": ((9, 9, 9), tuple(range(12))),
             pairs[0]["thin_path"]: ((9, 9, 9), tuple(range(12))),
             "/img/b.nii.gz": ((9, 9, 9), tuple(range(12)))}
    n = file_evidence(F, pairs, lambda x: grids.get(x), realpath=lambda x: link.get(x, x))
    assert f0["thin_of"] == ["p01"] and f0["thick_of"] == [], f0
    assert f0["series_not_by_name"] == ["thin of p01 (file and grid)"], f0
    assert f1["thin_of"] == ["p01"] and f1["series_not_by_name"] == ["thin of p01 (grid)"], f1
    assert n == {"scans that are the file of a series of a pair, under another name": 1,
                 "scans on the grid of a series of a pair, another file under another name": 1,
                 "pairs with a series found by file or grid only": 1}, n
    o = overlap_of_pair({"sets": {s: (F if s == "835" else new_set(s, s)) for s in rp.OVERLAP_SETS}}, pairs[0])
    assert o["series"]["835"] == "thin series (train+val)", o["series"]     # the train scan by file, the val scan by grid
    print("[self-test] a scan whose image is the file of a pair's series, or lies on its grid, is that series "
          "under any name, with the evidence written beside it: OK")

    # ── the number of stage-2 scans ───────────────────────────────────
    assert STAGE2_EXPECT == (68, 46) and stage2_count_stop("D", 68, 46) == ""
    w = stage2_count_stop("D", 67, 46)
    assert "67 scans of 46 subjects" in w and "expected are 68 scans of 46 subjects" in w, w
    assert stage2_count_stop("D", 68, 45)
    print("[self-test] the stage-2 datasets must be built on 68 scans of 46 subjects: OK")

    # ── stage-2 and CNISP naming ──────────────────────────────────────
    c = rp.corrector_ids(f"corr_{thin01['key']}_step06")
    assert c["key"] == thin01["key"] and ss.parse_case_id(f"corr_{thin01['key']}_step06") == (thin01["key"], 6)
    _, _, parse_casename = rp.stat_parsers()
    assert parse_casename("chk_100_OD")["source_type"] == "checklist" and parse_casename("chk_100_OD")["subject"] == "100"
    assert parse_casename("atlas_orbit0012_ubMask_al2_fill_OS")["source_type"] == "atlas"
    assert parse_casename("atlas_orbit0012_ubMask_al2_fill_OS")["source_id"][len("atlas_"):].split("_")[0] == "orbit0012"
    assert rp.photon_ids("atlas_orbit0012") is None and rp.photon_ids("chk_100") is None
    print("[self-test] corr_<case>_step<XX>, chk_<subject>_<eye> and atlas_<stem> are read by the repository's "
          "parsers; atlas and chk names are not PHOTON series: OK")

    # ── what the tables get ───────────────────────────────────────────
    C = new_set("cnisp", "cnisp")
    add_case(C, "chk_102", {"subject": "102", "session": None, "img_label": None, "key": None}, "train",
             case="chk_102_OD", kind="checklist")
    add_case(C, "chk_102", {"subject": "102"}, "train", case="chk_102_OS", kind="checklist")
    C["unmapped"]["atlas"] = {"cases": 6, "scans": 3, "examples": ["atlas_orbit0001"]}
    match_set(C, pairs, G1["keys"])
    assert C["patients"]["102"]["split"] == "train" and C["patients"]["102"]["scans"][0]["n_cases"] == 2
    B = new_set("stage2", "stage2")
    match_set(B, pairs, G1["keys"])
    T = new_set("test", "test")
    T["unmapped"]["atlas"] = {"cases": 50, "scans": 25, "examples": [], "on_pair_grid": 0, "images_read": 25}
    ov = json.loads(json.dumps(to_json(G1, [S, B, C, T], {"code": "x"})))      # as read back from the file
    by_id = {p["pair_id"]: p for p in pairs}
    o = overlap_of_pair(ov, by_id["p01"])
    assert o["status"] == {"835": OK, "stage2": OK, "cnisp": OK} and o["why"]["cnisp"] == "", o
    assert o["splits"]["835"] == "train+val" and o["splits"]["stage2"] == "" and o["splits"]["cnisp"] == ""
    assert o["series"]["835"] == "thick series (train+val); 1 other scan(s) of the patient", o["series"]
    assert rp.own_series(o["series"]["835"]) == {"thick": "train+val"} and rp.in_train("train+val")
    assert rp.own_series("thick series (val); thin series (train); 2 other scan(s) of the patient") == \
        {"thick": "val", "thin": "train"} and not rp.in_train("val") and not rp.in_train("")
    assert rp.own_series("2 other scan(s) of the patient, 1 of the same session") == {}
    assert o["test"] == "not determined (no mapping from the atlas_orbit cases to PHOTON patients)", o["test"]
    o = overlap_of_pair(ov, by_id["p02"])
    assert o["series"]["835"] == "2 other scan(s) of the patient, 1 of the same session"
    o = overlap_of_pair(ov, by_id["p05"])
    assert o["splits"] == {"835": "", "stage2": "", "cnisp": "train"} and o["series"]["cnisp"] == "1 other scan(s) of the patient"
    rec = rp.pair_record(by_id["p05"], None, None, None, o)
    assert rec["C_cnisp"] == "train" and rec["C_835"] == "none" and rec["_outcomes"]["C"][0] == rp.FAIL
    rec = rp.pair_record(by_id["p01"], None, None, None, overlap_of_pair(ov, by_id["p01"]))
    assert rec["_outcomes"]["C"][0] == rp.FAIL and rec["C_cnisp"] == "none"
    # a patient in no set: the 6 atlas cases of the CNISP pool are not PHOTON patients by statement
    rec = rp.pair_record(by_id["p07"], None, None, None, overlap_of_pair(ov, by_id["p07"]))
    assert rec["_outcomes"]["C"][0] == rp.PASS and rec["C_cnisp"] == "none" and "S5" not in rec["stop"]
    assert atlas_note(ov["sets"]["cnisp"]) == f"6 atlas cases (3 scans): {rp.ATLAS_RECORD}"
    assert "2026-12-22" in rp.ATLAS_RECORD and "not on a mapping" in rp.ATLAS_RECORD
    assert atlas_note(ov["sets"]["835"]) == "" and test_note(ov["sets"]["835"]) == ""
    assert test_note(ov["sets"]["test"]) == (
        "not determined: no mapping from the 50 atlas_orbit cases to PHOTON patients; 0 of 25 test images are "
        "on the grid of a pair series. No model is trained on the test subjects: this marks no pair")
    old = json.loads(json.dumps(ov["sets"]["test"]))                # a record written before the two numbers
    del old["unmapped"]["atlas"]["images_read"]
    old["facts"] = {GRID_FACT: "0 (of 25 atlas images read, 25 test subjects)"}
    assert f"{GRID_FACT}: 0 (of 25 atlas images read, 25 test subjects)" in test_note(old)
    # a set that could not be read is still a STOP and leaves rule C undetermined
    broken = json.loads(json.dumps(ov))
    broken["sets"]["cnisp"].update(status=STOP, why=["could not be read: X"])
    rec = rp.pair_record(by_id["p07"], None, None, None, overlap_of_pair(broken, by_id["p07"]))
    assert rec["_outcomes"]["C"][0] == rp.UNKNOWN and rec["C_cnisp"] == "undetermined" and "S5" in rec["stop"]
    assert atlas_note(broken["sets"]["cnisp"]) == ""
    print("[self-test] per pair: split of the patient per set, the pair's own series and their splits; atlas "
          "cases of a training set are not PHOTON patients by the statement of 2026-12-22, those of the test "
          "subjects are 'not determined' and a note; a set that was not read leaves rule C undetermined: OK")

    # ── STOP handling and the files ───────────────────────────────────
    bad = pair_keys(renamed)
    sets = [new_set(s, s) for s in ("835", "stage2", "cnisp", "test")]
    apply_g1(bad, sets)
    assert [x["status"] for x in sets] == [STOP, STOP, STOP, OK]
    U = new_set("835", "x")
    unparsed_stop(U, ["weird"], 10, "case names")
    assert U["status"] == STOP and "1 of 10" in U["why"][0]
    rows = patient_rows(ov, pairs)
    assert len(rows) == 7 and [r["C_835"] for r in rows][:2] == ["train+val", "val"], [r["C_835"] for r in rows]
    assert rows[2]["C_cnisp"] == "train" and rows[0]["C_835_scans"] == 2
    srows = series_rows(ov)
    assert len(srows) == 4 and srows[0]["thick_series_of"] == "p01" and srows[0]["splits_by_dataset"] == "D: train+val"
    text = csv_text(SERIES_COLUMNS, srows)
    assert text.splitlines()[0] == ",".join(SERIES_COLUMNS) and len(text.splitlines()) == 5
    buf = io.StringIO()
    keep, sys.stdout = sys.stdout, buf
    try:
        stops = report(G1, [S, B, C, T], pairs)
    finally:
        sys.stdout = keep
    assert stops == [], stops                                       # atlas cases are notes, not STOP items
    assert f"    note: 6 atlas cases (3 scans): {rp.ATLAS_RECORD}" in buf.getvalue()
    assert "    note: not determined: no mapping from the 50 atlas_orbit cases to PHOTON patients; 0 of 25 " \
           "test images are on the grid of a pair series" in buf.getvalue()
    assert "patients of the pair list with a scan in this set: 2" in buf.getvalue()
    print("[self-test] a failed G1 stops every training set; unread case names stop their set; the patient "
          "and series tables and the printed report: OK")
    print("SELF-TEST PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(rp.PAIR_CSV), help="the pair list (default: %(default)s)")
    ap.add_argument("--out-dir", default=str(rp.OUT_DIR), help="default: %(default)s")
    ap.add_argument("--info-csv", default=info_csv_default(),
                    help="the image table of run_predict_photon_ct_aniso.sh (default: %(default)s)")
    ap.add_argument("--stage2-fold", type=int, default=STAGE2_FOLD, help="default: %(default)s")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return run(Path(args.csv), Path(args.out_dir), args.info_csv, args.stage2_fold)


if __name__ == "__main__":
    sys.exit(main())
