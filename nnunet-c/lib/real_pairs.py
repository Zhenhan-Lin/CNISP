"""Real same-session thick/thin CT pairs (Task E1a): names, rules and pure logic.

E1a checks every pair of ``PHOTON_same_session_thick_thin_CT_LOCAL.csv`` and makes
NO selection. Everything is read only: no prediction, no image written anywhere,
nothing written under /nfs/masi. Results go to ``nnunet-c/real_pairs/``, which git
ignores (as it ignores the pair list itself).

This module holds what the E1a scripts share:

  * names and paths, the thresholds of the task text, and the counts the task
    text gives (the code must reproduce them);
  * the rules that mark a pair, as data, so that every script prints the rules it
    applied together with its result;
  * pure logic: reading and counting the CSV, the description rules, the bins,
    the geometry of an affine, three-valued rule outcomes, eligibility, tables.

Identifier conventions are not restated here: case names are parsed with the
functions of ``statistics/stat_nnunet.py`` and ``statistics/stat_cnisp.py``.

Import cost: stdlib; numpy only inside ``geometry``, nibabel only inside the
self-test helper ``as_loaded_nifti``. scipy, SimpleITK and torch are imported by
the scripts that need them.
"""

from __future__ import annotations

import csv
import importlib.util
import math
import os
import re
import sys
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from lib import single_stage as ss

# ── names and paths ──────────────────────────────────────────────────
NNUNET_C = ss.NNUNET_C
REPO_ROOT = ss.REPO_ROOT
OUT_DIR = NNUNET_C / "real_pairs"                       # ignored by git: data and results
PAIR_CSV = OUT_DIR / "PHOTON_same_session_thick_thin_CT_LOCAL.csv"
SERIES_CSV = OUT_DIR / "series_inventory.csv"           # part A
ALIGN_DIR = OUT_DIR / "alignment"                       # part B6: one JSON per pair
OVERLAP_JSON = OUT_DIR / "overlap.json"                 # part C
OVERLAP_PATIENTS_CSV = OUT_DIR / "overlap_patients.csv"
OVERLAP_SERIES_CSV = OUT_DIR / "overlap_series.csv"
PAIRS_CSV = OUT_DIR / "pairs_all.csv"                   # part D

PHOTON_ROOT = "/nfs/masi/leeh43/PHOTON_CP/PHOTON"       # where the task text says the paths point
READ_ONLY_ROOT = "/nfs/masi"                            # nothing is ever written under it

CSV_COLUMNS = (
    "pair_id", "patient", "session",
    "thick_label", "thick_slice_mm", "thick_inplane_mm", "thick_coverage",
    "thin_label", "thin_slice_mm", "thin_inplane_mm", "thin_plane", "thin_coverage",
    "thin_qa_table", "note", "thick_path", "thin_path",
)
ROLES = ("thick", "thin")

# ── thresholds of the task text ──────────────────────────────────────
SLICE_TOL_MM = 0.05          # A3: measured slice spacing vs the CSV's *_slice_mm
MIN_SLICES = 20              # B3: "thick CT has fewer than 20 slices"
THICK_MAX_MM = 6.0           # B4: thicker than this is excluded, for now
INPLANE_REPORT_MM = 0.6      # B5: thick in-plane voxel larger than this is reported
BONE_HU = 300.0              # B6: bone mask
REG_GRID_MM = 2.0            # B6: in-plane sample size of the thick series (its slices stay as stored)
REG_THIN_GRID_MM = 1.0       # B6: grid of the thin series (measured: 2 mm misreads small rotations)
MOVED_MM = 1.0               # B6: "moved" when the translation exceeds this ...
MOVED_DEG = 1.0              # B6: ... or the rotation exceeds this
NEAR_ISO_MAX_MM = 0.75       # D2: thin_plane iso and thin slice <= this
ALT_AXIAL_BELOW_MM = 1.0     # D4: axial thin references below this
CT_QA = "ct_qa"              # D4: thin_qa_table of the 1.0 mm axial thin references
CT_QA_SLICE_MM = 1.0
BIN_EDGES = (3.5, 4.75, THICK_MAX_MM)                   # D1
BINS = ("3 mm", "4-4.5 mm", "5 mm")
BIN_NONE = "> 6 mm"

# ── thresholds the task text leaves open (each one is printed with the rules) ──
ANGLE_REPORT_DEG = 0.5       # B5: tilt / obliquity above this is reported
SLICE_AXIS_MARGIN = 0.05     # the slice axis is the array axis whose voxel is the largest by > 5 %
EPS = 1e-6                   # numerical slack of every threshold comparison
CT_QA_SLICE_TOL_MM = 0.005   # "1.00 mm"

B1_DESC_TERMS = ("mips", "3d")
B1_IMAGETYPE_TERMS = ("MIP", "PROJECTION", "VOLUME RENDERING")
B2_DESC_TERMS = ("valsalva", "ctv")
B3_NOTE = "fewer than 20 slices"
REFORMAT_IMAGETYPE_TERMS = ("REFORMATTED", "MPR")
REFORMAT_DESC_TERMS = ("mpr", "reformat")
OBLIQUE_DESC_TERMS = ("obl",)
SERIES_SEP = "-x-"           # PHOTON series folder: <series number>-x-<description>-x-<description>
DESC_SOURCES = ("the series description in the path of the CSV: the series folder '<number>-x-<description>"
                "-x-<description>', or what follows the series number in the file name where there is no such "
                "folder; the CSV label; sidecar SeriesDescription")

SIDECAR_FIELDS = (
    "SeriesDescription", "ImageType", "ConvolutionKernel", "SliceThickness",
    "SpacingBetweenSlices", "SeriesNumber", "AcquisitionNumber", "AcquisitionTime",
    "ContrastBolusAgent", "GantryDetectorTilt", "Manufacturer", "ManufacturersModelName",
)

# ── the counts of the task text ("your code must reproduce them") ────
EXPECTED_CSV = OrderedDict([
    ("pairs", 199), ("patients", 109), ("sessions", 124),
    ("distinct thick series", 146), ("distinct thin series", 169),
    ("pairs with thin_plane iso", 142), ("pairs with thin_plane axial", 57),
    (f"axial pairs with thin_qa_table {CT_QA}", 40),
    (f"of these, thin slice not {CT_QA_SLICE_MM:.2f} mm", 0),
    (f"pairs with the note '{B3_NOTE}'", 5),
])
EXPECTED_DESC = OrderedDict([
    ("B1: pairs with a description containing 'mips'", 1),
    ("B1: pairs with a description containing '3d'", 3),
    ("B2: pairs with a description containing 'valsalva'", 2),
    ("B2: pairs with a description containing 'ctv'", 1),
])
# D5: (pairs, patients), from the CSV alone, after B1 to B4 and before B6 and C.
# The pair list was corrected on 2026-12-22 (thin_slice_mm of thin series with
# thin_plane iso; the list of the task text had the in-plane voxel there for some
# of them, see S2/S3 of the first inventory). One pair, whose thin_slice_mm went
# from 0.98 to 0.75 mm, has a near-isotropic thin reference since then, so four
# counts are one pair and one patient above the task text's. The corrected list
# is the one that is checked; the task text's counts are printed beside it.
EXPECTED_D5_TASK_TEXT = OrderedDict([
    ("after B1 to B4", (185, 107)),
    ("near-isotropic thin reference", (133, 91)),
    ("near-isotropic, bin 3 mm", (43, 36)),
    ("near-isotropic, bin 4-4.5 mm", (16, 13)),
    ("near-isotropic, bin 5 mm", (74, 53)),
    (f"allowing axial thin references below {ALT_AXIAL_BELOW_MM:.1f} mm", (148, 100)),
    (f"allowing the {CT_QA_SLICE_MM:.1f} mm {CT_QA} thin references instead", (169, 99)),
])
D5_LIST = "corrected pair list of 2026-12-22"
EXPECTED_D5 = OrderedDict(zip(EXPECTED_D5_TASK_TEXT,
                              [(185, 107), (134, 92), (44, 37), (16, 13), (74, 53), (149, 101), (170, 100)]))

# ── the rules that mark a pair ───────────────────────────────────────
# kind: exclude = the pair cannot be used at all; moved / eligibility = decide
# "eligible"; report = shown, never decides anything.
RULES = OrderedDict([
    ("B1", ("exclude",
            "either series is a projection or a rendering: ImageType (sidecar) with "
            + ", ".join(B1_IMAGETYPE_TERMS[:-1]) + f" or {B1_IMAGETYPE_TERMS[-1]}, or a description "
            f"({DESC_SOURCES}) containing "
            + " or ".join(repr(t) for t in B1_DESC_TERMS) + " (case ignored)")),
    ("B2", ("exclude",
            f"a Valsalva or a CT venography series: a description ({DESC_SOURCES}) containing "
            + " or ".join(repr(t) for t in B2_DESC_TERMS)
            + " (case ignored)")),
    ("B3", ("exclude", f"the note of the CSV says the thick series has {B3_NOTE}")),
    ("B4", ("exclude", f"for now: thick_slice_mm of the CSV above {THICK_MAX_MM:.1f} mm")),
    ("ISO", ("eligibility",
             f"the thin reference is near-isotropic: thin_plane iso and thin_slice_mm <= "
             f"{NEAR_ISO_MAX_MM:.2f} mm (CSV)")),
    ("B6", ("moved",
            f"rigid registration (SimpleITK, in memory: the thick series on its own slices with "
            f"in-plane samples of at most {REG_GRID_MM:.0f} mm, the thin series with the slice profile of "
            f"the thick one on a {REG_THIN_GRID_MM:.0f} mm grid): translation above {MOVED_MM:.1f} mm or "
            f"rotation above {MOVED_DEG:.1f} degree")),
    ("C", ("eligibility",
           "the patient has a scan in Dataset835, among the stage-2 scans (Dataset855/845) or in "
           "the CNISP pool of orbital_ad_v6_5_gt, in either split")),
])
RULE_ORDER = tuple(RULES)                               # the order the rules are applied in
# Rules that are computed and reported but decide nothing, with the reason.
# 2026-12-22: "B6 decides nothing until you have checked it" - 135 of 177 aligned
# pairs are flagged moved; real_pairs_b6_check.py is that check.
SUSPENDED = OrderedDict([
    ("B6", "decides nothing until the alignment is checked (12.8: real_pairs_b6_check.py); stated 2026-12-22"),
])


def deciding_rules() -> Tuple[str, ...]:
    """The rules that decide 'eligible', in the order of application."""
    return tuple(r for r in RULE_ORDER if r not in SUSPENDED)

REPORT_RULES = OrderedDict([
    ("B5a", "an oblique reformat: a description containing "
            + " or ".join(repr(t) for t in OBLIQUE_DESC_TERMS)
            + ", or a reformat (ImageType with " + " or ".join(REFORMAT_IMAGETYPE_TERMS)
            + ", or a description containing " + " or ".join(repr(t) for t in REFORMAT_DESC_TERMS)
            + f"; descriptions as in B1) whose slices are tilted or oblique by more than {ANGLE_REPORT_DEG:.1f} degree"),
    ("B5b", "separate acquisitions: AcquisitionNumber or AcquisitionTime of the two sidecars "
            "differ, or a sidecar (or both of these fields in it) is missing"),
    ("B5c", "contrast differs: ContrastBolusAgent of the two sidecars differ"),
    ("B5d", "ConvolutionKernel of the two sidecars differ"),
    ("B5e", f"gantry tilt or oblique slices, either series: angle between the slice axis and the "
            f"normal of the in-plane axes, angle between that normal and the nearest scanner axis, "
            f"or GantryDetectorTilt of the sidecar above {ANGLE_REPORT_DEG:.1f} degree"),
    ("B5f", "thin reference axial rather than near-isotropic: thin_plane of the CSV is axial"),
    ("B5g", f"thick in-plane voxel above {INPLANE_REPORT_MM:.1f} mm (header; the CSV value where "
            f"the header cannot be read)"),
])

STOP_RULES = OrderedDict([
    ("S1", "a path of the CSV does not exist or cannot be read"),
    ("S2", f"the slice spacing measured from the affine differs from the CSV's *_slice_mm by more "
           f"than {SLICE_TOL_MM:.2f} mm (A3); where the two values decide B4 or the thin reference "
           f"(ISO) differently, that rule is 'undetermined' for the pair; where they give another "
           f"bin, the pair stays in the bin of the CSV and the bin by the header is written beside it"),
    ("S3", f"the in-plane voxel of the header differs from the CSV's *_inplane_mm by more than "
           f"{SLICE_TOL_MM:.2f} mm"),
    ("S4", f"the note and the header disagree on 'fewer than {MIN_SLICES} slices'"),
    ("S5", "no mapping from case identifiers to PHOTON patients could be shown for a training set "
           "(part C): the overlap rule is 'undetermined'"),
    ("S6", "the alignment of the pair was not computed (file unreadable, not a 3-D CT, no common "
           "coverage, intensities that are not HU)"),
])

PASS, FAIL, UNKNOWN = "pass", "fail", "undetermined"
YES, NO = "yes", "no"


def print_rules(out=None) -> None:
    out = out or sys.stdout
    print("Rules (in the code before it ran):", file=out)
    for rid, (kind, text) in RULES.items():
        print(f"  {rid:<4} [{kind}{', SUSPENDED' if rid in SUSPENDED else ''}] {text}", file=out)
    for rid, why in SUSPENDED.items():
        print(f"  {rid} is SUSPENDED: it is computed and reported, and {why}", file=out)
    print("  order of application for 'eligible' and 'first rule': " + " > ".join(deciding_rules()),
          file=out)
    print("  a pair is eligible when no rule above marks it; a rule that cannot be decided makes the "
          "pair 'undetermined', never 'eligible'", file=out)
    for rid, text in REPORT_RULES.items():
        print(f"  {rid:<4} [report] {text}", file=out)
    for rid, text in STOP_RULES.items():
        print(f"  {rid:<4} [stop] {text}", file=out)
    print(f"  bins by thick_slice_mm of the CSV: '{BINS[0]}' below {BIN_EDGES[0]}; '{BINS[1]}' from "
          f"{BIN_EDGES[0]} to below {BIN_EDGES[1]}; '{BINS[2]}' from {BIN_EDGES[1]} to "
          f"{BIN_EDGES[2]:.1f}; '{BIN_NONE}' above (excluded by B4)", file=out)
    print(f"  thresholds the task text leaves open: tilt/obliquity reported above "
          f"{ANGLE_REPORT_DEG} degree; the slice axis is the array axis whose voxel is larger than "
          f"every other by more than {SLICE_AXIS_MARGIN:.0%}, else the third array axis; '1.00 mm' "
          f"means within {CT_QA_SLICE_TOL_MM} mm; every threshold is compared with a slack of {EPS:g}",
          file=out)


# ── guards ───────────────────────────────────────────────────────────
def refuse_under_read_only_root(path) -> Path:
    """Nothing is ever written under /nfs/masi."""
    p = Path(os.path.realpath(str(path)))
    root = Path(READ_ONLY_ROOT)
    if p == root or root in p.parents:
        raise ss.Stop(f"refusing to write under {READ_ONLY_ROOT}: {p}")
    return Path(path)


def refuse_overwrite(path) -> Path:
    """E1a only adds result files. Stop when ``path`` exists."""
    p = refuse_under_read_only_root(path)
    if p.exists() or p.is_symlink():
        raise ss.Stop(f"refusing to overwrite an existing result: {p}\n"
                      f"      Move it away yourself if it is stale, e.g.\n"
                      f"      mv {p} {p}.old")
    return p


# ── small helpers ────────────────────────────────────────────────────
def low(s) -> str:
    return str(s if s is not None else "").strip().lower()


def fnum(s) -> Optional[float]:
    """float or None; never raises."""
    try:
        v = float(str(s).strip())
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


_FLOAT = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def floats_in(s) -> List[float]:
    """Every number in a cell such as '0.43', '0.43x0.43' or '0.43 x 0.45 mm'."""
    return [float(m) for m in _FLOAT.findall(str(s or ""))]


def gt(x: float, thr: float) -> bool:
    return x > thr + EPS


def le(x: float, thr: float) -> bool:
    return x <= thr + EPS


def lt(x: float, thr: float) -> bool:
    return x < thr - EPS


def strip_nii(name: str) -> str:
    for suf in (".nii.gz", ".nii"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def signature(s: str) -> str:
    """The shape of an identifier: every run of digits becomes d<length>."""
    return re.sub(r"\d+", lambda m: f"d{len(m.group())}", str(s))


def safe_name(pair_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(pair_id))


def bin_of(thick_slice_mm: Optional[float]) -> str:
    if thick_slice_mm is None:
        return ""
    if lt(thick_slice_mm, BIN_EDGES[0]):
        return BINS[0]
    if lt(thick_slice_mm, BIN_EDGES[1]):
        return BINS[1]
    if le(thick_slice_mm, BIN_EDGES[2]):
        return BINS[2]
    return BIN_NONE


def desc_terms(desc, terms: Sequence[str]) -> List[str]:
    d = low(desc)
    return [t for t in terms if t in d]


def imagetype_terms(image_type, terms: Sequence[str]) -> List[str]:
    """``image_type``: the sidecar's list, or that list joined into one string."""
    if isinstance(image_type, (list, tuple)):
        image_type = " | ".join(str(x) for x in image_type)
    s = str(image_type or "").upper().replace("_", " ")
    return [t for t in terms if t in s]


def table(headers: Sequence[str], rows: Iterable[Sequence], indent: str = "  ") -> str:
    rows = [[str(c) for c in r] for r in rows]
    widths = [len(h) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))
    def line(cells):
        return indent + "  ".join(c.ljust(widths[i]) for i, c in enumerate(cells)).rstrip()
    out = [line(headers), line(["-" * w for w in widths])]
    out += [line(r) for r in rows]
    return "\n".join(out)


def n_pairs_patients(pairs: Iterable[Dict]) -> Tuple[int, int]:
    pairs = list(pairs)
    return len(pairs), len({p["patient"] for p in pairs})


# ── the pair list ────────────────────────────────────────────────────
def read_pairs(path=PAIR_CSV) -> List[Dict]:
    """The rows of the pair list, cells stripped, numbers parsed.

    Stops when the file, a column or a number is not what the task text says.
    """
    path = Path(path)
    if not path.is_file():
        raise ss.Stop(f"the pair list is not at {path}\n"
                      f"      (it is data, git ignores it: it has to be put there by hand)")
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = [(c or "").strip() for c in (reader.fieldnames or [])]
        missing = [c for c in CSV_COLUMNS if c not in cols]
        if missing:
            raise ss.Stop(f"{path.name}: columns missing: {missing}\n      columns found: {cols}")
        rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items() if k is not None}
                for r in reader]
    extra = [c for c in cols if c not in CSV_COLUMNS]
    if extra:
        print(f"[pairs] note: columns the task text does not name (ignored): {extra}")
    return parse_pairs(rows)


def parse_pairs(rows: Sequence[Dict]) -> List[Dict]:
    """Add the parsed values (keys starting with '_') to each row; stop on a cell
    that cannot be read."""
    problems: List[str] = []
    out: List[Dict] = []
    seen: Counter = Counter()
    for i, r in enumerate(rows, start=2):                 # line number in the file
        p = dict(r)
        pid = p.get("pair_id", "")
        seen[pid] += 1
        if not pid:
            problems.append(f"line {i}: empty pair_id")
        for col in ("patient", "session", "thick_path", "thin_path"):
            if not p.get(col):
                problems.append(f"line {i} ({pid}): empty {col}")
        for role in ROLES:
            v = fnum(p.get(f"{role}_slice_mm"))
            if v is None or v <= 0:
                problems.append(f"line {i} ({pid}): {role}_slice_mm is not a positive number: "
                                f"{p.get(f'{role}_slice_mm')!r}")
            p[f"_{role}_slice"] = v
            nums = [x for x in floats_in(p.get(f"{role}_inplane_mm")) if x > 0]
            p[f"_{role}_inplane"] = max(nums) if nums else None
        p["_plane"] = low(p.get("thin_plane"))
        if p["_plane"] not in ("iso", "axial"):
            problems.append(f"line {i} ({pid}): thin_plane is neither iso nor axial: "
                            f"{p.get('thin_plane')!r}")
        p["_qa"] = low(p.get("thin_qa_table"))
        out.append(p)
    dup = sorted(k for k, n in seen.items() if n > 1)
    if dup:
        problems.append(f"pair_id is not unique: {dup[:10]}{' ...' if len(dup) > 10 else ''}")
    names = Counter(safe_name(p["pair_id"]) for p in out)
    clash = sorted(k for k, n in names.items() if n > 1 and k not in dup)
    if clash:
        problems.append(f"pair_ids that give the same file name: {clash[:10]}")
    if problems:
        raise ss.Stop("the pair list cannot be read as the task text describes it:\n      "
                      + "\n      ".join(problems[:40])
                      + (f"\n      ... {len(problems) - 40} more" if len(problems) > 40 else ""))
    return out


def path_description(path) -> str:
    """The series description as a PHOTON path carries it.

    ``.../<number>-x-<desc>-x-<desc>/NIFTI/<patient>_<date>_CT_<number>_<DESC>.nii.gz``:
    what follows the series number in the folder named with '-x-'. The file name
    repeats it without its separators ('ax_mips' -> 'AXMIPS'), which could join
    two words into a term, so it is read only where there is no such folder: what
    follows the key that the repository's parser reads from the file name. 'na'
    (no description) is left out. '' when the path carries none.
    """
    path = str(path or "")
    found: List[str] = []
    for part in Path(path).parts[:-1]:
        if SERIES_SEP in part:
            found += part.split(SERIES_SEP)[1:]
    if not found:
        stem = strip_nii(os.path.basename(path))
        try:
            ids = photon_ids(stem)
        except Exception:
            ids = None
        if ids and stem.startswith(ids["key"] + "_"):
            found.append(stem[len(ids["key"]) + 1:])
    out: List[str] = []
    for x in found:
        x = x.strip()
        if x and low(x) != "na" and low(x) not in [low(o) for o in out]:
            out.append(x)
    return " | ".join(out)


def csv_descriptions(p: Dict, role: str) -> "OrderedDict[str, str]":
    """source -> text of the descriptions the CSV alone gives for a series."""
    return OrderedDict([("path", path_description(p.get(f"{role}_path"))), ("label", p.get(f"{role}_label", ""))])


def csv_flags(p: Dict) -> Dict:
    """What the CSV alone says about a pair (rules B1 to B4, bin, thin reference)."""
    texts = {role: " | ".join(low(v) for v in csv_descriptions(p, role).values()) for role in ROLES}
    f: Dict = {}
    for term in B1_DESC_TERMS + B2_DESC_TERMS:
        f[f"desc_{term}"] = [role for role in ROLES if term in texts[role]]
    f["B1"] = any(f[f"desc_{t}"] for t in B1_DESC_TERMS)
    f["B2"] = any(f[f"desc_{t}"] for t in B2_DESC_TERMS)
    f["B3"] = B3_NOTE in low(p.get("note"))
    f["B4"] = gt(p["_thick_slice"], THICK_MAX_MM)
    f["bin"] = bin_of(p["_thick_slice"])
    f["near_iso"] = p["_plane"] == "iso" and le(p["_thin_slice"], NEAR_ISO_MAX_MM)
    f["alt_axial"] = p["_plane"] == "axial" and lt(p["_thin_slice"], ALT_AXIAL_BELOW_MM)
    f["alt_ct_qa"] = (p["_qa"] == CT_QA
                      and abs(p["_thin_slice"] - CT_QA_SLICE_MM) <= CT_QA_SLICE_TOL_MM + EPS)
    return f


def csv_counts(pairs: Sequence[Dict]) -> "OrderedDict[str, int]":
    """The counts of the task text, in the order of EXPECTED_CSV."""
    thick = {p["thick_path"] for p in pairs}
    thin = {p["thin_path"] for p in pairs}
    axial_qa = [p for p in pairs if p["_plane"] == "axial" and p["_qa"] == CT_QA]
    vals = [
        len(pairs),
        len({p["patient"] for p in pairs}),
        len({(p["patient"], p["session"]) for p in pairs}),
        len(thick), len(thin),
        sum(p["_plane"] == "iso" for p in pairs),
        sum(p["_plane"] == "axial" for p in pairs),
        len(axial_qa),
        sum(abs(p["_thin_slice"] - CT_QA_SLICE_MM) > CT_QA_SLICE_TOL_MM + EPS for p in axial_qa),
        sum(csv_flags(p)["B3"] for p in pairs),
    ]
    return OrderedDict(zip(EXPECTED_CSV, vals))


def desc_counts(pairs: Sequence[Dict]) -> "OrderedDict[str, int]":
    terms = B1_DESC_TERMS + B2_DESC_TERMS
    vals = [sum(bool(csv_flags(p)[f"desc_{t}"]) for p in pairs) for t in terms]
    return OrderedDict(zip(EXPECTED_DESC, vals))


def d5_counts(pairs: Sequence[Dict]) -> "OrderedDict[str, Tuple[int, int]]":
    """D5: (pairs, patients) from the CSV alone, after B1 to B4, before B6 and C."""
    fl = {p["pair_id"]: csv_flags(p) for p in pairs}
    kept = [p for p in pairs if not any(fl[p["pair_id"]][b] for b in ("B1", "B2", "B3", "B4"))]
    iso = [p for p in kept if fl[p["pair_id"]]["near_iso"]]
    vals = [n_pairs_patients(kept), n_pairs_patients(iso)]
    vals += [n_pairs_patients(p for p in iso if fl[p["pair_id"]]["bin"] == b) for b in BINS]
    vals.append(n_pairs_patients(p for p in kept if fl[p["pair_id"]]["near_iso"]
                                 or fl[p["pair_id"]]["alt_axial"]))
    vals.append(n_pairs_patients(p for p in kept if fl[p["pair_id"]]["near_iso"]
                                 or fl[p["pair_id"]]["alt_ct_qa"]))
    return OrderedDict(zip(EXPECTED_D5, vals))


def compare_expected(found: Dict, expected: Dict) -> Tuple[List[List[str]], bool]:
    """Rows 'what | task text | found | verdict' and whether all agree."""
    rows, ok = [], True
    for key, exp in expected.items():
        got = found.get(key)
        same = got == exp
        ok &= same
        fmt = (lambda v: f"{v[0]} pairs / {v[1]} patients") if isinstance(exp, tuple) else str
        rows.append([key, fmt(exp), fmt(got) if got is not None else "-",
                     "ok" if same else "DIFFERENT"])
    return rows, ok


def check_csv(pairs: Sequence[Dict], with_d5: bool = True) -> Tuple[str, bool]:
    """The printed comparison with the task text, and whether everything agrees."""
    blocks, ok = [], True
    parts = [("Counts of the task text", csv_counts(pairs), EXPECTED_CSV),
             ("Descriptions (the series description in the paths of the CSV, and the CSV labels)", desc_counts(pairs), EXPECTED_DESC)]
    for title, found, expected in parts:
        rows, good = compare_expected(found, expected)
        ok &= good
        blocks.append(f"{title}:\n" + table(["what", "task text", "found", ""], rows))
    if with_d5:
        rows, good = compare_expected(d5_counts(pairs), EXPECTED_D5)
        ok &= good
        task = [f"{v[0]} pairs / {v[1]} patients" for v in EXPECTED_D5_TASK_TEXT.values()]
        blocks.append(f"D5: from the CSV alone, after B1 to B4 and before B6 and C (checked against the {D5_LIST}: "
                      f"thin_slice_mm of iso thin series was corrected, one pair more is near-isotropic):\n"
                      + table(["what", "task text", D5_LIST, "found", ""],
                              [[r[0], tt] + r[1:] for r, tt in zip(rows, task)]))
    return "\n\n".join(blocks), ok


def series_rows(pairs: Sequence[Dict]) -> List[Dict]:
    """One row per distinct thick_path and per distinct thin_path (a path that is
    thick in one pair and thin in another has two rows), in CSV order, with what
    the CSV says about the series."""
    rows: "OrderedDict[Tuple[str, str], Dict]" = OrderedDict()
    for p in pairs:
        for role in ROLES:
            key = (role, p[f"{role}_path"])
            r = rows.get(key)
            if r is None:
                r = rows[key] = {
                    "role": role, "path": p[f"{role}_path"], "pair_ids": [],
                    "patients": [], "sessions": [],
                    "csv_label": p[f"{role}_label"], "csv_slice_mm": p[f"{role}_slice_mm"],
                    "csv_inplane_mm": p[f"{role}_inplane_mm"], "csv_coverage": p[f"{role}_coverage"],
                    "csv_thin_plane": p["thin_plane"] if role == "thin" else "",
                    "csv_thin_qa_table": p["thin_qa_table"] if role == "thin" else "",
                    "_slice": p[f"_{role}_slice"], "_inplane": p[f"_{role}_inplane"],
                    "csv_inconsistent": [],
                }
            r["pair_ids"].append(p["pair_id"])
            for k, v in (("patients", p["patient"]), ("sessions", p["session"])):
                if v not in r[k]:
                    r[k].append(v)
            cols = ["label", "slice_mm", "inplane_mm", "coverage"]
            now = {c: p[f"{role}_{c}"] for c in cols}
            if role == "thin":
                now.update(thin_plane=p["thin_plane"], thin_qa_table=p["thin_qa_table"])
            for c, v in now.items():
                if v != r[f"csv_{c}"] and c not in r["csv_inconsistent"]:
                    r["csv_inconsistent"].append(c)
    return list(rows.values())


# ── identifiers: the repository's parsers, never a second copy ───────
_PARSERS = None


def stat_parsers():
    """(parse_835, parse_corrector, parse_casename): the naming conventions of
    Dataset835, Dataset845/855 and the CNISP case files, from statistics/."""
    global _PARSERS
    if _PARSERS is None:
        mods = []
        keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True   # leave statistics/ as it is
        try:
            for name in ("stat_nnunet", "stat_cnisp"):
                spec = importlib.util.spec_from_file_location(
                    f"_e1a_{name}", REPO_ROOT / "statistics" / f"{name}.py")
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                mods.append(mod)
        finally:
            sys.dont_write_bytecode = keep
        _PARSERS = (mods[0].parse_835, mods[0].parse_corrector, mods[1].parse_casename)
    return _PARSERS


def photon_ids(name: str) -> Optional[Dict]:
    """PHOTON identifiers of a file stem or a Dataset835 case name.

    ``{subj}_{subj}_{date}_CT_{img}_{na}__{index}`` (raw) and
    ``{subject}_{date}_CT_{img}`` (direct) both give subject, session, image
    label and the key ``{subject}_{date}_CT_{img}``. None when the name is not
    one of these.
    """
    parse_835, _, parse_casename = stat_parsers()
    a = parse_835(name)
    c = parse_casename(a["scan_core"])
    if c["source_type"] != "photon":
        return None
    return {"subject": c["subject"], "session": c["session"], "img_label": c["img_label"],
            "key": f'{c["subject"]}_{c["session"]}_CT_{c["img_label"]}'}


def corrector_ids(case: str) -> Optional[Dict]:
    """PHOTON identifiers of a Dataset845/855 case ``corr_{case}_step{XX}``."""
    _, parse_corrector, parse_casename = stat_parsers()
    a = parse_corrector(case)
    c = parse_casename(a["scan_core"])
    if c["source_type"] != "photon":
        return None
    return {"subject": c["subject"], "session": c["session"], "img_label": c["img_label"],
            "key": f'{c["subject"]}_{c["session"]}_CT_{c["img_label"]}', "step": a["step"]}


def session_matches(csv_patient: str, csv_session: str, parsed_session: str) -> bool:
    """The CSV's session is the parsed date, '<patient>_<date>', or the PHOTON
    session folder '<patient>_<date>_CT' (the parsed key without its image label)."""
    return csv_session in (parsed_session, f"{csv_patient}_{parsed_session}",
                           f"{csv_patient}_{parsed_session}_CT")


def stem_gate(pairs: Sequence[Dict]) -> Dict:
    """G1: do the file names of the pair list follow the naming the repository's
    parsers read, and do they give the CSV's patient and session?"""
    n = ok = labels = 0
    bad: List[str] = []
    keys: Dict[Tuple[str, str], Optional[Dict]] = {}
    for p in pairs:
        for role in ROLES:
            n += 1
            stem = strip_nii(os.path.basename(p[f"{role}_path"]))
            ids = photon_ids(stem)
            good = bool(ids and ids["subject"] == p["patient"]
                        and session_matches(p["patient"], p["session"], ids["session"]))
            keys[(p["pair_id"], role)] = ids if good else None
            labels += bool(ids and str(ids["img_label"]) == str(p.get(f"{role}_label", "")).strip())
            if good:
                ok += 1
            elif len(bad) < 5:
                bad.append(f"{p['pair_id']} {role}: file {stem!r}, CSV patient {p['patient']!r}, "
                           f"session {p['session']!r}, parsed {ids}")
    in_dir = sum(p["patient"] in Path(p[f"{role}_path"]).parts for p in pairs for role in ROLES)
    return {"n": n, "ok": ok, "passed": n > 0 and ok == n, "examples": bad,
            "patient_is_path_component": in_dir, "label_is_image_label": labels, "keys": keys}


# ── geometry of an affine ────────────────────────────────────────────
def geometry(affine, shape) -> Dict:
    """Voxel sizes, slice axis, slice spacing, tilt and obliquity of a 3-D grid.

    * voxel sizes: the lengths of the affine's columns;
    * slice axis: the array axis whose voxel is larger than every other by more
      than SLICE_AXIS_MARGIN, else the third array axis (the stacking axis);
    * slice spacing: distance between neighbouring slice centres = the length of
      the slice axis's column;
    * tilt: angle between that column and the normal of the two in-plane axes
      (0 for an orthogonal grid; a gantry tilt shears the grid);
    * oblique: angle between that normal and the nearest scanner axis.
    """
    import numpy as np

    A = np.asarray(affine, dtype=float)[:3, :3]
    n = [int(x) for x in tuple(shape)[:3]]
    if len(n) != 3:
        raise ValueError(f"not a 3-D grid: shape {tuple(shape)}")
    vox = np.linalg.norm(A, axis=0)
    if not np.all(np.isfinite(A)) or np.any(vox <= 0):
        raise ValueError(f"degenerate affine (voxel sizes {vox.tolist()})")
    order = np.argsort(vox)
    if vox[order[-1]] > (1.0 + SLICE_AXIS_MARGIN) * vox[order[-2]]:
        k, rule = int(order[-1]), "largest voxel"
    else:
        k, rule = 2, "third array axis"
    a, b = [i for i in range(3) if i != k]
    normal = np.cross(A[:, a], A[:, b])
    nn = float(np.linalg.norm(normal))
    if nn <= 0:
        raise ValueError("degenerate affine (in-plane axes are parallel)")
    normal = normal / nn
    col = A[:, k]
    if float(normal @ col) < 0:
        normal = -normal
    cos_tilt = float(np.clip((normal @ col) / vox[k], -1.0, 1.0))
    cos_obl = float(np.clip(np.max(np.abs(normal)), -1.0, 1.0))
    cos_in = float(np.clip((A[:, a] @ A[:, b]) / (vox[a] * vox[b]), -1.0, 1.0))
    return {
        "voxel_sizes": [float(v) for v in vox],
        "slice_axis": k, "slice_axis_rule": rule, "inplane_axes": [a, b],
        "slice_count": n[k],
        "slice_spacing_mm": float(vox[k]),
        "slice_spacing_perp_mm": float(vox[k] * cos_tilt),
        "inplane_mm": [float(vox[a]), float(vox[b])],
        "extent_mm": [float(n[i] * vox[i]) for i in range(3)],
        "extent_slice_mm": float(n[k] * vox[k]),
        "tilt_deg": float(math.degrees(math.acos(cos_tilt))),
        "oblique_deg": float(math.degrees(math.acos(cos_obl))),
        "inplane_skew_deg": float(abs(90.0 - math.degrees(math.acos(cos_in)))),
        "normal": [float(v) for v in normal],
    }


# ── a NIfTI file as nibabel hands it over ────────────────────────────
def stored_scaling(img) -> Tuple[float, float]:
    """scl_slope and scl_inter of the file: stored value * slope + inter is the
    intensity. nibabel moves the two numbers out of the header into the array
    proxy when it loads a file (the header then holds NaN), so the proxy is
    asked first. No scaling in the file (NaN, or a slope of 0) is (1, 0)."""
    proxy = getattr(img, "dataobj", None)
    slope, inter = getattr(proxy, "slope", None), getattr(proxy, "inter", None)
    if slope is None and inter is None:
        slope, inter = img.header.get_slope_inter()
    slope = 1.0 if slope is None or not math.isfinite(float(slope)) or float(slope) == 0 else float(slope)
    inter = 0.0 if inter is None or not math.isfinite(float(inter)) else float(inter)
    return slope, inter


def as_loaded_nifti(stored, affine, slope: float, inter: float):
    """For the self-tests: the image nibabel gives for a NIfTI file with these
    stored values and this scl_slope / scl_inter, built from the bytes of such
    a file in memory (nothing is written)."""
    import nibabel as nib
    import numpy as np

    stored = np.asarray(stored)
    hdr = nib.Nifti1Image(stored, np.asarray(affine, dtype=float)).header.copy()
    hdr.set_data_dtype(stored.dtype)
    hdr["vox_offset"] = 352
    hdr["scl_slope"], hdr["scl_inter"] = slope, inter
    return nib.Nifti1Image.from_bytes(hdr.binaryblock + b"\x00" * 4 + stored.tobytes(order="F"))


# ── three-valued rules of a pair ─────────────────────────────────────
def _decide(csv_fail: bool, header_fail: Optional[bool], what: str) -> Tuple[str, str]:
    """A rule the CSV decides, checked against the header: the two must agree."""
    if header_fail is None or header_fail == csv_fail:
        return (FAIL if csv_fail else PASS), ""
    return UNKNOWN, what


def moved(translation_mm: float, rotation_deg: float) -> bool:
    return gt(translation_mm, MOVED_MM) or gt(rotation_deg, MOVED_DEG)


def split_of(splits: Iterable[str]) -> str:
    """'' | 'train' | 'val' | 'train+val' from the splits a patient's scans are in."""
    s = set(splits)
    return "+".join(x for x in ("train", "val") if x in s)


OVERLAP_SETS = ("835", "stage2", "cnisp")               # C1, C2, C3

# No file maps an atlas case to a PHOTON patient. This is settled by a statement,
# not by a mapping; every output that uses it cites it.
ATLAS_STATEMENT = ("your statement of 2026-12-22: no atlas case (atlas_* of the CNISP pool or of the test set) "
                   "is a PHOTON patient")
ATLAS_RECORD = f"recorded as not overlapping on {ATLAS_STATEMENT}; not on a mapping"


def own_series_text(role: str, split: str) -> str:
    """How the columns C_<set>_series say that the pair's own series is a scan of the set."""
    return f"{role} series ({split})"


def own_series(series_text) -> "OrderedDict[str, str]":
    """role -> split, for the roles (thick, thin) whose series a column
    C_<set>_series names as a scan of the set."""
    out: "OrderedDict[str, str]" = OrderedDict()
    for part in str(series_text or "").split("; "):
        for role in ROLES:
            head = own_series_text(role, "")[:-1]                  # "<role> series ("
            if part.startswith(head) and part.endswith(")"):
                out[role] = part[len(head):-1]
    return out


def in_train(split: str) -> bool:
    return "train" in str(split or "").split("+")


def pair_record(p: Dict, thick: Optional[Dict], thin: Optional[Dict],
                align: Optional[Dict], overlap: Optional[Dict]) -> Dict:
    """Every flag of a pair, the numbers behind it, and its eligibility.

    ``thick`` / ``thin``: the series_inventory rows of the two series (numbers as
    numbers; None when the inventory has no row). ``align``: the alignment record
    of the pair. ``overlap``, for the pair's patient: ``{"status": {set:
    "ok"|"stop"}, "why": {set: text}, "splits": {set: ''|'train'|'val'|
    'train+val'}, "series": {set: text}, "test": text}``. "stop": nothing of
    the set is mapped, and a patient is undetermined for it.
    """
    cf = csv_flags(p)
    ser = {"thick": thick or {}, "thin": thin or {}}
    stops: List[str] = []
    rec: "OrderedDict[str, object]" = OrderedDict()
    for col in ("pair_id", "patient", "session"):
        rec[col] = p[col]
    rec["bin"] = cf["bin"]
    for col in CSV_COLUMNS[3:14]:
        rec[col] = p[col]
    for role in ROLES:
        rec[f"{role}_path_description"] = path_description(p[f"{role}_path"])

    def readable(role):
        return ser[role].get("readable") == YES

    for role in ROLES:
        if not readable(role):
            stops.append(f"S1 {role}: {ser[role].get('error') or 'not in the series inventory'}")

    # ── header against the CSV (S2, S3) ──────────────────────────────
    spacing = {role: ser[role].get("slice_spacing_mm") if readable(role) else None for role in ROLES}
    for role in ROLES:
        rec[f"{role}_spacing_mm_header"] = spacing[role]
        rec[f"{role}_slices_header"] = ser[role].get("slice_count") if readable(role) else None
        if spacing[role] is not None and gt(abs(spacing[role] - p[f"_{role}_slice"]), SLICE_TOL_MM):
            stops.append(f"S2 {role}: slice spacing {spacing[role]:.3f} mm in the header, "
                         f"{p[f'_{role}_slice']:.3f} mm in the CSV")
        inpl = ser[role].get("inplane_max_mm") if readable(role) else None
        rec[f"{role}_inplane_mm_header"] = inpl
        if inpl is not None and p[f"_{role}_inplane"] is not None \
                and gt(abs(inpl - p[f"_{role}_inplane"]), SLICE_TOL_MM):
            stops.append(f"S3 {role}: in-plane voxel {inpl:.3f} mm in the header, "
                         f"{p[f'_{role}_inplane']:.3f} mm in the CSV")
    bin_header = bin_of(spacing["thick"]) if spacing["thick"] is not None else ""
    rec["bin_by_header"] = bin_header
    if bin_header and bin_header != cf["bin"]:
        stops.append(f"S2 bin: '{cf['bin']}' by the CSV, '{bin_header}' by the header")

    outcomes: "OrderedDict[str, Tuple[str, str]]" = OrderedDict()

    # ── B1, B2: descriptions and ImageType ───────────────────────────
    ev1: List[str] = []
    ev2: List[str] = []
    checked = []
    for role in ROLES:
        s = ser[role]
        for src, text in list(csv_descriptions(p, role).items()) + [("SeriesDescription", s.get("SeriesDescription"))]:
            t1, t2 = desc_terms(text, B1_DESC_TERMS), desc_terms(text, B2_DESC_TERMS)
            if t1:
                ev1.append(f"{role} {src} has {'/'.join(t1)}")
            if t2:
                ev2.append(f"{role} {src} has {'/'.join(t2)}")
        if s.get("ImageType"):
            checked.append(role)
            t = imagetype_terms(s.get("ImageType"), B1_IMAGETYPE_TERMS)
            if t:
                ev1.append(f"{role} ImageType has {'/'.join(t)}")
    rec["B1_projection_or_rendering"] = YES if ev1 else NO
    rec["B1_evidence"] = "; ".join(ev1)
    rec["B1_imagetype_read_for"] = "+".join(checked) or "neither"
    rec["B2_valsalva_or_ctv"] = YES if ev2 else NO
    rec["B2_evidence"] = "; ".join(ev2)
    outcomes["B1"] = (FAIL if ev1 else PASS, rec["B1_evidence"])
    outcomes["B2"] = (FAIL if ev2 else PASS, rec["B2_evidence"])

    # ── B3: the note, checked against the header's slice count ───────
    count = rec["thick_slices_header"]
    rec["B3_note_fewer_than_20_slices"] = YES if cf["B3"] else NO
    if cf["B3"]:
        outcomes["B3"] = (FAIL, f"note: {p['note']}")
        if count is not None and count >= MIN_SLICES:
            stops.append(f"S4: the note says fewer than {MIN_SLICES} slices, the header has {count}")
    elif count is not None and count < MIN_SLICES:
        why = f"the header has {count} slices, the note does not say so"
        outcomes["B3"] = (UNKNOWN, why)
        stops.append(f"S4: {why}")
    else:
        outcomes["B3"] = (PASS, "")

    # ── B4 and the thin reference: the CSV decides, the header must agree ──
    rec["B4_thick_above_6mm"] = YES if cf["B4"] else NO
    h = None if spacing["thick"] is None else gt(spacing["thick"], THICK_MAX_MM)
    o, why = _decide(cf["B4"], h, "the CSV and the header decide B4 differently"
                     + (f" ({p['_thick_slice']:.3f} vs {spacing['thick']:.3f} mm)" if h is not None else ""))
    outcomes["B4"] = (o, why or (f"thick_slice_mm {p['_thick_slice']:g}" if cf["B4"] else ""))

    rec["thin_near_isotropic"] = YES if cf["near_iso"] else NO
    h = None if spacing["thin"] is None else (p["_plane"] == "iso" and le(spacing["thin"], NEAR_ISO_MAX_MM))
    o, why = _decide(not cf["near_iso"], None if h is None else not h,
                     "the CSV and the header decide the thin reference differently"
                     + (f" ({p['_thin_slice']:.3f} vs {spacing['thin']:.3f} mm)" if h is not None else ""))
    outcomes["ISO"] = (o, why or ("" if cf["near_iso"] else
                                  f"thin_plane {p['_plane']}, thin_slice_mm {p['_thin_slice']:g}"))

    # ── B5: reported, never decides ──────────────────────────────────
    obl, tilt_ev = [], []
    for role in ROLES:
        s = ser[role]
        descs = tuple(csv_descriptions(p, role).values()) + (s.get("SeriesDescription"),)
        angles = [(name, s.get(key)) for name, key in (("tilt", "tilt_deg"), ("oblique", "oblique_deg"))
                  if readable(role)]
        big = [f"{name} {v:.2f} deg" for name, v in angles if v is not None and gt(v, ANGLE_REPORT_DEG)]
        g = fnum(s.get("GantryDetectorTilt"))
        if g is not None and gt(abs(g), ANGLE_REPORT_DEG):
            big.append(f"GantryDetectorTilt {g:g}")
        if big:
            tilt_ev.append(f"{role}: " + ", ".join(big))
        if any(desc_terms(d, OBLIQUE_DESC_TERMS) for d in descs):
            obl.append(f"{role}: description says oblique")
        elif big and (imagetype_terms(s.get("ImageType"), REFORMAT_IMAGETYPE_TERMS)
                      or any(desc_terms(d, REFORMAT_DESC_TERMS) for d in descs)):
            obl.append(f"{role}: reformat, " + ", ".join(big))
        rec[f"{role}_tilt_deg"] = s.get("tilt_deg") if readable(role) else None
        rec[f"{role}_oblique_deg"] = s.get("oblique_deg") if readable(role) else None
        rec[f"{role}_GantryDetectorTilt"] = s.get("GantryDetectorTilt", "")
    rec["B5a_oblique_reformat"] = YES if obl else NO
    rec["B5a_evidence"] = "; ".join(obl)

    have = {role: ser[role].get("sidecar") == YES for role in ROLES}

    def side(field):
        return tuple(str(ser[role].get(field) or "").strip() for role in ROLES)

    acq_n, acq_t = side("AcquisitionNumber"), side("AcquisitionTime")
    sep = []
    if not all(have.values()):
        sep.append("sidecar missing: " + "+".join(r for r in ROLES if not have[r]))
    else:
        compared = 0
        for name, (a_, b_) in (("AcquisitionNumber", acq_n), ("AcquisitionTime", acq_t)):
            if a_ and b_:
                compared += 1
                if a_ != b_:
                    sep.append(f"{name} differs")
        if not compared:
            sep.append("neither AcquisitionNumber nor AcquisitionTime is in both sidecars")
    rec["B5b_separate_acquisitions"] = YES if sep else NO
    rec["B5b_evidence"] = "; ".join(sep)
    rec["AcquisitionNumber_thick"], rec["AcquisitionNumber_thin"] = acq_n
    rec["AcquisitionTime_thick"], rec["AcquisitionTime_thin"] = acq_t

    def differs(field):
        if not all(have.values()):
            return "not determined (sidecar missing)"
        a, b = (low(v) for v in side(field))
        if not a and not b:
            return "no (in neither sidecar)"
        return YES if a != b else NO

    rec["B5c_contrast_differs"] = differs("ContrastBolusAgent")
    rec["ContrastBolusAgent_thick"], rec["ContrastBolusAgent_thin"] = side("ContrastBolusAgent")
    rec["B5d_kernel_differs"] = differs("ConvolutionKernel")
    rec["ConvolutionKernel_thick"], rec["ConvolutionKernel_thin"] = side("ConvolutionKernel")
    rec["B5e_tilt_or_oblique"] = YES if tilt_ev else NO
    rec["B5e_evidence"] = "; ".join(tilt_ev)
    rec["B5f_thin_axial"] = YES if p["_plane"] == "axial" else NO
    inpl = rec["thick_inplane_mm_header"] if rec["thick_inplane_mm_header"] is not None else p["_thick_inplane"]
    rec["B5g_thick_inplane_above_0p6mm"] = ("not determined" if inpl is None
                                            else YES if gt(inpl, INPLANE_REPORT_MM) else NO)

    # ── B6: alignment ────────────────────────────────────────────────
    a = align or {}
    cols = ("bone_centroid_diff_mm", "bone_centroid_dx", "bone_centroid_dy", "bone_centroid_dz",
            "reg_translation_mm", "reg_tx", "reg_ty", "reg_tz",
            "reg_rotation_deg", "reg_rx_deg", "reg_ry_deg", "reg_rz_deg",
            "reg_max_displacement_mm", "reg_metric_identity", "reg_metric_final",
            "common_extent_slice_mm", "thick_slices_in_common")
    if a.get("status") == "ok":
        is_moved = moved(a["reg_translation_mm"], a["reg_rotation_deg"])
        rec["B6_moved"] = YES if is_moved else NO
        outcomes["B6"] = (FAIL if is_moved else PASS,
                          f"translation {a['reg_translation_mm']:.2f} mm, rotation "
                          f"{a['reg_rotation_deg']:.2f} deg" if is_moved else "")
    else:
        why = a.get("error") or "no alignment record"
        rec["B6_moved"] = "not computed"
        outcomes["B6"] = (UNKNOWN, f"alignment not computed: {why}")
        if "B6" not in SUSPENDED:
            stops.append(f"S6: {why}")
    for c in cols:
        rec[c] = a.get(c) if a.get("status") == "ok" else None
    rec["alignment_notes"] = "; ".join(a.get("notes") or [])

    # ── C: overlap with training and test data ───────────────────────
    ov = overlap or {"status": {}, "splits": {}, "series": {}, "test": ""}
    in_sets, unknown_sets = [], []
    for s in OVERLAP_SETS:
        status = ov["status"].get(s, "stop")
        split = ov["splits"].get(s, "") if status != "stop" else ""
        rec[f"C_{s}"] = split or ("none" if status == "ok" else "undetermined")
        rec[f"C_{s}_series"] = ov["series"].get(s, "") if status != "stop" else ""
        if split:
            in_sets.append(f"{s} ({split})")
        elif status != "ok":
            unknown_sets.append(f"{s} ({(ov.get('why') or {}).get(s) or 'no mapping shown'})")
    rec["C_test_subject"] = ov.get("test", "")
    if in_sets:
        outcomes["C"] = (FAIL, "patient in " + ", ".join(in_sets))
    elif unknown_sets:
        outcomes["C"] = (UNKNOWN, "undetermined for " + "; ".join(unknown_sets))
        stops.append("S5: " + "; ".join(unknown_sets))
    else:
        outcomes["C"] = (PASS, "")

    # ── eligibility ──────────────────────────────────────────────────
    outcomes = OrderedDict((r, outcomes[r]) for r in RULE_ORDER)        # every rule, suspended ones too
    deciding = OrderedDict((r, outcomes[r]) for r in deciding_rules())
    eligible, first, why = eligibility(deciding)
    rec["eligible"] = eligible
    rec["first_rule"] = first
    rec["first_rule_reason"] = why

    def others_pass(skip):
        return all(o == PASS for r, (o, _) in deciding.items() if r != skip)

    splits = {s: ov["splits"].get(s, "") for s in OVERLAP_SETS if ov["status"].get(s) == "ok"}
    all_known = len(splits) == len(OVERLAP_SETS)
    alts = {
        "alt_axial_below_1mm": outcomes["ISO"][0] == FAIL and cf["alt_axial"] and others_pass("ISO"),
        "alt_ct_qa_1mm": outcomes["ISO"][0] == FAIL and cf["alt_ct_qa"] and others_pass("ISO"),
        "alt_only_overlap_835": (outcomes["C"][0] == FAIL and all_known and bool(splits["835"])
                                 and not splits["stage2"] and not splits["cnisp"] and others_pass("C")),
        "alt_only_validation_splits": (outcomes["C"][0] == FAIL and all_known
                                       and all(v in ("", "val") for v in splits.values())
                                       and others_pass("C")),
    }
    for k, v in alts.items():
        rec[k] = YES if v else NO
    rec["stop"] = " | ".join(stops)
    rec["_outcomes"] = outcomes
    return rec


def eligibility(outcomes: "OrderedDict[str, Tuple[str, str]]") -> Tuple[str, str, str]:
    """('yes'|'no'|'undetermined', first rule, its reason).

    'no' as soon as a rule marks the pair (the first such rule in the order of
    application); otherwise 'undetermined' when a rule could not be decided."""
    for rid, (o, why) in outcomes.items():
        if o == FAIL:
            return NO, rid, why
    for rid, (o, why) in outcomes.items():
        if o == UNKNOWN:
            return UNKNOWN, rid, why
    return YES, "", ""


ALTERNATIVES = OrderedDict([
    ("alt_axial_below_1mm", f"axial thin references below {ALT_AXIAL_BELOW_MM:.1f} mm"),
    ("alt_ct_qa_1mm", f"the {CT_QA_SLICE_MM:.1f} mm {CT_QA} thin references"),
    ("alt_only_overlap_835", "patients whose only overlap is with Dataset835"),
    ("alt_only_validation_splits",
     "(not in the task text) patients whose overlaps are all in validation splits"),
])


# ── the tables of D4 ─────────────────────────────────────────────────
def removal_table(recs: Sequence[Dict]) -> str:
    """The pairs and patients each rule removes, in the order of application.

    A pair a rule cannot decide stays in 'left' and is counted under
    'undetermined here'."""
    left = list(recs)
    n0, p0 = n_pairs_patients(left)
    rows = [["(all pairs)", "", "", str(n0), str(p0), ""]]
    for rid in deciding_rules():
        gone = [r for r in left if r["_outcomes"][rid][0] == FAIL]
        unknown = sum(r["_outcomes"][rid][0] == UNKNOWN for r in left)
        before = {r["patient"] for r in left}
        left = [r for r in left if r["_outcomes"][rid][0] != FAIL]
        n, p = n_pairs_patients(left)
        rows.append([rid, str(len(gone)), str(len(before) - p), str(n), str(p), str(unknown)])
    e, ep = n_pairs_patients(r for r in left if r["eligible"] == YES)
    u, up = n_pairs_patients(r for r in left if r["eligible"] == UNKNOWN)
    assert e + u == len(left), (e, u, len(left))          # no rule marks them: eligible, or a rule undecided
    return (table(["rule", "pairs removed", "patients removed", "pairs left", "patients left",
                   "undetermined here"], rows)
            + f"\n  of the {len(left)} pairs left after the last rule: {e} eligible ({ep} patients) and "
              f"{u} undetermined ({up} patients; a rule could not be decided for them, they are not eligible)"
            + "".join(f"\n  {rid} is not applied (SUSPENDED): of the {len(left)} pairs left, it marks "
                      f"{sum(r['_outcomes'][rid][0] == FAIL for r in left)} and could not be computed for "
                      f"{sum(r['_outcomes'][rid][0] == UNKNOWN for r in left)}" for rid in SUSPENDED))


def bin_table(recs: Sequence[Dict], pick=lambda r: r["eligible"] == YES) -> str:
    rows = []
    for b in BINS + (BIN_NONE, ""):
        inb = [r for r in recs if r["bin"] == b]
        if not inb and b not in BINS:
            continue
        n, p = n_pairs_patients(r for r in inb if pick(r))
        u, up = n_pairs_patients(r for r in inb if r["eligible"] == UNKNOWN)
        rows.append([b or "(no bin)", str(len(inb)), str(n), str(p), str(u), str(up)])
    n, p = n_pairs_patients(r for r in recs if pick(r))
    u, up = n_pairs_patients(r for r in recs if r["eligible"] == UNKNOWN)
    rows.append(["all bins", str(len(recs)), str(n), str(p), str(u), str(up)])
    return table(["bin", "pairs", "eligible pairs", "eligible patients", "undetermined pairs",
                  "undetermined patients"], rows)


def patient_table(recs: Sequence[Dict]) -> str:
    by: "OrderedDict[str, Dict[str, List[str]]]" = OrderedDict()
    for r in recs:
        if r["eligible"] == YES:
            by.setdefault(r["patient"], {b: [] for b in BINS})[r["bin"]].append(r["pair_id"])
    rows = [[pat] + [str(len(d[b])) for b in BINS] + ["; ".join(f"{b}: {', '.join(d[b])}" for b in BINS if d[b])]
            for pat, d in sorted(by.items())]
    return table(["patient"] + list(BINS) + ["eligible pairs"], rows)


def alternatives_table(recs: Sequence[Dict]) -> str:
    """Per bin, the pairs and patients each alternative would add, each one alone."""
    out = []
    for key, text in ALTERNATIVES.items():
        rows = []
        for b in BINS + ("all bins",):
            inb = [r for r in recs if b == "all bins" or r["bin"] == b]
            base = [r for r in inb if r["eligible"] == YES]
            add = [r for r in inb if r.get(key) == YES]
            new_pat = {r["patient"] for r in add} - {r["patient"] for r in base}
            n, p = n_pairs_patients(base + add)
            rows.append([b, str(len(add)), str(len({r["patient"] for r in add})), str(len(new_pat)),
                         str(n), str(p)])
        out.append(f"{text}:\n" + table(
            ["bin", "pairs added", "their patients", "patients new to the bin", "pairs then",
             "patients then"], rows))
    return "\n\n".join(out)

