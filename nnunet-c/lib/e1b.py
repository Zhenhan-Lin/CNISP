"""E1b: the pure logic of the run on the selected real thick/thin pairs.

Nothing here predicts, resamples or writes an image. It needs numpy; scipy only
for the connected components of the globe (``globe_centroids``).

  inputs      selection.csv / selection_rules.txt: sha256 and subset checks
  B6          the 4x4 world transform of an alignment record and the affine of
              a thin reference moved by it (voxel data untouched)
  masks       volumes in mL on a mask's own grid, world centroid of each globe,
              voxels on the outermost layer of an image
  statistics  exact two-sided Wilcoxon signed-rank test, Holm, percentile
              bootstrap interval of the median paired difference
"""

from __future__ import annotations

import csv
import math
import re
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from lib import real_pairs as rp
from lib import single_stage as ss

E1B_DIR = rp.OUT_DIR / "e1b"                 # the one folder E1b writes into (git ignores nnunet-c/real_pairs/)
SELECTION_CSV = rp.OUT_DIR / "selection.csv"
RULES_TXT = rp.OUT_DIR / "selection_rules.txt"
SEL_COLUMNS = ("pair_id", "patient", "bin", "dice_set", "volume_set", "dice_set_C", "volume_set_C")
SETS = ("dice_set", "volume_set", "dice_set_C", "volume_set_C")
BINS = ("3 mm", "4-5 mm")
CHECK_BIN = "4-5 mm"
CHECK_PAIRS = ("TT0074", "TT0162")           # the task text: not moved, moved; both 5 mm

# Methods: folder name under e1b/pred/ -> the name in tables. "ref" is the reference.
METHODS = OrderedDict([
    ("nnunet", "nnU-Net"), ("cnisp", "CNISP"), ("c_crc", "C-CRC"), ("u_crc", "U-CRC"), ("d1", "D1"),
])
BASELINE = "nnunet"
COMPARISONS = (("cnisp", "nnunet"), ("c_crc", "nnunet"), ("u_crc", "nnunet"), ("d1", "nnunet"),
               ("u_crc", "c_crc"), ("u_crc", "d1"))

CENTROID_MAX_MM = 1.0                        # globe centroid of a method against the stage-1 thick prediction
GLOBE_MIN_FRACTION = 0.10                    # a globe component counts when it has this share of the largest one
MIN_PATIENTS_FOR_TEST = 6                    # as selection_rules.txt
N_BOOT = 10_000
BOOT_SEED = 0
ML_PER_MM3 = 1e-3


# ── inputs ───────────────────────────────────────────────────────────
_SHA = re.compile(r"^(?P<key>pair list|pairs_all\.csv|selection\.csv): (?P<path>.+?) sha256 (?P<sha>[0-9a-f]{64})\b")


def recorded_sha256(rules_text: str) -> "OrderedDict[str, Tuple[str, str]]":
    """{'pair list' | 'pairs_all.csv' | 'selection.csv': (path, sha256)} of selection_rules.txt."""
    out: "OrderedDict[str, Tuple[str, str]]" = OrderedDict()
    for line in rules_text.splitlines():
        m = _SHA.match(line.strip())
        if m and m.group("key") not in out:
            out[m.group("key")] = (m.group("path"), m.group("sha"))
    return out


def read_selection(path=SELECTION_CSV) -> List[Dict]:
    path = Path(path)
    if not path.is_file():
        raise ss.Stop(f"no selection: {path}\n      it is written by nnunet-c/diagnostics/real_pairs_selection.py")
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        cols = list(reader.fieldnames or [])
        if cols != list(SEL_COLUMNS):
            raise ss.Stop(f"{path}: columns {cols} are not {list(SEL_COLUMNS)}")
        rows = [dict(r) for r in reader]
    ids = [r["pair_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ss.Stop(f"{path}: a pair_id appears twice")
    bad = sorted({r[c] for r in rows for c in SETS} - {rp.YES, rp.NO, rp.UNKNOWN})
    if bad:
        raise ss.Stop(f"{path}: set values {bad} are not {rp.YES}, {rp.NO}, {rp.UNKNOWN}")
    return rows


def in_set(row: Dict, name: str) -> bool:
    return row[name] == rp.YES


def subset_problems(rows: Sequence[Dict]) -> List[str]:
    """The Dice set and both 'C' sets must be subsets of the volume set."""
    out = []
    for name in ("dice_set", "dice_set_C", "volume_set_C"):
        outside = [r["pair_id"] for r in rows if in_set(r, name) and not in_set(r, "volume_set")]
        if outside:
            out.append(f"{name}: {len(outside)} pair(s) are not in volume_set: {', '.join(outside[:12])}"
                       + (" ..." if len(outside) > 12 else ""))
    outside = [r["pair_id"] for r in rows if any(in_set(r, s) for s in SETS) and r["bin"] not in BINS]
    if outside:
        out.append(f"{len(outside)} pair(s) of a set are in neither bin ({', '.join(BINS)}): {', '.join(outside[:12])}")
    return out


def sha_problems(recorded: Dict[str, Tuple[str, str]], actual: Dict[str, Optional[str]]) -> List[str]:
    """``actual``: key -> sha256 of the file on disk now (None: not there)."""
    out = []
    for key in ("pair list", "pairs_all.csv", "selection.csv"):
        if key not in recorded:
            out.append(f"selection_rules.txt records no sha256 for '{key}'")
        elif actual.get(key) is None:
            out.append(f"'{key}' is not on disk")
        elif actual[key] != recorded[key][1]:
            out.append(f"'{key}' on disk has sha256 {actual[key][:16]}.., selection_rules.txt records "
                       f"{recorded[key][1][:16]}.. (for {recorded[key][0]})")
    return out


def check_pairs(rows: Sequence[Dict], moved: Dict[str, Optional[bool]]) -> Tuple[List[Tuple[str, str]], List[str]]:
    """The two pairs of the check run: [(pair_id, 'not moved' | 'moved')], and what was done.

    TT0074 (not moved) and TT0162 (moved) when each is in the Dice set with that
    B6 reading; otherwise the first not-moved and the first moved pair of the
    4-5 mm Dice set, in the order of selection.csv. ``moved``: pair_id -> the
    reading of its alignment record (``b6_moved``; None: no record, or the
    alignment was not computed). selection.csv lists every pair of the list, so
    None is the normal case for pairs outside the Dice set."""
    dice = [r for r in rows if in_set(r, "dice_set")]
    ids = {r["pair_id"] for r in dice}
    want = ((CHECK_PAIRS[0], False), (CHECK_PAIRS[1], True))
    notes = []
    if all(pid in ids and moved.get(pid) is flag for pid, flag in want):
        return [(CHECK_PAIRS[0], "not moved"), (CHECK_PAIRS[1], "moved")], notes
    for pid, flag in want:
        if pid not in ids:
            notes.append(f"{pid} is not in the Dice set")
        elif moved.get(pid) is None:
            notes.append(f"{pid} has no B6 reading (no record, or its alignment was not computed)")
        elif moved.get(pid) is not flag:
            notes.append(f"{pid} is {'moved' if moved.get(pid) else 'not moved'} by its B6 record, "
                         f"not {'moved' if flag else 'not moved'}")
    pool = [r["pair_id"] for r in dice if r["bin"] == CHECK_BIN]
    out = []
    for flag, name in ((False, "not moved"), (True, "moved")):
        first = next((pid for pid in pool if moved.get(pid) is flag), None)
        if first is None:
            raise ss.Stop(f"the {CHECK_BIN} Dice set has no {name} pair for the check run")
        out.append((first, name))
    notes.append(f"taken instead: the first not-moved and the first moved pair of the {CHECK_BIN} Dice set")
    return out, notes


# ── B6 ───────────────────────────────────────────────────────────────
B6_CONVENTION = "x_thick = R (x_thin - centre) + centre + t"


def b6_moved(rec: Dict) -> Optional[bool]:
    """The 'moved' reading of an alignment record. None when the alignment of
    the pair was not computed: real_pairs_alignment.py then writes status
    'error' with the reason and no reading (22 of the 199 pairs of the list,
    'no common coverage')."""
    return bool(rec["moved"]) if rec.get("status") == "ok" else None


def b6_matrix(rec: Dict) -> np.ndarray:
    """4x4 M of an alignment record, world mm of the NIfTI affines: x_thick = M x_thin."""
    if rec.get("reg_convention") != B6_CONVENTION:
        raise ss.Stop(f"alignment record with convention {rec.get('reg_convention')!r}, not {B6_CONVENTION!r}")
    R = np.asarray(rec["reg_matrix"], dtype=float)
    t = np.array([rec["reg_tx"], rec["reg_ty"], rec["reg_tz"]], dtype=float)
    c = np.asarray(rec["reg_centre"], dtype=float)
    if R.shape != (3, 3) or not np.allclose(R @ R.T, np.eye(3), atol=1e-6) or np.linalg.det(R) < 0:
        raise ss.Stop("alignment record: reg_matrix is not a rotation")
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = c - R @ c + t
    return M


def moved_affine(thin_affine, M) -> np.ndarray:
    """The affine of the thin reference after B6's move: its voxels stay as they
    are, each is placed where the thick series has the same anatomy."""
    return np.asarray(M, dtype=float) @ np.asarray(thin_affine, dtype=float)


# ── masks ────────────────────────────────────────────────────────────
def voxel_volume_mm3(affine) -> float:
    return float(abs(np.linalg.det(np.asarray(affine, dtype=float)[:3, :3])))


def volumes_ml(arr, affine, labels: Dict[str, int]) -> "OrderedDict[str, float]":
    """Per structure: voxel count x voxel volume of the mask's own grid, in mL."""
    vv = voxel_volume_mm3(affine) * ML_PER_MM3
    arr = np.asarray(arr)
    return OrderedDict((s, float(np.count_nonzero(arr == v)) * vv) for s, v in labels.items())


def world_centroid(binary, affine) -> Optional[np.ndarray]:
    idx = np.argwhere(binary)
    if idx.size == 0:
        return None
    return (np.asarray(affine, dtype=float) @ np.append(idx.mean(axis=0), 1.0))[:3]


def globe_centroids(arr, affine, globe_label: int) -> List[Dict]:
    """World centroid (mm) of each globe: the connected components (faces) of the
    globe label, largest first, at most two, each with at least
    GLOBE_MIN_FRACTION of the voxels of the largest. -> [{centroid, voxels}]."""
    from scipy import ndimage
    lab, n = ndimage.label(np.asarray(arr) == globe_label)
    if n == 0:
        return []
    sizes = np.bincount(lab.ravel())[1:]
    order = np.argsort(-sizes)[:2]
    out = []
    for i in order:
        if sizes[i] >= GLOBE_MIN_FRACTION * sizes[order[0]]:
            out.append({"centroid": world_centroid(lab == i + 1, affine), "voxels": int(sizes[i])})
    return out


def match_globes(a: Sequence[Dict], b: Sequence[Dict], Mb=None) -> List[Dict]:
    """Each globe of ``a`` with the nearest globe of ``b`` (each used once):
    [{a, b, distance_mm}]. ``Mb`` (4x4) moves the centroids of ``b`` first."""
    def moved(c):
        return c if Mb is None else (np.asarray(Mb, dtype=float) @ np.append(c, 1.0))[:3]
    cb = [moved(g["centroid"]) for g in b]
    free = list(range(len(cb)))
    out = []
    for g in a:
        if not free:
            out.append({"a": g["centroid"], "b": None, "distance_mm": float("nan")})
            continue
        d = [float(np.linalg.norm(g["centroid"] - cb[j])) for j in free]
        k = int(np.argmin(d))
        out.append({"a": g["centroid"], "b": cb[free[k]], "distance_mm": d[k]})
        free.pop(k)
    return out


def on_border(arr, labels: Dict[str, int]) -> List[str]:
    """The structures with a voxel on the outermost layer of the image, each
    with the faces it touches: ['Globe (axis 2 first)', ...]."""
    arr = np.asarray(arr)
    out = []
    for s, v in labels.items():
        faces = []
        for ax in range(3):
            for end, name in ((0, "first"), (arr.shape[ax] - 1, "last")):
                if np.any(np.take(arr, end, axis=ax) == v):
                    faces.append(f"axis {ax} {name}")
        if faces:
            out.append(f"{s} ({', '.join(faces)})")
    return out


def first_last_centres(affine, shape, axis: int) -> Tuple[np.ndarray, np.ndarray]:
    """World centre of the first and of the last voxel layer along ``axis``
    (the other two indices at the middle of the image)."""
    A = np.asarray(affine, dtype=float)
    mid = [(n - 1) / 2.0 for n in shape[:3]]
    lo, hi = list(mid), list(mid)
    lo[axis], hi[axis] = 0.0, float(shape[axis] - 1)
    return (A @ np.append(lo, 1.0))[:3], (A @ np.append(hi, 1.0))[:3]


# ── statistics ───────────────────────────────────────────────────────
def wilcoxon_exact(d: Iterable[float]) -> Dict[str, float]:
    """Two-sided exact Wilcoxon signed-rank test of paired differences.

    Zero differences are left out; tied |d| get midranks; the p-value is taken
    from the exact distribution of the sum of the positive ranks under sign
    flips of these ranks (so it is exact with ties too): p = min(1, 2 min(P(W <=
    w), P(W >= w))). -> {n (non-zero), w_plus, p}; p is NaN when n is 0."""
    d = np.asarray([x for x in d if x is not None and np.isfinite(x) and x != 0], dtype=float)
    n = int(d.size)
    if n == 0:
        return {"n": 0, "w_plus": float("nan"), "p": float("nan")}
    a = np.abs(d)
    order = np.argsort(a, kind="mergesort")
    ranks2 = np.empty(n, dtype=np.int64)                    # twice the midrank: an integer
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks2[order[i:j + 1]] = (i + 1) + (j + 1)          # 2 x mean of ranks i+1 .. j+1
        i = j + 1
    total = int(ranks2.sum())
    counts = [0] * (total + 1)                              # exact integers: no overflow at any n
    counts[0] = 1
    for r in ranks2:
        r = int(r)
        for s in range(total, r - 1, -1):
            counts[s] += counts[s - r]
    w2 = int(ranks2[d > 0].sum())
    den = 2 ** n
    lo, hi = sum(counts[:w2 + 1]) / den, sum(counts[w2:]) / den
    return {"n": n, "w_plus": w2 / 2.0, "p": float(min(1.0, 2.0 * min(lo, hi)))}


def holm(pvalues: Sequence[Optional[float]]) -> List[Optional[float]]:
    """Holm-adjusted p-values, in the order given; None / NaN entries are no
    test: they stay None and do not count."""
    idx = [i for i, p in enumerate(pvalues) if p is not None and math.isfinite(p)]
    m = len(idx)
    out: List[Optional[float]] = [None] * len(pvalues)
    running = 0.0
    for k, i in enumerate(sorted(idx, key=lambda i: pvalues[i])):
        running = max(running, min(1.0, (m - k) * float(pvalues[i])))
        out[i] = running
    return out


def bootstrap_median_ci(d: Sequence[float], n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Tuple[float, float]:
    """95% percentile bootstrap interval of the median of ``d`` (units resampled
    with replacement)."""
    d = np.asarray([x for x in d if x is not None and np.isfinite(x)], dtype=float)
    if d.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    med = np.median(d[rng.integers(0, d.size, size=(n_boot, d.size))], axis=1)
    lo, hi = np.percentile(med, [2.5, 97.5])
    return float(lo), float(hi)


def paired_test(d: Sequence[float]) -> Dict:
    """Summary of patient-level paired differences. No test below
    MIN_PATIENTS_FOR_TEST patients (p is None)."""
    d = np.asarray([x for x in d if x is not None and np.isfinite(x)], dtype=float)
    n = int(d.size)
    out = {"n": n, "mean": float(d.mean()) if n else float("nan"),
           "median": float(np.median(d)) if n else float("nan"),
           "min": float(d.min()) if n else float("nan"), "max": float(d.max()) if n else float("nan"),
           "n_above": int((d > 0).sum()), "n_below": int((d < 0).sum()),
           "ci_lo": float("nan"), "ci_hi": float("nan"), "p": None, "tested": n >= MIN_PATIENTS_FOR_TEST}
    if out["tested"]:
        out["ci_lo"], out["ci_hi"] = bootstrap_median_ci(d)
        p = wilcoxon_exact(d)["p"]
        out["p"] = 1.0 if not math.isfinite(p) else p      # every difference zero: nothing to detect
    return out


# ── the metrics table (e1b/metrics_long.csv) ─────────────────────────
MACRO = "macro"                              # the per pair and method row: macro Dice, mean absolute % volume difference
METRIC_COLUMNS = ("pair_id", "patient", "bin", "moved", "dice_set", "volume_set", "volume_set_final",
                  "dice_set_C", "volume_set_C", "method", "structure", "dice", "vol_ml", "ref_vol_ml",
                  "diff_ml", "diff_pct", "abs_pct")
# endpoint -> (column of the MACRO row, the set of the main analysis, the set of the sensitivity analysis)
ENDPOINTS = OrderedDict([
    ("macro Dice", ("dice", ("dice_set",), ("dice_set_C",))),
    ("mean absolute % volume difference", ("abs_pct", ("volume_set", "volume_set_final"),
                                           ("volume_set_C", "volume_set_final"))),
])


def patient_means(rows: Sequence[Dict], column: str, sets: Sequence[str], bin_name: str,
                  methods: Sequence[str]) -> Tuple["OrderedDict[str, Dict[str, float]]", int]:
    """Per patient: the mean over their pairs of the bin (pairs that are 'yes'
    in every one of ``sets`` and have a value for every method) of ``column``
    of the MACRO rows. -> ({patient: {method: mean}}, pairs used)."""
    by_pair: "OrderedDict[str, Dict]" = OrderedDict()
    for r in rows:
        if r["structure"] != MACRO or r["bin"] != bin_name or any(r[s] != rp.YES for s in sets):
            continue
        v = r[column]
        if v in ("", None):
            continue
        by_pair.setdefault(r["pair_id"], {"patient": r["patient"], "v": {}})["v"][r["method"]] = float(v)
    per: "OrderedDict[str, Dict[str, List[float]]]" = OrderedDict()
    used = 0
    for pid, rec in by_pair.items():
        missing = [m for m in methods if m not in rec["v"]]
        if missing:
            raise ss.Stop(f"pair {pid}: no {column} for method(s) {missing}; a comparison needs every method")
        used += 1
        for m in methods:
            per.setdefault(rec["patient"], {}).setdefault(m, []).append(rec["v"][m])
    return OrderedDict((p, {m: float(np.mean(v)) for m, v in d.items()}) for p, d in per.items()), used


# ── files ────────────────────────────────────────────────────────────
REF_DIRNAME, PRED_DIRNAME = "ref", "pred"
STAGE1_THICK_DIRNAME = "stage1_thick_grid"   # the stage-1 prediction on the thick series' own grid (nnU-Net's export)
VOLUME_SET_FINAL = "volume_set_final.csv"
VOLUME_SET_COLUMNS = ("pair_id", "patient", "bin", "volume_set_final", "why")
METRICS_CSV = "metrics_long.csv"


def mask_name(pair_id: str) -> str:
    return f"{rp.safe_name(pair_id)}.nii.gz"


def ref_path(e1b_dir, pair_id: str) -> Path:
    return Path(e1b_dir) / REF_DIRNAME / mask_name(pair_id)


def pred_path(e1b_dir, method: str, pair_id: str) -> Path:
    if method not in METHODS:
        raise KeyError(method)
    return Path(e1b_dir) / PRED_DIRNAME / method / mask_name(pair_id)


def stage1_thick_path(e1b_dir, pair_id: str) -> Path:
    return Path(e1b_dir) / STAGE1_THICK_DIRNAME / mask_name(pair_id)


def labels() -> "OrderedDict[str, int]":
    """structure -> value of every E1b mask: the nnU-Net scheme of
    simulation/evaluation/metrics.py, in its structure order."""
    metrics = ss.import_evaluation("metrics")
    return OrderedDict((s, int(metrics.SCHEMES["nnunet"][s])) for s in metrics.STRUCTURES)


def assert_scheme(arr, what: str, lab: Dict[str, int]) -> None:
    extra = sorted(set(int(v) for v in np.unique(arr)) - ({0} | set(lab.values())))
    if extra:
        raise ss.Stop(f"{what}: values {extra} are not of the label scheme {dict(lab)} (0 = background)")


def load_checked_selection(out_dir=rp.OUT_DIR, pair_csv=rp.PAIR_CSV, printer=print) -> List[Dict]:
    """selection.csv after the checks of the task text: the sha256 of the pair
    list, of pairs_all.csv and of selection.csv are those selection_rules.txt
    records, and the Dice set and both 'C' sets are subsets of the volume set."""
    out_dir = Path(out_dir)
    sel, rules = out_dir / SELECTION_CSV.name, out_dir / RULES_TXT.name
    if not rules.is_file():
        raise ss.Stop(f"no {rules}\n      it is written by nnunet-c/diagnostics/real_pairs_selection.py")
    rows = read_selection(sel)
    recorded = recorded_sha256(rules.read_text())
    files = {"pair list": Path(pair_csv), "pairs_all.csv": out_dir / rp.PAIRS_CSV.name, "selection.csv": sel}
    actual = {k: (ss.sha256_file(p) if p.is_file() else None) for k, p in files.items()}
    problems = sha_problems(recorded, actual) + subset_problems(rows)
    if problems:
        raise ss.Stop("the selection is not what selection_rules.txt records:\n      " + "\n      ".join(problems))
    for k, p in files.items():
        printer(f"[e1b] {k}: {p} sha256 {actual[k][:16]}.. = selection_rules.txt")
    n = {s: sum(in_set(r, s) for r in rows) for s in SETS}
    printer("[e1b] sets: " + ", ".join(f"{s} {n[s]}" for s in SETS)
            + "; the Dice set and both 'C' sets are inside the volume set")
    return rows


# ── the virtual fine grid of a thick series (decision of 2026-12-26) ──
FINE_TARGET_MM = 0.5         # k is the integer nearest to (slice spacing / this), a half rounds up
DICE_EQUAL = 0.999           # "equal" for a prediction that GPU inference does not reproduce bit by bit


def slice_axis_of(affine) -> Tuple[int, float, int]:
    """(voxel axis, voxel size, closest world axis) of the slice direction of a
    thick series: the voxel axis with the largest voxel size. Stops when no axis
    is the largest by more than 0.1 %."""
    a = np.asarray(affine, dtype=float)
    sp = np.linalg.norm(a[:3, :3], axis=0)
    ax = int(np.argmax(sp))
    rest = float(np.max(np.delete(sp, ax)))
    if sp[ax] - rest <= 1e-3 * sp[ax]:
        raise ss.Stop(f"voxel sizes {np.round(sp, 4).tolist()}: no axis is the thick one")
    return ax, float(sp[ax]), int(np.argmax(np.abs(a[:3, ax])))


def fine_k(slice_mm: float, forced: Optional[int] = None) -> int:
    if forced is not None:
        if int(forced) < 1:
            raise ss.Stop(f"k must be a positive integer, not {forced!r}")
        return int(forced)
    return max(1, int(math.floor(float(slice_mm) / FINE_TARGET_MM + 0.5)))


def fine_grid(shape, affine, forced_k: Optional[int] = None) -> Dict:
    """The virtual fine grid of a thick series, from that series alone: its
    in-plane grid and directions, slice spacing s / k, (N - 1) k + 1 slices, the
    first and the last slice centre on the thick series' own."""
    a = np.asarray(affine, dtype=float)
    ax, s, world = slice_axis_of(a)
    k = fine_k(s, forced_k)
    fa = a.copy()
    fa[:3, ax] = a[:3, ax] / k
    fs = [int(x) for x in shape[:3]]
    fs[ax] = (fs[ax] - 1) * k + 1
    return {"k": k, "axis": ax, "world_axis": world, "thick_mm": s, "fine_mm": s / k,
            "shape": tuple(fs), "affine": fa}


def expected_prior_offset(fine_mm: float, iso_mm: float) -> float:
    """(dense slice spacing - iso) / 2: where map_iso_results_to_native puts the
    isotropic CNISP mask relative to the dense path (cnisp_prior_offset.py)."""
    return (float(fine_mm) - float(iso_mm)) / 2.0


def grid_ends(thick_shape, thick_affine, grid_shape, grid_affine) -> Dict:
    """First and last voxel centres of a stage-2 grid against the thick series',
    along the thick series' slice direction (mm; positive = beyond the series)."""
    ax, s, _ = slice_axis_of(thick_affine)
    u = np.asarray(thick_affine, dtype=float)[:3, ax] / s
    t0, t1 = first_last_centres(thick_affine, thick_shape, ax)
    gax = int(np.argmax(np.abs(np.asarray(grid_affine, dtype=float)[:3, :3].T @ u)))
    g0, g1 = first_last_centres(grid_affine, grid_shape, gax)
    return {"thick_first": t0.tolist(), "thick_last": t1.tolist(), "grid_first": g0.tolist(),
            "grid_last": g1.tolist(), "first_offset_mm": float(np.dot(g0 - t0, u)),
            "beyond_last_mm": float(np.dot(g1 - t1, u)), "grid_axis": gax}


def dice_arrays(a, b, lab: Dict[str, int]) -> "OrderedDict[str, float]":
    """Dice per structure of two arrays on one grid (NaN when both are empty)."""
    out = OrderedDict()
    for s, v in lab.items():
        x, y = np.asarray(a) == v, np.asarray(b) == v
        d = int(x.sum()) + int(y.sum())
        out[s] = float("nan") if d == 0 else 2.0 * int((x & y).sum()) / d
    return out


def compare_on_common(a, a_affine, b, b_affine, atol: float = 1e-3) -> Dict:
    """Two arrays whose grids should be one grid of which each covers a leading
    part: the affines must agree, the arrays are compared on the common index
    range. -> {same_grid, common_shape, n_differ, max_abs}"""
    same = bool(np.allclose(np.asarray(a_affine, dtype=float), np.asarray(b_affine, dtype=float), atol=atol))
    shp = tuple(int(min(x, y)) for x, y in zip(a.shape[:3], b.shape[:3]))
    sl = tuple(slice(0, n) for n in shp)
    x, y = np.asarray(a)[sl], np.asarray(b)[sl]
    diff = x != y
    return {"same_grid": same, "shape_a": tuple(int(v) for v in a.shape[:3]),
            "shape_b": tuple(int(v) for v in b.shape[:3]), "common_shape": shp, "n_differ": int(diff.sum()),
            "max_abs": float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()) if diff.any() else 0.0}


# ── never reuse an output: fail, --force, or --resume on a matching record ──
def record_problems(rec: Optional[Dict], file_sha: Optional[str], checkpoint_sha: Dict[str, str],
                    commit: str) -> List[str]:
    """Why a stored output must not be skipped by --resume ([] = it may)."""
    if file_sha is None:
        return ["the file is missing"]
    if rec is None:
        return ["no provenance record"]
    out = []
    if rec.get("sha256") != file_sha:
        out.append("the file is not the one the record was written for")
    if rec.get("code_commit") != commit:
        out.append(f"made by commit {rec.get('code_commit')}, now {commit}")
    got = {k: (v or {}).get("sha256") for k, v in (rec.get("checkpoints") or {}).items()}
    if got != dict(checkpoint_sha):
        out.append("made with other checkpoints than the current ones")
    return out


def decide_unit(exists: Sequence[bool], problems: Sequence[Sequence[str]], resume: bool, force: bool) -> str:
    """'run' | 'skip' | 'fail' for one unit from its expected output files."""
    if not any(exists):
        return "run"
    if resume and all(exists) and not any(problems):
        return "skip"
    return "run" if force else "fail"
