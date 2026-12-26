#!/usr/bin/env python3
"""E1b statistics: the methods compared on the real thick/thin pairs.

Reads nnunet-c/real_pairs/e1b/metrics_long.csv (written by e1b_metrics.py) and
prints. It writes a file only with --csv. No image is read.

Rules (all printed with the result)
    unit         the patient: per patient, the mean over their pairs of a bin
    bins         3 mm and 4-5 mm (the bin column of selection.csv)
    endpoints    macro Dice, on the Dice set (higher is better);
                 mean absolute % volume difference over the four structures, on
                 the volume set after the border rule (lower is better)
    comparisons  CNISP, C-CRC, U-CRC and D1 each against nnU-Net; U-CRC against
                 C-CRC; U-CRC against D1. difference = first - second
    test         two-sided exact Wilcoxon signed-rank test on the patient-level
                 paired differences (zero differences left out, midranks for
                 ties, the exact distribution of the rank sum under sign flips)
    interval     95% percentile bootstrap interval of the median paired
                 difference, 10,000 resamples of patients, seed 0
    Holm         over all tests of an endpoint in one analysis: every tested
                 comparison of both bins together
    no test      a set with fewer than 6 patients in a bin is described, not tested
    sensitivity  the same for the two 'C' sets, as its own analysis (its own Holm);
                 and the Dice endpoint without the pairs cut by the image border
                 (the pairs that left the volume set by the border rule), as its
                 own analysis; the primary Dice analysis keeps them
    described    per structure: the signed volume difference (mL and %), per
                 patient, without a test

    python3 nnunet-c/diagnostics/e1b_stats.py
    python3 nnunet-c/diagnostics/e1b_stats.py --csv nnunet-c/real_pairs/e1b/stats.csv
    python3 nnunet-c/diagnostics/e1b_stats.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402
from lib import real_pairs as rp  # noqa: E402
from lib import e1b  # noqa: E402

METRICS_CSV = e1b.E1B_DIR / "metrics_long.csv"
BORDER = "sensitivity (Dice without the pairs cut by the image border)"
# analysis -> {endpoint: the sets a pair must be 'yes' in}
ANALYSES = OrderedDict([
    ("main", OrderedDict((k, v[1]) for k, v in e1b.ENDPOINTS.items())),
    ("sensitivity ('C' sets)", OrderedDict((k, v[2]) for k, v in e1b.ENDPOINTS.items())),
    (BORDER, OrderedDict([("macro Dice", ("dice_set", "volume_set_final"))])),
])
OUT_FIELDS = ("analysis", "endpoint", "bin", "kind", "first", "second", "structure", "pairs", "patients",
              "mean_first", "mean_second", "mean", "median", "min", "max", "ci_lo", "ci_hi", "n_above",
              "n_below", "p", "p_holm", "tested")


def read_metrics(path) -> List[Dict]:
    path = Path(path)
    if not path.is_file():
        raise ss.Stop(f"no metrics table: {path}\n      it is written by nnunet-c/diagnostics/e1b_metrics.py")
    with open(path, newline="") as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    reader = csv.DictReader(lines)
    missing = [c for c in e1b.METRIC_COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise ss.Stop(f"{path}: columns missing: {missing}")
    rows = [dict(r) for r in reader]
    unknown = sorted({r["method"] for r in rows} - set(e1b.METHODS))
    if unknown:
        raise ss.Stop(f"{path}: methods {unknown} are not {list(e1b.METHODS)}")
    return rows


def fmt(v, spec=".4f") -> str:
    return "-" if v is None or (isinstance(v, float) and not math.isfinite(v)) else format(v, spec)


def analyse(rows: Sequence[Dict], which) -> List[Dict]:
    """The records of one analysis: ``which`` is {endpoint: sets}, or 1 (the main
    sets) or 2 (the 'C' sets)."""
    import numpy as np
    methods = list(e1b.METHODS)
    out: List[Dict] = []
    if isinstance(which, int):
        which = list(ANALYSES.values())[which - 1]
    for endpoint, sets in which.items():
        column = e1b.ENDPOINTS[endpoint][0]
        tests: List[Dict] = []
        for b in e1b.BINS:
            per, n_pairs = e1b.patient_means(rows, column, sets, b, methods)
            for m in methods:
                v = np.array([d[m] for d in per.values()], dtype=float)
                out.append({"endpoint": endpoint, "bin": b, "kind": "method", "first": m, "second": "",
                            "structure": "", "pairs": n_pairs, "patients": len(per),
                            "mean": float(v.mean()) if v.size else float("nan"),
                            "median": float(np.median(v)) if v.size else float("nan"),
                            "min": float(v.min()) if v.size else float("nan"),
                            "max": float(v.max()) if v.size else float("nan")})
            for a, c in e1b.COMPARISONS:
                d = [per[p][a] - per[p][c] for p in per]
                st = e1b.paired_test(d)
                rec = {"endpoint": endpoint, "bin": b, "kind": "comparison", "first": a, "second": c,
                       "structure": "", "pairs": n_pairs, "patients": st["n"],
                       "mean_first": float(np.mean([per[p][a] for p in per])) if per else float("nan"),
                       "mean_second": float(np.mean([per[p][c] for p in per])) if per else float("nan"),
                       **{k: st[k] for k in ("mean", "median", "min", "max", "ci_lo", "ci_hi", "n_above",
                                             "n_below", "p", "tested")}}
                out.append(rec)
                tests.append(rec)
        for rec, adj in zip(tests, e1b.holm([r["p"] for r in tests])):
            rec["p_holm"] = adj
    return out


def describe_structures(rows: Sequence[Dict], sets: Sequence[str]) -> List[Dict]:
    """Per bin, method and structure: the signed volume difference per patient (no test)."""
    import numpy as np
    out = []
    structures = [s for s in OrderedDict.fromkeys(r["structure"] for r in rows) if s != e1b.MACRO]
    for b in e1b.BINS:
        for m in e1b.METHODS:
            for s in structures:
                for column in ("diff_ml", "diff_pct"):
                    per: Dict[str, List[float]] = OrderedDict()
                    n_pairs = 0
                    for r in rows:
                        if (r["bin"] == b and r["method"] == m and r["structure"] == s
                                and all(r[x] == rp.YES for x in sets) and r[column] not in ("", None)):
                            per.setdefault(r["patient"], []).append(float(r[column]))
                            n_pairs += 1
                    v = np.array([np.mean(x) for x in per.values()], dtype=float)
                    out.append({"endpoint": f"signed volume difference ({'mL' if column == 'diff_ml' else '%'})",
                                "bin": b, "kind": "structure", "first": m, "second": "ref", "structure": s,
                                "pairs": n_pairs, "patients": len(per),
                                "mean": float(v.mean()) if v.size else float("nan"),
                                "median": float(np.median(v)) if v.size else float("nan"),
                                "min": float(v.min()) if v.size else float("nan"),
                                "max": float(v.max()) if v.size else float("nan")})
    return out


def print_rules() -> None:
    print("Rules")
    print(f"  unit: the patient (the mean over their pairs of a bin); bins: {', '.join(e1b.BINS)}")
    for name, spec in e1b.ENDPOINTS.items():
        print(f"  endpoint '{name}': pairs that are '{rp.YES}' in {' and '.join(spec[1])} "
              f"(sensitivity: {' and '.join(spec[2])})")
    print(f"  the primary Dice analysis keeps the pairs cut by the image border; '{BORDER}' is the same analysis "
          f"on the pairs that are '{rp.YES}' in {' and '.join(ANALYSES[BORDER]['macro Dice'])}")
    print("  comparisons (difference = first - second): "
          + "; ".join(f"{e1b.METHODS[a]} - {e1b.METHODS[c]}" for a, c in e1b.COMPARISONS))
    print("  test: two-sided exact Wilcoxon signed-rank test on the patient-level paired differences (zero "
          "differences left out, midranks for ties, exact distribution of the rank sum under sign flips)")
    print(f"  interval: 95% percentile bootstrap interval of the median paired difference, {e1b.N_BOOT} resamples "
          f"of patients, seed {e1b.BOOT_SEED}")
    print("  Holm: over all tests of an endpoint in one analysis (the tested comparisons of both bins together)")
    print(f"  fewer than {e1b.MIN_PATIENTS_FOR_TEST} patients in a bin: described, no test, no interval")
    print("  per structure: the signed volume difference per patient is described, not tested\n")


def report(rows: Sequence[Dict]) -> List[Dict]:
    all_recs: List[Dict] = []
    name = e1b.METHODS
    for analysis, which in ANALYSES.items():
        recs = analyse(rows, which)
        print("=" * 110)
        print(f"ANALYSIS: {analysis}")
        for endpoint in which:
            better = "higher is better" if e1b.ENDPOINTS[endpoint][0] == "dice" else "lower is better"
            for b in e1b.BINS:
                sub = [r for r in recs if r["endpoint"] == endpoint and r["bin"] == b]
                meth = [r for r in sub if r["kind"] == "method"]
                comp = [r for r in sub if r["kind"] == "comparison"]
                n_pat, n_pairs = meth[0]["patients"], meth[0]["pairs"]
                tested = n_pat >= e1b.MIN_PATIENTS_FOR_TEST
                print(f"\n {endpoint} ({better}), bin {b}: {n_pairs} pairs of {n_pat} patients"
                      + ("" if tested else f"  -> fewer than {e1b.MIN_PATIENTS_FOR_TEST} patients: "
                                           f"descriptive only, no test"))
                if not n_pat:
                    continue
                print(rp.table(["method", "mean", "median", "min", "max"],
                               [[name[r["first"]], fmt(r["mean"]), fmt(r["median"]), fmt(r["min"]), fmt(r["max"])]
                                for r in meth]))
                head = ["first - second", "patients", "mean", "median", "min", "max", "above 0", "below 0"]
                body = [[f"{name[r['first']]} - {name[r['second']]}", r["patients"], fmt(r["mean"], "+.4f"),
                         fmt(r["median"], "+.4f"), fmt(r["min"], "+.4f"), fmt(r["max"], "+.4f"),
                         r["n_above"], r["n_below"]] for r in comp]
                if tested:
                    head += ["95% interval of the median", "p (exact)", "p (Holm)"]
                    for row, r in zip(body, comp):
                        row += [f"[{fmt(r['ci_lo'], '+.4f')}, {fmt(r['ci_hi'], '+.4f')}]", fmt(r["p"], ".4g"),
                                fmt(r.get("p_holm"), ".4g")]
                print(rp.table(head, body))
            n_tests = sum(1 for r in recs if r["endpoint"] == endpoint and r["kind"] == "comparison"
                          and r.get("p") is not None)
            print(f"\n Holm for '{endpoint}': {n_tests} test(s) in this analysis")
        for r in recs:
            r["analysis"] = analysis
        all_recs += recs
    print("=" * 110)
    print("DESCRIBED, NOT TESTED: signed volume difference per structure (method - reference), per patient, on "
          "the volume set after the border rule")
    desc = describe_structures(rows, e1b.ENDPOINTS["mean absolute % volume difference"][1])
    for b in e1b.BINS:
        for unit in ("mL", "%"):
            sub = [r for r in desc if r["bin"] == b and r["endpoint"].endswith(f"({unit})")]
            if not sub or not sub[0]["patients"]:
                continue
            print(f"\n bin {b}, {unit}: {sub[0]['pairs']} pairs of {sub[0]['patients']} patients")
            spec = "+.3f" if unit == "mL" else "+.1f"
            print(rp.table(["method", "structure", "mean", "median", "min", "max"],
                           [[name[r["first"]], r["structure"], fmt(r["mean"], spec), fmt(r["median"], spec),
                             fmt(r["min"], spec), fmt(r["max"], spec)] for r in sub]))
    for r in desc:
        r["analysis"] = "main"
    return all_recs + desc


def run(metrics_csv: Path, out_csv) -> int:
    rows = read_metrics(metrics_csv)
    print(f"[e1b-stats] {metrics_csv} (sha256 {ss.sha256_file(metrics_csv)[:16]}), {len(rows)} rows, "
          f"code {ss.git_head()}\n")
    print_rules()
    recs = report(rows)
    if out_csv:
        out = rp.refuse_overwrite(Path(out_csv))
        with open(out, "x", newline="") as f:
            f.write(f"# from {metrics_csv} sha256 {ss.sha256_file(metrics_csv)}; code {ss.git_head()}\n")
            w = csv.DictWriter(f, fieldnames=OUT_FIELDS)
            w.writeheader()
            for r in recs:
                w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in OUT_FIELDS})
        print(f"\n[e1b-stats] wrote {out} ({len(recs)} rows)")
    return 0


# ── self-test ────────────────────────────────────────────────────────
def _rows(n_patients=8, small_bin_patients=4):
    """Synthetic metrics rows. Bin 4-5 mm: n_patients patients (patient 0 has two
    pairs); bin 3 mm: small_bin_patients patients. Planted: C-CRC = nnU-Net +
    0.03 + 0.001 i in macro Dice, U-CRC = C-CRC, CNISP = nnU-Net, D1 = nnU-Net - 0.01 - 0.001 i."""
    add = {"nnunet": lambda i: 0.0, "cnisp": lambda i: 0.0, "c_crc": lambda i: 0.03 + 0.001 * i,
           "u_crc": lambda i: 0.03 + 0.001 * i, "d1": lambda i: -0.01 - 0.001 * i}
    rows, k = [], 0
    for b, n in (("4-5 mm", n_patients), ("3 mm", small_bin_patients)):
        for i in range(n):
            for rep in range(2 if (b == "4-5 mm" and i == 0) else 1):
                k += 1
                for m in e1b.METHODS:
                    base = {"pair_id": f"TT{k:04d}", "patient": f"{b[0]}p{i}", "bin": b, "moved": rp.NO,
                            "dice_set": rp.YES, "volume_set": rp.YES,
                            "volume_set_final": rp.NO if (b == "4-5 mm" and i == 1) else rp.YES,
                            "dice_set_C": rp.YES if i % 2 == 0 else rp.NO,
                            "volume_set_C": rp.YES if i % 2 == 0 else rp.NO, "method": m}
                    dice = 0.70 + 0.01 * i + add[m](i) + 0.02 * rep
                    rows.append({**base, "structure": e1b.MACRO, "dice": dice, "vol_ml": "", "ref_vol_ml": "",
                                 "diff_ml": "", "diff_pct": "", "abs_pct": 20.0 - 100 * add[m](i) + i})
                    for s, v in (("Globe", 7.0), ("Fat", 20.0)):
                        rows.append({**base, "structure": s, "dice": dice, "vol_ml": v * 1.1, "ref_vol_ml": v,
                                     "diff_ml": 0.1 * v, "diff_pct": 10.0, "abs_pct": 10.0})
    return rows


def self_test() -> int:
    import numpy as np
    from scipy.stats import wilcoxon

    # exact Wilcoxon: equals scipy's exact test without ties; exact with ties and zeros too
    rng = np.random.default_rng(1)
    for n in (6, 7, 11, 20):
        d = rng.normal(0.3, 1.0, n)
        mine = e1b.wilcoxon_exact(d)["p"]
        try:
            ref = wilcoxon(d, alternative="two-sided", method="exact").pvalue
        except TypeError:                                   # scipy before 1.9
            ref = wilcoxon(d, alternative="two-sided", mode="exact").pvalue
        assert abs(mine - ref) < 1e-12, (n, mine, ref)
    assert abs(e1b.wilcoxon_exact([1, 2, 3, 4, 5, 6])["p"] - 2 / 64) < 1e-15
    assert e1b.wilcoxon_exact([1, 2, 3, 4, 5])["p"] > 0.05            # 5 units cannot reach 0.05
    t = e1b.wilcoxon_exact([0.0, 0.0, 1, 1, 1, 1, 1, 1, -1])           # zeros out; 7 tied
    assert t["n"] == 7 and abs(t["p"] - 2 * 8 / 128) < 1e-15, t        # P(at most one minus sign) = 8/128
    assert math.isnan(e1b.wilcoxon_exact([0.0, 0.0])["p"]) and e1b.paired_test([0.0] * 6)["p"] == 1.0
    print("  ok    exact Wilcoxon: equal to scipy's exact test without ties (n = 6, 7, 11, 20); 6 units all above "
          "zero -> 2/64; 5 units cannot reach 0.05; zeros left out, ties by midranks (7 tied, one below zero -> 16/128)")

    assert e1b.holm([0.01, 0.04, 0.03, None]) == [0.03, 0.06, 0.06, None]
    assert e1b.holm([0.5, 0.5]) == [1.0, 1.0] and e1b.holm([]) == []
    lo, hi = e1b.bootstrap_median_ci(np.arange(1.0, 12.0))
    lo2, hi2 = e1b.bootstrap_median_ci(np.arange(1.0, 12.0))
    assert (lo, hi) == (lo2, hi2) and lo < 6.0 < hi and 2.0 <= lo and hi <= 10.0
    assert all(math.isnan(v) for v in e1b.bootstrap_median_ci([1.0]))
    print("  ok    Holm: (0.01, 0.04, 0.03) -> (0.03, 0.06, 0.06), a missing test does not count; the bootstrap "
          f"interval of the median is the same on every call (seed {e1b.BOOT_SEED}): [{lo:g}, {hi:g}] for 1..11")

    rows = _rows()
    recs = analyse(rows, 1)

    def one(**kw):
        got = [r for r in recs if all(r[k] == v for k, v in kw.items())]
        assert len(got) == 1, (kw, len(got))
        return got[0]
    r = one(endpoint="macro Dice", bin="4-5 mm", kind="comparison", first="c_crc", second="nnunet")
    assert r["patients"] == 8 and r["pairs"] == 9 and abs(r["mean"] - 0.0335) < 1e-12 and r["n_above"] == 8
    assert abs(r["p"] - 2 / 256) < 1e-15 and r["ci_lo"] > 0 and r["tested"]
    r0 = one(endpoint="macro Dice", bin="4-5 mm", kind="method", first="nnunet")
    assert abs(r0["mean"] - (0.70 + 0.01 * 3.5 + 0.01 / 8)) < 1e-12        # patient 0: the mean of its two pairs
    r = one(endpoint="macro Dice", bin="4-5 mm", kind="comparison", first="u_crc", second="c_crc")
    assert r["p"] == 1.0 and r["mean"] == 0.0
    r = one(endpoint="macro Dice", bin="4-5 mm", kind="comparison", first="u_crc", second="d1")
    assert abs(r["mean"] - 0.047) < 1e-12
    r = one(endpoint="macro Dice", bin="3 mm", kind="comparison", first="c_crc", second="nnunet")
    assert r["patients"] == 4 and r["p"] is None and not r["tested"] and r["p_holm"] is None
    tested = [x for x in recs if x["endpoint"] == "macro Dice" and x["kind"] == "comparison" and x["p"] is not None]
    assert len(tested) == 6 and all(x["bin"] == "4-5 mm" for x in tested)
    r = one(endpoint="macro Dice", bin="4-5 mm", kind="comparison", first="d1", second="nnunet")
    assert abs(r["p"] - 2 / 256) < 1e-15 and abs(r["p_holm"] - 6 * 2 / 256) < 1e-15   # 6 tests: 4 at 2/256, 2 at 1
    print("  ok    macro Dice: a patient with two pairs counts once (their mean); planted differences found "
          "(C-CRC - nnU-Net +0.0335, 8 of 8 above zero, exact p 2/256); 4 patients in the 3 mm bin -> no test; "
          "Holm over the 6 tests of the endpoint")
    r = one(endpoint="mean absolute % volume difference", bin="4-5 mm", kind="comparison", first="c_crc", second="nnunet")
    assert r["patients"] == 7 and r["pairs"] == 8 and r["n_below"] == 7      # the pair that left the volume set is out
    sens = analyse(rows, 2)
    r = [x for x in sens if x["endpoint"] == "macro Dice" and x["bin"] == "4-5 mm" and x["kind"] == "comparison"
         and x["first"] == "c_crc" and x["second"] == "nnunet"][0]
    assert r["patients"] == 4 and r["p"] is None
    r = [x for x in sens if x["endpoint"].startswith("mean absolute") and x["bin"] == "4-5 mm"
         and x["kind"] == "method" and x["first"] == "nnunet"][0]
    assert r["patients"] == 4                               # volume_set_C and volume_set_final together
    print("  ok    volume endpoint: only pairs still in the volume set after the border rule (7 of 8 patients); "
          "sensitivity: the 'C' sets (4 patients -> described, not tested)")
    border = analyse(rows, ANALYSES[BORDER])
    assert {x["endpoint"] for x in border} == {"macro Dice"}
    r = [x for x in border if x["bin"] == "4-5 mm" and x["kind"] == "comparison" and x["first"] == "c_crc"
         and x["second"] == "nnunet"][0]
    assert r["patients"] == 7 and r["pairs"] == 8 and abs(r["p"] - 2 / 128) < 1e-15   # the main analysis: 8 and 9
    print("  ok    Dice without the pairs cut by the image border: its own analysis (7 of 8 patients, its own "
          "Holm); the main Dice analysis keeps them")
    desc = describe_structures(rows, ("volume_set", "volume_set_final"))
    r = [x for x in desc if x["bin"] == "4-5 mm" and x["first"] == "d1" and x["structure"] == "Globe"
         and x["endpoint"].endswith("(mL)")][0]
    assert r["patients"] == 7 and abs(r["mean"] - 0.7) < 1e-12
    hole = [x for x in rows if not (x["method"] == "d1" and x["pair_id"] == "TT0003")]
    try:
        analyse(hole, 1)
        raise AssertionError("accepted a pair without one method")
    except SystemExit:
        pass
    print("  ok    per structure: signed volume difference described per patient; stop when a pair lacks a method")
    print("\n  --- the report as it prints (synthetic numbers) ---")
    print_rules()
    report(rows)
    print("E1B STATS SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", default=str(METRICS_CSV), help="default: %(default)s")
    ap.add_argument("--csv", default=None, help="also write the numbers to this file (an existing one is not overwritten)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    return run(Path(args.metrics), args.csv)


if __name__ == "__main__":
    sys.exit(main())
