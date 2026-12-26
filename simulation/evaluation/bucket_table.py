#!/usr/bin/env python3
"""Driver: macro Dice per slice-spacing bucket, for every arm of one metrics table.
It prints; it writes nothing.

Reads ONE long table (the paper's metrics_long.csv, or a new CSV that
nnunet-c/run_build_regenerated_table.sh wrote beside it) and prints the bucket
table twice:

  unit = observation   one (case, step) is one value. This is the format of the
                       paper's bucket table (its N add up to the 115 pairs).
  unit = subject       per bucket, a subject's observations in that bucket are
                       averaged first; one value per subject.

Definitions
    bucket      nnunet.helpers.buckets.assign_bucket on eff_res with
                DEFAULT_BUCKET_EDGES_MM (the buckets of aggregate.dice_vs_eff_res)
    macro Dice  unweighted mean of the four structures
    cell        mean +- SD over the units of the bucket (numpy std, as the error
                bars of plots._dice_series)
    pairs       the (case, step) pairs that every arm of the table has
    test        two-sided Wilcoxon signed-rank test on the paired differences of
                the units (single_stage_summary.paired_summary): every arm
                against the baseline "nnUNet", then "Cascade UNet" (U-CRC)
                against "Proposed" (C-CRC), and against "Single-stage" where the
                table has it. No test below 6 units ("-"): a two-sided Wilcoxon
                cannot reach p < 0.05 there.
    stars       * p < 0.05, ** p < 0.01, *** p < 0.001, not corrected for the
                number of tests (plausibility_plots._significance_star).
    p (normal)  the same test with the normal approximation of the statistic
                (no continuity correction) in place of the exact distribution.
                Printed beside the exact p because the two give different stars
                in small buckets.

    python simulation/evaluation/bucket_table.py --fold 0 --selection all
    python simulation/evaluation/bucket_table.py --fold 0 --selection all --with-single-stage
    python simulation/evaluation/bucket_table.py --table <a metrics_long csv>
    python simulation/evaluation/bucket_table.py --self-test
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "nnunet-c"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import single_stage as ss  # noqa: E402
from lib import stage2_regen as rg  # noqa: E402
import single_stage_summary as H    # noqa: E402
import regenerated_summary as R     # noqa: E402  (load: one copy)

MIN_UNITS_FOR_TEST = 6
STARS = ((0.001, "***"), (0.01, "**"), (0.05, "*"))      # plausibility_plots._significance_star
UNITS = ("observation", "subject")
PAPER_NAME = {"ARM_PROPOSED": "C-CRC", "ARM_CASCADE": "U-CRC"}


def star(p: Optional[float], n: int) -> str:
    if n < MIN_UNITS_FOR_TEST or p is None or not math.isfinite(p):
        return "-"
    for below, s in STARS:
        if p < below:
            return s
    return "n.s."


def normal_p(d: Sequence[float]) -> float:
    """Two-sided Wilcoxon signed-rank p by the normal approximation, zero
    differences left out, no continuity correction."""
    from scipy.stats import norm, rankdata
    d = np.asarray([x for x in d if x is not None and np.isfinite(x) and x != 0], dtype=float)
    n = d.size
    if n == 0:
        return 1.0
    r = rankdata(np.abs(d))
    w = float(min(r[d > 0].sum(), r[d < 0].sum()))
    _, counts = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24.0 - float((counts ** 3 - counts).sum()) / 48.0
    if var <= 0:
        return 1.0
    return float(2 * norm.sf(abs(w - n * (n + 1) / 4.0) / math.sqrt(var)))


def buckets_of(df, index) -> Tuple[List[str], "object"]:
    """-> (bucket labels in order, bucket label per (case, step) of ``index``)."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from nnunet.helpers.buckets import assign_bucket, bucket_sort_key, DEFAULT_BUCKET_EDGES_MM
    eff = df.groupby(["case", "step"])["eff_res"].first().reindex(index)
    lab = eff.map(lambda e: assign_bucket(float(e), list(DEFAULT_BUCKET_EDGES_MM))[1])
    return sorted(set(lab), key=bucket_sort_key), lab


def unit_values(macro, keep, unit: str):
    """macro: (case, step) x arm. -> unit x arm within one bucket."""
    sub = macro[keep]
    return sub if unit == "observation" else sub.groupby(level="case").mean()


def table(df, arms: Sequence[str], cmps: Sequence[Tuple[str, str]], structures: Sequence[str], unit: str) -> List[Dict]:
    """One record per bucket: n_obs, n_subjects, n_units, cells[arm] = (mean, sd),
    tests[(a, b)] = {n, mean, p, p_normal}."""
    import pandas as pd
    wide, _ = H.obs_table(df, list(arms), "dice", structures)
    macro = pd.DataFrame({a: wide[a].mean(axis=1) for a in arms})
    order, lab = buckets_of(df, wide.index)
    rows = []
    for b in order:
        keep = (lab == b).to_numpy(bool)
        v = unit_values(macro, keep, unit)
        rec = {"bucket": b, "n_obs": int(keep.sum()),
               "n_subjects": int(macro[keep].index.get_level_values("case").nunique()), "n_units": int(len(v)),
               "cells": {a: (float(v[a].mean()), float(np.std(v[a].to_numpy(float)))) for a in arms}, "tests": {}}
        for a, c in cmps:
            d = (v[a] - v[c]).to_numpy(float)
            if len(d) >= MIN_UNITS_FOR_TEST:
                st = H.paired_summary(d)
                rec["tests"][(a, c)] = {"n": st["n"], "mean": st["mean"], "p": st["wilcoxon_p"], "p_normal": normal_p(d)}
            else:
                rec["tests"][(a, c)] = {"n": int(len(d)), "mean": float(d.mean()) if len(d) else float("nan"),
                                        "p": None, "p_normal": None}
        rows.append(rec)
    return rows


def arms_and_comparisons(df) -> Tuple[List[str], List[Tuple[str, str]], Dict[str, str]]:
    L = rg.arm_labels()
    N, U, C = L["ARM_NNUNET"], L["ARM_CASCADE"], L["ARM_PROPOSED"]
    have = [a for a in (N, L["ARM_CNISP"], C, U, ss.S_ARM, L["ARM_ORACLE"]) if a in set(df["arm"])]
    if N not in have:
        raise ss.Stop(f"the table has no arm {N!r} (it has {sorted(set(df['arm']))})")
    cmps = [(a, N) for a in have if a != N]
    cmps += [(U, x) for x in (C, ss.S_ARM) if U in have and x in have]
    names = {L[k]: f"{v} ({L[k]})" for k, v in PAPER_NAME.items()}
    return have, cmps, names


def print_table(rows: Sequence[Dict], arms, cmps, names, unit: str, p=print) -> None:
    base = arms[0]
    short = lambda a: names.get(a, a).split(" (")[0]             # noqa: E731
    last = [c for c in cmps if c[1] != base]
    p(f"\n UNIT = {unit}" + ("  (one (case, step); the format of the paper's bucket table)" if unit == "observation"
                             else "  (a subject's observations in the bucket averaged first)"))
    p(f"  macro Dice, mean +- SD over the units; stars: against {base!r}; the last column(s): the test of that pair")
    p(f"  {'bucket':<13}{'obs':>4}{'subj':>5}{'units':>6}  " + "".join(f"{short(a):<19}" for a in arms)
      + "".join(f"{short(a) + ' vs ' + short(c):<22}" for a, c in last))
    for r in rows:
        cells = []
        for a in arms:
            m, s = r["cells"][a]
            t = r["tests"].get((a, base))
            mark = "" if a == base else " " + star(t["p"], t["n"])
            cells.append(f"{f'{m:.3f}+-{s:.3f}{mark}':<19}")
        tail = "".join(f"{star(r['tests'][c]['p'], r['tests'][c]['n']):<22}" for c in last)
        p(f"  {r['bucket']:<13}{r['n_obs']:>4}{r['n_subjects']:>5}{r['n_units']:>6}  " + "".join(cells) + tail)
    p(f"\n  the tests behind the stars (unit = {unit}): mean difference, exact p with its stars, "
      f"p by the normal approximation with its stars")
    for a, c in cmps:
        p(f"  {short(a)} - {short(c)}")
        for r in rows:
            t = r["tests"][(a, c)]
            if t["p"] is None:
                p(f"    {r['bucket']:<13}{t['n']:>4} units: no test below {MIN_UNITS_FOR_TEST}")
            else:
                p(f"    {r['bucket']:<13}{t['n']:>4} units  {t['mean']:>+8.4f}   p {t['p']:<10.4g}{star(t['p'], t['n']):<5}"
                  f"  p (normal) {t['p_normal']:<10.4g}{star(t['p_normal'], t['n'])}")


def report(df, mode: str, expect_subjects: Optional[int], printer=print) -> Dict[str, List[Dict]]:
    structures = H.structures_of(df)
    arms, cmps, names = arms_and_comparisons(df)
    unit = H.assert_one_scan_each(sorted(set(df[df["arm"] == arms[0]]["case"])), expect_subjects)
    wide, _ = H.obs_table(df, arms, "dice", structures)
    printer("=" * 112)
    printer(f"Macro Dice per slice-spacing bucket, mode {mode!r}; arms {[names.get(a, a) for a in arms]}")
    printer(f"  the test subject: {unit}; macro Dice: unweighted mean of {', '.join(structures)}")
    printer("  (case, step) pairs per arm: " + ", ".join(f"{a!r} {len(H.pairs_of(df, a, structures))}" for a in arms)
            + f"; pairs every arm has (used below): {len(wide)}")
    printer(f"  test: two-sided Wilcoxon signed-rank on paired units, not corrected for the number of tests; "
            f"no test below {MIN_UNITS_FOR_TEST} units; " + ", ".join(f"{s} p < {b:g}" for b, s in reversed(STARS)))
    out = {}
    for u in UNITS:
        out[u] = table(df, arms, cmps, structures, u)
        print_table(out[u], arms, cmps, names, u, printer)
    printer("=" * 112)
    return out


def run(args) -> int:
    if args.table:
        path = Path(args.table)
    else:
        path = rg.table_names(args.paper_csv, args.fold, args.selection, args.with_single_stage)["csv"]
    if not path.is_file():
        raise ss.Stop(f"no table: {path}")
    print(f"table: {path}\ncommit of this script: {ss.git_head()}")
    df, mode = R.load(path, args.mode)
    report(df, mode, args.expect_subjects)
    return 0


def _selftest() -> int:
    import pandas as pd
    L = rg.arm_labels()
    N, U, C = L["ARM_NNUNET"], L["ARM_CASCADE"], L["ARM_PROPOSED"]
    structures = list(ss.import_evaluation("metrics").STRUCTURES)
    # 8 subjects; steps 1 and 2 are both in (2.0, 3.0], step 3 in (4.0, 5.0]; subjects s0..s4 only have step 4 in (8.5, 11.0]
    eff = {1: 2.4, 2: 3.0, 3: 4.5, 4: 10.0}
    recs = []
    for i in range(8):
        for step, e in eff.items():
            if step == 4 and i >= 5:
                continue
            for a, add in ((N, 0.0), (C, 0.03 + 0.001 * i), (U, 0.03 + 0.001 * i + (0.02 + 0.002 * i if step == 2 else 0.0))):
                for k, s in enumerate(structures):
                    recs.append({"case": f"s{i}_20200101", "arm": a, "step": step, "mode": "thick", "eff_res": e,
                                 "structure": s, "dice": 0.6 + 0.01 * i + 0.01 * k + add - 0.02 * step})
    df = pd.DataFrame(recs)
    for c in H.COLUMNS:
        if c not in df.columns:
            df[c] = 0.0
    quiet = lambda *_a, **_k: None                                   # noqa: E731
    out = report(df, "thick", 8, printer=quiet)
    obs = {r["bucket"]: r for r in out["observation"]}
    sub = {r["bucket"]: r for r in out["subject"]}
    assert list(obs) == ["(2.0, 3.0]", "(4.0, 5.0]", "(8.5, 11.0]"], list(obs)
    a, b = obs["(2.0, 3.0]"], sub["(2.0, 3.0]"]
    assert (a["n_obs"], a["n_subjects"], a["n_units"]) == (16, 8, 16) and (b["n_obs"], b["n_units"]) == (16, 8)
    print("  ok    buckets by assign_bucket: 3.0 mm is in (2.0, 3.0]; two steps of a subject in one bucket are 16 "
          "observations and 8 subjects")
    macro = lambda i, step, add: 0.6 + 0.01 * i + 0.015 + add - 0.02 * step     # noqa: E731
    want_obs = np.array([macro(i, s, 0.0) for i in range(8) for s in (1, 2)])
    want_sub = want_obs.reshape(8, 2).mean(axis=1)
    assert abs(a["cells"][N][0] - want_obs.mean()) < 1e-12 and abs(a["cells"][N][1] - want_obs.std()) < 1e-12
    assert abs(b["cells"][N][0] - want_sub.mean()) < 1e-12 and abs(b["cells"][N][1] - want_sub.std()) < 1e-12
    assert a["cells"][N][1] > b["cells"][N][1]
    print("  ok    cells: mean and SD over the 16 observations, and over the 8 subject means (the same mean, a smaller SD)")
    t = b["tests"][(U, C)]
    assert t["n"] == 8 and abs(t["mean"] - 0.0135) < 1e-12 and abs(t["p"] - 2 / 2 ** 8) < 1e-12, t   # all 8 above zero, no ties
    z = (8 * 9 / 4) / math.sqrt(8 * 9 * 17 / 24)
    from scipy.stats import norm
    assert abs(t["p_normal"] - 2 * norm.sf(z)) < 1e-12 and star(t["p"], 8) == "**" and star(t["p_normal"], 8) == "*"
    t = a["tests"][(U, C)]
    assert t["n"] == 16 and abs(t["mean"] - 0.0135) < 1e-12                           # 8 zeros, 8 above zero
    assert sub["(4.0, 5.0]"]["tests"][(U, C)]["p"] == 1.0                           # all differences zero
    print("  ok    tests: U-CRC - C-CRC planted at step 2 only: subject unit n = 8, mean +0.0135, exact p = 2/256 (**), "
          "normal approximation * ; observation unit n = 16; all-zero differences -> p = 1")
    t = obs["(8.5, 11.0]"]["tests"][(U, N)]
    assert t["n"] == 5 and t["p"] is None and star(t["p"], t["n"]) == "-"
    assert [star(x, 9) for x in (0.0009, 0.001, 0.0099, 0.049, 0.05, float("nan"))] == ["***", "**", "**", "*", "n.s.", "-"]
    try:
        pp = ss.import_evaluation("plausibility_plots")
        assert all(pp._significance_star(x) == star(x, 9) for x in (0.0001, 0.001, 0.005, 0.01, 0.03, 0.05, 0.5))
        print("  ok    stars equal plausibility_plots._significance_star")
    except ImportError:
        print("  --    plausibility_plots (matplotlib) not importable here: its stars not compared")
    print(f"  ok    no test below {MIN_UNITS_FOR_TEST} units (5 units -> '-'); star thresholds")
    arms, cmps, names = arms_and_comparisons(df)
    assert arms == [N, C, U] and cmps == [(C, N), (U, N), (U, C)] and names[U].startswith("U-CRC")
    hole = (df["arm"] == C) & (df["case"] == "s0_20200101") & (df["step"] == 1)
    assert report(df[~hole], "thick", 8, printer=quiet)["observation"][0]["n_obs"] == 15
    try:
        report(df[df["arm"] != N], "thick", 8, printer=quiet)
        raise AssertionError("accepted a table without the baseline")
    except SystemExit:
        pass
    print("  ok    only pairs every arm has are used (15 where one arm lacks a pair); stop without the baseline arm")
    print("\n  --- the table as it prints (synthetic numbers) ---")
    report(df, "thick", 8)
    print("BUCKET TABLE SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", default="0")
    ap.add_argument("--selection", choices=ss.SELECTIONS, default=None)
    ap.add_argument("--with-single-stage", action="store_true", help="read the table that holds 'Single-stage' too")
    ap.add_argument("--table", default=None, help="a metrics_long csv (default: named from --fold / --selection)")
    ap.add_argument("--paper-csv", default=str(ss.PAPER_METRICS_CSV), help="the paper's metrics_long.csv (read only)")
    ap.add_argument("--mode", default=None)
    ap.add_argument("--expect-subjects", type=int, default=H.EXPECT_SUBJECTS)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _selftest()
    if not args.selection and not args.table:
        ap.error("--selection (with --fold), or --table, is required")
    args.selection = args.selection or "all"
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
