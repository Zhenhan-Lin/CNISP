#!/usr/bin/env python3
"""Driver: the numbers of the regenerated comparison (parts C2 and C3).

Reads the new CSV that nnunet-c/run_build_regenerated_table.sh wrote beside the
paper's metrics_long.csv ("nnUNet", "CNISP", "Oracle" unchanged; "Cascade UNet"
and "Proposed" predicted again with checkpoint_final.pth; "Single-stage" when it
is in the table) and, for the old-against-new part only, the paper's
metrics_long.csv (read, never written).

Prints a table and writes the same numbers as a plain CSV beside the new CSV
(<new csv name>_summary.csv; an existing one is not overwritten). Both name the
commit and the provenance files the table was built from.

Definitions: those of single_stage_summary.py, by the same functions (unit = the
test subject; observation = one (case, step); macro Dice = unweighted mean of
the four structures; slice spacing = eff_res rounded to 3 decimals; 95%
percentile bootstrap interval over subjects, 10,000 resamples, seed 20261217;
two-sided Wilcoxon signed-rank test). Every comparison uses the (case, step)
pairs that the compared arms all have, and gives how many.

  C2  old against new, for "Cascade UNet" and "Proposed": macro Dice per
      slice-spacing interval and Dice per structure, the subject-level
      difference new - old with its interval, and the number of pairs whose
      macro Dice moved by more than 0.01.
  C3  U-CRC ("Cascade UNet") - baseline ("nnUNet"), C-CRC ("Proposed") -
      baseline, U-CRC - C-CRC: above 3 mm first, then all observations, 3-5 mm,
      <= 3 mm; per structure; and for every arm of the table the per-subject
      slope of macro Dice against slice spacing, the signed volume error and
      the volume CoV across a subject's steps (aggregate.stability_table).

No verdict is drawn here.

    python simulation/evaluation/regenerated_summary.py --fold 0 --selection all
    python simulation/evaluation/regenerated_summary.py --fold 0 --selection all --with-single-stage
    python simulation/evaluation/regenerated_summary.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "nnunet-c"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import single_stage as ss  # noqa: E402
from lib import stage2_regen as rg  # noqa: E402
import single_stage_summary as H    # noqa: E402  (the functions of part H: one copy)

MOVED = 0.01                         # C2: "pairs whose macro Dice moved by more than 0.01"
STRATA_ORDER = ("above 3 mm", "all observations", "3 < spacing <= 5 mm", "spacing <= 3 mm")
FIELDS = ("section", "quantity", "arm_a", "arm_b", "stratum", "structure", "n_pairs", "n_subjects",
          "mean_a", "mean_b", "mean", "median", "ci_lo", "ci_hi", "wilcoxon_p", "n_above", "n_below", "note")


def load(csv_path, mode: Optional[str]):
    import pandas as pd
    df = pd.read_csv(str(csv_path), dtype={"case": str})
    missing = [c for c in H.COLUMNS if c not in df.columns]
    if missing:
        raise ss.Stop(f"{csv_path} has no column(s) {missing}")
    df = df.assign(case=df["case"].astype(str), step=df["step"].astype(int), arm=df["arm"].astype(str))
    modes = sorted(df["mode"].astype(str).unique())
    if mode is None:
        if len(modes) != 1:
            raise ss.Stop(f"{csv_path} holds modes {modes}: name one with --mode")
        mode = modes[0]
    df = df[df["mode"].astype(str) == mode].reset_index(drop=True)
    if df.duplicated(["case", "arm", "step", "structure"]).any():
        raise ss.Stop(f"{csv_path}: a (case, arm, step, structure) row appears twice")
    return df, mode


class Out:
    def __init__(self, printer=print):
        self.rows: List[Dict] = []
        self.p = printer

    def diff(self, section, quantity, a, b, stratum, structure, st, n_pairs, mean_a=None, mean_b=None,
             note="", fmt="+.4f"):
        self.rows.append({"section": section, "quantity": quantity, "arm_a": a, "arm_b": b, "stratum": stratum,
                          "structure": structure, "n_pairs": n_pairs, "n_subjects": st["n"],
                          "mean_a": mean_a, "mean_b": mean_b, "mean": st["mean"], "median": st["median"],
                          "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], "wilcoxon_p": st["wilcoxon_p"],
                          "n_above": st["n_above"], "n_below": st["n_below"], "note": note})

        def f(v, spec=fmt):
            return format(v, spec) if v is not None and math.isfinite(v) else "n/a"
        pv = st["wilcoxon_p"]
        ab = f"{f(mean_a, '.4f'):>8} {f(mean_b, '.4f'):>8}" if mean_a is not None else f"{'':>17}"
        self.p(f"  {(structure or stratum)[:22]:<22}{n_pairs:>6}{st['n']:>5}  {ab}  {f(st['mean']):>8} "
               f"{f(st['median']):>8}  [{f(st['ci_lo'])}, {f(st['ci_hi'])}]  "
               f"{(format(pv, '.4g') if math.isfinite(pv) else 'n/a'):>9}  {st['n_above']:>3}/{st['n']:<3} {note}")

    def head(self, a_name="mean a", b_name="mean b"):
        self.p(f"  {'':<22}{'pairs':>6}{'subj':>5}  {a_name[:8]:>8} {b_name[:8]:>8}  {'diff':>8} {'median':>8}  "
               f"{'95% bootstrap interval':<20}  {'Wilcoxon p':>9}  {'above 0':>7}")


def compare(out: Out, df, a: str, b: str, section: str, structures: Sequence[str], mode: str) -> Dict:
    """a - b: macro Dice by stratum, Dice per structure, slope difference."""
    res: Dict = {}
    wide, sp = H.obs_table(df, [a, b], "dice", structures)
    out.p(f"\n {a!r} - {b!r}: (case, step) pairs both arms have: {len(wide)}")
    out.p("  macro Dice by slice spacing")
    out.head(a, b)
    for name in STRATA_ORDER:
        d, ma, mb, n = H.subject_diff(wide, sp, a, b, name)
        st = H.paired_summary(d.to_numpy(float))
        res[name] = st
        out.diff(section, "macro Dice", a, b, name, "", st, n,
                 float(ma.loc[d.index].mean()) if len(d) else None,
                 float(mb.loc[d.index].mean()) if len(d) else None)
    for name in STRATA_ORDER[:2]:
        out.p(f"  Dice per structure, {name}")
        for s in structures:
            d, ma, mb, n = H.subject_diff(wide, sp, a, b, name, structure=s)
            out.diff(section, "Dice", a, b, name, s, H.paired_summary(d.to_numpy(float)), n,
                     float(ma.loc[d.index].mean()) if len(d) else None,
                     float(mb.loc[d.index].mean()) if len(d) else None)
    return res


def slopes_of(wide, sp, arm: str) -> Dict[str, float]:
    macro = wide[arm].mean(axis=1)
    vals = {}
    for case, g in macro.groupby(level="case"):
        x = sp.loc[g.index].to_numpy(float)
        if len(np.unique(x)) >= 2:
            vals[case] = float(np.polyfit(x, g.to_numpy(float), 1)[0])
    return vals


def per_arm(out: Out, df, arms: Sequence[str], pairs_of_cmp: Sequence[Sequence[str]],
            structures: Sequence[str], mode: str) -> None:
    """For every arm: macro Dice, slope, signed volume error, volume CoV; for the
    compared pairs of arms: the differences of slope, signed volume error and CoV."""
    wide, sp = H.obs_table(df, list(arms), "dice", structures)
    out.p(f"\n Every arm, on the (case, step) pairs all {len(arms)} arms have: {len(wide)}")
    out.p("  macro Dice per arm (subject-level mean and its interval)")
    out.head("", "")
    for name in STRATA_ORDER:
        out.p(f"  -- {name}")
        keep = H.STRATUM[name](sp).to_numpy(bool)
        for a in arms:
            v = wide[a][keep].mean(axis=1).groupby(level="case").mean().dropna()
            st = H.paired_summary(v.to_numpy(float))
            out.rows.append({"section": "C3 arm", "quantity": "macro Dice", "arm_a": a, "arm_b": "", "stratum": name,
                             "structure": "", "n_pairs": int(keep.sum()), "n_subjects": st["n"], "mean_a": st["mean"],
                             "mean_b": None, "mean": st["mean"], "median": st["median"], "ci_lo": st["ci_lo"],
                             "ci_hi": st["ci_hi"], "wilcoxon_p": None, "n_above": None, "n_below": None, "note": ""})
            out.p(f"  {a[:22]:<22}{int(keep.sum()):>6}{st['n']:>5}  {st['mean']:>8.4f} {'':>8}  {'':>8} "
                  f"{st['median']:>8.4f}  [{st['ci_lo']:.4f}, {st['ci_hi']:.4f}]")
    out.p("\n  per-subject slope of macro Dice against slice spacing (Dice per mm; nearer zero loses less)")
    sl = {a: slopes_of(wide, sp, a) for a in arms}
    for a in arms:
        st = H.paired_summary(list(sl[a].values()))
        out.rows.append({"section": "C3 arm", "quantity": "slope of macro Dice per mm", "arm_a": a, "arm_b": "",
                         "stratum": "all observations", "structure": "", "n_pairs": len(wide), "n_subjects": st["n"],
                         "mean_a": st["mean"], "mean_b": None, "mean": st["mean"], "median": st["median"],
                         "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], "wilcoxon_p": None, "n_above": None,
                         "n_below": None, "note": ""})
        out.p(f"  {a[:22]:<22}{len(wide):>6}{st['n']:>5}  {st['mean']:>+8.4f} {'':>8}  {'':>8} {st['median']:>+8.4f}  "
              f"[{st['ci_lo']:+.4f}, {st['ci_hi']:+.4f}]" if st["n"] >= 2 else
              f"  {a[:22]:<22}{len(wide):>6}{st['n']:>5}  needs subjects with at least two slice spacings")
    out.head()
    for a, b in pairs_of_cmp:
        both = sorted(set(sl[a]) & set(sl[b]))
        if len(both) >= 2:
            st = H.paired_summary([sl[a][c] - sl[b][c] for c in both])
            out.diff("C3", "slope of macro Dice per mm", a, b, "all observations", "", st, len(wide),
                     float(np.mean([sl[a][c] for c in both])), float(np.mean([sl[b][c] for c in both])),
                     note=f"{a} - {b}")

    wv, spv = H.obs_table(df, list(arms), "signed_pct", structures)
    out.p(f"\n  signed volume error in % (100 x (predicted - manual) / manual), slice spacing above "
          f"{H.ENDPOINT_MM:g} mm; pairs all arms have: {len(wv)}")
    keep = H.STRATUM["above 3 mm"](spv).to_numpy(bool)
    out.p(f"  {'':<14}" + "".join(f"{a[:13]:>14}" for a in arms))
    for s in structures:
        cells = []
        for a in arms:
            v = wv[a][s][keep].groupby(level="case").mean().dropna()
            st = H.paired_summary(v.to_numpy(float))
            cells.append(st["mean"])
            out.rows.append({"section": "C3 arm", "quantity": "signed volume error %", "arm_a": a, "arm_b": "",
                             "stratum": "above 3 mm", "structure": s, "n_pairs": int(keep.sum()),
                             "n_subjects": st["n"], "mean_a": st["mean"], "mean_b": None, "mean": st["mean"],
                             "median": st["median"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], "wilcoxon_p": None,
                             "n_above": None, "n_below": None, "note": ""})
        out.p(f"  {s:<14}" + "".join(f"{c:>+14.2f}" for c in cells))
    out.head()
    for a, b in pairs_of_cmp:
        for s in structures:
            d, ma, mb, n = H.subject_diff(wv, spv, a, b, "above 3 mm", structure=s)
            out.diff("C3", "signed volume error %", a, b, "above 3 mm", s, H.paired_summary(d.to_numpy(float)), n,
                     float(ma.loc[d.index].mean()) if len(d) else None,
                     float(mb.loc[d.index].mean()) if len(d) else None, note=f"{a} - {b}", fmt="+.2f")

    out.p("\n  volume CoV in % across a subject's steps (aggregate.stability_table), steps all arms have;")
    out.p("  subjects with at least two such steps")
    aggregate = ss.import_evaluation("aggregate")
    sub = df[df["arm"].isin(list(arms))].set_index(["case", "step"])
    sub = sub[sub.index.isin(wide.index)].reset_index()
    detail, _, _ = aggregate.stability_table(sub, mode)
    cov: Dict = {}
    for r in detail:
        if r["n_steps"] >= 2:
            cov.setdefault((r["arm"], r["structure"]), {})[str(r["case"])] = float(r["cov_pct"])
    if not any(cov.values()):
        out.p("  no subject has two steps in all arms: not computed")
        return
    out.p(f"  {'':<14}" + "".join(f"{a[:13]:>14}" for a in arms))
    for s in structures:
        cells = []
        for a in arms:
            v = list(cov.get((a, s), {}).values())
            st = H.paired_summary(v)
            cells.append(st["mean"])
            out.rows.append({"section": "C3 arm", "quantity": "volume CoV %", "arm_a": a, "arm_b": "",
                             "stratum": "all observations", "structure": s, "n_pairs": len(wide),
                             "n_subjects": st["n"], "mean_a": st["mean"], "mean_b": None, "mean": st["mean"],
                             "median": st["median"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], "wilcoxon_p": None,
                             "n_above": None, "n_below": None, "note": ""})
        out.p(f"  {s:<14}" + "".join(f"{c:>14.2f}" for c in cells))
    out.head()
    for a, b in pairs_of_cmp:
        for s in structures:
            ca, cb = cov.get((a, s), {}), cov.get((b, s), {})
            both = sorted(set(ca) & set(cb))
            st = H.paired_summary([ca[c] - cb[c] for c in both])
            out.diff("C3", "volume CoV %", a, b, "all observations", s, st, len(wide),
                     float(np.mean([ca[c] for c in both])) if both else None,
                     float(np.mean([cb[c] for c in both])) if both else None, note=f"{a} - {b}", fmt="+.2f")


def old_new(out: Out, new_df, paper_df, arm: str, structures: Sequence[str]) -> Dict:
    """C2 for one arm: new - old."""
    import pandas as pd
    o_name, n_name = f"{arm} [old]", f"{arm} [new]"
    both = pd.concat([paper_df[paper_df["arm"] == arm].assign(arm=o_name),
                      new_df[new_df["arm"] == arm].assign(arm=n_name)], ignore_index=True)
    wide, sp = H.obs_table(both, [n_name, o_name], "dice", structures)
    n_old = len(H.pairs_of(both, o_name, structures))
    n_new = len(H.pairs_of(both, n_name, structures))
    out.p(f"\n {arm!r}: new (checkpoint_final.pth) - old (the paper's table). pairs: old {n_old}, new {n_new}, "
          f"both {len(wide)}")
    if not len(wide):
        raise ss.Stop(f"arm {arm!r}: the old and the new table share no (case, step) pair")
    macro_d = (wide[n_name] - wide[o_name]).mean(axis=1)
    moved = int((macro_d.abs() > MOVED).sum())
    out.p("  macro Dice by slice spacing")
    out.head("new", "old")
    res = {"n_both": int(len(wide)), "moved": moved}
    for name in STRATA_ORDER:
        d, ma, mb, n = H.subject_diff(wide, sp, n_name, o_name, name)
        st = H.paired_summary(d.to_numpy(float))
        res[name] = st
        out.diff("C2 old vs new", "macro Dice", n_name, o_name, name, "", st, n,
                 float(ma.loc[d.index].mean()) if len(d) else None, float(mb.loc[d.index].mean()) if len(d) else None)
    for name in STRATA_ORDER[:2]:
        out.p(f"  Dice per structure, {name}")
        for s in structures:
            d, ma, mb, n = H.subject_diff(wide, sp, n_name, o_name, name, structure=s)
            out.diff("C2 old vs new", "Dice", n_name, o_name, name, s, H.paired_summary(d.to_numpy(float)), n,
                     float(ma.loc[d.index].mean()) if len(d) else None,
                     float(mb.loc[d.index].mean()) if len(d) else None)
    up, down = int((macro_d > MOVED).sum()), int((macro_d < -MOVED).sum())
    out.p(f"  pairs whose macro Dice moved by more than {MOVED:g}: {moved} of {len(wide)} "
          f"({up} up, {down} down); largest change {macro_d.abs().max():.4f}")
    out.rows.append({"section": "C2 old vs new", "quantity": f"pairs with |macro Dice change| > {MOVED:g}",
                     "arm_a": n_name, "arm_b": o_name, "stratum": "all observations", "structure": "",
                     "n_pairs": int(len(wide)), "n_subjects": None, "mean_a": None, "mean_b": None, "mean": moved,
                     "median": None, "ci_lo": None, "ci_hi": None, "wilcoxon_p": None, "n_above": up,
                     "n_below": down, "note": "mean = number of pairs moved; n_above up, n_below down"})
    return res


def report(new_df, paper_df, mode: str, expect_subjects: Optional[int], printer=print) -> Out:
    arms = rg.arm_labels()
    N, U, C = arms["ARM_NNUNET"], arms["ARM_CASCADE"], arms["ARM_PROPOSED"]
    structures = H.structures_of(new_df)
    have = [a for a in (N, arms["ARM_CNISP"], C, U, ss.S_ARM, arms["ARM_ORACLE"]) if a in set(new_df["arm"])]
    for a in (N, U, C):
        if a not in have:
            raise ss.Stop(f"the new table has no arm {a!r}")
    out = Out(printer)
    unit = H.assert_one_scan_each(sorted(set(new_df[new_df["arm"] == U]["case"])), expect_subjects)
    out.p("=" * 112)
    out.p(f"Regenerated comparison, mode {mode!r}; arms {have}")
    out.p(f"  U-CRC = {U!r}, C-CRC = {C!r}, baseline = {N!r}; {U!r} and {C!r} predicted with checkpoint_final.pth")
    out.p(f"  unit: the test subject: {unit}; macro Dice: unweighted mean of {', '.join(structures)}")
    out.p(f"  bootstrap: {H.N_BOOT} resamples of subjects, seed {H.SEED}, percentile interval; diff = first - second")
    out.p("  (case, step) pairs per arm: "
          + ", ".join(f"{a!r} {len(H.pairs_of(new_df, a, structures))}" for a in have))
    out.p("-" * 112)
    out.p("C2  OLD AGAINST NEW")
    if paper_df is None:
        out.p("  (the paper's table was not given: skipped)")
    else:
        for a in (U, C):
            old_new(out, new_df, paper_df, a, structures)
    out.p("-" * 112)
    out.p("C3  SUBJECT-LEVEL SUMMARY OF THE NEW TABLE (no verdict)")
    cmps = [(U, N), (C, N), (U, C)]
    for a, b in cmps:
        compare(out, new_df, a, b, "C3", structures, mode)
    per_arm(out, new_df, have, cmps, structures, mode)
    out.p("=" * 112)
    return out


def run(args) -> int:
    t = rg.table_names(args.paper_csv, args.fold, args.selection, args.with_single_stage)
    table = Path(args.table) if args.table else t["csv"]
    if not table.is_file():
        raise ss.Stop(f"no table yet: {table}\n      it is written by nnunet-c/run_build_regenerated_table.sh")
    summary = table.with_name(table.stem + "_summary.csv")
    ss.refuse_overwrite(summary)
    rec_p = table.with_name(table.stem + ".provenance.json")
    rec = ss.load_json(rec_p) if rec_p.is_file() else {}
    head = [f"table: {table}", f"commit of this summary: {ss.git_head()}; commit that built the table: {rec.get('git_head')}"]
    head += [f"provenance of {a!r}: {pr.get('file')} (sha256 {str(pr.get('sha256'))[:12]}..)"
             for a, pr in rec.get("provenance", {}).items()]
    if not rec:
        head.append(f"NO provenance record beside the table ({rec_p})")
    for h in head:
        print(h)
    new_df, mode = load(table, args.mode)
    paper_df = load(args.paper_csv, mode)[0] if Path(args.paper_csv).is_file() else None
    out = report(new_df, paper_df, mode, args.expect_subjects)
    with open(summary, "x", newline="") as f:
        for h in head:
            f.write(f"# {h}\n")
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in out.rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in FIELDS})
    print(f"summary csv ({len(out.rows)} rows) -> {summary}")
    return 0


def _selftest() -> int:
    import pandas as pd
    print("  (the STOP lines below are the refusals being tested)")
    arms = rg.arm_labels()
    N, U, C = arms["ARM_NNUNET"], arms["ARM_CASCADE"], arms["ARM_PROPOSED"]
    paper, single = H._tables(np.linspace(0.015, 0.045, 25))       # nnUNet = base-0.05, U = base, Proposed = base+0.01
    # the new table: U lower by 0.02 at step 9 only, Proposed unchanged
    new = paper.copy()
    hit = (new["arm"] == U) & (new["step"] == 9)
    new.loc[hit, "dice"] = new.loc[hit, "dice"] - 0.02
    quiet = lambda *_a, **_k: None                                   # noqa: E731
    out = report(pd.concat([new, single], ignore_index=True), paper, "thick", 25, printer=quiet)
    rows = out.rows

    def row(**kw):
        got = [r for r in rows if all(r[k] == v for k, v in kw.items())]
        assert len(got) == 1, (kw, len(got))
        return got[0]
    r = row(section="C2 old vs new", quantity="macro Dice", arm_a=f"{U} [new]", stratum="all observations")
    assert abs(r["mean"] + 0.02 / 4) < 1e-9 and r["n_pairs"] == 100 and r["n_subjects"] == 25, r
    r = row(section="C2 old vs new", quantity="macro Dice", arm_a=f"{U} [new]", stratum="spacing <= 3 mm")
    assert abs(r["mean"]) < 1e-12
    r = row(section="C2 old vs new", quantity=f"pairs with |macro Dice change| > {MOVED:g}", arm_a=f"{U} [new]")
    assert r["mean"] == 25 and r["n_below"] == 25 and r["n_above"] == 0, r
    r = row(section="C2 old vs new", quantity=f"pairs with |macro Dice change| > {MOVED:g}", arm_a=f"{C} [new]")
    assert r["mean"] == 0
    r = row(section="C2 old vs new", quantity="Dice", arm_a=f"{C} [new]", stratum="above 3 mm", structure="Globe")
    assert abs(r["mean"]) < 1e-12 and r["ci_lo"] == r["ci_hi"] == 0.0
    print("  ok    C2: 'Cascade UNet' lowered by 0.02 at step 9 only -> new - old = -0.005 over all observations, "
          "0 at <= 3 mm, 25 of 100 pairs moved by more than 0.01 (all down); an unchanged 'Proposed' -> 0 pairs, difference 0")
    r = row(section="C3", quantity="macro Dice", arm_a=C, arm_b=N, stratum="all observations")
    assert abs(r["mean"] - 0.06) < 1e-9 and r["n_pairs"] == 100
    r = row(section="C3", quantity="macro Dice", arm_a=U, arm_b=C, stratum="spacing <= 3 mm")
    assert abs(r["mean"] + 0.01) < 1e-9
    r = row(section="C3", quantity="macro Dice", arm_a=U, arm_b=N, stratum="spacing <= 3 mm")
    assert abs(r["mean"] - 0.05) < 1e-9
    order = [r["stratum"] for r in rows if r["section"] == "C3" and r["quantity"] == "macro Dice" and r["arm_a"] == U and r["arm_b"] == N]
    assert order == list(STRATA_ORDER) and order[0] == "above 3 mm"
    assert len([r for r in rows if r["section"] == "C3" and r["quantity"] == "Dice" and r["arm_a"] == U and r["arm_b"] == C]) == 8
    for q in ("slope of macro Dice per mm", "signed volume error %", "volume CoV %"):
        assert {r["arm_a"] for r in rows if r["section"] == "C3 arm" and r["quantity"] == q} == {N, U, C, ss.S_ARM}, q
        assert {(r["arm_a"], r["arm_b"]) for r in rows if r["section"] == "C3" and r["quantity"] == q} == {(U, N), (C, N), (U, C)}, q
    r = row(section="C3", quantity="slope of macro Dice per mm", arm_a=U, arm_b=C)
    assert r["mean"] < 0                       # U was lowered at the largest spacing: a steeper loss per mm
    print("  ok    C3: U-CRC - baseline, C-CRC - baseline, U-CRC - C-CRC in the order above 3 mm, all, 3-5 mm, "
          "<= 3 mm, with the planted differences (+0.05, +0.06, -0.01 at <= 3 mm); per structure; slope, signed "
          "volume error and volume CoV for every arm of the table and for the three comparisons")
    # pairs: a comparison uses the pairs both arms have
    hole = (new["arm"] == C) & (new["case"] == sorted(set(new["case"]))[0]) & (new["step"] == 2)
    out2 = report(new[~hole], paper, "thick", 25, printer=quiet)
    r = [x for x in out2.rows if x["section"] == "C3" and x["quantity"] == "macro Dice" and x["arm_a"] == C
         and x["stratum"] == "all observations"][0]
    assert r["n_pairs"] == 99
    r = [x for x in out2.rows if x["section"] == "C3" and x["quantity"] == "macro Dice" and x["arm_a"] == U
         and x["arm_b"] == N and x["stratum"] == "all observations"][0]
    assert r["n_pairs"] == 100
    for bad, why in ((lambda: report(new[new["arm"] != C], paper, "thick", 25, printer=quiet), "no 'Proposed'"),
                     (lambda: report(new, paper[paper["step"] > 99], "thick", 25, printer=quiet), "no shared pair"),
                     (lambda: report(new, paper, "thick", 24, printer=quiet), "another number of subjects")):
        try:
            bad()
            raise AssertionError(f"accepted: {why}")
        except SystemExit:
            pass
    print("  ok    a comparison uses the pairs both of its arms have (99 where 'Proposed' lacks one, 100 "
          "elsewhere); stops: a missing arm, no pair shared by old and new, another number of subjects")
    print("\n  --- the table as it prints (synthetic numbers) ---")
    report(pd.concat([new, single], ignore_index=True), paper, "thick", 25)
    print("REGENERATED SUMMARY SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", default="0")
    ap.add_argument("--selection", choices=ss.SELECTIONS, default=None)
    ap.add_argument("--with-single-stage", action="store_true", help="read the table that holds 'Single-stage' too")
    ap.add_argument("--table", default=None, help="the new csv (default: named from --fold / --selection)")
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
