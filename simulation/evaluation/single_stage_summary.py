#!/usr/bin/env python3
"""Driver: two-stage (U-CRC, arm "Cascade UNet") against the single-stage control
arm (Task D1, part H). It prints; it writes nothing.

Reads
    --paper-csv         the paper's metrics_long.csv: arms "nnUNet" and "Cascade UNet"
    --single-stage-csv  the NEW csv written beside it by nnunet-c/run_eval_single_stage.sh:
                        one arm, "Single-stage"

Definitions (fixed before any single-stage test number existed)
    unit           the test subject (= case; one scan each, asserted)
    observation    one (case, step)
    macro Dice     unweighted mean of the four structures
    slice spacing  eff_res rounded to 3 decimals
    Every comparison uses the (case, step) pairs that all compared arms have, and
    prints how many.

Primary endpoint (H2)
    per subject: the mean, over its observations with slice spacing above 3 mm, of
    macro Dice("Cascade UNet") - macro Dice("Single-stage").
    Over the subjects: mean, median, 95% percentile bootstrap interval (10,000
    resamples of subjects, seed 20261217), two-sided Wilcoxon signed-rank test,
    number of subjects above zero.

Verdict (H3), margin 0.01, printed only when all pairs of both arms are present
(before that: INTERIM with the count, no verdict)
    EQUIVALENT           the whole interval inside (-0.01, +0.01)
    TWO-STAGE BETTER     mean >= +0.01 and the interval above 0
    SINGLE-STAGE BETTER  mean <= -0.01 and the interval below 0
    INCONCLUSIVE         anything else
One training run per arm: run-to-run variation is not measured.

Described without a verdict (H4): the same summary for all observations, for
3-5 mm and for <= 3 mm; per structure above 3 mm; "Single-stage" minus "nnUNet"
and the share of the gain from "nnUNet" to "Cascade UNet" that "Single-stage"
reaches; the per-subject slope of macro Dice against slice spacing; ASSD and
HD95; signed volume error per structure; volume CoV across a subject's steps
(simulation/evaluation/aggregate.py) per structure.

A run with another checkpoint than B's checkpoint rule (part F3) never gets a
verdict; it is printed beside the run with B's checkpoint rule on the pairs
both have.

Usage:
    python simulation/evaluation/single_stage_summary.py --fold 0 --selection subset
    python simulation/evaluation/single_stage_summary.py --fold 0 --selection all
    python simulation/evaluation/single_stage_summary.py --fold 0 --selection subset --chk checkpoint_final.pth
    python simulation/evaluation/single_stage_summary.py \\
        --paper-csv comparison/viz/evaluation__thick/metrics_long.csv \\
        --single-stage-csv comparison/viz/evaluation__thick/metrics_long_single_stage_fold0_all.csv
    python simulation/evaluation/single_stage_summary.py --self-test
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "nnunet-c"))
from lib import single_stage as ss  # noqa: E402  (names, slice-spacing rule, torch-free import)

# Fixed before any single-stage test number existed (Task D1, H2 / H3).
MARGIN = 0.01
N_BOOT = 10_000
SEED = 20261217
EXPECT_SUBJECTS = 25
ENDPOINT_MM = ss.ENDPOINT_SPACING_MM          # "slice spacing above 3 mm"
UPPER_MM = 5.0                                # the descriptive "3-5 mm" stratum

COLUMNS = ("case", "arm", "step", "mode", "eff_res", "structure", "dice",
           "vol_pred", "vol_gt", "assd", "hd95", "signed_pct")
_SUBJECT_DATE = re.compile(r"^(?P<subject>.+)_(?P<date>\d{8})$")
_SENSITIVITY_NAME = re.compile(r"__checkpoint_[A-Za-z0-9_]+$")

VERDICTS = ("EQUIVALENT", "TWO-STAGE BETTER", "SINGLE-STAGE BETTER", "INCONCLUSIVE")


# ── statistics (numpy + scipy) ───────────────────────────────────────
def bootstrap_indices(n: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """n_boot resamples of n subjects with replacement: an (n_boot, n) index array.
    Seeded afresh on every call, so every quantity over the same subjects is
    computed on the same resamples."""
    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(0, n, n) for _ in range(n_boot)])


def paired_summary(d: Sequence[float], n_boot: int = N_BOOT, seed: int = SEED) -> Dict[str, float]:
    """Summary of per-subject paired differences: mean, median, 95% percentile
    bootstrap interval of the mean (subjects resampled), two-sided Wilcoxon
    signed-rank test, number of subjects above / below / at zero."""
    d = np.asarray([x for x in d if x is not None and np.isfinite(x)], dtype=float)
    n = int(d.size)
    out = {"n": n, "mean": float("nan"), "median": float("nan"), "ci_lo": float("nan"),
           "ci_hi": float("nan"), "wilcoxon_p": float("nan"),
           "n_above": int((d > 0).sum()), "n_below": int((d < 0).sum()), "n_zero": int((d == 0).sum())}
    if n == 0:
        return out
    out["mean"], out["median"] = float(d.mean()), float(np.median(d))
    if n < 2:
        return out
    boot = d[bootstrap_indices(n, n_boot, seed)].mean(axis=1)
    out["ci_lo"], out["ci_hi"] = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
    if np.any(d != 0):
        from scipy.stats import wilcoxon
        out["wilcoxon_p"] = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    else:
        out["wilcoxon_p"] = 1.0
    return out


def ratio_summary(num: Sequence[float], den: Sequence[float], n_boot: int = N_BOOT,
                  seed: int = SEED) -> Dict[str, float]:
    """mean(num) / mean(den) over the same subjects, with a percentile bootstrap
    interval (subjects resampled, pairs kept together). ``n_den_not_positive`` is
    the number of resamples whose denominator is <= 0; the interval is only given
    when there is none."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    ok = np.isfinite(num) & np.isfinite(den)
    num, den = num[ok], den[ok]
    n = int(num.size)
    out = {"n": n, "ratio": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
           "mean_num": float("nan"), "mean_den": float("nan"), "n_den_not_positive": 0}
    if n == 0:
        return out
    out["mean_num"], out["mean_den"] = float(num.mean()), float(den.mean())
    if out["mean_den"] > 0:
        out["ratio"] = out["mean_num"] / out["mean_den"]
    if n < 2:
        return out
    idx = bootstrap_indices(n, n_boot, seed)
    bn, bd = num[idx].mean(axis=1), den[idx].mean(axis=1)
    out["n_den_not_positive"] = int((bd <= 0).sum())
    if out["n_den_not_positive"] == 0 and out["mean_den"] > 0:
        out["ci_lo"], out["ci_hi"] = (float(v) for v in np.percentile(bn / bd, [2.5, 97.5]))
    return out


def verdict(mean: float, lo: float, hi: float, margin: float = MARGIN) -> str:
    """H3. The interval is the 95% bootstrap interval of the mean difference
    "Cascade UNet" - "Single-stage"."""
    if not all(math.isfinite(v) for v in (mean, lo, hi)):
        return "INCONCLUSIVE"
    if lo > -margin and hi < margin:
        return "EQUIVALENT"
    if mean >= margin and lo > 0:
        return "TWO-STAGE BETTER"
    if mean <= -margin and hi < 0:
        return "SINGLE-STAGE BETTER"
    return "INCONCLUSIVE"


# ── tables ───────────────────────────────────────────────────────────
def subjects_of(cases: Sequence[str]) -> Tuple[Dict[str, str], str]:
    """case -> subject, and how it was read. A case id of the form
    <subject>_<8 digits> carries the subject; any other case id is its own
    subject. Decided per case, so that two scans of one subject are seen also
    when other case ids have no date."""
    cases = [str(c) for c in cases]
    out, dated = {}, 0
    for c in cases:
        m = _SUBJECT_DATE.match(c)
        out[c] = m.group("subject") if m else c
        dated += bool(m)
    if cases and dated == len(cases):
        how = "case ids are <subject>_<date>"
    elif dated == 0:
        how = "case ids carry no <subject>_<date> part: the case is taken as the subject"
    else:
        how = (f"{dated} case ids are <subject>_<date>; the other {len(cases) - dated} carry no date "
               f"and are taken as their own subject")
    return out, how


def assert_one_scan_each(cases: Sequence[str], expect: Optional[int]) -> str:
    subj, how = subjects_of(sorted(set(cases)))
    by: Dict[str, List[str]] = {}
    for c, s in subj.items():
        by.setdefault(s, []).append(c)
    multi = {s: v for s, v in by.items() if len(v) > 1}
    if multi:
        raise ss.Stop(f"{len(multi)} subject(s) have more than one scan, e.g. "
                      f"{dict(list(multi.items())[:3])}: the unit 'subject = case' does not hold")
    if expect is not None and len(by) != expect:
        raise ss.Stop(f"{len(by)} test subjects, expected {expect} (--expect-subjects)")
    return f"{len(by)} subjects, one scan each ({how})"


def load_tables(paper_csv, single_csv, mode: Optional[str]):
    """-> (long table of the three arms, arm names, mode). Checks what must hold."""
    import pandas as pd
    arms = ss.paper_arms()
    first, cascade = arms["ARM_NNUNET"], arms["ARM_CASCADE"]
    paper = pd.read_csv(str(paper_csv), dtype={"case": str})
    single = pd.read_csv(str(single_csv), dtype={"case": str})
    for name, df in (("--paper-csv", paper), ("--single-stage-csv", single)):
        missing = [c for c in COLUMNS if c not in df.columns]
        if missing:
            raise ss.Stop(f"{name} has no column(s) {missing}")
    s_arms = sorted(single["arm"].astype(str).unique())
    if len(s_arms) != 1:
        raise ss.Stop(f"--single-stage-csv must hold exactly one arm, it holds {s_arms}")
    s_arm = s_arms[0]
    paper_arms = set(paper["arm"].astype(str).unique())
    if s_arm in paper_arms:
        raise ss.Stop(f"the paper's csv already holds arm {s_arm!r}: it must never be written into")
    if s_arm != ss.S_ARM:
        raise ss.Stop(f"--single-stage-csv holds arm {s_arm!r}, not {ss.S_ARM!r}")
    for a in (first, cascade):
        if a not in paper_arms:
            raise ss.Stop(f"the paper's csv has no arm {a!r} (it has {sorted(paper_arms)})")
    df = pd.concat([paper[paper["arm"].isin([first, cascade])], single], ignore_index=True)
    df = df.assign(case=df["case"].astype(str), step=df["step"].astype(int), arm=df["arm"].astype(str))
    modes = sorted(df["mode"].astype(str).unique())
    if mode is None:
        if len(modes) != 1:
            raise ss.Stop(f"the tables hold modes {modes}: name one with --mode")
        mode = modes[0]
    df = df[df["mode"].astype(str) == mode].reset_index(drop=True)
    if df.duplicated(["case", "arm", "step", "structure"]).any():
        raise ss.Stop("a (case, arm, step, structure) row appears twice")
    return df, {"first": first, "cascade": cascade, "single": s_arm}, mode


def structures_of(df) -> List[str]:
    metrics = ss.import_evaluation("metrics")
    have = set(df["structure"].astype(str).unique())
    if have != set(metrics.STRUCTURES):
        raise ss.Stop(f"structures in the tables {sorted(have)} are not {metrics.STRUCTURES}")
    return list(metrics.STRUCTURES)


def obs_table(df, arms: Sequence[str], value: str, structures: Sequence[str]):
    """One row per (case, step) that EVERY arm in ``arms`` has with all structures.
    Columns: (arm, structure) -> value. Also returns the slice spacing per row."""
    import pandas as pd
    sub = df[df["arm"].isin(list(arms))]
    cols = pd.MultiIndex.from_product([list(arms), list(structures)])
    wide = sub.set_index(["case", "step", "arm", "structure"])[value].unstack(["arm", "structure"])
    have = sub.assign(_one=1.0).set_index(["case", "step", "arm", "structure"])["_one"] \
        .unstack(["arm", "structure"])
    wide, have = wide.reindex(columns=cols), have.reindex(columns=cols)
    full = have.notna().all(axis=1)
    wide = wide[full]
    eff = sub.groupby(["case", "step"])["eff_res"].agg(["min", "max"])
    eff = eff.reindex(wide.index)
    if not np.allclose(eff["min"].to_numpy(float), eff["max"].to_numpy(float), atol=1e-9, equal_nan=True):
        raise ss.Stop("the arms disagree on eff_res for the same (case, step)")
    spacing = eff["min"].map(ss.slice_spacing)
    if spacing.isna().any():
        raise ss.Stop(f"{int(spacing.isna().sum())} (case, step) pair(s) have no eff_res (slice spacing)")
    return wide, spacing.astype(float)


def pairs_of(df, arm: str, structures: Sequence[str]) -> set:
    wide, _ = obs_table(df, [arm], "dice", structures)
    return set(wide.index)


STRATA = (
    ("above 3 mm", lambda s: s > ENDPOINT_MM),
    ("all observations", lambda s: s == s),
    ("3 < spacing <= 5 mm", lambda s: (s > ENDPOINT_MM) & (s <= UPPER_MM)),
    ("spacing <= 3 mm", lambda s: s <= ENDPOINT_MM),
)
STRATUM = dict(STRATA)


def subject_diff(wide, spacing, a: str, b: str, stratum: str, structure: Optional[str] = None):
    """Per subject: mean over its observations in the stratum of value(a) - value(b),
    the value being the unweighted mean over the structures (or one structure).
    -> (per-subject differences, per-subject mean of a, of b, pairs used)."""
    keep = STRATUM[stratum](spacing).to_numpy(bool)
    wa, wb = wide[a][keep], wide[b][keep]
    if structure is not None:
        da, db = wa[structure], wb[structure]
        diff = da - db
    else:
        diff = (wa - wb).mean(axis=1, skipna=True)      # structures missing in either arm are left out
        da, db = wa.where(wb.notna()).mean(axis=1, skipna=True), wb.where(wa.notna()).mean(axis=1, skipna=True)
    n_pairs = int(diff.notna().sum())
    by = lambda x: x.groupby(level="case").mean()       # noqa: E731  (NaN observations are skipped)
    return by(diff).dropna(), by(da), by(db), n_pairs


def line(tag: str, st: Dict, n_pairs: int, extra: str = "") -> str:
    def f(v):
        return f"{v:+.4f}" if math.isfinite(v) else "   n/a"
    p = st["wilcoxon_p"]
    return (f"  {tag:<24}{n_pairs:>5}{st['n']:>5}  {f(st['mean'])}  {f(st['median'])}  "
            f"[{f(st['ci_lo'])}, {f(st['ci_hi'])}]  "
            f"{(f'{p:.4g}' if math.isfinite(p) else 'n/a'):>9}  {st['n_above']:>3}/{st['n']:<3}{extra}")


HEAD = (f"  {'':<24}{'pairs':>5}{'subj':>5}  {'mean':>7}  {'median':>7}  {'95% bootstrap interval':<20}  "
        f"{'Wilcoxon p':>9}  {'above 0':>7}")


# ── the report ───────────────────────────────────────────────────────
def report(df, arm: Dict[str, str], mode: str, expect_subjects: Optional[int], sensitivity: bool,
           out=print) -> Dict:
    """Prints the comparison. Returns what the self-test checks."""
    structures = structures_of(df)
    N, B, S = arm["first"], arm["cascade"], arm["single"]
    pairs = {a: pairs_of(df, a, structures) for a in (N, B, S)}
    unit = assert_one_scan_each([c for c, _ in pairs[B]], expect_subjects)
    extra = sorted(pairs[S] - pairs[B])
    if extra:
        raise ss.Stop(f"{S!r} has {len(extra)} (case, step) pair(s) that {B!r} does not have, "
                      f"e.g. {extra[:3]}: it was not derived from the paper's index")
    wide_bs, sp_bs = obs_table(df, [B, S], "dice", structures)
    if wide_bs.isna().any().any():
        raise ss.Stop("a Dice value is missing (NaN) in the tables")
    n_subjects = len({c for c, _ in pairs[B]})
    b_sp = obs_table(df, [B], "dice", structures)[1]
    n_b_above = int((b_sp > ENDPOINT_MM).sum())
    subj_b_above = {c for (c, _), v in b_sp.items() if v > ENDPOINT_MM}

    out("=" * 100)
    out(f"Two-stage ({B!r}) against the single-stage control ({S!r})" + ("   [SENSITIVITY RUN]" if sensitivity else ""))
    out(f"  unit: the test subject (= case): {unit}")
    out(f"  observation: one (case, step), mode {mode!r}; macro Dice: unweighted mean of {', '.join(structures)}")
    out(f"  slice spacing: eff_res rounded to {ss.SLICE_SPACING_DECIMALS} decimals")
    out(f"  (case, step) pairs: {B!r} {len(pairs[B])}, {S!r} {len(pairs[S])}, {N!r} {len(pairs[N])}; "
        f"{B!r} and {S!r}: {len(pairs[B] & pairs[S])}; all three: {len(pairs[B] & pairs[S] & pairs[N])}")
    out(f"  bootstrap: {N_BOOT} resamples of subjects, seed {SEED}, percentile interval; "
        f"difference = first arm - second arm")

    # ── H2 ────────────────────────────────────────────────────────────
    d, ma, mb, n_pairs = subject_diff(wide_bs, sp_bs, B, S, "above 3 mm")
    st = paired_summary(d.to_numpy(float))
    out("-" * 100)
    out(f"H2  PRIMARY ENDPOINT: macro Dice, {B!r} - {S!r}, slice spacing above {ENDPOINT_MM:g} mm")
    out(f"    pairs used: {n_pairs} (case, step) from {st['n']} subjects")
    out(HEAD)
    out(line("primary endpoint", st, n_pairs))
    out(f"    subjects above zero: {st['n_above']}, below: {st['n_below']}, at zero: {st['n_zero']}")
    if st["n"]:
        out(f"    arm means over these subjects: {B!r} {ma.loc[d.index].mean():.4f}, "
            f"{S!r} {mb.loc[d.index].mean():.4f}")

    # ── H3 ────────────────────────────────────────────────────────────
    complete = pairs[S] == pairs[B]
    all_subjects = st["n"] == n_subjects and set(d.index) == subj_b_above and len(subj_b_above) == n_subjects
    out("-" * 100)
    result = {"primary": st, "n_pairs_primary": n_pairs, "complete": complete, "verdict": None,
              "interim": None, "pairs": {a: len(p) for a, p in pairs.items()}}
    if sensitivity:
        result["interim"] = "sensitivity"
        out(f"H3  NO VERDICT: this is a sensitivity run (another checkpoint than B's checkpoint rule). "
            f"{len(pairs[S])} of {len(pairs[B])} pairs.")
    elif not complete:
        result["interim"] = f"{len(pairs[S])} of {len(pairs[B])}"
        n_above_s = int((sp_bs > ENDPOINT_MM).sum())
        out(f"H3  INTERIM: {len(pairs[S])} of {len(pairs[B])} (case, step) pairs of {S!r} are present "
            f"({n_above_s} of the {n_b_above} with slice spacing above {ENDPOINT_MM:g} mm, "
            f"{st['n']} of {n_subjects} subjects). No verdict.")
    elif not all_subjects:
        result["interim"] = "subjects"
        out(f"H3  NO VERDICT: {st['n']} of {n_subjects} subjects have an observation with slice spacing "
            f"above {ENDPOINT_MM:g} mm; the endpoint is defined over all of them.")
    else:
        v = verdict(st["mean"], st["ci_lo"], st["ci_hi"])
        result["verdict"] = v
        out(f"H3  VERDICT (margin {MARGIN:g}): {v}")
        out(f"    mean {st['mean']:+.4f}, 95% interval [{st['ci_lo']:+.4f}, {st['ci_hi']:+.4f}], "
            f"all {len(pairs[B])} pairs of both arms present")
        out("    one training run per arm; run-to-run variation is not measured")

    # ── H4 ────────────────────────────────────────────────────────────
    out("-" * 100)
    out("H4  DESCRIBED, NO VERDICT")
    out(f"\n (a) macro Dice, {B!r} - {S!r}, by slice spacing")
    out(HEAD)
    for name in ("all observations", "3 < spacing <= 5 mm", "spacing <= 3 mm"):
        dd, _, _, npairs = subject_diff(wide_bs, sp_bs, B, S, name)
        out(line(name, paired_summary(dd.to_numpy(float)), npairs))

    out(f"\n (b) Dice per structure, {B!r} - {S!r}, slice spacing above {ENDPOINT_MM:g} mm")
    out(HEAD)
    result["per_structure"] = {}
    for s in structures:
        dd, _, _, npairs = subject_diff(wide_bs, sp_bs, B, S, "above 3 mm", structure=s)
        result["per_structure"][s] = paired_summary(dd.to_numpy(float))
        out(line(s, result["per_structure"][s], npairs))

    wide3, sp3 = obs_table(df, [N, B, S], "dice", structures)
    out(f"\n (c) {S!r} - {N!r} (macro Dice), and the share of the gain from {N!r} to {B!r} that {S!r} reaches")
    out(f"     pairs all three arms have: {len(wide3)}")
    out(HEAD)
    result["share"] = {}
    for name in ("above 3 mm", "all observations"):
        d_sn, _, _, npairs = subject_diff(wide3, sp3, S, N, name)
        d_bn, _, _, _ = subject_diff(wide3, sp3, B, N, name)
        out(line(f"{name}", paired_summary(d_sn.to_numpy(float)), npairs))
        common = d_sn.index.intersection(d_bn.index)
        rs = ratio_summary(d_sn.loc[common].to_numpy(float), d_bn.loc[common].to_numpy(float))
        result["share"][name] = rs
        if not math.isfinite(rs["ratio"]):
            out(f"       share: not defined (mean gain {N!r} -> {B!r} = {rs['mean_den']:+.4f}, not positive)")
        elif rs["n_den_not_positive"]:
            out(f"       share of the gain: {rs['ratio']:.3f} = {rs['mean_num']:+.4f} / {rs['mean_den']:+.4f}; "
                f"no interval: the gain is not positive in {rs['n_den_not_positive']} of {N_BOOT} resamples")
        else:
            out(f"       share of the gain: {rs['ratio']:.3f} = {rs['mean_num']:+.4f} / {rs['mean_den']:+.4f}, "
                f"95% interval [{rs['ci_lo']:.3f}, {rs['ci_hi']:.3f}] ({rs['n']} subjects)")

    out(f"\n (d) per-subject slope of macro Dice against slice spacing (Dice per mm; pairs all three arms have)")
    slopes = {}
    macro = {a: wide3[a].mean(axis=1) for a in (N, B, S)}
    for a in (N, B, S):
        vals = {}
        for case, g in macro[a].groupby(level="case"):
            x = sp3.loc[g.index].to_numpy(float)
            if len(np.unique(x)) >= 2:
                vals[case] = float(np.polyfit(x, g.to_numpy(float), 1)[0])
        slopes[a] = vals
    out(f"  {'':<24}{'subj':>5}  {'mean':>8}  {'median':>8}  95% bootstrap interval")
    for a in (N, B, S):
        v = np.asarray(list(slopes[a].values()), dtype=float)
        ps = paired_summary(v)
        out(f"  {a:<24}{ps['n']:>5}  {ps['mean']:>+8.4f}  {ps['median']:>+8.4f}  "
            f"[{ps['ci_lo']:+.4f}, {ps['ci_hi']:+.4f}]" if ps["n"] >= 2 else
            f"  {a:<24}{ps['n']:>5}  needs subjects with at least two slice spacings")
    both = sorted(set(slopes[B]) & set(slopes[S]))
    if len(both) >= 2:
        ps = paired_summary([slopes[B][c] - slopes[S][c] for c in both])
        out(f"     difference of the slopes, {B!r} - {S!r} (a slope nearer zero loses less Dice per mm):")
        out(HEAD)
        out(line("slope difference", ps, len(wide3)))
    result["slopes"] = {a: len(v) for a, v in slopes.items()}

    out(f"\n (e) ASSD and HD95 in mm (lower is better), {B!r} - {S!r}; unweighted mean over the structures")
    out("     for which the distance exists in both arms (a structure that is empty in a mask has none)")
    out(HEAD)
    for metric in ("assd", "hd95"):
        wm, spm = obs_table(df, [B, S], metric, structures)
        undefined = int((wm[B].isna() | wm[S].isna()).to_numpy().sum())
        for name in ("above 3 mm", "all observations"):
            dd, _, _, npairs = subject_diff(wm, spm, B, S, name)
            out(line(f"{metric.upper()} {name}", paired_summary(dd.to_numpy(float)), npairs))
        out(f"       {metric.upper()}: {undefined} (case, step, structure) entries without a distance in one arm")

    out(f"\n (f) signed volume error in % per structure (100 x (predicted - manual) / manual); "
        f"slice spacing above {ENDPOINT_MM:g} mm")
    wv, spv = obs_table(df, [N, B, S], "signed_pct", structures)
    out(f"     pairs all three arms have: {len(wv)}")
    out(f"  {'':<14}{'subj':>5}  {N[:14]:>14}  {B[:14]:>14}  {S[:14]:>14}   {(B + ' - ' + S)[:30]}: mean [95% interval]")
    for s in structures:
        dd, mb_, ms_, _ = subject_diff(wv, spv, B, S, "above 3 mm", structure=s)
        _, _, mn_, _ = subject_diff(wv, spv, B, N, "above 3 mm", structure=s)
        ps = paired_summary(dd.to_numpy(float))
        out(f"  {s:<14}{ps['n']:>5}  {mn_.mean():>+14.2f}  {mb_.mean():>+14.2f}  {ms_.mean():>+14.2f}   "
            f"{ps['mean']:+.2f} [{ps['ci_lo']:+.2f}, {ps['ci_hi']:+.2f}]")

    out(f"\n (g) volume CoV in % across a subject's steps (aggregate.stability_table), per structure;")
    out(f"     steps all three arms have; subjects with at least two such steps")
    aggregate = ss.import_evaluation("aggregate")
    common3 = wide3.index
    sub = df.set_index(["case", "step"])
    sub = sub[sub.index.isin(common3)].reset_index()
    cov_detail, _, _ = aggregate.stability_table(sub, mode)
    cov: Dict[Tuple[str, str], Dict[str, float]] = {}
    for r in cov_detail:
        if r["n_steps"] >= 2:
            cov.setdefault((r["arm"], r["structure"]), {})[str(r["case"])] = float(r["cov_pct"])
    result["cov_subjects"] = len(cov.get((B, structures[0]), {}))
    if not result["cov_subjects"]:
        out("     no subject has two steps in all three arms yet: not computed")
    else:
        out(f"  {'':<14}{'subj':>5}  {N[:14]:>14}  {B[:14]:>14}  {S[:14]:>14}   {(B + ' - ' + S)[:30]}: mean [95% interval]")
        for s in structures:
            cb, cs, cn = cov.get((B, s), {}), cov.get((S, s), {}), cov.get((N, s), {})
            both = sorted(set(cb) & set(cs))
            ps = paired_summary([cb[c] - cs[c] for c in both])
            mean = lambda dct: float(np.nanmean(list(dct.values()))) if dct else float("nan")  # noqa: E731
            out(f"  {s:<14}{ps['n']:>5}  {mean(cn):>14.2f}  {mean(cb):>14.2f}  {mean(cs):>14.2f}   "
                f"{ps['mean']:+.2f} [{ps['ci_lo']:+.2f}, {ps['ci_hi']:+.2f}]")
    out("=" * 100)
    return result


def beside(df_rule, df_other, arm: Dict[str, str], out=print) -> Dict:
    """F3: the run with another checkpoint BESIDE the run with B's checkpoint
    rule, on the (case, step) pairs both D1 runs have. Described, no verdict."""
    import pandas as pd
    structures = structures_of(df_rule)
    B, S = arm["cascade"], arm["single"]
    S2 = S + " [other checkpoint]"
    other = df_other[df_other["arm"] == S].assign(arm=S2)
    both = pd.concat([df_rule[df_rule["arm"].isin([B, S])], other], ignore_index=True)
    wide, sp = obs_table(both, [B, S, S2], "dice", structures)
    n_rule, n_other = len(pairs_of(df_rule, S, structures)), len(pairs_of(df_other, S, structures))
    out("-" * 100)
    out(f"F3  SENSITIVITY BESIDE F2: macro Dice, slice spacing above {ENDPOINT_MM:g} mm, on the pairs both D1 "
        f"runs have")
    out(f"    D1 with B's checkpoint rule: {n_rule} pairs; D1 with the other checkpoint: {n_other}; both: {len(wide)}")
    out(HEAD)
    res = {"n_common": int(len(wide))}
    for key, tag, a, b in (("rule", "F2: B - D1 (rule)", B, S), ("other", "F3: B - D1 (other)", B, S2),
                           ("d1", "D1 (other) - D1 (rule)", S2, S)):
        d, _, _, n = subject_diff(wide, sp, a, b, "above 3 mm")
        res[key] = paired_summary(d.to_numpy(float))
        out(line(tag, res[key], n))
    out(f"    B = {B!r}; D1 = {S!r}; 'rule' = D1's checkpoint of B's checkpoint rule, 'other' = this run's.")
    out("    No verdict is drawn from this block: the verdict of H3 uses B's checkpoint rule and all pairs.")
    return res


def rule_csv_of(single_stage_csv) -> Optional[Path]:
    """The table of the run with B's checkpoint rule that belongs to a
    sensitivity table: the same file name without its __checkpoint_* part."""
    p = Path(single_stage_csv)
    if not _SENSITIVITY_NAME.search(p.stem):
        return None
    return p.with_name(_SENSITIVITY_NAME.sub("", p.stem) + p.suffix)


def resolve_run(args) -> None:
    """--fold / --selection [/ --chk]: the two tables of that D1 test run, from the
    inventory record and ss.run_names (the one place that names D1's files). The
    paper's table must still be the file the inventory looked at."""
    inv = ss.load_inventory(Path(args.inventory))
    ss.check_pins(inv, whats=("paper_metrics_csv",))
    rule = ss.load_checkpoint_rule()["checkpoint_rule"]
    names = ss.run_names(args.fold, args.selection, args.chk, rule, inv["paper"]["metrics_csv"])
    args.paper_csv = str(inv["paper"]["metrics_csv"])
    args.single_stage_csv = str(names["S_METRICS_CSV"])
    args.sensitivity = bool(args.sensitivity or names["S_SENSITIVITY"] == "1")
    if not Path(args.single_stage_csv).is_file():
        raise ss.Stop(f"no table of this run yet: {args.single_stage_csv}\n"
                      f"      it is written by nnunet-c/run_eval_single_stage.sh {args.fold} {args.selection}")


def run(args) -> int:
    df, arm, mode = load_tables(args.paper_csv, args.single_stage_csv, args.mode)
    sensitivity = bool(args.sensitivity or _SENSITIVITY_NAME.search(Path(args.single_stage_csv).stem))
    print(f"paper table:   {args.paper_csv}")
    print(f"single-stage:  {args.single_stage_csv}")
    report(df, arm, mode, args.expect_subjects, sensitivity)
    if sensitivity:
        rule_csv = Path(args.beside) if args.beside else rule_csv_of(args.single_stage_csv)
        if rule_csv is None:
            print("F3: no table to put beside (name the run with B's checkpoint rule with --beside).")
        elif not rule_csv.is_file():
            print(f"F3: the table of the run with B's checkpoint rule is not there: {rule_csv}")
        elif rule_csv.resolve() == Path(args.single_stage_csv).resolve():
            raise ss.Stop("--beside names the sensitivity table itself")
        else:
            df_rule, arm_rule, mode_rule = load_tables(args.paper_csv, rule_csv, mode)
            print(f"beside (F2):   {rule_csv}")
            beside(df_rule, df, arm, out=print)
            print("=" * 100)
    return 0


# ── self-test: synthetic tables ──────────────────────────────────────
def _tables(diffs: Sequence[float], seed: int = 0, steps=(2, 3, 6, 9), gain: float = 0.05,
            dated_ids: bool = True):
    """Synthetic metrics tables for len(diffs) subjects. Subject i's macro Dice
    difference 'Cascade UNet' - 'Single-stage' is diffs[i] at every step."""
    import pandas as pd
    metrics = ss.import_evaluation("metrics")
    arms = ss.paper_arms()
    rng = np.random.default_rng(seed)
    rows = []
    for i, dlt in enumerate(diffs):
        case = f"{10000 + i}_2033{(i % 12) + 1:02d}15" if dated_ids else f"atlas{i:03d}"
        dz = 0.5 + 0.02 * (i % 6)                       # native slice thickness: 0.50 .. 0.60 mm
        for step in steps:
            eff = dz * step
            base = 0.90 - 0.012 * eff + rng.normal(0, 0.01)
            for k, s in enumerate(metrics.STRUCTURES):
                off = (-0.03, -0.06, 0.02, 0.04)[k]
                vg = 1000.0 * (k + 1)
                for a, val in ((arms["ARM_NNUNET"], base - gain + off), (arms["ARM_CASCADE"], base + off),
                               ("Proposed", base + 0.01 + off), (ss.S_ARM, base - dlt + off)):
                    vp = vg * (1.0 + 0.01 * (k - 1) + (0.02 if a == ss.S_ARM else 0.0) + 0.004 * step)
                    rows.append({"case": case, "arm": a, "step": step, "mode": "thick", "eff_res": eff,
                                 "structure": s, "dice": val, "vol_pred": vp, "vol_gt": vg,
                                 "assd": 0.5 + (1.0 - val), "hd95": 2.0 + 5 * (1.0 - val), "nsd": val,
                                 "signed_pct": 100.0 * (vp - vg) / vg})
    df = pd.DataFrame(rows)
    return df[df["arm"] != ss.S_ARM].reset_index(drop=True), df[df["arm"] == ss.S_ARM].reset_index(drop=True)


def _run_synthetic(paper, single, expect=EXPECT_SUBJECTS, sensitivity=False, quiet=True) -> Dict:
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p, s = Path(d) / "metrics_long.csv", Path(d) / "metrics_long_single_stage_fold0_all.csv"
        paper.to_csv(p, index=False)
        single.to_csv(s, index=False)
        df, arm, mode = load_tables(p, s, None)
    sink = (lambda *_a, **_k: None) if quiet else print
    return report(df, arm, mode, expect, sensitivity, out=sink)


def _selftest() -> int:
    import tempfile
    print("  (the STOP lines below are the refusals being tested)")
    rng = np.random.default_rng(7)

    # the decision rule itself, at its edges
    assert verdict(0.0, -0.009, 0.009) == "EQUIVALENT"
    assert verdict(0.0, -0.010, 0.009) == "INCONCLUSIVE"          # the interval must be INSIDE (-0.01, +0.01)
    assert verdict(0.004, 0.001, 0.0099) == "EQUIVALENT"          # above zero, but inside the margin
    assert verdict(0.010, 0.001, 0.020) == "TWO-STAGE BETTER"
    assert verdict(0.0099, 0.001, 0.020) == "INCONCLUSIVE"        # mean below the margin
    assert verdict(0.020, -0.001, 0.040) == "INCONCLUSIVE"        # interval reaches zero
    assert verdict(0.020, 0.0, 0.040) == "INCONCLUSIVE"           # "above 0" is strict
    assert verdict(-0.010, -0.020, -0.001) == "SINGLE-STAGE BETTER"
    assert verdict(-0.020, -0.040, 0.001) == "INCONCLUSIVE"
    assert verdict(float("nan"), 0.0, 0.0) == "INCONCLUSIVE"
    print("  ok    decision rule at its edges: the interval must lie inside (-0.01, +0.01) for EQUIVALENT; "
          "'better' needs |mean| >= 0.01 and an interval that excludes 0")

    # arithmetic of the endpoint on a table small enough to do by hand
    import pandas as pd
    metrics = ss.import_evaluation("metrics")
    arms = ss.paper_arms()
    N, B = arms["ARM_NNUNET"], arms["ARM_CASCADE"]
    rows = []

    def add(case, step, eff, arm, dice4):
        for s, v in zip(metrics.STRUCTURES, dice4):
            rows.append({"case": case, "arm": arm, "step": step, "mode": "thick", "eff_res": eff,
                         "structure": s, "dice": v, "vol_pred": 1.0, "vol_gt": 1.0, "assd": 1.0,
                         "hd95": 1.0, "nsd": 1.0, "signed_pct": 0.0})
    # subject P: steps 3 (1.8 mm), 6 (3.6 mm), 9 (5.4 mm); subject Q: steps 5 (3.0004 mm -> 3.000), 6 (3.6 mm)
    add("P_20330101", 3, 1.8, B, (0.9, 0.9, 0.9, 0.9));   add("P_20330101", 3, 1.8, ss.S_ARM, (0.5, 0.5, 0.5, 0.5))
    add("P_20330101", 6, 3.6, B, (0.8, 0.6, 0.9, 0.7));   add("P_20330101", 6, 3.6, ss.S_ARM, (0.7, 0.6, 0.9, 0.6))
    add("P_20330101", 9, 5.4, B, (0.7, 0.5, 0.8, 0.6));   add("P_20330101", 9, 5.4, ss.S_ARM, (0.6, 0.5, 0.7, 0.6))
    add("Q_20330202", 5, 3.0004, B, (0.9, 0.9, 0.9, 0.9)); add("Q_20330202", 5, 3.0004, ss.S_ARM, (0.1, 0.1, 0.1, 0.1))
    add("Q_20330202", 6, 3.6, B, (0.8, 0.8, 0.8, 0.8));   add("Q_20330202", 6, 3.6, ss.S_ARM, (0.9, 0.9, 0.9, 0.9))
    for r in list(rows):
        if r["arm"] == B:
            rows.append(dict(r, arm=N, dice=r["dice"] - 0.1))
    df = pd.DataFrame(rows)
    wide, sp = obs_table(df, [B, ss.S_ARM], "dice", list(metrics.STRUCTURES))
    d, _, _, n_pairs = subject_diff(wide, sp, B, ss.S_ARM, "above 3 mm")
    # P: step 6 -> 0.75 - 0.70 = 0.05; step 9 -> 0.65 - 0.60 = 0.05; mean 0.05. (step 3 is 1.8 mm: not in)
    # Q: step 6 -> 0.80 - 0.90 = -0.10. (step 5 is 3.0004 -> 3.000 mm: NOT above 3 mm)
    assert n_pairs == 3 and abs(d["P_20330101"] - 0.05) < 1e-12 and abs(d["Q_20330202"] + 0.10) < 1e-12, d
    d_all, _, _, n_all = subject_diff(wide, sp, B, ss.S_ARM, "all observations")
    assert n_all == 5 and abs(d_all["P_20330101"] - (0.4 + 0.05 + 0.05) / 3) < 1e-12
    assert abs(d_all["Q_20330202"] - (0.8 - 0.1) / 2) < 1e-12
    d_low, _, _, n_low = subject_diff(wide, sp, B, ss.S_ARM, "spacing <= 3 mm")
    assert n_low == 2 and abs(d_low["Q_20330202"] - 0.8) < 1e-12
    d_mid, _, _, n_mid = subject_diff(wide, sp, B, ss.S_ARM, "3 < spacing <= 5 mm")
    assert n_mid == 2 and abs(d_mid["P_20330101"] - 0.05) < 1e-12        # 5.4 mm is not in 3-5 mm
    st = paired_summary(d.to_numpy(float))
    assert abs(st["mean"] + 0.025) < 1e-12 and abs(st["median"] + 0.025) < 1e-12 and st["n_above"] == 1
    print("  ok    endpoint by hand: macro Dice = mean of the 4 structures; per subject the mean over its "
          "observations above 3 mm (3.0004 mm rounds to 3.000 and is not above); 2 subjects -> +0.05, -0.10")

    # the statistics
    dd = rng.normal(0.02, 0.01, 25)
    st = paired_summary(dd)
    assert st["n"] == 25 and st["ci_lo"] < st["mean"] < st["ci_hi"] and st["n_above"] == int((dd > 0).sum())
    assert paired_summary(dd) == st, "not deterministic"
    idx = bootstrap_indices(25)
    assert idx.shape == (N_BOOT, 25) and idx.min() == 0 and idx.max() == 24
    lo, hi = np.percentile(dd[idx].mean(axis=1), [2.5, 97.5])
    assert abs(st["ci_lo"] - lo) < 1e-15 and abs(st["ci_hi"] - hi) < 1e-15
    assert paired_summary(np.zeros(5))["wilcoxon_p"] == 1.0
    assert paired_summary([0.01])["n"] == 1 and math.isnan(paired_summary([0.01])["ci_lo"])
    note = ""
    try:                                     # the FOV experiment's function, where it can be imported
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "_fov_stats", REPO_ROOT / "nnunet-c" / "diagnostics" / "fov_completion_stats.py")
        fov = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fov)
        ref = fov.paired_test(dd, n_boot=N_BOOT, seed=SEED)
        assert abs(ref["ci_lo"] - st["ci_lo"]) < 1e-15 and abs(ref["ci_hi"] - st["ci_hi"]) < 1e-15
        assert abs(ref["wilcoxon_p"] - st["wilcoxon_p"]) < 1e-15 and abs(ref["mean"] - st["mean"]) < 1e-15
        note = "; same interval and p as nnunet-c/diagnostics/fov_completion_stats.paired_test"
    except Exception as e:  # noqa: BLE001
        note = f"; cross-check with fov_completion_stats skipped ({type(e).__name__})"
    print(f"  ok    statistics: {N_BOOT} resamples of subjects, seed {SEED}, percentile interval, "
          f"deterministic{note}")
    rs = ratio_summary([0.03] * 10, [0.05] * 10)
    assert abs(rs["ratio"] - 0.6) < 1e-12 and abs(rs["ci_lo"] - 0.6) < 1e-12 and rs["n_den_not_positive"] == 0
    rs0 = ratio_summary(rng.normal(0.0, 0.01, 10), rng.normal(0.0, 0.01, 10))
    assert rs0["n_den_not_positive"] > 0 and math.isnan(rs0["ci_lo"])
    print("  ok    share of the gain: ratio of the subject means with its interval; no interval when the "
          "gain is not positive in a resample")

    # each verdict, on synthetic tables of 25 subjects x 4 steps
    # planted per-subject differences (fixed numbers, so the expected verdict is not left to a draw)
    cases = (("EQUIVALENT", np.linspace(-0.004, 0.006, 25)),                 # mean +0.001, narrow
             ("TWO-STAGE BETTER", np.linspace(0.015, 0.045, 25)),            # mean +0.030
             ("SINGLE-STAGE BETTER", np.linspace(-0.045, -0.015, 25)),       # mean -0.030
             ("INCONCLUSIVE", np.linspace(-0.012, 0.028, 25)),               # mean +0.008, interval crosses +0.01
             ("INCONCLUSIVE", np.r_[np.linspace(-0.004, 0.004, 22), [0.35, 0.30, -0.20]]))  # mean +0.018, interval through 0
    for want, diffs in cases:
        paper, single = _tables(diffs)
        r = _run_synthetic(paper, single)
        assert r["complete"] and r["interim"] is None, r["interim"]
        assert r["verdict"] == want, (want, r["verdict"], r["primary"])
        assert abs(r["primary"]["mean"] - float(np.mean(diffs))) < 1e-9, "the endpoint is not the planted difference"
        assert r["pairs"] == {N: 100, B: 100, ss.S_ARM: 100} and r["n_pairs_primary"] > 0
        p = r["primary"]
        print(f"  ok    {want:<20} mean {p['mean']:+.4f}  interval [{p['ci_lo']:+.4f}, {p['ci_hi']:+.4f}]  "
              f"p {p['wilcoxon_p']:.3g}  above zero {p['n_above']}/{p['n']}")

    # INTERIM: only the subset is there (one pair per subject) -> numbers, no verdict
    paper, single = _tables(np.linspace(0.015, 0.045, 25))
    sp_all = single["eff_res"].map(ss.slice_spacing)
    above = single[sp_all > ENDPOINT_MM]
    pick = above.groupby("case")["eff_res"].transform("min") == above["eff_res"]
    subset = above[pick]                      # per subject the smallest slice spacing above 3 mm (part D2)
    assert subset.groupby("case")["step"].nunique().eq(1).all() and subset["case"].nunique() == 25
    r = _run_synthetic(paper, subset)
    assert r["verdict"] is None and r["interim"] == "25 of 100" and r["primary"]["n"] == 25
    assert r["cov_subjects"] == 0
    print(f"  ok    INTERIM: 25 of 100 pairs present -> endpoint printed (mean {r['primary']['mean']:+.4f}), "
          f"no verdict; CoV not computed from one step per subject")

    # an arm with a missing pair
    one = (single["case"] == single["case"].iloc[0]) & (single["step"] == 9)
    r = _run_synthetic(paper, single[~one])
    assert r["verdict"] is None and r["interim"] == "99 of 100"
    ids = sorted(set(paper["case"]))
    # subject 1 has two observations above 3 mm (steps 6 and 9); subject 0 only one (step 9: 4.5 mm)
    hole = (paper["arm"] == N) & (paper["case"] == ids[1]) & (paper["step"] == 9)
    r = _run_synthetic(paper[~hole], single)
    assert r["verdict"] == "TWO-STAGE BETTER" and r["pairs"][N] == 99 and r["share"]["above 3 mm"]["n"] == 25
    hole0 = (paper["arm"] == N) & (paper["case"] == ids[0]) & (paper["step"] == 9)
    r = _run_synthetic(paper[~hole0], single)
    assert r["verdict"] == "TWO-STAGE BETTER" and r["share"]["above 3 mm"]["n"] == 24 \
        and r["share"]["all observations"]["n"] == 25
    part = hole & (paper["structure"] == "Fat")
    r = _run_synthetic(paper[~part], single)
    assert r["pairs"][N] == 99, "a pair with a structure missing was counted"
    print("  ok    a missing pair: in 'Single-stage' -> INTERIM (99 of 100), no verdict; in 'nnUNet' -> the "
          "verdict stands and the three-arm comparisons use the 99 pairs all arms have (24 subjects above "
          "3 mm when it was a subject's only such pair); a pair with one structure missing counts as missing")

    # sensitivity run: never a verdict
    r = _run_synthetic(paper, single, sensitivity=True)
    assert r["verdict"] is None and r["interim"] == "sensitivity"
    assert _SENSITIVITY_NAME.search("metrics_long_single_stage_fold0_subset__checkpoint_final")
    assert not _SENSITIVITY_NAME.search("metrics_long_single_stage_fold0_all")
    print("  ok    a sensitivity run (another checkpoint) prints no verdict; it is recognised by --sensitivity "
          "or by its file name")
    # F3 beside F2: the other checkpoint is 0.004 worse for every subject, and only the subset is there
    S = ss.S_ARM
    sub_keys = set(zip(single["case"], single["step"]))
    sub_keys = {(c, s) for c, s in sub_keys if s == 9}                 # one volume per subject, above 3 mm
    pick = lambda df_: df_[[(c, s) in sub_keys for c, s in zip(df_["case"], df_["step"])]]   # noqa: E731
    rule_sub = pick(single).reset_index(drop=True)
    other_sub = rule_sub.assign(dice=rule_sub["dice"] - 0.004)
    with tempfile.TemporaryDirectory() as d_:
        pp = Path(d_) / "metrics_long.csv"
        paper.to_csv(pp, index=False)
        f_rule, f_other = Path(d_) / "m_fold0_subset.csv", Path(d_) / "m_fold0_subset__checkpoint_final.csv"
        rule_sub.to_csv(f_rule, index=False)
        other_sub.to_csv(f_other, index=False)
        assert rule_csv_of(f_other) == f_rule and rule_csv_of(f_rule) is None
        df_r, arm_r, mode_r = load_tables(pp, f_rule, None)
        df_o, _, _ = load_tables(pp, f_other, None)
    bz = beside(df_r, df_o, arm_r, out=lambda *_a, **_k: None)
    assert bz["n_common"] == 25 and bz["rule"]["n"] == 25
    assert abs(bz["other"]["mean"] - bz["rule"]["mean"] - 0.004) < 1e-9
    assert abs(bz["d1"]["mean"] + 0.004) < 1e-9 and bz["d1"]["n_above"] == 0
    print("  ok    F3 beside F2: on the 25 pairs both D1 runs have, a checkpoint that is 0.004 worse shows as "
          "+0.004 in 'B - D1' and as -0.004 in 'D1 (other) - D1 (rule)'")

    # the unit
    assert "25 subjects" in assert_one_scan_each(sorted(set(paper["case"])), 25)
    mixed = assert_one_scan_each(["10000_20330115", "10001_20330115", "atlas_orbit0001_ubMask"], 3)
    assert "2 case ids are <subject>_<date>; the other 1" in mixed, mixed
    for bad, why in (
        (lambda: assert_one_scan_each(["10000_20330115", "10000_20340115", "10001_20330115"], None),
         "two scans of one subject"),
        (lambda: assert_one_scan_each(["10000_20330115", "10000_20340115", "atlas_orbit0001_ubMask"], None),
         "two scans of one subject among case ids of both forms"),
        (lambda: assert_one_scan_each(sorted(set(paper["case"])), 24), "another number of subjects"),
        (lambda: _run_synthetic(pd.concat([paper, single]), single), "the paper's csv holding the new arm"),
        (lambda: _run_synthetic(paper, pd.concat([single, paper[paper["arm"] == B]])), "two arms in the new csv"),
        (lambda: _run_synthetic(paper[paper["arm"] != B], single), "no 'Cascade UNet' in the paper's csv"),
        (lambda: _run_synthetic(paper[~((paper["arm"] == B) & (paper["step"] == 9))], single),
         "a single-stage pair the paper's arm lacks"),
    ):
        try:
            bad()
            raise AssertionError(f"accepted: {why}")
        except SystemExit:
            pass
    p2, s2 = _tables(np.linspace(0.015, 0.045, 25), dated_ids=False)
    assert _run_synthetic(p2, s2)["verdict"] == "TWO-STAGE BETTER"
    print("  ok    stops: two scans of one subject, another number of subjects, the new arm inside the paper's "
          "csv, two arms in the new csv, a missing paper arm, a single-stage pair the paper's arm lacks")

    print("\n  --- the report as it prints, for one synthetic table (TWO-STAGE BETTER planted) ---")
    paper, single = _tables(np.linspace(0.015, 0.045, 25))
    _run_synthetic(paper, single, quiet=False)
    print("SINGLE-STAGE SUMMARY SELF-TEST PASSED")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", default=None, help="with --selection: take both tables of that D1 test "
                                                 "run from the inventory record (no path to type)")
    ap.add_argument("--selection", default=None, choices=ss.SELECTIONS)
    ap.add_argument("--chk", default=None, help="with --fold/--selection: the checkpoint of a "
                                                "sensitivity run (default: B's checkpoint rule)")
    ap.add_argument("--inventory", default=str(ss.INVENTORY_JSON))
    ap.add_argument("--paper-csv", help="the paper's metrics_long.csv (read only)")
    ap.add_argument("--single-stage-csv", help="the new csv of arm 'Single-stage'")
    ap.add_argument("--mode", default=None, help="sweep mode (default: the only one in the tables)")
    ap.add_argument("--expect-subjects", type=int, default=EXPECT_SUBJECTS,
                    help=f"number of test subjects that is asserted (default {EXPECT_SUBJECTS})")
    ap.add_argument("--beside", default=None,
                    help="for a sensitivity table: the table of the run with B's checkpoint rule to "
                         "print beside it (default: the same file name without __checkpoint_*)")
    ap.add_argument("--sensitivity", action="store_true",
                    help="the csv comes from another checkpoint than B's checkpoint rule: no verdict")
    ap.add_argument("--self-test", action="store_true")
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    if args.self_test:
        return _selftest()
    if args.fold is not None or args.selection is not None:
        if args.fold is None or args.selection is None:
            ap.error("--fold and --selection go together")
        if args.paper_csv or args.single_stage_csv:
            ap.error("give either --fold/--selection or the two csv paths, not both")
        resolve_run(args)
    elif not args.paper_csv or not args.single_stage_csv:
        ap.error("--fold and --selection, or --paper-csv and --single-stage-csv, are required")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
