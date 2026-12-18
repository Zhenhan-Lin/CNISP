#!/usr/bin/env python3
"""Readouts of the single-stage control arm (Task D1, part F). They print; they
write nothing and start no inference.

    training   F1, after the training: for B and for D1 the EMA pseudo Dice from
               the training logs (best value and its epoch, value at the last
               epoch) and the Dice per class of validation/summary.json, side by
               side; whether D1's checkpoint_best.pth and checkpoint_final.pth
               hold the same weights; and the debug.json of the D1 training
               against B's, key by key (as the smoke test did for its scratch run).

    dice       F2, after run_eval_single_stage.sh: D1's rows of eval_S_fold<fold>.csv
               beside B's rows for the same (case, step) pairs (same evaluation
               code, same restricted map), and whether B's rows equal the ones in
               B's stored eval CSV.

    python3 nnunet-c/diagnostics/single_stage_readout.py training --fold 0
    python3 nnunet-c/diagnostics/single_stage_readout.py dice --fold 0 --selection subset
    python3 nnunet-c/diagnostics/single_stage_readout.py --self-test

Nothing here is a verdict. The comparison and its decision rule are
simulation/evaluation/single_stage_summary.py.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import single_stage as ss  # noqa: E402

BEST, FINAL = "checkpoint_best.pth", "checkpoint_final.pth"


# ── pure parts ───────────────────────────────────────────────────────
def read_logs_each(fold_dir: Path) -> Tuple[List[str], List[Dict]]:
    """All training logs of a fold folder, oldest first (by the time in their name)."""
    logs = sorted((p for p in Path(fold_dir).glob("training_log_*.txt") if ss.log_name_time(p.name)),
                  key=lambda p: ss.log_name_time(p.name))
    return [p.name for p in logs], [ss.parse_training_log(p.read_text(errors="replace")) for p in logs]


def read_logs(fold_dir: Path) -> Tuple[List[str], Dict]:
    """The same, merged into one run."""
    names, each = read_logs_each(fold_dir)
    return names, ss.merge_logs(each)


def starts_lines(names: Sequence[str], each: Sequence[Dict]) -> List[str]:
    """One line per start after the first: where that log continued."""
    out = []
    for name, p in list(zip(names, each))[1:]:
        e = p.get("first_epoch")
        out.append(f"{name}: " + (f"continues at epoch {e}" if e is not None
                                  else "starts no epoch (e.g. a validation-only start)"))
    return out


def ema_table(parsed: Dict) -> Dict:
    """What F1 prints for one run, from its (merged) training logs."""
    e = ss.ema_summary(parsed)
    ema = parsed["ema_recomputed"]
    fin = [(v, parsed["epochs"][i]) for i, v in enumerate(ema) if v == v]
    best_re = max(fin, key=lambda t: (t[0], -t[1])) if fin else (None, None)
    gaps = [b for a, b in zip(parsed["epochs"], parsed["epochs"][1:]) if b != a + 1]
    return {
        "epochs_logged": e["n_epochs_logged"], "last_epoch": e["last_epoch"],
        "best_ema": e["best_ema_logged"], "best_ema_epoch": e["best_ema_epoch"],
        "best_ema_recomputed": best_re[0], "best_ema_recomputed_epoch": best_re[1],
        "ema_last": e["ema_last_recomputed"],
        "finished": parsed["done_ts"] is not None, "split": parsed["split"],
        "contiguous": not gaps and (not parsed["epochs"] or parsed["epochs"][0] == 0),
    }


def dice_per_class(summary: Dict) -> Tuple[Dict[str, float], Optional[float], int]:
    """validation/summary.json -> ({label id: mean Dice}, foreground mean, n cases)."""
    per = {str(k): float(v["Dice"]) for k, v in summary.get("mean", {}).items()}
    fg = summary.get("foreground_mean", {}).get("Dice")
    return per, (None if fg is None else float(fg)), len(summary.get("metric_per_case", []))


def read_eval_csv(path) -> Tuple[List[str], Dict[str, Dict[str, str]]]:
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        rows = {row["case_id"]: row for row in r}
        return list(r.fieldnames or []), rows


def side_by_side(s_rows: Dict[str, Dict], b_rows: Dict[str, Dict], dice_cols: Sequence[str],
                 spacing_of: Dict[str, float]) -> List[Dict]:
    """One line per (case, step) pair that BOTH tables have; B, D1 and B - D1."""
    out = []
    for cid in sorted(set(s_rows) & set(b_rows)):
        s, b = s_rows[cid], b_rows[cid]
        e = {"case_id": cid, "source_id": s.get("source_id"), "step": int(float(s["step"])),
             "slice_spacing": spacing_of.get(cid)}
        for c in dice_cols:
            e[f"b_{c}"], e[f"s_{c}"] = float(b[c]), float(s[c])
            e[f"d_{c}"] = float(b[c]) - float(s[c])
        out.append(e)
    return out


def compare_stored(b_new: Dict[str, Dict], b_stored: Dict[str, Dict], dice_cols: Sequence[str],
                   tol: float = 1e-5) -> Tuple[int, List[str]]:
    """B's recomputed rows against the rows of B's stored eval CSV (same pairs)."""
    common = sorted(set(b_new) & set(b_stored))
    diffs = []
    for cid in common:
        for c in dice_cols:
            if c not in b_stored[cid]:
                diffs.append(f"{cid}: stored CSV has no column {c}")
                continue
            a, b = float(b_new[cid][c]), float(b_stored[cid][c])
            if not (abs(a - b) <= tol or (math.isnan(a) and math.isnan(b))):
                diffs.append(f"{cid} {c}: recomputed {a:.5f}, stored {b:.5f}")
    return len(common), diffs


def _fmt(v, nd=4, w=10) -> str:
    return f"{'-':>{w}}" if v is None else (f"{v:>{w}d}" if isinstance(v, int) else f"{v:>{w}.{nd}f}")


# ── F1 ───────────────────────────────────────────────────────────────
def run_training(args) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(ss.NNUNET_C / "scripts"))
    import single_stage_env as sse
    import single_stage_inventory as inventory
    import smoke_single_stage as smoke

    inv_path = Path(args.inventory)
    inv = ss.load_inventory(inv_path)
    env = ss.corrector_env(ss.B_CONTROL, args.config)
    sse.check_identity(inv, env)
    b = inv["b_run"]
    if str(args.fold) != str(b["fold"]):
        raise ss.Stop(f"fold {args.fold} is not the fold B was trained on ({b['fold']})")
    b_fold, s_fold = Path(b["fold_dir"]), ss.s_model_dir(env) / f"fold_{b['fold']}"
    if not s_fold.is_dir():
        raise ss.Stop(f"no D1 training at {s_fold}")
    name_of = {str(v): k for k, v in ss.nnunet_labels().items()}
    problems: List[str] = []

    print("=" * 78)
    print("F1  After training: B (U-CRC) and D1 (single-stage), no new inference")
    print("=" * 78)
    print(f"  B : {b_fold}")
    print(f"  D1: {s_fold}")

    print("\n-- 1  EMA pseudo Dice, from the training logs " + "-" * 32)
    tabs, log_names, log_each = {}, {}, {}
    for tag, d in (("B", b_fold), ("D1", s_fold)):
        log_names[tag], log_each[tag] = read_logs_each(d)
        tabs[tag] = ema_table(ss.merge_logs(log_each[tag]))
        print(f"  {tag:<2} logs: {', '.join(log_names[tag]) if log_names[tag] else 'NONE'}")
        if len(log_names[tag]) > 1:
            print(f"     {tag} was started {len(log_names[tag])} times. A later log replaces the earlier "
                  f"one's epochs from its first epoch on.")
            for line in starts_lines(log_names[tag], log_each[tag]):
                print(f"       {line}")
    rows = (("epochs logged", "epochs_logged", 0), ("last epoch logged (starts at 0)", "last_epoch", 0),
            ("best EMA pseudo Dice (log line)", "best_ema", 4), ("  at epoch", "best_ema_epoch", 0),
            ("best EMA, recomputed from the log", "best_ema_recomputed", 4),
            ("  at epoch", "best_ema_recomputed_epoch", 0),
            ("EMA at the last epoch (recomputed)", "ema_last", 4))
    print(f"  {'':<38}{'B':>10}{'D1':>10}")
    for title, key, nd in rows:
        print(f"  {title:<38}{_fmt(tabs['B'][key], nd)}{_fmt(tabs['D1'][key], nd)}")
    print(f"  {'training finished (Training done.)':<38}{str(tabs['B']['finished']):>10}"
          f"{str(tabs['D1']['finished']):>10}")
    print(f"  {'split (training, validation)':<38}{str(tabs['B']['split']):>10}  {tabs['D1']['split']}")
    print("  'recomputed' = EMA (0.9 / 0.1) of the per-epoch mean of the printed pseudo Dice; it carries")
    print("  their 4-decimal rounding, so it can differ from the log line in the last digit.")
    want_epochs = b.get("num_epochs")
    for tag in ("B", "D1"):
        t = tabs[tag]
        if not t["finished"]:
            problems.append(f"{tag}: the log has no 'Training done.' line")
        if not t["contiguous"]:
            problems.append(f"{tag}: the logged epochs are not 0, 1, 2, ... without a gap")
        if want_epochs is not None and t["epochs_logged"] != int(want_epochs):
            problems.append(f"{tag}: {t['epochs_logged']} epochs logged, B's record says {want_epochs}")
    if tabs["B"]["split"] != tabs["D1"]["split"]:
        problems.append(f"the split counts differ: B {tabs['B']['split']}, D1 {tabs['D1']['split']}")

    print("\n-- 2  nnU-Net's validation (validation/summary.json), Dice per class " + "-" * 8)
    summ = {}
    for tag, d in (("B", b_fold), ("D1", s_fold)):
        p = d / "validation" / "summary.json"
        summ[tag] = dice_per_class(ss.load_json(p)) if p.is_file() else None
        if summ[tag] is None:
            problems.append(f"{tag}: no {p}")
    if all(summ.values()):
        print(f"  {'class':<16}{'B':>10}{'D1':>10}{'B - D1':>10}")
        for k in sorted(set(summ["B"][0]) | set(summ["D1"][0]), key=lambda x: (len(x), x)):
            vb, vs = summ["B"][0].get(k), summ["D1"][0].get(k)
            diff = None if (vb is None or vs is None) else vb - vs
            print(f"  {(k + ' ' + name_of.get(k, '?')):<16}{_fmt(vb)}{_fmt(vs)}"
                  + (f"{diff:>+10.4f}" if diff is not None else f"{'-':>10}"))
        fb, fs = summ["B"][1], summ["D1"][1]
        print(f"  {'foreground mean':<16}{_fmt(fb)}{_fmt(fs)}"
              + (f"{fb - fs:>+10.4f}" if fb is not None and fs is not None else ""))
        print(f"  {'cases':<16}{_fmt(summ['B'][2])}{_fmt(summ['D1'][2])}")
        print("  These are the fold's validation cases, predicted by nnU-Net at the end of each training")
        print("  with the weights it had then (the final ones unless --val_best was given). B's")
        print("  validation cases have their mask input; D1's have none. Not the test set.")
        if summ["B"][2] != summ["D1"][2]:
            problems.append(f"validation case counts differ: B {summ['B'][2]}, D1 {summ['D1'][2]}")

    print("\n-- 3  D1's checkpoints " + "-" * 55)
    held = {}
    for name in (BEST, FINAL):
        p = s_fold / name
        if not p.is_file():
            problems.append(f"D1: no {p}")
            continue
        ck = inventory.torch_loader(p)
        held[name] = inventory.weights_digest(ck["network_weights"])
        print(f"  {name:<22} epoch stored {ck.get('current_epoch')}   best EMA stored "
              f"{ck.get('_best_ema')}   weights sha256 {held[name][:16]}")
        del ck
    same = None
    if len(held) == 2:
        same = held[BEST] == held[FINAL]
        print(f"  D1's {BEST} and {FINAL} hold the same weights: {'YES' if same else 'NO'}")
    print(f"  B's {BEST} and {FINAL} hold the same weights: "
          f"{'YES' if b.get('best_equals_final') else 'NO'} (inventory)")
    try:
        rule = ss.load_checkpoint_rule()["checkpoint_rule"]
        print(f"  B's checkpoint rule: {rule}  -> D1's test predictions use D1's {rule}")
        if same is False:
            other = FINAL if rule == BEST else BEST
            print(f"  F3 applies: the subset once more with {other} (CHK={other}), as a sensitivity check.")
        elif same:
            print("  F3 does not apply: both files hold the same weights.")
    except SystemExit:
        print("  B's checkpoint rule is not named yet (run_check_b_checkpoint.sh).")

    continued = False
    print("\n-- 4  debug.json of the D1 training against B's, key by key " + "-" * 17)
    b_dbg, s_dbg = Path(b["debug_json"]), s_fold / "debug.json"
    if not s_dbg.is_file():
        problems.append(f"D1: no {s_dbg}")
    else:
        b_plan = ss.load_json(inv["data"]["plan_path"])
        s_plan = ss.load_json(Path(inv["data"]["plan_path"]).with_name(f"{ss.S_PLAN_NAME}.json"))
        dataset_json = ss.load_json(Path(b["model_dir"]) / "dataset.json")
        n_fg = len([v for v in dataset_json.get("labels", {}).values() if v != 0])
        ctx = {
            "plan_diff": [(p, kind) for p, kind, _, _ in ss.plan_diff(b_plan, s_plan)],
            "configuration": env["CONFIGURATION"],
            "b_model": ss.model_dirname(env["CORRECTOR_TRAINER"], ss.B_PLAN_NAME, env["CONFIGURATION"]),
            "s_model": ss.model_dirname(ss.S_TRAINER, ss.S_PLAN_NAME, env["CONFIGURATION"]),
            "dataset_dir": ss.dataset_dirname(env),
            "n_image": 1, "n_prior": n_fg,
        }
        b_json, s_json = ss.load_json(b_dbg), ss.load_json(s_dbg)
        # nnunetv2 rewrites debug.json at every start. Which start wrote D1's is
        # read from the log it names; a continued start is compared against what
        # the earlier log printed, not waved through.
        try:
            ctx["resume"] = ss.resume_record(log_names["D1"], log_each["D1"], s_json.get("log_file", ""))
        except ss.Stop:          # the reason is printed by Stop itself
            problems.append("D1: debug.json names a log that is not in the fold folder, so the "
                            "start that wrote it cannot be identified")
        res = ctx.get("resume")
        if res is not None:
            print(f"  D1's debug.json was written by start {res['n_starts_before'] + 1} of "
                  f"{len(log_names['D1'])} ({res['log']}), which continued the training"
                  + (f" at epoch {res['epoch']}." if res["epoch"] is not None else "; it starts no epoch."))
            print("  B's was written by its only start." if len(log_names["B"]) == 1 else
                  f"  B has {len(log_names['B'])} logs: see the inventory.")
        groups = smoke.classify_debug(b_json, s_json, ctx)
        continued = bool(groups.get("resume"))
        smoke.print_groups(groups)
        if groups["unexplained"]:
            problems.append(f"{len(groups['unexplained'])} unexplained difference(s) between D1's "
                            f"debug.json and B's")

    print("\n" + "=" * 78)
    if problems:
        print("F1: NOT AS EXPECTED")
        for p in problems:
            print(f"  - {p}")
        return 2
    print("F1: both runs read; no difference beyond the intended ones in debug.json"
          + (" and the three entries the continuation (--c) rewrote" if continued else ""))
    return 0


# ── F2 ───────────────────────────────────────────────────────────────
def run_dice(args) -> int:
    sys.path.insert(0, str(ss.NNUNET_C / "scripts"))
    import single_stage_env as sse
    inv_path = Path(args.inventory)
    inv = ss.load_inventory(inv_path)
    env = ss.corrector_env(ss.B_CONTROL, args.config)
    sse.check_identity(inv, env)
    chk = sse.gate_checkpoint(inv_path)
    fold = inv["b_run"]["fold"]
    if str(args.fold) != str(fold):
        raise ss.Stop(f"fold {args.fold} is not the fold B was trained on ({fold})")
    names = ss.run_names(fold, args.selection, args.chk, chk["checkpoint_rule"],
                         inv["paper"]["metrics_csv"])
    for k in ("S_EVAL_CSV", "S_B_EVAL_CSV"):
        if not Path(names[k]).is_file():
            raise ss.Stop(f"no {names[k]}: run nnunet-c/run_eval_single_stage.sh first")
    cols_s, s_rows = read_eval_csv(names["S_EVAL_CSV"])
    cols_b, b_rows = read_eval_csv(names["S_B_EVAL_CSV"])
    dice_cols = [c for c in cols_s if c.startswith("dice_")]
    if [c for c in cols_b if c.startswith("dice_")] != dice_cols:
        raise ss.Stop("the two eval CSVs do not have the same Dice columns")
    spacing_of = {p["case_id"]: p["slice_spacing"] for p in inv["paper"]["pairs"]}
    n_map = len(ss.load_json(names["S_MAP"])["cases"])
    lines = side_by_side(s_rows, b_rows, dice_cols, spacing_of)

    print("=" * 100)
    print(f"F2  Dice (diagnostics/eval_corrector.py), fold {fold}, {args.selection}, "
          f"D1 checkpoint {names['S_CHK']}"
          + ("   [SENSITIVITY run, not B's checkpoint rule]" if names["S_SENSITIVITY"] == "1" else ""))
    print(f"    D1: {names['S_EVAL_CSV']}")
    print(f"    B : {names['S_B_EVAL_CSV']}   (B's stored predictions, same code, same pairs)")
    print(f"    pairs in the map: {n_map}; scored for D1: {len(s_rows)}; for B: {len(b_rows)}; "
          f"both: {len(lines)}")
    print("=" * 100)
    short = [c[len("dice_"):] for c in dice_cols]
    print(f"  {'case_id':<34}{'step':>4}{'mm':>7}  " + "  ".join(f"{('B ' + s):>8}{('D1 ' + s):>9}" for s in short)
          + f"  {'B-D1 mean':>10}")
    for e in lines:
        sp = e["slice_spacing"]
        print(f"  {e['case_id']:<34}{e['step']:>4}{(f'{float(sp):.3f}' if sp is not None else '-'):>7}  "
              + "  ".join(f"{e['b_' + c]:>8.4f}{e['s_' + c]:>9.4f}" for c in dice_cols)
              + f"  {e['d_dice_mean']:>+10.4f}")
    print("-" * 100)

    def mean(key, sel):
        return sum(e[key] for e in sel) / len(sel) if sel else float("nan")

    print(f"  {'mean over these pairs':<45}  "
          + "  ".join(f"{mean('b_' + c, lines):>8.4f}{mean('s_' + c, lines):>9.4f}" for c in dice_cols)
          + f"  {mean('d_dice_mean', lines):>+10.4f}")
    for step in sorted({e["step"] for e in lines}):
        sel = [e for e in lines if e["step"] == step]
        print(f"  {f'  step {step} (n={len(sel)})':<45}  "
              + "  ".join(f"{mean('b_' + c, sel):>8.4f}{mean('s_' + c, sel):>9.4f}" for c in dice_cols)
              + f"  {mean('d_dice_mean', sel):>+10.4f}")
    print("  Means over (case, step) pairs, for reading. The comparison by subject and its decision")
    print("  rule are simulation/evaluation/single_stage_summary.py.")

    stored = ss.NNUNET_C / "predictions" / env["CTRL_DATASET_NAME"] / f"eval_{ss.B_CONTROL}_fold{fold}.csv"
    rc = 0
    if stored.is_file():
        _, st_rows = read_eval_csv(stored)
        n, diffs = compare_stored(b_rows, st_rows, dice_cols)
        if diffs:
            rc = 2
            print(f"\n  B's rows DIFFER from B's stored {stored} ({len(diffs)} values, {n} pairs in both):")
            for d in diffs[:10]:
                print(f"      {d}")
            print("  The evaluation code or B's predictions are not what made that file. Stop and say so.")
        else:
            print(f"\n  B's recomputed rows equal the rows of B's stored {stored} ({n} pairs in both).")
    else:
        print(f"\n  B has no stored eval CSV at {stored}; nothing to compare B's rows with.")
    if len(lines) != n_map:
        rc = 2
        print(f"\n  INCOMPLETE: {len(lines)} of {n_map} pairs are in both tables.")
    return rc


# ── self-test ────────────────────────────────────────────────────────
def _log(epochs, vals, start_best=None, done=True, split=(160, 40), t0=0, lr=lambda e: 0.01) -> str:
    """A nnunetv2 training log: per-epoch pseudo Dice of four classes."""
    out = [f"2026-07-16 12:25:{30 + t0:02d}.000000: This split has {split[0]} training and "
           f"{split[1]} validation cases."]
    ema, best = (start_best if start_best is not None else (None, None))
    for e, v in zip(epochs, vals):
        out.append(f"2026-07-16 12:30:00.000000: ")
        out.append(f"2026-07-16 12:30:00.000000: Epoch {e}")
        out.append(f"2026-07-16 12:30:00.000000: Current learning rate: {lr(e)}")
        out.append(f"2026-07-16 12:31:00.000000: train_loss -0.5")
        out.append(f"2026-07-16 12:31:00.000000: val_loss -0.4")
        out.append(f"2026-07-16 12:31:00.000000: Pseudo dice [np.float32({v:.4f}), np.float32({v:.4f}), "
                   f"np.float32({v:.4f}), np.float32({v:.4f})]")
        ema = v if ema is None else 0.9 * ema + 0.1 * v
        if best is None or ema > best:
            best = ema
            out.append(f"2026-07-16 12:31:00.000000: Yayy! New best EMA pseudo Dice: {round(best, 4)}")
    if done:
        out.append("2026-07-17 11:05:00.000000: Training done.")
    return "\n".join(out) + "\n"


def _selftest() -> int:
    import tempfile
    print("  (the STOP line below is the refusal being tested)")
    # one log: best in the middle, lower at the end
    vals = [0.50, 0.60, 0.70, 0.80, 0.60, 0.50]
    t = ema_table(ss.merge_logs([ss.parse_training_log(_log(range(6), vals))]))
    ema = []
    for v in vals:
        ema.append(v if not ema else 0.9 * ema[-1] + 0.1 * v)
    assert t["epochs_logged"] == 6 and t["last_epoch"] == 5 and t["finished"] and t["contiguous"]
    # EMA by hand: 0.5, 0.51, 0.529, 0.5561, 0.56049, 0.554441 -> best at epoch 4, lower at 5
    assert [round(v, 6) for v in ema] == [0.5, 0.51, 0.529, 0.5561, 0.56049, 0.554441]
    assert t["best_ema_epoch"] == 4 and abs(t["best_ema"] - 0.5605) < 1e-9
    assert abs(t["ema_last"] - 0.554441) < 1e-9 and t["ema_last"] < t["best_ema"]
    assert t["best_ema_recomputed_epoch"] == 4 and abs(t["best_ema_recomputed"] - 0.56049) < 1e-9
    assert t["split"] == (160, 40)
    print(f"  ok    one log: best EMA {t['best_ema']:.4f} at epoch {t['best_ema_epoch']}, "
          f"{t['ema_last']:.4f} at the last epoch (5)")

    # a continued training: the second log repeats epochs 4.. of the first
    full = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    first = _log(range(0, 6), [0.50, 0.55, 0.60, 0.65, 0.10, 0.10], done=False)   # 4, 5 are lost
    ema4 = []
    for v in full[:4]:
        ema4.append(v if not ema4 else 0.9 * ema4[-1] + 0.1 * v)
    second = _log(range(4, 8), full[4:], start_best=(ema4[-1], max(ema4)), t0=1)
    merged = ss.merge_logs([ss.parse_training_log(first), ss.parse_training_log(second)])
    t2 = ema_table(merged)
    ema_full = []
    for v in full:
        ema_full.append(v if not ema_full else 0.9 * ema_full[-1] + 0.1 * v)
    assert merged["epochs"] == list(range(8)) and t2["contiguous"] and t2["finished"]
    assert abs(t2["ema_last"] - ema_full[-1]) < 1e-9 and t2["best_ema_epoch"] == 7
    assert abs(t2["best_ema"] - round(ema_full[-1], 4)) < 1e-9
    print("  ok    two logs of a continued training: the later log replaces the repeated epochs; "
          "8 epochs, best at the last")
    t3 = ema_table(ss.merge_logs([ss.parse_training_log(_log([0, 1, 3], [0.5, 0.6, 0.7], done=False))]))
    assert not t3["contiguous"] and not t3["finished"]
    print("  ok    a gap in the epochs and a missing 'Training done.' are seen")
    nan_log = _log([0, 1], [0.5, 0.6]).replace("[np.float32(0.6000), ", "[nan, ")
    pn = ss.parse_training_log(nan_log)
    assert abs(pn["mean_fg_dice_printed"][1] - 0.6) < 1e-9, pn["mean_fg_dice_printed"]
    print("  ok    a class without pseudo Dice (nan) is left out of the epoch mean, as nnunetv2 does")

    # validation summary
    summ = {"foreground_mean": {"Dice": 0.8}, "mean": {"1": {"Dice": 0.7, "IoU": 0.5}, "2": {"Dice": 0.75},
                                                        "3": {"Dice": 0.9}, "4": {"Dice": 0.85}},
            "metric_per_case": [{}] * 40}
    per, fg, n = dice_per_class(summ)
    assert per == {"1": 0.7, "2": 0.75, "3": 0.9, "4": 0.85} and fg == 0.8 and n == 40
    print("  ok    validation/summary.json: Dice per class, foreground mean, 40 cases")

    # side by side
    cols = ["dice_ON", "dice_Recti", "dice_Globe", "dice_Fat", "dice_mean"]

    def row(cid, step, vals_):
        d = {"case_id": cid, "source_id": cid[5:-7], "step": str(step)}
        d.update({c: f"{v:.5f}" for c, v in zip(cols, vals_)})
        return d
    b_rows = {"corr_a_step06": row("corr_a_step06", 6, [0.7, 0.6, 0.9, 0.8, 0.75]),
              "corr_b_step09": row("corr_b_step09", 9, [0.6, 0.5, 0.9, 0.8, 0.70]),
              "corr_c_step03": row("corr_c_step03", 3, [0.8, 0.7, 0.9, 0.8, 0.80])}
    s_rows = {"corr_a_step06": row("corr_a_step06", 6, [0.6, 0.6, 0.9, 0.8, 0.725]),
              "corr_b_step09": row("corr_b_step09", 9, [0.6, 0.5, 0.9, 0.8, 0.70])}
    lines = side_by_side(s_rows, b_rows, cols, {"corr_a_step06": 3.6})
    assert [e["case_id"] for e in lines] == ["corr_a_step06", "corr_b_step09"]
    assert abs(lines[0]["d_dice_mean"] - 0.025) < 1e-9 and abs(lines[0]["d_dice_ON"] - 0.1) < 1e-9
    assert lines[1]["d_dice_mean"] == 0.0 and lines[1]["slice_spacing"] is None
    print("  ok    side by side: only pairs both tables have; difference is B - D1")
    n, diffs = compare_stored(b_rows, dict(b_rows), cols)
    assert n == 3 and diffs == []
    changed = {k: dict(v) for k, v in b_rows.items()}
    changed["corr_b_step09"]["dice_ON"] = "0.61000"
    n, diffs = compare_stored(b_rows, changed, cols)
    assert len(diffs) == 1 and "corr_b_step09 dice_ON" in diffs[0]
    print("  ok    B's recomputed rows against B's stored eval CSV: equal rows pass, a changed value is named")

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "training_log_2026_7_16_12_25_30.txt").write_text(first)
        (d / "training_log_2026_7_17_9_0_0.txt").write_text(second)
        (d / "training_log_notalog.txt").write_text("x")
        names, parsed = read_logs(d)
        assert names == ["training_log_2026_7_16_12_25_30.txt", "training_log_2026_7_17_9_0_0.txt"]
        assert parsed["epochs"] == list(range(8))
    print("  ok    logs of a fold folder are read oldest first (by the time in their name)")

    # which start wrote debug.json, and what the earlier log says about that moment
    def lr_of(e):
        return round(0.01 - 0.001 * e, 5)
    p1 = ss.parse_training_log(_log(range(0, 6), [0.50, 0.55, 0.60, 0.65, 0.10, 0.10], done=False, lr=lr_of))
    p2 = ss.parse_training_log(_log(range(4, 8), full[4:], start_best=(ema4[-1], max(ema4)), t0=1, lr=lr_of))
    assert p1["first_epoch"] == 0 and p2["first_epoch"] == 4
    assert p1["lr_printed"][3] == 0.007 and p2["lr_printed"][4] == 0.006
    two = ["training_log_2026_7_16_12_25_30.txt", "training_log_2026_7_17_9_0_0.txt"]
    assert ss.resume_record(two, [p1, p2], f"/x/fold_0/{two[0]}") is None
    rec = ss.resume_record(two, [p1, p2], f"/x/fold_0/{two[1]}")
    assert rec["epoch"] == 4 and rec["n_starts_before"] == 1 and rec["log"] == two[1]
    # a checkpoint that stores epoch 4 was written in epoch 3: it holds the optimizer of epoch 3
    # (LR 0.007) and the best EMA as it was before epoch 3's update (epoch 2), or with it (epoch 3)
    assert rec["lr_before"] == 0.007
    assert [e for e, _ in rec["best_ema_before"]] == [2, 3]
    assert abs(rec["best_ema_before"][0][1] - round(ema4[2], 4)) < 1e-9
    assert abs(rec["best_ema_before"][1][1] - round(ema4[3], 4)) < 1e-9
    assert starts_lines(two, [p1, p2]) == [f"{two[1]}: continues at epoch 4"]
    m12 = ss.merge_logs([p1, p2])
    assert m12["lr_printed"] == {e: lr_of(e) for e in range(8)} and m12["first_epoch"] == 0
    try:
        ss.resume_record(two, [p1, p2], "/x/fold_0/training_log_2030_1_1_0_0_0.txt")
        raise AssertionError("a log that is not in the folder must stop")
    except ss.Stop:
        pass
    # a start that began an epoch and did not finish it still rewinds the run to that epoch
    p3 = ss.parse_training_log(_log([4], [0.7], done=False, lr=lr_of).split("train_loss")[0])
    assert p3["first_epoch"] == 4 and p3["epochs"] == []
    assert ss.merge_logs([p1, p3])["epochs"] == [0, 1, 2, 3]
    # a start that began no epoch (validation only) changes nothing
    p4 = ss.parse_training_log("2026-07-18 08:00:00.000000: This split has 160 training and 40 validation cases.\n")
    assert p4["first_epoch"] is None and ss.merge_logs([p1, p4])["epochs"] == p1["epochs"]
    r4 = ss.resume_record(two, [p1, p4], two[1])
    assert r4["epoch"] is None and r4["best_ema_before"] == [] and r4["lr_before"] is None
    print("  ok    a continued run: the log debug.json names tells which start wrote it; epoch 4, the "
          "best EMA and the learning rate the earlier log printed before it are found; an unfinished "
          "first epoch rewinds, a start without an epoch does not")
    print("SINGLE-STAGE READOUT SELF-TEST PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", choices=("training", "dice"))
    ap.add_argument("--fold")
    ap.add_argument("--selection", choices=ss.SELECTIONS)
    ap.add_argument("--chk", default=None, help="checkpoint of the test run (default: B's checkpoint rule)")
    ap.add_argument("--config", default=None, help="corrector.yaml (default: the repo's)")
    ap.add_argument("--inventory", default=str(ss.INVENTORY_JSON))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _selftest()
    if args.what is None or args.fold is None:
        ap.error("training|dice and --fold are required")
    if args.what == "training":
        return run_training(args)
    if not args.selection:
        ap.error("dice needs --selection")
    return run_dice(args)


if __name__ == "__main__":
    sys.exit(main())
