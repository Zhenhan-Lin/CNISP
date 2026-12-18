#!/usr/bin/env bash
# Single-stage control (Task D1, part F2 / F3): evaluation of a D1 test run.
# No GPU, no inference. Run it after run_predict_single_stage.sh AND after the
# alignment check: it refuses to read a metric without that check's PASS record
# for exactly the prediction files that are in the folder now.
#
#   1. diagnostics/eval_corrector.py with B's map restricted to the run's pairs
#        D1's predictions  -> predictions/PHOTON_CT_CORR_S_single/<selection>/eval_S_fold<fold>.csv
#        B's stored ones   -> .../<selection>/eval_B_fold<fold>_recomputed.csv   (same code, same pairs)
#      and both printed side by side (diagnostics/single_stage_readout.py dice).
#   2. the paper's metrics: simulation/evaluation/build_metrics.py from an index
#      that is the "Cascade UNet" entries of these pairs with only arm
#      ("Single-stage") and pred_path changed, into a NEW csv beside
#      metrics_long.csv. mask_index.json and metrics_long.csv are not written.
#
# Every output is new; an existing one stops the launcher (nothing is overwritten).
#
# Usage (repo root, environment activated, RUNBOOK section-0 exports):
#   bash nnunet-c/run_eval_single_stage.sh 0 subset
#   bash nnunet-c/run_eval_single_stage.sh 0 all
#   CHK=checkpoint_final.pth bash nnunet-c/run_eval_single_stage.sh 0 subset     # F3 sensitivity run
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
USAGE="usage: [CHK=<checkpoint file>] run_eval_single_stage.sh <fold> <subset|all>"
FOLD="${1:?$USAGE}"
SELECTION="${2:?$USAGE}"
: "${nnUNet_results:?export nnUNet_results (RUNBOOK.md section 0)}"

stop() { echo "" >&2; echo "STOP: $*" >&2; exit 2; }

S_ENV="$(python3 "$HERE/scripts/single_stage_env.py" --require checkpoint --require plan \
            --fold "$FOLD" --selection "$SELECTION" ${CHK:+--chk "$CHK"})" || exit 1
eval "$S_ENV"

echo "================================================================"
echo "[eval-S] fold=$FOLD selection=$SELECTION checkpoint=$S_CHK (B's checkpoint rule: $B_CHECKPOINT_RULE)"
[[ "$S_SENSITIVITY" == "1" ]] && echo "[eval-S] SENSITIVITY run: not B's checkpoint rule; the verdict never uses it"
echo "[eval-S] D1 predictions: $S_PRED_DIR"
echo "[eval-S] B predictions:  $B_PRED_DIR   (stored; read only)"
echo "================================================================"

# The predictions were made by the checkpoint that is in D1's fold folder NOW
# (sha256 recorded by run_predict_single_stage.sh before it predicted). A fold
# folder that was trained again after the prediction is caught here.
python3 "$HERE/diagnostics/fov_prediction_provenance.py" check --pred-dir "$S_PRED_DIR" \
    --checkpoint "$S_MODEL_DIR/fold_$FOLD/$S_CHK" --trainer "$S_TRAINER" \
    --plans-file "$S_PLAN_PATH" --fold "$FOLD" \
    || stop "$S_PRED_DIR was not predicted with $S_MODEL_DIR/fold_$FOLD/$S_CHK as it is now
      (see $S_PRED_DIR/prediction_provenance.json). Nothing was evaluated."

# Every prediction of the run is there, and the alignment check passed for these files.
python3 "$HERE/scripts/select_single_stage_cases.py" --selection "$SELECTION" \
    --count-predictions "$S_PRED_DIR" \
    || stop "the run is not completely predicted; nothing was evaluated"
python3 "$HERE/diagnostics/check_single_stage_alignment.py" --fold "$FOLD" \
    --selection "$SELECTION" --chk "$S_CHK" --verify

# Nothing is overwritten: not D1's own outputs, and never a file of the paper's table.
[[ "$S_METRICS_CSV" != "$PAPER_METRICS_CSV" && "$S_INDEX_JSON" != "$PAPER_MASK_INDEX" ]] \
    || stop "the output names collide with the paper's table"
EXISTING=()
for f in "$S_EVAL_CSV" "${S_EVAL_CSV%.csv}_by_step.csv" \
         "$S_B_EVAL_CSV" "${S_B_EVAL_CSV%.csv}_by_step.csv" \
         "$S_INDEX_JSON" "$S_METRICS_CSV"; do
    [[ -e "$f" ]] && EXISTING+=("$f")
done
if (( ${#EXISTING[@]} )); then
    printf '[eval-S] exists: %s\n' "${EXISTING[@]}" >&2
    stop "this run was evaluated before (or stopped half-way). D1 overwrites nothing; move these
      files away yourself to evaluate again."
fi

echo "[eval-S] (1a) eval_corrector.py on D1's predictions"
echo "         (the map is B's, restricted to this run's pairs, so the script prints control=B;"
echo "          the predictions it scores here are D1's)"
python3 "$HERE/diagnostics/eval_corrector.py" \
    --map "$S_MAP" --pred-dir "$S_PRED_DIR" --out-csv "$S_EVAL_CSV"

echo "[eval-S] (1b) eval_corrector.py on B's stored predictions, same map"
python3 "$HERE/diagnostics/eval_corrector.py" \
    --map "$S_MAP" --pred-dir "$B_PRED_DIR" --out-csv "$S_B_EVAL_CSV"

echo "[eval-S] (1c) side by side"
python3 "$HERE/diagnostics/single_stage_readout.py" dice --fold "$FOLD" \
    --selection "$SELECTION" --chk "$S_CHK"

echo "[eval-S] (2a) mask index of arm \"$S_ARM\" (only arm and pred_path differ from the paper's entries)"
python3 "$HERE/scripts/build_single_stage_index.py" --fold "$FOLD" \
    --selection "$SELECTION" --chk "$S_CHK"

echo "[eval-S] (2b) build_metrics.py -> $S_METRICS_CSV"
python3 "$REPO_ROOT/simulation/evaluation/build_metrics.py" \
    --mask-index "$S_INDEX_JSON" --out-csv "$S_METRICS_CSV"

echo "[eval-S] done."
echo "[eval-S]   Dice (eval_corrector.py): $S_EVAL_CSV"
echo "[eval-S]   paper metrics, new arm:   $S_METRICS_CSV"
if [[ "$S_SENSITIVITY" == "1" ]]; then
    echo "[eval-S] next (sensitivity table, no verdict):"
    echo "         python3 simulation/evaluation/single_stage_summary.py --fold $FOLD --selection $SELECTION --chk $S_CHK"
else
    echo "[eval-S] next (comparison):"
    echo "         python3 simulation/evaluation/single_stage_summary.py --fold $FOLD --selection $SELECTION"
fi
