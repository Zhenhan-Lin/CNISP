#!/usr/bin/env bash
# Single-stage control (Task D1, part F2): evaluation of a D1 test run.
# No GPU, no inference. Run it after run_predict_single_stage.sh, after B's new
# predictions of the same selection were evaluated (run_eval_regenerated.sh B)
# and after the alignment check of arm S: it refuses to read a metric without
# that check's PASS record for exactly the prediction files that are in the
# folder now.
#
#   1. diagnostics/eval_corrector.py with B's map restricted to the run's pairs
#        D1's predictions -> predictions/PHOTON_CT_CORR_S_single/<selection>/eval_S_fold<fold>.csv
#   2. side by side with B's NEW predictions of the same pairs
#        (predictions/<B>__best/fold_<fold>[_subset]/eval_B_fold<fold>.csv,
#         written by run_eval_regenerated.sh; diagnostics/single_stage_readout.py dice).
#
# The paper-style table with arm "Single-stage" is built afterwards by
#   bash nnunet-c/run_build_regenerated_table.sh <fold> <selection> with_single_stage
# Every output is new; an existing one stops the launcher (nothing is overwritten).
#
# Usage (repo root, environment activated, RUNBOOK section-0 exports):
#   bash nnunet-c/run_eval_single_stage.sh 0 subset
#   bash nnunet-c/run_eval_single_stage.sh 0 all
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
USAGE="usage: bash nnunet-c/run_eval_single_stage.sh <fold> <subset|all>"
FOLD="${1:?$USAGE}"
SELECTION="${2:?$USAGE}"
: "${nnUNet_results:?export nnUNet_results (RUNBOOK.md section 0)}"

stop() { echo "" >&2; echo "STOP: $*" >&2; exit 2; }

# Gates: the inventory's training gate, the derived plan, and the comparison
# gate (the inventory's part on the paper's table; B's new predictions of this
# selection complete and made by checkpoint_best.pth as it is now).
S_ENV="$(python3 "$HERE/scripts/single_stage_env.py" --require plan --require comparison \
            --fold "$FOLD" --selection "$SELECTION")" || exit 1
eval "$S_ENV"

echo "================================================================"
echo "[eval-S] fold=$FOLD selection=$SELECTION checkpoint=$S_CHK (D1; B's new predictions: checkpoint_best.pth, its last-epoch weights)"
echo "[eval-S] D1 predictions:    $S_PRED_DIR"
echo "[eval-S] B new predictions: $B_NEW_PRED_DIR   (read only)"
echo "================================================================"

# The predictions were made by the checkpoint that is in D1's fold folder NOW
# (sha256 recorded by run_predict_single_stage.sh before it predicted).
python3 "$HERE/diagnostics/fov_prediction_provenance.py" check --pred-dir "$S_PRED_DIR" \
    --checkpoint "$S_MODEL_DIR/fold_$FOLD/$S_CHK" --trainer "$S_TRAINER" \
    --plans-file "$S_PLAN_PATH" --fold "$FOLD" \
    || stop "$S_PRED_DIR was not predicted with $S_MODEL_DIR/fold_$FOLD/$S_CHK as it is now
      (see $S_PRED_DIR/prediction_provenance.json). Nothing was evaluated."
[[ -f "$S_RUN_RECORD" ]] || stop "no $S_RUN_RECORD: '$SELECTION' was not predicted by run_predict_single_stage.sh"

# Every prediction of the run is there, and the alignment check passed for these files.
python3 "$HERE/scripts/select_single_stage_cases.py" --selection "$SELECTION" \
    --count-predictions "$S_PRED_DIR" \
    || stop "the run is not completely predicted; nothing was evaluated"
python3 "$HERE/diagnostics/check_stage2_alignment.py" --arm S --fold "$FOLD" \
    --selection "$SELECTION" --verify
[[ -f "$B_NEW_EVAL_CSV" ]] || stop "B's new predictions of '$SELECTION' are not evaluated yet:
      bash nnunet-c/run_eval_regenerated.sh B $FOLD $SELECTION"

for f in "$S_EVAL_CSV" "${S_EVAL_CSV%.csv}_by_step.csv"; do
    [[ -e "$f" ]] && stop "$f exists: this run was evaluated before. Nothing is overwritten; move it away yourself."
done

echo "[eval-S] (1) eval_corrector.py on D1's predictions"
echo "         (the map is B's, restricted to this run's pairs, so the script prints control=B;"
echo "          the predictions it scores here are D1's)"
python3 "$HERE/diagnostics/eval_corrector.py" \
    --map "$S_MAP" --pred-dir "$S_PRED_DIR" --out-csv "$S_EVAL_CSV"

echo "[eval-S] (2) side by side with B's new predictions"
python3 "$HERE/diagnostics/single_stage_readout.py" dice --fold "$FOLD" --selection "$SELECTION"

echo "[eval-S] done: $S_EVAL_CSV"
echo "[eval-S] next (paper-style table with arm \"$S_ARM\", then the comparison):"
echo "         bash nnunet-c/run_build_regenerated_table.sh $FOLD $SELECTION with_single_stage"
echo "         python3 simulation/evaluation/single_stage_summary.py --fold $FOLD --selection $SELECTION"
