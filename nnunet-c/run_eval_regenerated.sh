#!/usr/bin/env bash
# Evaluation of a regenerated stage-2 run (part B3). No GPU, no inference.
#
#   bash nnunet-c/run_eval_regenerated.sh <B|C> <fold> <subset|all>
#
# diagnostics/eval_corrector.py, as for the old predictions, with the control's
# test_cases_map.json restricted to the predicted pairs, --out-csv inside the
# new prediction folder (eval_<B|C>_fold<fold>.csv).
#
# It refuses to read a metric unless
#   - provenance.json of the folder is complete and names checkpoint_final.pth
#     as it is now, for exactly the pairs of the selection;
#   - the alignment check has a PASS record for exactly the prediction files
#     that are in the folder now.
# It overwrites nothing.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
USAGE="usage: bash nnunet-c/run_eval_regenerated.sh <B|C> <fold> <subset|all>"
CONTROL="${1:?$USAGE}"
FOLD="${2:?$USAGE}"
SELECTION="${3:?$USAGE}"
: "${nnUNet_results:?export nnUNet_results (RUNBOOK.md section 0)}"

stop() { echo "" >&2; echo "STOP: $*" >&2; exit 2; }

R_ENV="$(python3 "$HERE/scripts/regenerate_stage2.py" verify --control "$CONTROL" \
            --fold "$FOLD" --selection "$SELECTION" --print-names | grep '^R_')" || exit 1
eval "$R_ENV"

python3 "$HERE/diagnostics/check_stage2_alignment.py" --arm "$CONTROL" --fold "$FOLD" \
    --selection "$SELECTION" --verify

for f in "$R_EVAL_CSV" "${R_EVAL_CSV%.csv}_by_step.csv"; do
    [[ -e "$f" ]] && stop "$f exists: this run was evaluated before. Nothing is overwritten; move it away yourself."
done

echo "[eval-$R_CONTROL] eval_corrector.py: arm \"$R_ARM\", $SELECTION, predictions of checkpoint_final.pth"
echo "[eval-$R_CONTROL]   map      $R_MAP"
echo "[eval-$R_CONTROL]   pred-dir $R_PRED_DIR"
python3 "$HERE/diagnostics/eval_corrector.py" \
    --map "$R_MAP" --pred-dir "$R_PRED_DIR" --out-csv "$R_EVAL_CSV"
echo "[eval-$R_CONTROL] done: $R_EVAL_CSV"
