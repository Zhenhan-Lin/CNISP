#!/usr/bin/env bash
# The new table of the regenerated comparison (part C1). No GPU, no inference.
#
#   bash nnunet-c/run_build_regenerated_table.sh <fold> <subset|all> [with_single_stage]
#
# 1. scripts/build_regenerated_index.py build: an index derived from the paper's
#    mask_index.json ("nnUNet", "CNISP", "Oracle" unchanged; "Cascade UNet" and
#    "Proposed" pointing at the regenerated predictions; "Single-stage" added
#    with with_single_stage). It refuses an arm without a complete
#    provenance.json, with other pairs than the table's, with predictions older
#    than its checkpoint, or without a PASS record of the alignment check.
# 2. simulation/evaluation/build_metrics.py writes the new CSV from that index.
#    With with_single_stage only the "Single-stage" rows are computed
#    (build_regenerated_index.py assemble); the rows of the other arms are copied
#    from metrics_long_regenerated_fold<f>_<selection>.csv, which must exist: its
#    path and sha256 are in the record, a missing or doubled row stops the run,
#    and three observations per copied arm are computed again and must equal the
#    file within 1e-9.
# 3. scripts/build_regenerated_index.py check: the rows of the unchanged arms
#    against the paper's metrics_long.csv.
#
# Written, beside the paper's metrics_long.csv (which, like mask_index.json, is
# read and never written):
#   mask_index_regenerated_fold<f>_<selection>[_with_single_stage].json
#   metrics_long_regenerated_fold<f>_<selection>[_with_single_stage].csv
#   metrics_long_regenerated_fold<f>_<selection>[_with_single_stage].provenance.json
# An existing one stops the launcher.
#
# Task D2: a fourth argument names one of D2's trainers (lib/single_stage.py S_VARIANTS):
#   bash nnunet-c/run_build_regenerated_table.sh <fold> <subset|all> with_single_stage <trainer>
# That arm is read when all its predictions are on the grid of D1's (no alignment record).
# The new files end in _with_single_stage_<scratch|scratch1000>: the rows of that arm are computed
# and added to the rows of the table that holds D1 (..._with_single_stage.csv), which are copied.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
USAGE="usage: bash nnunet-c/run_build_regenerated_table.sh <fold> <subset|all> [with_single_stage [trainer of D2]]"
FOLD="${1:?$USAGE}"
SELECTION="${2:?$USAGE}"
WITH=()
case "${3:-}" in
    "") ;;
    with_single_stage) WITH=(--with-single-stage ${4:+--trainer "$4"}) ;;
    *) echo "$USAGE" >&2; exit 2 ;;
esac
: "${nnUNet_results:?export nnUNet_results (RUNBOOK.md section 0)}"

OUT="$(python3 "$HERE/scripts/build_regenerated_index.py" build --fold "$FOLD" \
          --selection "$SELECTION" "${WITH[@]}")" || exit 1
echo "$OUT"
INDEX="$(echo "$OUT" | sed -n 's/^INDEX=//p')"
CSV="$(echo "$OUT" | sed -n 's/^CSV=//p')"
[[ -n "$INDEX" && -n "$CSV" ]] || { echo "STOP: the index was not written" >&2; exit 2; }
[[ -e "$CSV" ]] && { echo "STOP: $CSV exists; nothing is overwritten" >&2; exit 2; }

if [[ ${#WITH[@]} -gt 0 ]]; then
    # only the "Single-stage" rows are computed; the other arms' rows are copied
    # from the table of the same fold and selection without the single stage
    echo "[table] assemble -> $CSV"
    python3 "$HERE/scripts/build_regenerated_index.py" assemble --fold "$FOLD" \
        --selection "$SELECTION" "${WITH[@]}"
else
    echo "[table] build_metrics.py -> $CSV"
    python3 "$REPO_ROOT/simulation/evaluation/build_metrics.py" --mask-index "$INDEX" --out-csv "$CSV"
fi

python3 "$HERE/scripts/build_regenerated_index.py" check --fold "$FOLD" \
    --selection "$SELECTION" "${WITH[@]}"
echo "[table] done: $CSV"
