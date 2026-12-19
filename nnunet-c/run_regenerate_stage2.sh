#!/usr/bin/env bash
# Regenerated stage-2 predictions (parts B2 and B3): control B ("Cascade UNet")
# or C ("Proposed") predicted again with checkpoint_best.pth
# of the finished training.
#
#   CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_regenerate_stage2.sh <B|C> <fold> <subset|all>
#
#   subset  for each subject the pair with the smallest slice spacing above 3 mm
#   all     the arm's pairs of the paper's mask_index.json
#
# The nnUNetv2_predict call of run_corrector_predict.sh (step 4) with these
# differences and no other:
#     -chk checkpoint_best.pth         (as the original call; now of the FINISHED training)
#     no --continue_prediction         (the output folder must hold no prediction)
#     -i / -prev_stage_predictions     LINKS to the control's stored imagesTs and
#                                      prevsegTs files of the selected pairs
#     -o                               nnunet-c/predictions/<CTRL_DATASET_NAME>__best/fold_<fold>
#                                      (subset: fold_<fold>_subset)
# nnUNet_compile=f, as in that call. Step size and mirroring are nnU-Net's
# defaults, as in that call (neither is set).
#
# It installs nothing, builds no test input, runs no CNISP and writes nothing
# into the old folders. It refuses to run (scripts/regenerate_stage2.py prepare)
#   - before the environment check (B0) passed and part A has no STOP for the control;
#   - when an installed runtime module or corrector_resampling.py differs from
#     the repository's;
#   - when the training has not ended (no checkpoint_final.pth storing the epoch
#     num_epochs of debug.json, or checkpoint_best.pth newer than it);
#   - when the output folder holds a prediction or a provenance.json.
# provenance.json is written beside the predictions: at the start, and completed
# after the last prediction.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
USAGE="usage: CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_regenerate_stage2.sh <B|C> <fold> <subset|all>"
CONTROL="${1:?$USAGE}"
FOLD="${2:?$USAGE}"
SELECTION="${3:?$USAGE}"

: "${CUDA_VISIBLE_DEVICES:?choose a GPU after nvidia-smi.  $USAGE}"
: "${nnUNet_raw:?export nnUNet_raw (RUNBOOK.md section 0)}"
: "${nnUNet_preprocessed:?export nnUNet_preprocessed (RUNBOOK.md section 0)}"
: "${nnUNet_results:?export nnUNet_results (RUNBOOK.md section 0)}"
export nnUNet_compile=f

R_ENV="$(python3 "$HERE/scripts/regenerate_stage2.py" prepare --control "$CONTROL" \
            --fold "$FOLD" --selection "$SELECTION")" || exit 1
eval "$R_ENV"

CMD=(nnUNetv2_predict
     -i "$R_INPUT_DIR" -o "$R_PRED_DIR"
     -d "$CTRL_DATASET_ID" -c "$CONFIGURATION" -tr "$CORRECTOR_TRAINER"
     -p "$R_PLAN_NAME" -f "$FOLD" -chk "$R_CHK"
     -prev_stage_predictions "$R_PREVSEG_DIR")

echo "================================================================"
echo "[regen-$R_CONTROL] arm \"$R_ARM\"  fold=$FOLD  selection=$SELECTION  pairs=$R_N_PAIRS"
echo "[regen-$R_CONTROL] checkpoint $R_CKPT"
echo "[regen-$R_CONTROL] in   $R_INPUT_DIR"
echo "[regen-$R_CONTROL] prev $R_PREVSEG_DIR"
echo "[regen-$R_CONTROL] out  $R_PRED_DIR"
echo "[regen-$R_CONTROL] host $(hostname)  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  nnUNet_compile=$nnUNet_compile"
echo "[regen-$R_CONTROL] ${CMD[*]}"
echo "================================================================"
"${CMD[@]}"

python3 "$HERE/scripts/regenerate_stage2.py" finish --control "$CONTROL" --fold "$FOLD" \
    --selection "$SELECTION" --command "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES nnUNet_compile=$nnUNet_compile ${CMD[*]}"

echo "[regen-$R_CONTROL] done: $R_PRED_DIR"
echo "[regen-$R_CONTROL] next, before any metric is read:"
echo "            python3 nnunet-c/diagnostics/check_stage2_alignment.py --arm $R_CONTROL --fold $FOLD --selection $SELECTION"
