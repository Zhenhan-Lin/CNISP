#!/usr/bin/env bash
# Single-stage control (Task D1, part D2): test predictions.
#
# The nnUNetv2_predict call of B (run_corrector_predict.sh, step 4) with two
# changes and nothing else:
#     -tr / -p                    the single-stage trainer and its derived plan
#     -prev_stage_predictions     not passed (there is no mask input)
# Same as B: the checkpoint of B's checkpoint rule, nnUNet_compile=f, nnU-Net's
# defaults for mirroring and step size (neither is set here, as in B's call),
# --continue_prediction.
#
# Inputs are LINKS to B's stored imagesTs files (no copy, no rebuilt image):
#     nnunet-c/test_input/PHOTON_CT_CORR_S_single/<subset|all>/imagesTs
# Output:
#     nnunet-c/predictions/PHOTON_CT_CORR_S_single/fold_<fold>
#
#   subset  for each case the (case, step) pair with the smallest slice spacing
#           above 3 mm: one volume per subject
#   all     the (case, step) pairs of arm "Cascade UNet" in the paper's mask_index.json
#
# CHK=<checkpoint file> other than B's checkpoint rule: accepted for the subset
# only (sensitivity check, part F3) and written into a folder of its own
# (fold_<fold>__<checkpoint name>).
#
# Which checkpoint made a prediction folder is recorded in it BEFORE predicting
# (diagnostics/fov_prediction_provenance.py); --continue_prediction is refused
# when the folder was started with another checkpoint, trainer or plan.
#
# Usage (GPU box; choose the GPU after nvidia-smi):
#   CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_predict_single_stage.sh 0 subset
#   CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_predict_single_stage.sh 0 all
#   CUDA_VISIBLE_DEVICES=<gpu> CHK=checkpoint_final.pth bash nnunet-c/run_predict_single_stage.sh 0 subset
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
USAGE="usage: [CHK=<checkpoint file>] run_predict_single_stage.sh <fold> <subset|all>"
FOLD="${1:?$USAGE}"
SELECTION="${2:?$USAGE}"

: "${CUDA_VISIBLE_DEVICES:?choose a GPU after nvidia-smi:  CUDA_VISIBLE_DEVICES=<id> bash nnunet-c/run_predict_single_stage.sh $FOLD $SELECTION}"
: "${nnUNet_raw:?export nnUNet_raw (RUNBOOK.md section 0)}"
: "${nnUNet_preprocessed:?export nnUNet_preprocessed (RUNBOOK.md section 0)}"
: "${nnUNet_results:?export nnUNet_results (RUNBOOK.md section 0)}"
export nnUNet_compile=f

stop() { echo "" >&2; echo "STOP: $*" >&2; exit 2; }

# Gates: inventory PASS and unchanged, B's checkpoint rule named, derived plan intact.
S_ENV="$(python3 "$HERE/scripts/single_stage_env.py" --require checkpoint --require plan \
            --fold "$FOLD" --selection "$SELECTION" ${CHK:+--chk "$CHK"})" || exit 1
eval "$S_ENV"

FOLD_DIR="$S_MODEL_DIR/fold_$FOLD"
CKPT_PATH="$FOLD_DIR/$S_CHK"
[[ -f "$FOLD_DIR/checkpoint_final.pth" ]] || stop "D1's training has not finished: no $FOLD_DIR/checkpoint_final.pth"
[[ -f "$CKPT_PATH" ]] || stop "no such checkpoint: $CKPT_PATH"

echo "================================================================"
echo "[predict-S] fold=$FOLD selection=$SELECTION checkpoint=$S_CHK (B's checkpoint rule: $B_CHECKPOINT_RULE)"
[[ "$S_SENSITIVITY" == "1" ]] && echo "[predict-S] SENSITIVITY run: not B's checkpoint rule; the verdict never uses it"
echo "[predict-S] nnUNet_compile=$nnUNet_compile  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "================================================================"

# The trainer class must be importable by nnunetv2 (-tr). Verify-or-install; a
# different installed copy is a STOP, never overwritten.
python3 "$HERE/scripts/install_single_stage_modules.py"

# Input folder: links to B's stored imagesTs files + B's map restricted to the pairs.
python3 "$HERE/scripts/select_single_stage_cases.py" --selection "$SELECTION"

# Provenance of the prediction folder (checkpoint sha256, trainer, plan, fold).
PROV=(--pred-dir "$S_PRED_DIR" --checkpoint "$CKPT_PATH" --trainer "$S_TRAINER"
      --plans-file "$S_PLAN_PATH" --fold "$FOLD")
if [[ -e "$S_PRED_DIR/prediction_provenance.json" ]]; then
    if ! python3 "$HERE/diagnostics/fov_prediction_provenance.py" check "${PROV[@]}"; then
        stop "$S_PRED_DIR was started with another checkpoint, trainer, plan or fold
      (see $S_PRED_DIR/prediction_provenance.json). --continue_prediction would mix two models.
      D1 does not delete predictions; move the folder away yourself."
    fi
    echo "[predict-S] provenance of $S_PRED_DIR matches; continuing"
elif compgen -G "$S_PRED_DIR/*.nii.gz" > /dev/null; then
    stop "$S_PRED_DIR holds predictions but no prediction_provenance.json: it is not known
      which checkpoint made them. Move the folder away yourself."
else
    python3 "$HERE/diagnostics/fov_prediction_provenance.py" write "${PROV[@]}"
fi

echo "[predict-S] nnUNetv2_predict d=$CTRL_DATASET_ID c=$CONFIGURATION tr=$S_TRAINER p=$S_PLAN_NAME f=$FOLD chk=$S_CHK (continue)"
echo "            checkpoint=$CKPT_PATH"
echo "            in=$S_INPUT_DIR"
echo "            out=$S_PRED_DIR"
nnUNetv2_predict \
    -i "$S_INPUT_DIR" -o "$S_PRED_DIR" \
    -d "$CTRL_DATASET_ID" -c "$CONFIGURATION" -tr "$S_TRAINER" \
    -p "$S_PLAN_NAME" -f "$FOLD" -chk "$S_CHK" --continue_prediction

python3 "$HERE/scripts/select_single_stage_cases.py" --selection "$SELECTION" \
    --count-predictions "$S_PRED_DIR"

echo "[predict-S] done: $S_PRED_DIR"
echo "[predict-S] next: the alignment check, before any metric is read:"
if [[ "$S_SENSITIVITY" == "1" ]]; then
    echo "            python3 nnunet-c/diagnostics/check_single_stage_alignment.py --fold $FOLD --selection $SELECTION --chk $S_CHK"
else
    echo "            python3 nnunet-c/diagnostics/check_single_stage_alignment.py --fold $FOLD --selection $SELECTION"
fi
