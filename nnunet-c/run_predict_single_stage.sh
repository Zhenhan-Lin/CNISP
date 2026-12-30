#!/usr/bin/env bash
# Single-stage control (Task D1, part D2): test predictions.
#
# The nnUNetv2_predict call of B (run_corrector_predict.sh, step 4) with these
# changes and nothing else:
#     -tr / -p                    the single-stage trainer and its derived plan
#     -prev_stage_predictions     not passed (there is no mask input)
#     -chk checkpoint_final.pth   the weights at the end of training, as every
#                                 other arm (B's and C's checkpoint_best.pth hold
#                                 their last-epoch weights; "nnUNet" used
#                                 checkpoint_final.pth)
# Same as B: nnUNet_compile=f, nnU-Net's defaults for mirroring and step size
# (neither is set here, as in B's call), --continue_prediction.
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
# It refuses to run when an installed runtime module, corrector_resampling.py or
# the single-stage trainer differs from the repository's, and installs nothing.
# Their SHA-256, the host, the GPU and the nnunetv2 / torch versions are written
# to provenance_<selection>.json in the prediction folder. Which checkpoint made
# the folder is recorded in it BEFORE predicting
# (diagnostics/fov_prediction_provenance.py); --continue_prediction is refused
# when the folder was started with another checkpoint, trainer or plan.
#
# Usage (GPU box; choose the GPU after nvidia-smi):
#   CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_predict_single_stage.sh 0 subset
#   CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_predict_single_stage.sh 0 all
#
# Task D2: a third argument names one of D2's trainers (lib/single_stage.py S_VARIANTS):
#   CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_predict_single_stage.sh 0 all <trainer>
# Its folders carry that trainer's tag (PHOTON_CT_CORR_S_single_<scratch|scratch1000>), its output
# folder must be new or empty, and after predicting it is counted how many of its files are on the
# grid of D1's prediction of the same case and step.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
USAGE="usage: CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_predict_single_stage.sh <fold> <subset|all> [trainer of D2]"
FOLD="${1:?$USAGE}"
SELECTION="${2:?$USAGE}"
TRAINER="${3:-}"
SUFFIX="${TRAINER#nnUNetTrainer_OrbitalSingleStage}"      # Scratch | Scratch1000 -> the tag below

: "${CUDA_VISIBLE_DEVICES:?choose a GPU after nvidia-smi:  CUDA_VISIBLE_DEVICES=<id> bash nnunet-c/run_predict_single_stage.sh $FOLD $SELECTION}"
: "${nnUNet_raw:?export nnUNet_raw (RUNBOOK.md section 0)}"
: "${nnUNet_preprocessed:?export nnUNet_preprocessed (RUNBOOK.md section 0)}"
: "${nnUNet_results:?export nnUNet_results (RUNBOOK.md section 0)}"
export nnUNet_compile=f

stop() { echo "" >&2; echo "STOP: $*" >&2; exit 2; }

# Gates: inventory training gate and its files unchanged, environment check,
# installed modules are the repository's (recorded), derived plan intact.
RUN_RECORD="$HERE/predictions/PHOTON_CT_CORR_S_single${SUFFIX:+_${SUFFIX,,}}/fold_$FOLD/provenance_$SELECTION.json"
if [[ -n "$TRAINER" && -n "$(ls -A "$(dirname "$RUN_RECORD")" 2>/dev/null)" ]]; then
    stop "$(dirname "$RUN_RECORD") is not empty. For a trainer of D2 the output folder must be
      new or empty (--continue_prediction would keep its older files); move it away yourself."
fi
[[ -e "$RUN_RECORD" ]] && stop "$RUN_RECORD exists: '$SELECTION' was predicted before (or stopped half-way).
      Nothing is overwritten; move that file away yourself to run this selection again."
S_ENV="$(python3 "$HERE/scripts/single_stage_env.py" --require env --require modules --require plan \
            --fold "$FOLD" --selection "$SELECTION" --record "$RUN_RECORD" ${TRAINER:+--trainer "$TRAINER"} \
            --what "test predictions of the single-stage control, fold $FOLD, $SELECTION, checkpoint_final.pth")" || exit 1
eval "$S_ENV"
[[ "$S_RUN_RECORD" == "$RUN_RECORD" ]] || stop "the run record is not where lib/single_stage.py names it"

FOLD_DIR="$S_MODEL_DIR/fold_$FOLD"
CKPT_PATH="$FOLD_DIR/$S_CHK"
if [[ ! -f "$CKPT_PATH" ]]; then
    rm -f "$RUN_RECORD"      # written a moment ago by this call; nothing was predicted
    stop "D1's training has not finished: no $CKPT_PATH"
fi
# checkpoint_final.pth must be that of a finished training of the full length
# (its stored epoch = num_epochs of debug.json).
if ! python3 "$HERE/scripts/regenerate_stage2.py" checkpoint --use final --fold-dir "$FOLD_DIR"; then
    rm -f "$RUN_RECORD"
    exit 1
fi

echo "================================================================"
echo "[predict-S] fold=$FOLD selection=$SELECTION checkpoint=$S_CHK"
echo "[predict-S] host $(hostname)  nnUNet_compile=$nnUNet_compile  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "[predict-S] run record (modules, versions): $RUN_RECORD"
echo "================================================================"

# Input folder: links to B's stored imagesTs files + B's map restricted to the pairs.
python3 "$HERE/scripts/select_single_stage_cases.py" --selection "$SELECTION" ${TRAINER:+--trainer "$TRAINER"}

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
    --count-predictions "$S_PRED_DIR" ${TRAINER:+--trainer "$TRAINER"}

echo "[predict-S] done: $S_PRED_DIR"
if [[ -n "$TRAINER" ]]; then
    echo "[predict-S] next: the table (an arm of D2 is read on the count above, not on an alignment record):"
    echo "            bash nnunet-c/run_build_regenerated_table.sh $FOLD $SELECTION with_single_stage $TRAINER"
    exit 0
fi
echo "[predict-S] next: the alignment check, before any metric is read (it waits for B's new"
echo "            predictions of '$SELECTION': bash nnunet-c/run_regenerate_stage2.sh B $FOLD $SELECTION):"
echo "            python3 nnunet-c/diagnostics/check_stage2_alignment.py --arm S --fold $FOLD --selection $SELECTION"
