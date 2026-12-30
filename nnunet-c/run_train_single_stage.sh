#!/usr/bin/env bash
# Train the single-stage control arm (Task D1): the reported U-CRC run (control B)
# with ONE thing removed, the first-stage mask as network input.
#
#   nnUNetv2_train <855> 3d_fullres <fold> -p nnUNetPlansFinetuneSingle \
#       -tr nnUNetTrainer_OrbitalSingleStage \
#       -pretrained_weights <Dataset835 fold-2 checkpoint_final.pth, NOT adapted>
#
# Everything else is B's and comes from B's own records, not from this file:
#   * dataset, configuration, the Dataset835 checkpoint: scripts/corrector_env.py --control B
#   * fold, epochs, LR, strata, stratified batching: B's debug.json (through the
#     inventory). Where corrector.yaml says something else, B's record wins and
#     the launcher says so.
#   * nnUNet_compile=f, as run_train.sh exports for B
#   * the preprocessed arrays and splits_final.json of Dataset855 (nothing is
#     preprocessed, resampled or planned again)
#
# Training gate: the inventory's training gate (facts, A1 to A4), the environment
# check (B0) and the smoke test passed. It does not wait for the new predictions
# of B and C; every comparison does. A trainer of Task D2 (--scratch) is not asked
# for the smoke record (decision of 2026-12-30): the record is of D1's class, from
# the trainer file as it was before the classes of D2 were added to it.
# It refuses to run when an installed runtime module, corrector_resampling.py or
# the single-stage trainer differs from the repository's, and installs nothing.
# Their SHA-256, the host, the GPU and the nnunetv2 / torch versions are recorded
# in nnunet-c/staging/_single_stage/runs/train_fold<fold>_<time>.json.
#
# Reads:  the above.
# Writes: that record, and
#         $nnUNet_results/Dataset855_*/nnUNetTrainer_OrbitalSingleStage__nnUNetPlansFinetuneSingle__3d_fullres/
#         A fresh start refuses a fold folder that already exists.
#
# Usage (GPU box, repo root, environment activated, RUNBOOK section-0 exports):
#   CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_train_single_stage.sh <fold>
#   RESUME=1 CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_train_single_stage.sh <fold>   # after an interruption
#
# Task D2 (the same network from nnU-Net's own random initialisation):
#   --scratch <trainer>   train that class (lib/single_stage.py S_VARIANTS; it lives in D1's
#                         trainer file) and leave out -pretrained_weights. Everything else is
#                         passed as for D1. The class name gives its own results folder.
#   --dry-run             print the training command (D1's, then this call's) and start nothing
#   CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_train_single_stage.sh <fold> --scratch <trainer> [--dry-run]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
FOLD="${1:?usage: CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_train_single_stage.sh <fold>}"
: "${CUDA_VISIBLE_DEVICES:?choose a GPU after nvidia-smi:  CUDA_VISIBLE_DEVICES=<id> bash nnunet-c/run_train_single_stage.sh $FOLD}"
: "${nnUNet_raw:?export nnUNet_raw (RUNBOOK section 0)}"
: "${nnUNet_preprocessed:?export nnUNet_preprocessed (RUNBOOK section 0)}"
: "${nnUNet_results:?export nnUNet_results (RUNBOOK section 0)}"
# torch.compile off, as run_train.sh has it for B
export nnUNet_compile=f
SCRATCH=""
DRY_RUN=0
shift
while (( $# )); do
    case "$1" in
        --scratch) SCRATCH="${2:?--scratch needs a trainer class}"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

# Gates (each one stops the launcher): inventory training gate PASS and its files
# unchanged; environment check passed; installed modules are the repository's;
# derived plan exact; smoke test passed for this inventory, plan, trainer file
# and Dataset835 checkpoint.
# Also exports CORRECTOR_EPOCHS / _LR / _STRATA / _STRATIFIED (and the prior-aug
# knobs, which have no effect without prior channels) with B's recorded values.
# A fold other than the one B was trained on is refused there too (same fold, same split).
RUN_RECORD="$HERE/staging/_single_stage/runs/train_fold${FOLD}_$(date +%Y%m%d_%H%M%S).json"
RECORD=(--record "$RUN_RECORD" --what "training of the single-stage control, fold $FOLD, RESUME=${RESUME:-0}${SCRATCH:+, $SCRATCH}")
if [[ "$DRY_RUN" == 1 ]]; then RECORD=(); RUN_RECORD="none (dry run)"; fi
SMOKE="--require smoke"
[[ -z "$SCRATCH" ]] || SMOKE=""          # Task D2: see "Training gate" above
S_ENV="$(python3 "$HERE/scripts/single_stage_env.py" --fold "$FOLD" ${SCRATCH:+--trainer "$SCRATCH"} \
    --require env --require modules --require plan $SMOKE --export-training-env \
    ${RECORD[@]+"${RECORD[@]}"})" || exit 1
eval "$S_ENV"

FOLD_DIR="$S_MODEL_DIR/fold_$FOLD"
echo "================================================================"
echo "[train-S] dataset $CTRL_DATASET_ID ($CTRL_DATASET_NAME)  $CONFIGURATION  fold $FOLD"
echo "[train-S] plan $S_PLAN_NAME   trainer $S_TRAINER"
echo "[train-S] results -> $FOLD_DIR"
echo "[train-S] host $(hostname)   GPU: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES   nnUNet_compile=$nnUNet_compile"
echo "[train-S] run record (modules, versions): $RUN_RECORD"
echo "[train-S] B's recorded settings, exported:"
env | grep '^CORRECTOR_' | sort | sed 's/^/[train-S]   /'
echo "================================================================"

# The training command of a fresh start. --scratch leaves out -pretrained_weights.
CMD=(nnUNetv2_train "$CTRL_DATASET_ID" "$CONFIGURATION" "$FOLD" -p "$S_PLAN_NAME" -tr "$S_TRAINER")
[[ -n "$SCRATCH" ]] || CMD+=(-pretrained_weights "$REF_CKPT")
if [[ "$DRY_RUN" == 1 ]]; then
    echo "[train-S] dry run, nothing is started. D1's training command, then the command of this call:"
    echo "nnUNetv2_train $CTRL_DATASET_ID $CONFIGURATION $FOLD -p $S_PLAN_NAME -tr $D1_TRAINER -pretrained_weights $REF_CKPT"
    echo "${CMD[*]}"
    exit 0
fi

if [[ "${RESUME:-0}" == "1" ]]; then
    # nnUNetv2_train --c takes checkpoint_final, else checkpoint_latest, else
    # checkpoint_best, else prints a warning and starts a NEW training from random
    # weights. Only the second case is a continuation of this run.
    if [[ -f "$FOLD_DIR/checkpoint_final.pth" ]]; then
        echo "[train-S] $FOLD_DIR/checkpoint_final.pth exists: the training is finished. Nothing started." >&2
        exit 2
    fi
    if [[ ! -f "$FOLD_DIR/checkpoint_latest.pth" ]]; then
        echo "[train-S] RESUME=1 but there is no $FOLD_DIR/checkpoint_latest.pth." >&2
        echo "          --c would restart from checkpoint_best.pth or from random weights." >&2
        echo "          Nothing started. Move the fold folder away and start fresh instead." >&2
        exit 2
    fi
    echo "[train-S] RESUME: nnUNetv2_train $CTRL_DATASET_ID $CONFIGURATION $FOLD -p $S_PLAN_NAME -tr $S_TRAINER --c"
    nnUNetv2_train "$CTRL_DATASET_ID" "$CONFIGURATION" "$FOLD" \
        -p "$S_PLAN_NAME" -tr "$S_TRAINER" --c
else
    if [[ -e "$FOLD_DIR" ]]; then
        echo "[train-S] refusing to start: $FOLD_DIR already exists." >&2
        echo "          An interrupted run is continued with RESUME=1; a run to discard is moved away by you." >&2
        exit 2
    fi
    echo "[train-S] ${CMD[*]}"
    "${CMD[@]}"
fi

echo "[train-S] done: $FOLD_DIR"
