#!/usr/bin/env bash
# Which checkpoint made B's stored test predictions? (Task D1, part A5)
#
# nnunetv2 does not store the checkpoint name with a prediction, so ONE stored
# test case of B is predicted again, from B's stored imagesTs and prevsegTs files
# (linked into a scratch folder, nothing copied or rebuilt), into a scratch
# folder, and compared with B's stored prediction: Dice per label and the number
# of differing voxels. Order: checkpoint_best.pth; checkpoint_final.pth when its
# weights differ; then the snapshots, newest first. The first bit-identical one
# ends the search.
#
# The nnUNetv2_predict call is the one of run_corrector_predict.sh (step 4) for
# control B, without --continue_prediction (the output folder is new).
#
# Reads:  B's results folder, B's stored test inputs and predictions, the inventory.
# Writes: nnunet-c/staging/_single_stage/ckpt_check_XXXXXX/   (scratch, new each run)
#         nnunet-c/staging/_single_stage/checkpoint_check.json (refuses to overwrite)
#
# Usage (GPU box, repo root, environment activated, RUNBOOK section-0 exports):
#   CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_check_b_checkpoint.sh
#   CASE=<B test case id> CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_check_b_checkpoint.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
: "${CUDA_VISIBLE_DEVICES:?choose a GPU after nvidia-smi:  CUDA_VISIBLE_DEVICES=<id> bash nnunet-c/run_check_b_checkpoint.sh}"
: "${nnUNet_raw:?export nnUNet_raw (RUNBOOK section 0)}"
: "${nnUNet_preprocessed:?export nnUNet_preprocessed (RUNBOOK section 0)}"
: "${nnUNet_results:?export nnUNet_results (RUNBOOK section 0)}"
export nnUNet_compile=f

# identities of B + the inventory gate (PASS, same files as when it was written)
S_ENV="$(python3 "$HERE/scripts/single_stage_env.py")" || exit 1
eval "$S_ENV"

OUT_JSON="$S_STAGING/checkpoint_check.json"
if [[ -e "$OUT_JSON" ]]; then
    echo "[ckpt-check] refusing to overwrite $OUT_JSON" >&2
    echo "             it already holds a result; move it away yourself to run the check again." >&2
    exit 2
fi

CK="$(python3 "$HERE/diagnostics/check_b_checkpoint.py" plan ${CASE:+--case "$CASE"})" || exit 1
eval "$CK"
for f in "$CK_B_IMAGE" "$CK_B_PREVSEG" "$CK_B_PRED"; do
    [[ -f "$f" ]] || { echo "[ckpt-check] missing stored file of B: $f" >&2; exit 2; }
done

SCRATCH="$(mktemp -d "$S_STAGING/ckpt_check_XXXXXX")"
mkdir "$SCRATCH/imagesTs" "$SCRATCH/prevsegTs"
ln -s "$CK_B_IMAGE" "$SCRATCH/imagesTs/${CK_CASE}_0000.nii.gz"
ln -s "$CK_B_PREVSEG" "$SCRATCH/prevsegTs/${CK_CASE}.nii.gz"

echo "================================================================"
echo "[ckpt-check] case        $CK_CASE  (slice spacing $CK_CASE_SPACING mm)"
echo "[ckpt-check] candidates  $CK_CANDIDATES"
echo "[ckpt-check] stored      $CK_B_PRED"
echo "[ckpt-check] scratch     $SCRATCH"
echo "[ckpt-check] GPU         CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES   nnUNet_compile=$nnUNet_compile"
echo "================================================================"

for CHK in $CK_CANDIDATES; do
    OUT="$SCRATCH/pred_${CHK%.pth}"
    echo "[ckpt-check] predict $CK_CASE with $CHK"
    nnUNetv2_predict \
        -i "$SCRATCH/imagesTs" -o "$OUT" \
        -d "$CTRL_DATASET_ID" -c "$CONFIGURATION" -tr "$B_TRAINER" \
        -p "$B_PLAN_NAME" -f "$B_FOLD" -chk "$CHK" \
        -prev_stage_predictions "$SCRATCH/prevsegTs"
    rc=0
    python3 "$HERE/diagnostics/check_b_checkpoint.py" compare \
        --stored "$CK_B_PRED" --new "$OUT/${CK_CASE}.nii.gz" \
        --checkpoint "$CHK" --scratch "$SCRATCH" || rc=$?
    if [[ "$rc" -eq 0 ]]; then
        break                       # bit-identical: found
    elif [[ "$rc" -ne 10 ]]; then
        exit "$rc"                  # 10 = different, try the next; anything else is an error
    fi
done

python3 "$HERE/diagnostics/check_b_checkpoint.py" decide \
    --scratch "$SCRATCH" --case "$CK_CASE" --out "$OUT_JSON"
