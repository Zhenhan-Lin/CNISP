#!/usr/bin/env bash
# Stored-prediction check (B1), report only: one stored test case of a stage-2
# arm predicted again with checkpoint_final.pth and compared with the stored file.
#
#   CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_check_stored_prediction.sh <B|C>
#
# Runs after the environment check (B0) passed; it does not need the inventory.
# Reads the control's results folder, its stored test inputs and its stored
# prediction. Writes a scratch folder under nnunet-c/staging/_stage2_regen/ and
# stored_check_<B|C>.json there; refuses to overwrite that file. Installs
# nothing. FOLD (default 0) and CASE (a case id of the table) can be set.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
CONTROL="${1:?usage: CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_check_stored_prediction.sh <B|C>}"
: "${CUDA_VISIBLE_DEVICES:?choose a GPU after nvidia-smi:  CUDA_VISIBLE_DEVICES=<id> bash nnunet-c/run_check_stored_prediction.sh $CONTROL}"
: "${nnUNet_raw:?export nnUNet_raw (RUNBOOK section 0)}"
: "${nnUNet_preprocessed:?export nnUNet_preprocessed (RUNBOOK section 0)}"
: "${nnUNet_results:?export nnUNet_results (RUNBOOK section 0)}"
export nnUNet_compile=f
FOLD="${FOLD:-0}"
STAGING="$HERE/staging/_stage2_regen"

SP="$(python3 "$HERE/diagnostics/check_stored_prediction.py" plan --control "$CONTROL" --fold "$FOLD" ${CASE:+--case "$CASE"})" || exit 1
eval "$SP"
for f in "$SP_IMAGE" "$SP_PREVSEG" "$SP_STORED" "$SP_CKPT"; do
    [[ -f "$f" ]] || { echo "[stored-check] missing: $f" >&2; exit 2; }
done

mkdir -p "$STAGING"
SCRATCH="$(mktemp -d "$STAGING/stored_check_${CONTROL}_XXXXXX")"
mkdir "$SCRATCH/imagesTs" "$SCRATCH/prevsegTs"
ln -s "$SP_IMAGE" "$SCRATCH/imagesTs/${SP_CASE}_0000.nii.gz"
ln -s "$SP_PREVSEG" "$SCRATCH/prevsegTs/${SP_CASE}.nii.gz"

echo "================================================================"
echo "[stored-check] control $CONTROL (\"$SP_ARM\")   case $SP_CASE  (slice spacing $SP_SPACING mm)"
echo "[stored-check] stored  $SP_STORED"
echo "[stored-check] scratch $SCRATCH"
echo "[stored-check] GPU     CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES   nnUNet_compile=$nnUNet_compile"
echo "================================================================"
nnUNetv2_predict \
    -i "$SCRATCH/imagesTs" -o "$SCRATCH/pred" \
    -d "$SP_D" -c "$SP_C" -tr "$SP_TR" -p "$SP_P" -f "$SP_F" -chk checkpoint_final.pth \
    -prev_stage_predictions "$SCRATCH/prevsegTs"

python3 "$HERE/diagnostics/check_stored_prediction.py" compare --control "$CONTROL" \
    --case "$SP_CASE" --stored "$SP_STORED" --new "$SCRATCH/pred/${SP_CASE}.nii.gz"
