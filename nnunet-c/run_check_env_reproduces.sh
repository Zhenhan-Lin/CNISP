#!/usr/bin/env bash
# Environment check (B0): does this environment reproduce the mask that B's
# training exported at its end, with its final weights?
#
#   CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_check_env_reproduces.sh
#
# One case of B's fold_<fold>/validation is predicted again from its raw image
# and the prior B trained with, with checkpoint_final.pth, into a scratch folder
# under nnunet-c/staging/_stage2_regen/, and compared with the stored export.
# Reads B's results folder and $nnUNet_raw. Writes the scratch folder and
# nnunet-c/staging/_stage2_regen/env_check.json; refuses to overwrite that file.
# Installs nothing: it refuses when the installed runtime modules differ from
# the repository. FOLD (default 0) and CASE (a validation case) can be set.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
: "${CUDA_VISIBLE_DEVICES:?choose a GPU after nvidia-smi:  CUDA_VISIBLE_DEVICES=<id> bash nnunet-c/run_check_env_reproduces.sh}"
: "${nnUNet_raw:?export nnUNet_raw (RUNBOOK section 0)}"
: "${nnUNet_preprocessed:?export nnUNet_preprocessed (RUNBOOK section 0)}"
: "${nnUNet_results:?export nnUNet_results (RUNBOOK section 0)}"
export nnUNet_compile=f
FOLD="${FOLD:-0}"
STAGING="$HERE/staging/_stage2_regen"
OUT_JSON="$STAGING/env_check.json"

if [[ -e "$OUT_JSON" ]]; then
    echo "[env-check] refusing to overwrite $OUT_JSON" >&2
    echo "            it already holds a result; move it away yourself to run the check again." >&2
    exit 2
fi

EC="$(python3 "$HERE/diagnostics/check_env_reproduces.py" plan --fold "$FOLD" ${CASE:+--case "$CASE"})" || exit 1
eval "$EC"
for f in "$EC_IMAGE" "$EC_STORED" "$EC_CKPT"; do
    [[ -f "$f" ]] || { echo "[env-check] missing: $f" >&2; exit 2; }
done

mkdir -p "$STAGING"
SCRATCH="$(mktemp -d "$STAGING/env_check_XXXXXX")"
mkdir "$SCRATCH/imagesTs"
ln -s "$EC_IMAGE" "$SCRATCH/imagesTs/${EC_CASE}_0000.nii.gz"
PREV=()
if [[ "$EC_MODE" == "B" ]]; then
    [[ -f "$EC_PRIOR" ]] || { echo "[env-check] missing: $EC_PRIOR" >&2; exit 2; }
    mkdir "$SCRATCH/prevsegTs"
    ln -s "$EC_PRIOR" "$SCRATCH/prevsegTs/${EC_CASE}.nii.gz"
    PREV=(-prev_stage_predictions "$SCRATCH/prevsegTs")
fi

echo "================================================================"
echo "[env-check] mode    $EC_MODE   case $EC_CASE"
echo "[env-check] stored  $EC_STORED"
echo "[env-check] scratch $SCRATCH"
echo "[env-check] GPU     CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES   nnUNet_compile=$nnUNet_compile"
echo "[env-check] nnUNetv2_predict -i $SCRATCH/imagesTs -o $SCRATCH/pred -d $EC_D -c $EC_C -tr $EC_TR -p $EC_P -f $EC_F -chk checkpoint_final.pth ${PREV[*]}"
echo "================================================================"
nnUNetv2_predict \
    -i "$SCRATCH/imagesTs" -o "$SCRATCH/pred" \
    -d "$EC_D" -c "$EC_C" -tr "$EC_TR" -p "$EC_P" -f "$EC_F" -chk checkpoint_final.pth "${PREV[@]}"

python3 "$HERE/diagnostics/check_env_reproduces.py" compare \
    --mode "$EC_MODE" --case "$EC_CASE" --stored "$EC_STORED" --new "$SCRATCH/pred/${EC_CASE}.nii.gz" \
    --checkpoint "$EC_CKPT" --modules-sha "$EC_MODULES_SHA" --out "$OUT_JSON"
