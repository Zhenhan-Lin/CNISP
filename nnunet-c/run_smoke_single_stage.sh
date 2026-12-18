#!/usr/bin/env bash
# Smoke test of the single-stage control arm (Task D1, part E). Run it on the GPU
# box before the training. It trains nothing that is kept: nnUNet_results points
# at a new scratch folder for this process, so the real results tree is not
# written, and nnUNet_compile=f as for B.
#
# What it checks is in nnunet-c/diagnostics/smoke_single_stage.py (1 input channel,
# starting weights = the Dataset835 checkpoint, two batches, the transforms against
# B's, two training steps + one validation step, debug.json against B's).
#
# Reads:  the inventory, B's plan and debug.json, the derived plan, the preprocessed
#         arrays, the Dataset835 checkpoint.
# Writes: nnunetv2/training/nnUNetTrainer/nnUNetTrainer_OrbitalSingleStage.py (if absent)
#         nnunet-c/staging/_single_stage/smoke_XXXXXX/          (scratch, new each run)
#         nnunet-c/staging/_single_stage/smoke_pass.json        (only on PASS; never overwritten)
#
# Usage (GPU box, repo root, environment activated, RUNBOOK section-0 exports):
#   CUDA_VISIBLE_DEVICES=<gpu> bash nnunet-c/run_smoke_single_stage.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
: "${CUDA_VISIBLE_DEVICES:?choose a GPU after nvidia-smi:  CUDA_VISIBLE_DEVICES=<id> bash nnunet-c/run_smoke_single_stage.sh}"
: "${nnUNet_raw:?export nnUNet_raw (RUNBOOK section 0)}"
: "${nnUNet_preprocessed:?export nnUNet_preprocessed (RUNBOOK section 0)}"
: "${nnUNet_results:?export nnUNet_results (RUNBOOK section 0)}"

# Gates: inventory PASS (and its files unchanged), derived plan in place and exact.
# Also exports CORRECTOR_EPOCHS / _LR / _STRATA / _STRATIFIED (and the prior-aug
# knobs) with the values B's debug.json records.
# Gates: the inventory's training gate, the environment check (B0), the installed
# modules are the repository's (nothing is installed here; their SHA-256, host,
# GPU and versions are recorded), the derived plan is exact.
S_ENV="$(python3 "$HERE/scripts/single_stage_env.py" --require env --require modules --require plan \
    --export-training-env \
    --record "$HERE/staging/_single_stage/runs/smoke_$(date +%Y%m%d_%H%M%S).json" \
    --what "smoke test of the single-stage control")" || exit 1
eval "$S_ENV"

if [[ -e "$S_STAGING/smoke_pass.json" ]]; then
    echo "[smoke] refusing to overwrite $S_STAGING/smoke_pass.json" >&2
    echo "        the smoke test already passed; move the file away yourself to run it again." >&2
    exit 2
fi

REAL_RESULTS="$nnUNet_results"
SCRATCH="$(mktemp -d "$S_STAGING/smoke_XXXXXX")"
mkdir "$SCRATCH/results"
export nnUNet_results="$SCRATCH/results"
export nnUNet_compile=f

echo "================================================================"
echo "[smoke] real results tree (not written): $REAL_RESULTS"
echo "[smoke] nnUNet_results for this process:  $nnUNet_results"
echo "[smoke] GPU: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES   nnUNet_compile=$nnUNet_compile"
echo "[smoke] B's recorded settings, exported:"
env | grep '^CORRECTOR_' | sort | sed 's/^/[smoke]   /'
echo "================================================================"

python3 "$HERE/diagnostics/smoke_single_stage.py" --real-results "$REAL_RESULTS"
