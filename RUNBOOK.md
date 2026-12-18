# nnUNet-C Corrector — Master Runbook

Authoritative, detailed run instructions for the **current** corrector pipeline
(supersedes the older `nnunet-c/CASCADE_RUNBOOK.md`). Covers arms A/B/C, the
native-cascade (Route A) path for arm C, single-case testing, cleanup/reset, and
what to check at each stage. The FOV-truncation experiment has its own file:
**`RUNBOOK_FOV.md`**.

- **Arm A** = plain 835 nnUNet on the degraded CT (`Dataset835_PHOTON_CT_QAfiltered`,
  external — nothing to build/train).
- **Arm B** = stacked nnUNet-prior corrector (`Dataset855_PHOTON_CT_CORR_B_stacked`,
  5-ch image).
- **Arm C** = CNISP-prior corrector (`Dataset845_PHOTON_CT_CORR_C_cnisp`). The
  **current** C uses the **native cascade (Route A)**: image = 1-ch CT, the CNISP
  prior rides a per-case `seg_prev`, folded in by `MoveSegAsOneHot` after intensity
  aug. Its parallel prior dataset is `Dataset846_PHOTON_CT_CORR_C_cnisp_prior`.

All commands run from the repo root (`CNISP/`). `$CFG=3d_fullres`, `$PLAN=nnUNetPlansFinetune`.

---

## 0. Prerequisites (GPU/data box)

```bash
# nnUNet env (must be exported in every shell)
export nnUNet_raw=/fs5/p_masi/linz18/EyeSegmentation/nnUNet_raw
export nnUNet_preprocessed=/fs5/p_masi/linz18/EyeSegmentation/nnUNet_preprocessed
export nnUNet_results=/fs5/p_masi/linz18/EyeSegmentation/nnUNet_results
# torch.compile off by default (broken forward passes on some CUDA combos)
export nnUNet_compile=f
```
- Python venv with `nnunetv2` (2.6.3), `batchgeneratorsv2`, `blosc2`, torch, numpy,
  scipy, nibabel. The corrector modules are installed INTO nnunetv2 site-packages by
  `run_train.sh` / `run_corrector_predict.sh` (idempotent copies) — you never edit
  site-packages by hand.
- Config: `nnunet-c/configs/corrector.yaml` (identities/paths/schedule). Inspect the
  resolved env for any control with:
  ```bash
  eval "$(python3 nnunet-c/scripts/corrector_env.py --control C)"; env | grep -E 'CTRL_|CORRECTOR_|REF_|DATA_'
  ```

### Dataset identities (from corrector.yaml)
| Arm | id | name | image | prior |
|---|---|---|---|---|
| A | 835 | PHOTON_CT_QAfiltered | 1-ch CT | — (external) |
| B | 855 | PHOTON_CT_CORR_B_stacked | 5-ch | nnUNet pred (ch1–4) |
| C (cascade) | 845 | PHOTON_CT_CORR_C_cnisp | 1-ch CT | CNISP `seg_prev` (Dataset846) |
| C prior | 846 | PHOTON_CT_CORR_C_cnisp_prior | 1-ch CT | (label = CNISP prior) |
| ref | 835 | PHOTON_CT_QAfiltered | plan `nnUNetPlans`, json `nnUNetPlans_iso05`, fold 2 |

### Env-var quick reference
`run_train.sh <B|C> <fold>`:
`CASCADE`(default 1) · `SKIP_PREPROCESS`(default 1) · `PREPROCESS_NP` · `MASK_INIT`(zero) ·
`RESUME`(0/1) · `PLAN_NAME` · `CONFIG` · `CORRECTOR_TRAINER` · `CORRECTOR_EPOCHS/LR`
(from config `finetune:`) · cascade trainer knobs `CORRECTOR_PRIOR_AUG`(default 1 =
new prior-channel aug ON; `0` = stock cascade morph only) · `CORRECTOR_STRATIFIED`(1) ·
`CORRECTOR_STRATA`("3,6,9") · `CORRECTOR_JITTER_VOXELS`("4,2,2") ·
`CORRECTOR_DROP_ALL`(0.1) · `CORRECTOR_DROP_EACH`(0.25).

`run_corrector_predict.sh <B|C> <fold>`:
`CASCADE`(default 1) · `CHK`(checkpoint_best.pth) · `CNISP_CHK`(latest) · `GPUS` · `GRID`(iso) ·
`RUN_CNISP`(auto) · `EMIT_ISO`(auto) · `ISO_MM` · `BUILD_STEPS`(auto) · `REBUILD_TESTSET` ·
`FORCE` · `RUN_EVAL`(1) · `SOURCE`/`BUILD_CASEFILE` (single-case) · `RESUME_FROM_LATENT`.

---

## 1. Arm C — native cascade (the current corrected pipeline)

### Stage 0 — CNISP TRAIN prelabels (the prior source)
Generates `data/cnisp_pred_train_iso/` (iso-0.5 CNISP decode), the ch1–4 / prior:
```bash
EMIT_ISO=1 STEPS=3,6,9 bash nnunet-c/run_corrector_cnisp.sh    # gpu0+gpu1; DEVICES="0 1 cpu" to add CPU
#   RERUN_FAILED=1 bash nnunet-c/run_corrector_cnisp.sh        # retry only crashed shards
#   SKIP_EXISTING=0 ...                                        # recompute all (regenerate latents)
```
Check: `nnunet-c/data/cnisp_pred_train_iso/native_space_step_XX/*_cnisp_iso_stepXX.nii.gz` +
`manifest_by_source/<source_id>.json`; worker logs in `nnunet-c/logs/`.

### Stage 1 — degraded CTs + manifest
```bash
python nnunet-c/scripts/build_corrector_data.py --steps 3,6,9 --target-samples 200
#   --force to re-degrade existing images
```
Writes `nnunet-c/data/images/{case}_step{XX}_0000.nii.gz` +
`nnunet-c/data/corrector_data_manifest.json`.
Check: `ls nnunet-c/data/images | wc -l` and the manifest `cases[*].steps[*].kept`.

### Stage 2 — build the two cascade datasets (845 main + 846 prior)
```bash
python nnunet-c/scripts/build_corrector_dataset.py \
    --control C --layout cascade --steps 3,6,9 --max-samples 200 [--workers 8]
```
Writes `$nnUNet_raw/Dataset845_PHOTON_CT_CORR_C_cnisp/{imagesTr,labelsTr}` (1-ch CT + GT)
and `$nnUNet_raw/Dataset846_PHOTON_CT_CORR_C_cnisp_prior/{imagesTr,labelsTr}` (same CT +
CNISP prior label), each with `dataset.json` (1 image channel).
Check: `python -c "import json;print(json.load(open('$nnUNet_raw/Dataset845_PHOTON_CT_CORR_C_cnisp/dataset.json'))['channel_names'])"` → `{'0': 'CT'}`.

### Stage 3 — cascade plan + preprocess BOTH
```bash
nnUNetv2_extract_fingerprint -d 845 --verify_dataset_integrity && nnUNetv2_plan_experiment -d 845
nnUNetv2_extract_fingerprint -d 846 --verify_dataset_integrity && nnUNetv2_plan_experiment -d 846

export PLAN=nnUNetPlansFinetune
export CFG=3d_fullres

python nnunet-c/scripts/build_finetune_plan.py --control C --cascade --out-plan-name "$PLAN"
# give 846 the SAME plan (identical geometry):
python3 - <<'PY'
import json, os
pp = os.environ["nnUNet_preprocessed"]
d = json.load(open(f"{pp}/Dataset845_PHOTON_CT_CORR_C_cnisp/nnUNetPlansFinetune.json"))
d["dataset_name"] = "Dataset846_PHOTON_CT_CORR_C_cnisp_prior"
d["configurations"]["3d_fullres"].pop("previous_stage", None)   # prior is not a cascade
json.dump(d, open(f"{pp}/Dataset846_PHOTON_CT_CORR_C_cnisp_prior/nnUNetPlansFinetune.json", "w"), indent=2)
print("wrote 846 plan")
PY
nnUNetv2_preprocess -d 845 -plans_name "$PLAN" -c "$CFG"
nnUNetv2_preprocess -d 846 -plans_name "$PLAN" -c "$CFG"
```
Check: `plan_after.json` has `configurations.3d_fullres.previous_stage = cnisp_prior`
and NO `resampling_fn_data`; the printed `overrides` list from build_finetune_plan.

### Stage 4 — relocate the prior into the seg_prev slot + gate
```bash
python nnunet-c/scripts/relocate_prevseg.py --control C --plan-name "$PLAN"   # add --move to free 846 disk
python nnunet-c/diagnostics/check_preprocessed.py --control C --plan-name "$PLAN" --cascade
```
The seg_prev folder is keyed by the **training trainer class name**:
`$nnUNet_results/Dataset845_.../<TRAINER>__${PLAN}__cnisp_prior/predicted_next_stage/${CFG}/`.
Both commands default `--trainer nnUNetTrainer_OrbitalCascade`; if you train with a
different `-tr`, pass the SAME `--trainer` to both (else training reads a different
folder and fails "seg_prev not found").
Check: relocate prints `dest now has seg_prev for N/N main cases`; the gate prints
**PASS** (1-ch data z-scored to 835 stats, seg_prev integer {0..4} on the data grid,
labels ⊆ {0..4}).

### Stage 5 — train (installs modules, adapts 835 1→5ch, trains)
```bash
CASCADE=1 SKIP_PREPROCESS=1 \
CORRECTOR_TRAINER=nnUNetTrainer_OrbitalCascade \
bash nnunet-c/run_train.sh C 0
#   RESUME=1 ...  to continue an interrupted run (nnUNetv2_train --c)
```
Check the train log: `num_input_channels: 5`, no "seg_prev not found", and the
`[StepStratified]` loader message. Periodic snapshots land as
`$nnUNet_results/Dataset845_*/nnUNetTrainer_OrbitalCascade__${PLAN}__${CFG}/fold_0/checkpoint_epoch_XXXX.pth`.

### Stage 6 — predict + eval
```bash
CASCADE=1 CORRECTOR_TRAINER=nnUNetTrainer_OrbitalCascade CHK=checkpoint_best.pth \
bash nnunet-c/run_corrector_predict.sh C 0
```
Builds a 1-ch CT testset + `prevsegTs/` and runs
`nnUNetv2_predict … -prev_stage_predictions <prevsegTs>` then `eval_corrector.py`.
Outputs: `nnunet-c/predictions/PHOTON_CT_CORR_C_cnisp/eval_C_fold0.csv` (+ `_by_step.csv`).

### Stage 7 — refinement metrics + stratified checkpoint selection
```bash
MAP=nnunet-c/test_input/PHOTON_CT_CORR_C_cnisp/test_cases_map.json
PRED=nnunet-c/predictions/PHOTON_CT_CORR_C_cnisp/fold_0
# ASSD/HD95/NSD + volume + signed bias (reuses simulation.evaluation.surface_metrics):
python nnunet-c/diagnostics/eval_corrector.py --map $MAP --pred-dir $PRED --full-metrics

# whole-volume, step-stratified checkpoint selection over the periodic snapshots:
python nnunet-c/diagnostics/select_checkpoint.py \
    --map $MAP --images-ts nnunet-c/test_input/PHOTON_CT_CORR_C_cnisp/imagesTs \
    --dataset-id 845 --plan-name "$PLAN" --configuration "$CFG" \
    --trainer nnUNetTrainer_OrbitalCascade --fold 0 \
    --checkpoints "$nnUNet_results/Dataset845_*/*/fold_0/checkpoint_epoch*.pth" \
    --work-dir nnunet-c/predictions/_select_C --criterion stratified_mean

# fair B-vs-C on the shared (source,step) set:
python nnunet-c/diagnostics/eval_corrector.py --map $MAP --pred-dir $PRED \
    --intersect-with nnunet-c/test_input/PHOTON_CT_CORR_B_stacked/test_cases_map.json
```

---

## 2. Arm B — same cascade + aug as C (default; prior = nnUNet pred)
Arm B trains with the **identical** native-cascade + OrbitalCascade aug as C (the
default now) — only the prior source differs (nnUNet pred vs CNISP). Repeat §1
Stages 1–7 with `--control B` (datasets `855` main + `856` prior; the prior label =
the 835 nnUNet pred under `data/nnunet_pred/`, produced by the nnUNet sweep):
```bash
python nnunet-c/scripts/build_corrector_dataset.py --control B --layout cascade \
    --steps 3,6,9 --max-samples 200 --require-cnisp
# then §1 Stages 3-4 with --control B: build_finetune_plan --control B --cascade;
# copy the plan to 856; preprocess 855 + 856; relocate_prevseg --control B;
# check_preprocessed --control B --cascade
# Stage 3: fingerprint/plan 两个 + cascade plan + 复制 plan 给 856 + 预处理两个
nnUNetv2_extract_fingerprint -d 855 --verify_dataset_integrity && nnUNetv2_plan_experiment -d 855
nnUNetv2_extract_fingerprint -d 856 --verify_dataset_integrity && nnUNetv2_plan_experiment -d 856

python nnunet-c/scripts/build_finetune_plan.py --control B --cascade --out-plan-name "$PLAN"
python3 - <<'PY'
import json, os
pp = os.environ["nnUNet_preprocessed"]
d = json.load(open(f"{pp}/Dataset855_PHOTON_CT_CORR_B_stacked/nnUNetPlansFinetune.json"))
d["dataset_name"] = "Dataset856_PHOTON_CT_CORR_B_stacked_prior"
d["configurations"]["3d_fullres"].pop("previous_stage", None)
json.dump(d, open(f"{pp}/Dataset856_PHOTON_CT_CORR_B_stacked_prior/nnUNetPlansFinetune.json","w"), indent=2)
print("wrote 856 plan")
PY
nnUNetv2_preprocess -d 855 -plans_name "$PLAN" -c 3d_fullres
nnUNetv2_preprocess -d 856 -plans_name "$PLAN" -c 3d_fullres
# Stage 4: relocate + gate（--control B）
python nnunet-c/scripts/relocate_prevseg.py --control B --plan-name "$PLAN"
python nnunet-c/diagnostics/check_preprocessed.py --control B --plan-name "$PLAN" --cascade

bash nnunet-c/run_train.sh B 0                 # CASCADE=1 + OrbitalCascade are the defaults
bash nnunet-c/run_corrector_predict.sh B 0
```
Legacy stacked B (old 5-ch image, no prior-aug): build WITHOUT `--layout cascade` and run
`CASCADE=0 CORRECTOR_TRAINER=nnUNetTrainer_corrector bash nnunet-c/run_train.sh B 0`
(its `check_preprocessed` then verifies ch1–4 are binary instead of seg_prev).

---

## 3. Single-case test (fast iteration)
`SOURCE=<source_id>` (or `BUILD_CASEFILE=<file>`) restricts predict to ONE image into
ISOLATED `test_input_single/` + `predictions_single/` (never clobbers the full run).
Pair with `RUN_CNISP=0` to reuse existing CNISP preds:
```bash
# cascade single-case:
CASCADE=1 CORRECTOR_TRAINER=nnUNetTrainer_OrbitalCascade \
RUN_CNISP=0 SOURCE=atlas_orbit0001_ubMask_al2_fill BUILD_STEPS=auto \
bash nnunet-c/run_corrector_predict.sh C 0

# a config variant (e.g. a rollback config):
RUN_CNISP=0 SOURCE=atlas_orbit0001_ubMask_al2_fill BUILD_STEPS=auto \
CONFIG=nnunet-c/configs/corrector_rollback_buggy_train.yaml \
bash nnunet-c/run_corrector_predict.sh C 0
```
Check: `nnunet-c/predictions_single/PHOTON_CT_CORR_C_cnisp/fold_0/*.nii.gz` + the printed
per-step Dice.

---

## 4. Cleanup / reset (force regeneration)
nnUNet preprocessing has **no resume** — to rebuild a stage you delete its outputs first.

```bash
RAW=$nnUNet_raw/Dataset845_PHOTON_CT_CORR_C_cnisp
PP=$nnUNet_preprocessed/Dataset845_PHOTON_CT_CORR_C_cnisp
PRIORPP=$nnUNet_preprocessed/Dataset846_PHOTON_CT_CORR_C_cnisp_prior
RES=$nnUNet_results/Dataset845_PHOTON_CT_CORR_C_cnisp

# re-build the raw dataset (Stage 2):        rm -rf "$RAW/imagesTr" "$RAW/labelsTr"
# re-preprocess 845 (Stage 3):               rm -rf "$PP/nnUNetPlansFinetune_3d_fullres" "$PP"/predicted_next_stage "$PP"/*.json
# re-preprocess the prior 846:               rm -rf "$PRIORPP/nnUNetPlansFinetune_3d_fullres"
# re-relocate seg_prev (Stage 4):            rm -rf "$PP"/predicted_next_stage   # then rerun relocate_prevseg
# retrain from scratch (Stage 5):            rm -rf "$RES/nnUNetTrainer_OrbitalCascade__nnUNetPlansFinetune__3d_fullres/fold_0"   # or RESUME=1 to continue
# rebuild the test inputs (Stage 6):         rm -rf nnunet-c/test_input/PHOTON_CT_CORR_C_cnisp        # or REBUILD_TESTSET=1
# re-predict (Stage 6):                      rm -rf nnunet-c/predictions/PHOTON_CT_CORR_C_cnisp       # or FORCE=1
# regenerate CNISP prelabels (Stage 0):      rm -rf nnunet-c/data/cnisp_pred_train_iso               # or SKIP_EXISTING=0
# regenerate degraded CTs (Stage 1):         rm -rf nnunet-c/data/images                             # or --force
```
Notes:
- The corrector modules in nnunetv2 site-packages are re-copied on every `run_*` — no
  need to delete them; to force a clean copy just re-run the wrapper.
- `predicted_next_stage/` MUST be repopulated (`relocate_prevseg.py`) after any 845
  re-preprocess, or training fails with "seg_prev not found".
- After deleting `imagesTr/labelsTr`, re-run Stage 2 THEN Stages 3–4 (grids change).

---

## 5. What to check (per stage)
| Stage | File / signal | Expect |
|---|---|---|
| 0 | `data/cnisp_pred_train_iso/native_space_step_XX/…` | one mask per (source, step) + manifest |
| 2 | `Dataset845…/dataset.json` `channel_names` | `{"0":"CT"}` (cascade) / 5 keys (stacked) |
| 3 | `Dataset845…/plan_after.json` | `configurations.3d_fullres.previous_stage=cnisp_prior`, no `resampling_fn_data` |
| 3 | `…/nnUNetPlansFinetune_3d_fullres/{id}.b2nd`, `{id}_seg.b2nd`, `{id}.pkl` | 600+ files (200 cases × 3 steps) |
| 4 | `check_preprocessed --cascade` | PASS: 1-ch, seg_prev {0..4} same grid, labels ⊆ {0..4} |
| 5 | train log | `num_input_channels: 5`; `checkpoint_epoch_XXXX.pth` snapshots appear |
| 6 | `predictions/…/eval_C_fold0.csv` + `_by_step.csv` | per-case + per-step Dice |
| 7 | `--full-metrics` summary | ASSD/HD95/NSD/volBias per structure |

---
## 6. Config variants
`--config nnunet-c/configs/<name>.yaml` (and `CONFIG=…` for the wrappers) switches the
whole identity/schedule set — used for rollback / buggy-mapping ablations
(`corrector_rollback*.yaml`, `corrector_*_buggy*.yaml`). The dataset ids/names,
`data_root`, `steps`, and `finetune:` schedule all come from the chosen config, so a
variant runs the identical pipeline against its own datasets/outputs.
## 7. Visualization
```bash
IDX=comparison/viz/evaluation__thick/mask_index.json
OUT=comparison/viz/evaluation__thick; CSV=$OUT/metrics_long.csv
python3 simulation/evaluation/build_metrics.py           --mask-index $IDX --out-csv $CSV
python3 simulation/evaluation/surface_quality_summary.py  --out $OUT --mode thick --metrics-csv $CSV
python3 simulation/evaluation/volume_agreement_summary.py --out $OUT --mode thick --ba-structure Globe --metrics-csv $CSV
python3 simulation/evaluation/volume_stability_summary.py --out $OUT --mode thick --metrics-csv $CSV
python3 simulation/evaluation/plausibility_summary.py     --mask-index $IDX --out $OUT/plausibility
```
## 8. FOV-truncation experiment → `RUNBOOK_FOV.md`.

---

## 9. Single-stage control (D1)

One nnU-Net trained from the degraded CT to the high-resolution reference
segmentation: the reported U-CRC run (arm B, "Cascade UNet" in the paper's table)
with ONE thing removed, the first-stage mask as network input, and with it the
augmentations that act only on that mask. The number it gives is "Cascade UNet"
minus "Single-stage" on the 25 test subjects. D1 is a control, not a method: nothing
in it is tuned.

What is B's stays B's, and the scripts read it from B's own records instead of from
this text: the Dataset835 fold-2 starting weights, the preprocessed arrays and
`splits_final.json` of Dataset855, the fold, the epochs and learning rate, the
step-stratified batches, `nnUNet_compile=f`, the checkpoint that is evaluated, the
stored test inputs, the evaluation code.

- Nothing of B, of C or of the paper's tables is written. D1 only adds files (list in
  9.10), and every step refuses to overwrite one that exists: when a step has to be
  repeated, its message names the file that you move away yourself.
- Three records in `nnunet-c/staging/_single_stage/` let the later steps start:
  `inventory.json` (PASS), `checkpoint_check.json` (names B's checkpoint rule) and
  `smoke_pass.json`.
- A step that prints `STOP` ends the section there. Nothing after it is run.
- `<gpu>` is the index you choose after `nvidia-smi`. A block pasted with `<gpu>`
  still in it starts nothing.
- One command per block, in this order. Paths are written out; only the `git` blocks
  need the `cd` of 9.0.

### 9.0 Shell, branch, environment

```bash
cd /fs5/p_masi/linz18/local_projects/CNISP
```
```bash
source /fs5/p_masi/linz18/local_projects/CNISP/.venv/bin/activate
```
Look at: no error; `python3` is now the one of `.venv`.

```bash
git status --short
```
Look at: no line for the four runtime modules in `nnunet-c/engine/` (`nnUNetTrainer_corrector.py`, `nnUNetTrainer_OrbitalCascade.py`, `corrector_augment.py`, `corrector_stratified_loader.py`; an uncommitted change there stops the inventory) and none for `RUNBOOK.md`, `COMMANDS.md`, `.gitignore` (a local change there can block the checkout).

```bash
git fetch origin claude/serene-pascal-6ccpux
```
Look at: a line that ends in `claude/serene-pascal-6ccpux -> FETCH_HEAD`.

```bash
git checkout claude/serene-pascal-6ccpux
```
Look at: `Switched to` the branch `claude/serene-pascal-6ccpux` and no "would be overwritten" error.

Only if that block answers `error: pathspec 'claude/serene-pascal-6ccpux' did not match any file(s) known to git` (a clone that follows one branch only):

```bash
git checkout -b claude/serene-pascal-6ccpux FETCH_HEAD
```
Look at: `Switched to a new branch 'claude/serene-pascal-6ccpux'`.

```bash
git log --oneline -3
```
Look at: the commit(s) of the single-stage control (D1) on top of `d450036 cnisp: zero-latent average-shape Dice baseline`.

Only later, when this branch got a new commit (for example after a STOP was reported):

```bash
git pull --ff-only origin claude/serene-pascal-6ccpux
```
Look at: `Fast-forward` and the changed files; then start again at the step that stopped.

```bash
export nnUNet_raw=/fs5/p_masi/linz18/EyeSegmentation/nnUNet_raw
```
```bash
export nnUNet_preprocessed=/fs5/p_masi/linz18/EyeSegmentation/nnUNet_preprocessed
```
```bash
export nnUNet_results=/fs5/p_masi/linz18/EyeSegmentation/nnUNet_results
```
```bash
export nnUNet_compile=f
```
Look at: nothing is printed. These four are needed in every new shell (section 0).

### 9.1 Inventory of B (reads only; no GPU)

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/single_stage_inventory.py
```
Look at: the last block, `INVENTORY: PASS`. Then, for the manuscript, under A3: the number of stage-2 samples, the samples per step (3, 6, 9, 12) in training and validation, the number of source scans and how many have samples on both sides of fold 0. Under A1: the line `torch.compile was off for B`, which checkpoints exist, the epoch stored in each beside the epoch in its name, and whether `checkpoint_best.pth` and `checkpoint_final.pth` hold the same weights. Under A6: 115 pairs from 25 cases.

`INVENTORY: STOP` lists its reasons under that line (a runtime module that changed
after B's training started is shown with its diff). `NOTE` lines do not stop. The
record is written either way; after the cause of a STOP is settled, move
`nnunet-c/staging/_single_stage/inventory.json` away and run the block again. If the
paper's `mask_index.json` and `metrics_long.csv` are not in
`comparison/viz/evaluation__thick/`, name them with `--mask-index` and `--metrics-csv`.

### 9.2 Which checkpoint made B's test predictions (GPU, one stored case)

```bash
nvidia-smi
```
Look at: a GPU with no process on it; its index replaces `<gpu>` in the next block.

```bash
CUDA_VISIBLE_DEVICES=<gpu> bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_check_b_checkpoint.sh
```
Look at: `differing voxels 0 of ...` and `IDENTICAL to B's stored prediction` for the first candidate, then `PASS:` and `B's checkpoint rule: checkpoint_best.pth` (or `checkpoint_final.pth`). If only a snapshot reproduces the stored prediction, if a Stage-7 selection artefact exists, or if no candidate reproduces it, the block ends with STOP: how to compare is then your advisor's and your decision.

### 9.3 The derived plan (no GPU)

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/scripts/build_single_stage_plan.py
```
Look at: `= 3 difference(s); everything else is identical` (changed `plans_name`; removed `configurations.3d_fullres.previous_stage`; removed the configuration it named), the line that `data_identifier` stays `nnUNetPlansFinetune_3d_fullres`, and `[plan] wrote .../nnUNetPlansFinetuneSingle.json`.

### 9.4 Smoke test (GPU; the real results tree is not written)

```bash
nvidia-smi
```
Look at: as in 9.2.

```bash
CUDA_VISIBLE_DEVICES=<gpu> bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_smoke_single_stage.sh
```
Look at: every check line starts with `ok` (1 input channel, not cascaded, the starting weights equal the Dataset835 checkpoint, two batches with the step composition of the stratified loader, D1's transforms = B's minus the five mask transforms, finite losses), `UNEXPLAINED: 0` in the debug.json comparison, and the last block `SMOKE TEST: PASS`.

### 9.5 Training (GPU)

```bash
nvidia-smi
```
Look at: as in 9.2.

```bash
CUDA_VISIBLE_DEVICES=<gpu> nohup bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_train_single_stage.sh 0 > /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/logs/train_single_stage_fold0.log 2>&1 &
```
Look at: the shell prints the job number and the process id; everything else goes into the log file.

```bash
tail -f /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/logs/train_single_stage_fold0.log
```
Look at: the four `[single-stage]` gate lines; `[install] identical` for B's four modules; the exported `CORRECTOR_*` values (B's record); the `nnUNetv2_train 855 3d_fullres 0 -p nnUNetPlansFinetuneSingle -tr nnUNetTrainer_OrbitalSingleStage -pretrained_weights` line, whose file is the Dataset835 fold-2 `checkpoint_final.pth` and not the adapted copy; `This split has ... training and ... validation cases.` with the counts of B's log; then `Epoch 0`. At the end: `Training done.` and `[train-S] done:`. Ctrl-C ends `tail`, not the training.

Only if the training was interrupted (the log ends without `Training done.`):

```bash
CUDA_VISIBLE_DEVICES=<gpu> RESUME=1 nohup bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_train_single_stage.sh 0 > /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/logs/train_single_stage_fold0_resume.log 2>&1 &
```
```bash
tail -f /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/logs/train_single_stage_fold0_resume.log
```
Look at: `[train-S] RESUME: nnUNetv2_train ... --c`. It starts nothing when there is no `checkpoint_latest.pth` to continue from, or when `checkpoint_final.pth` already exists.

### 9.6 Readout after training (no GPU, no inference)

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/single_stage_readout.py training --fold 0
```
Look at: the EMA pseudo Dice of B and D1 from their logs (best value and its epoch, value at the last epoch); the Dice per class of `validation/summary.json` side by side; `D1's checkpoint_best.pth and checkpoint_final.pth hold the same weights: YES` or `NO` (NO means 9.8 applies); `UNEXPLAINED: 0`; the last line starts with `F1: both runs read`.

### 9.7 Subset: one volume per subject (25)

```bash
nvidia-smi
```
Look at: as in 9.2.

```bash
CUDA_VISIBLE_DEVICES=<gpu> bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_predict_single_stage.sh 0 subset
```
Look at: `[select] subset: 25 (case, step) pairs from 25 cases`; the checkpoint in the header line is B's checkpoint rule; `[select] 25 of 25 predictions present`.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/check_single_stage_alignment.py --fold 0 --selection subset
```
Look at: `(i) grid: 25 of 25`; in the table the column D1-B near zero (the line under the table says what half a slice spacing and (step-1)/2 native slices would look like); `ALIGNMENT: PASS`. After `ALIGNMENT: FAIL` no metric of this run is read and nothing is corrected.

```bash
bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_eval_single_stage.sh 0 subset
```
Look at: the table with B, D1 and B-D1 per pair; `B's recomputed rows equal the rows of B's stored ...eval_B_fold0.csv`; `[build_metrics] 25 mask(s) -> 100 row(s)`.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/simulation/evaluation/single_stage_summary.py --fold 0 --selection subset
```
Look at: `25 subjects, one scan each`; the pair counts; the `primary endpoint` line; `H3  INTERIM: 25 of 115 ... No verdict.`

### 9.8 Only if 9.6 says D1's best and final differ: the subset with the other checkpoint

Written for B's checkpoint rule `checkpoint_best.pth`, where the other file is
`checkpoint_final.pth`. If 9.2 named `checkpoint_final.pth`, write
`checkpoint_best.pth` in the four blocks.

```bash
nvidia-smi
```
Look at: as in 9.2.

```bash
CUDA_VISIBLE_DEVICES=<gpu> CHK=checkpoint_final.pth bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_predict_single_stage.sh 0 subset
```
Look at: `SENSITIVITY run: not B's checkpoint rule`; the output folder ends in `fold_0__checkpoint_final`; `[select] 25 of 25 predictions present`.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/check_single_stage_alignment.py --fold 0 --selection subset --chk checkpoint_final.pth
```
Look at: `ALIGNMENT: PASS`.

```bash
CHK=checkpoint_final.pth bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_eval_single_stage.sh 0 subset
```
Look at: as in 9.7; the new tables carry `__checkpoint_final` in their names.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/simulation/evaluation/single_stage_summary.py --fold 0 --selection subset --chk checkpoint_final.pth
```
Look at: `H3  NO VERDICT: this is a sensitivity run`, and the block `F3  SENSITIVITY BESIDE F2` with its three lines on the pairs both D1 runs have. The verdict of 9.9 never uses this run.

### 9.9 All pairs of arm "Cascade UNet" (115)

```bash
nvidia-smi
```
Look at: as in 9.2.

```bash
CUDA_VISIBLE_DEVICES=<gpu> bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_predict_single_stage.sh 0 all
```
Look at: `[select] all: 115 (case, step) pairs from 25 cases`; `provenance of ... matches; continuing` (the 25 volumes of 9.7 are not predicted again); `[select] 115 of 115 predictions present`.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/check_single_stage_alignment.py --fold 0 --selection all
```
Look at: `(i) grid: 115 of 115`; the table per step and structure; `ALIGNMENT: PASS`.

```bash
bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_eval_single_stage.sh 0 all
```
Look at: `B's recomputed rows equal the rows of B's stored ...eval_B_fold0.csv`; `[build_metrics] 115 mask(s) -> 460 row(s)`.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/simulation/evaluation/single_stage_summary.py --fold 0 --selection all
```
Look at: `all 115 pairs of both arms present`; `H3  VERDICT (margin 0.01):` followed by EQUIVALENT, TWO-STAGE BETTER, SINGLE-STAGE BETTER or INCONCLUSIVE, with `one training run per arm; run-to-run variation is not measured` under it; H4 is described without a verdict.

### 9.10 Files D1 adds (nothing else is written)

| Where | What |
|---|---|
| `$nnUNet_preprocessed/Dataset855_PHOTON_CT_CORR_B_stacked/nnUNetPlansFinetuneSingle.json` | the derived plan: the one file added inside an existing nnU-Net folder |
| `$nnUNet_results/Dataset855_PHOTON_CT_CORR_B_stacked/nnUNetTrainer_OrbitalSingleStage__nnUNetPlansFinetuneSingle__3d_fullres/` | D1's training (new folder) |
| `nnunetv2/training/nnUNetTrainer/nnUNetTrainer_OrbitalSingleStage.py` (site-packages) | the trainer class, added beside B's four modules; those are compared with the repo's files and never replaced |
| `nnunet-c/staging/_single_stage/` | the three records and the scratch folders of 9.2 and 9.4 |
| `nnunet-c/test_input/PHOTON_CT_CORR_S_single/<subset\|all>/` | links to B's stored `imagesTs` files and B's `test_cases_map.json` restricted to the pairs |
| `nnunet-c/predictions/PHOTON_CT_CORR_S_single/fold_0/` (`fold_0__checkpoint_final/` for 9.8) | D1's test predictions, written by nnU-Net's own export |
| `nnunet-c/predictions/PHOTON_CT_CORR_S_single/<subset\|all>/` | `alignment_fold0.json`, `eval_S_fold0.csv`, `eval_B_fold0_recomputed.csv` |
| beside the paper's `metrics_long.csv` | `mask_index_single_stage_fold0_<subset\|all>.json`, `metrics_long_single_stage_fold0_<subset\|all>.csv` |
| `nnunet-c/logs/train_single_stage_fold0.log` | the training log of 9.5 |
