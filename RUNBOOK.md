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
step-stratified batches, `nnUNet_compile=f`, the stored test inputs, the evaluation
code.

- **Checkpoint.** D1 is evaluated with `checkpoint_final.pth`: the weights at the
  end of training, as for every other arm (section 10, decision 1). No checkpoint
  is selected; there is no sensitivity run.
- **Two gates.** *Training gate*: the inventory's facts and A1 to A4, the
  environment check (11.4) and the smoke test (11.6). D1 may train as soon as these
  pass. *Comparison gate*: the inventory's A6 (the paper's table) and the new
  predictions of B. Every step that compares D1 with B waits for them. A5 of the
  inventory describes B's old test predictions; it is report only.
- **Installed modules.** The launchers install nothing. They refuse to run when an
  installed runtime module, `corrector_resampling.py` or the single-stage trainer
  differs from the repository's file, and they record the SHA-256 of each, the host,
  the GPU and the nnunetv2 and torch versions with every run
  (`nnunet-c/staging/_single_stage/runs/`, and `provenance_<selection>.json` beside
  D1's predictions).
- **Comparison (part H).** `single_stage_summary.py` reads "nnUNet", "Cascade UNet"
  and "Single-stage" from the new table of section 10, not from `metrics_long.csv`.
  The verdict is printed only when all 115 pairs of the new "Cascade UNet" and of
  "Single-stage" are present; before that it prints INTERIM. The margin is 0.01.
- The snapshot naming of `nnUNetTrainer_OrbitalCascade` (a file named for epoch N
  stores epoch N-50) is left as it is.
- Nothing of B, of C or of the paper's tables is written. Every step refuses to
  overwrite a file that exists: when a step has to be repeated, its message names the
  file that you move away yourself.

Files D1 adds:

| Where | What |
|---|---|
| `$nnUNet_preprocessed/Dataset855_PHOTON_CT_CORR_B_stacked/nnUNetPlansFinetuneSingle.json` | the derived plan: the one file added inside an existing nnU-Net folder |
| `$nnUNet_results/Dataset855_PHOTON_CT_CORR_B_stacked/nnUNetTrainer_OrbitalSingleStage__nnUNetPlansFinetuneSingle__3d_fullres/` | D1's training (new folder) |
| `nnunetv2/training/nnUNetTrainer/nnUNetTrainer_OrbitalSingleStage.py` (site-packages) | the trainer class, installed by you in 11.2 |
| `nnunet-c/staging/_single_stage/` | `inventory.json`, `smoke_pass.json`, `runs/`, the scratch folder of the smoke test |
| `nnunet-c/test_input/PHOTON_CT_CORR_S_single/<subset\|all>/` | links to B's stored `imagesTs` files and B's `test_cases_map.json` restricted to the pairs |
| `nnunet-c/predictions/PHOTON_CT_CORR_S_single/fold_0/` | D1's test predictions (nnU-Net's own export), `prediction_provenance.json`, `provenance_<subset\|all>.json` |
| `nnunet-c/predictions/PHOTON_CT_CORR_S_single/<subset\|all>/` | `alignment_fold0.json`, `eval_S_fold0.csv` |
| `nnunet-c/logs/train_single_stage_fold0.log` | the training log |

## 10. Regenerated stage-2 predictions

**Why.** Checked on masi-55 on 2026-12-18: the files behind "Cascade UNet"
(`nnunet-c/predictions/PHOTON_CT_CORR_B_stacked/fold_0`, written 2026-07-17
01:40 to 02:48) and "Proposed" (`nnunet-c/predictions/PHOTON_CT_CORR_C_cnisp/fold_0`,
written 2026-07-16 10:36 to 11:08) were written while their models were still
training (B: 2026-07-16 12:25 to 2026-07-17 11:05; C: 2026-07-16 09:01 to
2026-07-17 22:01). "nnUNet", "CNISP" and "Oracle" were written after their models
finished.

**Decisions.**
1. Every arm is evaluated with the weights at the end of its training (decisions of
   2026-12-19). B and C are predicted with `checkpoint_best.pth`, which for both
   stores epoch 300 and was written seconds before `checkpoint_final.pth`: the same
   weights. nnU-Net overwrites that file while a training runs, which is how the
   paper's files came from mid-training weights (epoch 162 for B, epoch 13 for C),
   so the launcher reads it only after the training ended: `checkpoint_final.pth`
   must exist, store the epoch `num_epochs` of `debug.json` and not be older than
   it. D1 is predicted with `checkpoint_final.pth`. The "nnUNet" arm was predicted
   with `checkpoint_final.pth` of Dataset835 fold 2 and stays as it is. The
   environment check (11.4) uses `checkpoint_final.pth`: the validation export it
   reproduces was written with the final weights.
2. B and C are both predicted again. "nnUNet", "CNISP" and "Oracle" stay as they
   are. The old prediction folders stay on disk unchanged.
3. Training and prediction run on masi-55 with this `.venv`; host, GPU, nnunetv2 and
   torch versions are recorded with every run.

**The runtime modules were installed again (2026-12-18).** The `nnunetv2` folder of
`.venv` is dated 2026-09-28 14:48, after both trainings ended, and the four runtime
modules (`nnUNetTrainer_corrector.py`, `nnUNetTrainer_OrbitalCascade.py`,
`corrector_augment.py`, `corrector_stratified_loader.py`) were no longer in it
(inventory of 2026-12-18: A2, four times "not installed"). They are installed again
from the repository in 11.2; the date of that run is written to
`nnunet-c/staging/_stage2_regen/module_install.json` and copied into
`inventory.json` (`module_reinstall`). After it the byte-identical check of A2
passes. That shows only that the installed copies equal the repository **now**, not
that they are the copies B and C ran with in July. Whether this environment
reproduces what the July training exported is checked by the environment check
(11.4).

**What the launcher does.** `nnunet-c/run_regenerate_stage2.sh <B|C> <fold> <subset|all>`
runs the `nnUNetv2_predict` call of `run_corrector_predict.sh` with
`-chk checkpoint_best.pth`, without `--continue_prediction`, `nnUNet_compile=f`, from
links to the control's stored `imagesTs` and `prevsegTs` files, into
`nnunet-c/predictions/<CTRL_DATASET_NAME>__best/fold_<fold>` (`fold_<fold>_subset` for
the subset). It installs nothing, builds no test input and runs no CNISP. It refuses
to run before 11.3 and 11.4 passed, when an installed module differs from the
repository, when the training has not ended (no `checkpoint_final.pth` storing the
epoch `num_epochs` of `debug.json`, or a `checkpoint_best.pth` newer than it), or when the output folder holds a prediction. `provenance.json` beside
the predictions holds the checkpoint (path, SHA-256, stored epoch, mtime), the
SHA-256 of every installed module, the nnunetv2 and torch versions, the git commit
and whether the tree was clean, host and GPU, the command line, start and end time,
the input folders and the number of pairs.

**Grid alignment.** No new code resamples an image, changes a slice count or a
spacing, or writes an image: every new prediction is written by nnU-Net's own export
from stored inputs. `nnunet-c/diagnostics/check_stage2_alignment.py` runs on every new
prediction folder before any metric is read; a FAIL stops the metrics of that arm
and nothing is corrected. For B and C, when 11.3 recorded that the stored inputs did
not change after the old predictions, each new prediction is also compared with the
old one of the same pair: a shape or affine mismatch (i), a mean slice-axis offset
above 0.1 of the slice spacing (R1) or an offset that grows with the step (R3) stops
the metrics of that arm.

**The new table.** `nnunet-c/run_build_regenerated_table.sh` derives a mask index
from the paper's ("nnUNet", "CNISP", "Oracle" unchanged; "Cascade UNet" and
"Proposed" pointing at the new predictions; "Single-stage" added when asked) and has
`build_metrics.py` write a new CSV beside `metrics_long.csv`. Neither
`metrics_long.csv` nor `mask_index.json` is written. The launcher makes no figure; the
figures are drawn from the new CSV by the drivers that drew the paper's, into a new
folder (11.12).

Files this adds:

| Where | What |
|---|---|
| `nnunet-c/staging/_stage2_regen/` | `module_install.json`, `checks.json` (11.3), `env_check.json` (11.4), `stored_check_<B\|C>.json` (11.5), scratch folders of 11.4 and 11.5 |
| `nnunet-c/test_input/<CTRL_DATASET_NAME>__best/fold_0_<subset\|all>/` | links to the stored `imagesTs` and `prevsegTs` files, the restricted `test_cases_map.json` |
| `nnunet-c/predictions/<CTRL_DATASET_NAME>__best/fold_0_subset/`, `.../fold_0/` | the new predictions, `provenance.json`, `alignment.json`, `eval_<B\|C>_fold0.csv` |
| beside the paper's `metrics_long.csv` | `mask_index_regenerated_fold0_<subset\|all>[_with_single_stage].json`, `metrics_long_regenerated_...csv`, `...provenance.json`, `..._summary.csv` |
| `metrics_long_regenerated_fold0_<subset\|all>[_with_single_stage]_figures/`, beside the new CSV | the figures of 11.12 and the CSVs their drivers write |

## 11. Run order for sections 9 and 10

- One command per block, in this order. Paths are written out; only the `git`
  blocks need the `cd` of 11.1.
- A step that prints `STOP` ends the run there. Nothing after it is run.
- `<gpu>` is the index you choose after `nvidia-smi`. A block pasted with `<gpu>`
  still in it starts nothing.
- You start every command. Nothing here starts a training or a prediction by itself.

### 11.1 Shell, branch, environment

```bash
cd /fs5/p_masi/linz18/local_projects/CNISP
```
```bash
git status --short
```
Look at: no line for a file under `nnunet-c/engine/` (an uncommitted change there stops the inventory) and none for `RUNBOOK.md`, `COMMANDS.md`, `.gitignore`.

While the branch is not on GitHub it comes as a bundle file that you download from the chat and copy to masi-55. `<bundle>` below is the full path of that file on masi-55:

```bash
git bundle verify <bundle>
```
Look at: `<bundle> is okay`. "The bundle requires this ref" with a commit your checkout lacks means the checkout is not at the commit the bundle was made for.

```bash
git fetch <bundle> claude/serene-pascal-6ccpux
```
Look at: a line that ends in `claude/serene-pascal-6ccpux -> FETCH_HEAD`.

Once the branch is on GitHub, this block replaces the two above:

```bash
git fetch origin claude/serene-pascal-6ccpux
```
```bash
git merge --ff-only FETCH_HEAD
```
Look at: `Fast-forward` and the list of changed files. `fatal: Not possible to fast-forward` means the checkout has commits the branch lacks: stop and tell me.

```bash
git log --oneline -3
```
Look at: the commit "Single-stage control: predict with checkpoint_final.pth" on top of `a69746f`.

```bash
source /fs5/p_masi/linz18/local_projects/CNISP/.venv/bin/activate
```
Look at: no error; the prompt shows `(eye-segmentation)`.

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

### 11.2 Your reinstall of the runtime modules, then the inventory again

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/scripts/install_single_stage_modules.py
```
Look at: `[install] installed` for the four runtime modules and for `nnUNetTrainer_OrbitalSingleStage.py`, each with its SHA-256; `[install] install record -> .../module_install.json`; `all five modules in nnunetv2 are the repo's files`. `DIFFERENT` stops: an installed copy is never overwritten.

The inventory of 2026-12-18 said STOP and is kept under another name (the new one refuses to overwrite it):

```bash
mv /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/staging/_single_stage/inventory.json /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/staging/_single_stage/inventory_2026-12-18_before_reinstall.json
```
```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/single_stage_inventory.py
```
Look at: under A2 four times `installed copy is byte-identical`; the block `A2 (addendum)` with the install record, the statement that this shows only that the copies equal the repository now, and the reason; the last block `INVENTORY: training gate PASS; comparison gate PASS`. The lines `REPORT ONLY  A5: ...` (115 predictions older than the end of B's training) are expected and gate nothing.

### 11.3 Read-only checks of the old predictions and of the stored inputs (part A; no GPU)

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/stage2_checks.py
```
Look at, for B and for C: under A1 the epoch of the last `New best EMA pseudo Dice` before the first old file was written (the weights `checkpoint_best.pth` held then) and any `[predict] nnUNet-C ckpt=` line found; under A2 `the stored inputs cover all 115 pairs`, whether any stored input was written after the old predictions, and for C the CNISP model, run and checkpoint behind the test priors beside those of the training prelabels and of the "CNISP" arm; under A3 the log lines on the checkpoint of the "nnUNet" arm and the five other entries of B's `fold_0`. Last block: `PART A: PASS`. `PART A: STOP` names the control and the reason (pairs not covered; C's test priors and training prelabels from different CNISP models or checkpoints) and says what rebuilding would take; the regeneration of that control then refuses to start.

### 11.4 Environment check (B0; GPU, one case)

```bash
nvidia-smi
```
Look at: a GPU with no process on it; its index replaces `<gpu>` in the next block.

```bash
CUDA_VISIBLE_DEVICES=<gpu> bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_check_env_reproduces.sh
```
Look at: the header names the case, a validation case of B's `fold_0/validation` (exported at the end of the July training with the final weights), its raw image in `Dataset855_.../imagesTr` and its prior in `Dataset856_..._prior/labelsTr`. If that prior is not on disk as an image, the header says `mode 835`: one case of the Dataset835 fold-2 validation is used instead, and that does not exercise the four modules. The call it prints and runs is `nnUNetv2_predict -i <scratch>/imagesTs -o <scratch>/pred -d 855 -c 3d_fullres -tr nnUNetTrainer_OrbitalCascade -p nnUNetPlansFinetune -f 0 -chk checkpoint_final.pth -prev_stage_predictions <scratch>/prevsegTs`. Then the Dice per structure and the number of differing voxels, and `ENVIRONMENT CHECK: PASS` (identical, or every structure with Dice >= 0.999). `ENVIRONMENT CHECK: STOP` prints the Dice per structure and where the differences lie; nothing after this step is run.

### 11.5 One stored test case of each arm again (B1; GPU, report only)

```bash
nvidia-smi
```
Look at: a GPU with no process on it; its index replaces `<gpu>` in the next block.

```bash
CUDA_VISIBLE_DEVICES=<gpu> bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_check_stored_prediction.sh B
```
```bash
CUDA_VISIBLE_DEVICES=<gpu> bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_check_stored_prediction.sh C
```
Look at, each: the case (the pair with the largest slice spacing), the Dice per structure between the stored file and the new prediction, the differing voxels, and the line `REPORT (B): ...` / `REPORT (C): ...`. The new prediction uses `checkpoint_best.pth` as it is now. With 11.4 passed, a mismatch shows that the stored file came from other weights. This step stops nothing.

### 11.6 D1: derived plan and smoke test (GPU; the real results tree is not written)

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/scripts/build_single_stage_plan.py
```
Look at: `= 3 difference(s); everything else is identical` (changed `plans_name`; removed `configurations.3d_fullres.previous_stage`; removed the configuration it named), the line that `data_identifier` stays `nnUNetPlansFinetune_3d_fullres`, and `[plan] wrote .../nnUNetPlansFinetuneSingle.json`. The resampling functions are B's (`resampling_fn_data: resample_data_or_seg_to_shape`, nnunetv2's own).

```bash
nvidia-smi
```
Look at: a GPU with no process on it; its index replaces `<gpu>` in the next block.

```bash
CUDA_VISIBLE_DEVICES=<gpu> bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_smoke_single_stage.sh
```
Look at: the gate lines (`inventory: training gate PASS`, `environment check PASS`, six `[modules] identical` lines or `missing ... (not on the path ...)` for `corrector_resampling.py`); every check line starts with `ok`; `UNEXPLAINED: 0`; the last block `SMOKE TEST: PASS`.

### 11.7 D1: training (GPU)

```bash
nvidia-smi
```
Look at: a GPU with no process on it; its index replaces `<gpu>` in the next block.

```bash
CUDA_VISIBLE_DEVICES=<gpu> nohup bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_train_single_stage.sh 0 > /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/logs/train_single_stage_fold0.log 2>&1 &
```
Look at: the shell prints the job number and the process id; everything else goes into the log file.

```bash
tail -f /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/logs/train_single_stage_fold0.log
```
Look at: the gate lines and `smoke test PASS`; `modules, host, GPU and versions recorded: .../runs/train_fold0_....json`; the exported `CORRECTOR_*` values (B's record); the `nnUNetv2_train 855 3d_fullres 0 -p nnUNetPlansFinetuneSingle -tr nnUNetTrainer_OrbitalSingleStage -pretrained_weights` line, whose file is the Dataset835 fold-2 `checkpoint_final.pth`; `This split has ... training and ... validation cases.` with the counts of B's log; then `Epoch 0`. At the end: `Training done.` and `[train-S] done:`. Ctrl-C ends `tail`, not the training. The next steps do not wait for it.

This file can stay at the line `using pin_memory on device 0` for the whole training: the output of `nnUNetv2_train` into a file is buffered, and the line `################### Done ###################` above it ends the list of the pretrained weights, not the training. The epochs are in nnU-Net's own log in the fold folder, written as they happen (its name carries the start time):

```bash
ls -t /fs5/p_masi/linz18/EyeSegmentation/nnUNet_results/Dataset855_PHOTON_CT_CORR_B_stacked/nnUNetTrainer_OrbitalSingleStage__nnUNetPlansFinetuneSingle__3d_fullres/fold_0/
```
Look at: the newest `training_log_<date>.txt`; its name replaces `<training_log>` in the next block.

```bash
tail -n 12 /fs5/p_masi/linz18/EyeSegmentation/nnUNet_results/Dataset855_PHOTON_CT_CORR_B_stacked/nnUNetTrainer_OrbitalSingleStage__nnUNetPlansFinetuneSingle__3d_fullres/fold_0/<training_log>
```
Look at: the last `Epoch <n>` with its time stamp, losses, pseudo Dice and epoch time; the training runs to the epoch count of B's record whether or not a new best value appears; the last line of a finished training is `Training done.`

Only if the training was interrupted (the log ends without `Training done.`):

```bash
CUDA_VISIBLE_DEVICES=<gpu> RESUME=1 nohup bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_train_single_stage.sh 0 > /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/logs/train_single_stage_fold0_resume.log 2>&1 &
```
```bash
tail -f /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/logs/train_single_stage_fold0_resume.log
```
Look at: `[train-S] RESUME: nnUNetv2_train ... --c`. It starts nothing when there is no `checkpoint_latest.pth` to continue from, or when `checkpoint_final.pth` already exists.

### 11.8 B ("Cascade UNet") again: the subset, then all pairs (GPU)

```bash
nvidia-smi
```
Look at: a GPU with no process on it; its index replaces `<gpu>` in the next block.

```bash
CUDA_VISIBLE_DEVICES=<gpu> bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_regenerate_stage2.sh B 0 subset
```
Look at: `environment check PASS`; `part A: no STOP for B`; the `module` lines (`identical`, with SHA-256); `training ended: checkpoint_final.pth stores epoch 300 = num_epochs of debug.json` and `checkpoint ...checkpoint_best.pth: stored epoch ..., written ..., not after checkpoint_final.pth`; `subset: 25 (case, step) pairs from 25 cases`; the `nnUNetv2_predict` line with `-chk checkpoint_best.pth` and without `--continue_prediction`; `25 of 25 predictions present`; `options recorded by nnunetv2 equal those of the original call`; `provenance -> .../fold_0_subset/provenance.json`.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/check_stage2_alignment.py --arm B --fold 0 --selection subset
```
Look at: the `reference (old)` line (the old predictions, or `-` with the reason when 11.3 did not record unchanged inputs); `(i) grid: 25 of 25`; in the table the column new-old near zero; the `R3 slope` note; `ALIGNMENT (B, subset): PASS`. After `FAIL` no metric of this arm is read and nothing is corrected.

```bash
bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_eval_regenerated.sh B 0 subset
```
Look at: `complete, 25 pairs, predicted with checkpoint_best.pth as it is now`; `PASS record verified for 25 predictions`; the Dice table of `eval_corrector.py`; `done: .../fold_0_subset/eval_B_fold0.csv`.

```bash
nvidia-smi
```
Look at: a GPU with no process on it; its index replaces `<gpu>` in the next block.

```bash
CUDA_VISIBLE_DEVICES=<gpu> bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_regenerate_stage2.sh B 0 all
```
Look at: `environment check PASS`; `part A: no STOP for B`; the `module` lines (`identical`, with SHA-256); `training ended: checkpoint_final.pth stores epoch 300 = num_epochs of debug.json` and `checkpoint ...checkpoint_best.pth: stored epoch ..., written ..., not after checkpoint_final.pth`; `all: 115 (case, step) pairs from 25 cases`; the `nnUNetv2_predict` line with `-chk checkpoint_best.pth` and without `--continue_prediction`; `115 of 115 predictions present`; `options recorded by nnunetv2 equal those of the original call`; `provenance -> .../fold_0/provenance.json`.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/check_stage2_alignment.py --arm B --fold 0 --selection all
```
Look at: the `reference (old)` line (the old predictions, or `-` with the reason when 11.3 did not record unchanged inputs); `(i) grid: 115 of 115`; in the table the column new-old near zero; the `R3 slope` note; `ALIGNMENT (B, all): PASS`. After `FAIL` no metric of this arm is read and nothing is corrected.

```bash
bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_eval_regenerated.sh B 0 all
```
Look at: `complete, 115 pairs, predicted with checkpoint_best.pth as it is now`; `PASS record verified for 115 predictions`; the Dice table of `eval_corrector.py`; `done: .../fold_0/eval_B_fold0.csv`.

### 11.9 C ("Proposed") again: the subset, then all pairs (GPU)

```bash
nvidia-smi
```
Look at: a GPU with no process on it; its index replaces `<gpu>` in the next block.

```bash
CUDA_VISIBLE_DEVICES=<gpu> bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_regenerate_stage2.sh C 0 subset
```
Look at: `environment check PASS`; `part A: no STOP for C`; the `module` lines (`identical`, with SHA-256); `training ended: checkpoint_final.pth stores epoch 300 = num_epochs of debug.json` and `checkpoint ...checkpoint_best.pth: stored epoch ..., written ..., not after checkpoint_final.pth`; `subset: 25 (case, step) pairs from 25 cases`; the `nnUNetv2_predict` line with `-chk checkpoint_best.pth` and without `--continue_prediction`; `25 of 25 predictions present`; `options recorded by nnunetv2 equal those of the original call`; `provenance -> .../fold_0_subset/provenance.json`.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/check_stage2_alignment.py --arm C --fold 0 --selection subset
```
Look at: the `reference (old)` line (the old predictions, or `-` with the reason when 11.3 did not record unchanged inputs); `(i) grid: 25 of 25`; in the table the column new-old near zero; the `R3 slope` note; `ALIGNMENT (C, subset): PASS`. After `FAIL` no metric of this arm is read and nothing is corrected.

```bash
bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_eval_regenerated.sh C 0 subset
```
Look at: `complete, 25 pairs, predicted with checkpoint_best.pth as it is now`; `PASS record verified for 25 predictions`; the Dice table of `eval_corrector.py`; `done: .../fold_0_subset/eval_C_fold0.csv`.

```bash
nvidia-smi
```
Look at: a GPU with no process on it; its index replaces `<gpu>` in the next block.

```bash
CUDA_VISIBLE_DEVICES=<gpu> bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_regenerate_stage2.sh C 0 all
```
Look at: `environment check PASS`; `part A: no STOP for C`; the `module` lines (`identical`, with SHA-256); `training ended: checkpoint_final.pth stores epoch 300 = num_epochs of debug.json` and `checkpoint ...checkpoint_best.pth: stored epoch ..., written ..., not after checkpoint_final.pth`; `all: 115 (case, step) pairs from 25 cases`; the `nnUNetv2_predict` line with `-chk checkpoint_best.pth` and without `--continue_prediction`; `115 of 115 predictions present`; `options recorded by nnunetv2 equal those of the original call`; `provenance -> .../fold_0/provenance.json`.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/check_stage2_alignment.py --arm C --fold 0 --selection all
```
Look at: the `reference (old)` line (the old predictions, or `-` with the reason when 11.3 did not record unchanged inputs); `(i) grid: 115 of 115`; in the table the column new-old near zero; the `R3 slope` note; `ALIGNMENT (C, all): PASS`. After `FAIL` no metric of this arm is read and nothing is corrected.

```bash
bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_eval_regenerated.sh C 0 all
```
Look at: `complete, 115 pairs, predicted with checkpoint_best.pth as it is now`; `PASS record verified for 115 predictions`; the Dice table of `eval_corrector.py`; `done: .../fold_0/eval_C_fold0.csv`.

### 11.10 D1: readouts after its training (no inference in the first block)

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/single_stage_readout.py training --fold 0
```
Look at: the EMA pseudo Dice of B and D1 from their logs (best value and its epoch, value at the last epoch); the Dice per class of `validation/summary.json` side by side; `UNEXPLAINED: 0`; the last line starts with `F1: both runs read`.

```bash
nvidia-smi
```
Look at: a GPU with no process on it; its index replaces `<gpu>` in the next block.

```bash
CUDA_VISIBLE_DEVICES=<gpu> bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_predict_single_stage.sh 0 subset
```
Look at: `[select] subset: 25 (case, step) pairs from 25 cases`; `checkpoint=checkpoint_final.pth` in the header; the `[checkpoint]` line (`checkpoint_final.pth` stores the epoch `num_epochs` of `debug.json`); the `[modules]` lines; `[select] 25 of 25 predictions present`.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/check_stage2_alignment.py --arm S --fold 0 --selection subset
```
Look at: the reference is B's new predictions of `subset` (11.8); `(i) grid: 25 of 25`; the column D1-B near zero; `ALIGNMENT (S, subset): PASS`.

```bash
bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_eval_single_stage.sh 0 subset
```
Look at: `comparison gate PASS`; the table with B, D1 and B-D1 per pair, where B is B's new prediction.

```bash
nvidia-smi
```
Look at: a GPU with no process on it; its index replaces `<gpu>` in the next block.

```bash
CUDA_VISIBLE_DEVICES=<gpu> bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_predict_single_stage.sh 0 all
```
Look at: `[select] all: 115 (case, step) pairs from 25 cases`; `checkpoint=checkpoint_final.pth` in the header; the `[checkpoint]` line (`checkpoint_final.pth` stores the epoch `num_epochs` of `debug.json`); the `[modules]` lines; `[select] 115 of 115 predictions present`; `provenance of ... matches; continuing` (the 25 volumes of the subset are not predicted again).

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/check_stage2_alignment.py --arm S --fold 0 --selection all
```
Look at: the reference is B's new predictions of `all` (11.8); `(i) grid: 115 of 115`; the column D1-B near zero; `ALIGNMENT (S, all): PASS`.

```bash
bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_eval_single_stage.sh 0 all
```
Look at: `comparison gate PASS`; the table with B, D1 and B-D1 per pair, where B is B's new prediction.

### 11.11 The new table and its numbers (no GPU)

Without D1 (needs 11.8 and 11.9 for all pairs):

```bash
bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_build_regenerated_table.sh 0 all
```
Look at: for 'Cascade UNet' and 'Proposed' `115 pairs, provenance complete ..., alignment PASS`; `entries per arm`; `[build_metrics] ... row(s)`; `every row of the unchanged arms equals the paper's`. A STOP names the arm and the reason (no provenance, other pairs than the table's, predictions older than the checkpoint, no alignment PASS, or a value of an unchanged arm that differs from the paper's).

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/simulation/evaluation/regenerated_summary.py --fold 0 --selection all
```
Look at: the head lines with the commit and the `provenance.json` of each regenerated arm; `C2  OLD AGAINST NEW` for 'Cascade UNet' and 'Proposed' (macro Dice per slice-spacing interval, Dice per structure, new - old with its interval, `pairs whose macro Dice moved by more than 0.01`); `C3` with 'Cascade UNet' - 'nnUNet', 'Proposed' - 'nnUNet', 'Cascade UNet' - 'Proposed', above 3 mm first; slopes, signed volume error and volume CoV per arm; `summary csv ... -> ..._summary.csv`.

With D1 (needs 11.10 too; the subset first gives an interim reading, `all` the verdict):

```bash
bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_build_regenerated_table.sh 0 subset with_single_stage
```
Look at: as above, with a line for 'Single-stage'.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/simulation/evaluation/single_stage_summary.py --fold 0 --selection subset
```
Look at: `25 subjects, one scan each`; the pair counts; the `primary endpoint` line; `H3  INTERIM: ... No verdict.`

```bash
bash /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/run_build_regenerated_table.sh 0 all with_single_stage
```
Look at: as above, with a line for 'Single-stage'. With `with_single_stage` only the 'Single-stage' rows are computed: the rows of the other arms are copied from `metrics_long_regenerated_fold0_<selection>.csv` (the table without D1, which must exist; its path and sha256 are in the new record). `[table] reused: ... rows of ... observations`; `rows computed again equal the file within 1e-09` (three observations per copied arm); `rows copied + ... rows of arm 'Single-stage'`. A STOP names a missing or doubled row, other prediction files behind the old table, or a value that differs.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/simulation/evaluation/single_stage_summary.py --fold 0 --selection all
```
Look at: `25 subjects, one scan each`; the pair counts; the `primary endpoint` line; `all 115 pairs of both arms present`; `H3  VERDICT (margin 0.01):` followed by EQUIVALENT, TWO-STAGE BETTER, SINGLE-STAGE BETTER or INCONCLUSIVE, with `one training run per arm; run-to-run variation is not measured` under it; H4 is described without a verdict.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/simulation/evaluation/regenerated_summary.py --fold 0 --selection all --with-single-stage
```
Look at: as the summary above, with 'Single-stage' among the arms of the per-arm blocks.

The bucket table (macro Dice per slice-spacing bucket for every arm; it prints, it
writes nothing), once with the observation as unit (the format of the paper's
table) and once with the subject as unit. On the paper's table first, then on the
new one:

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/simulation/evaluation/bucket_table.py --table /fs5/p_masi/linz18/local_projects/CNISP/comparison/viz/evaluation__thick/metrics_long.csv
```
Look at: `UNIT = observation`: the columns of 'nnUNet', 'CNISP' and 'Oracle' against the paper's table, and which of the two star columns (exact p, normal approximation) gives the paper's stars.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/simulation/evaluation/bucket_table.py --fold 0 --selection all --with-single-stage
```
Look at: `pairs every arm has (used below): 115`; the two tables and the tests under each.

### 11.12 Figures of the new table (no GPU)

The figures are drawn by the drivers that drew the paper's
(`simulation/evaluation/*_summary.py`; `simulation/evaluation/FIGURES_BOOK.md` says
what each one shows), from the new CSV and the new index of 11.11, into a new folder
beside them: `metrics_long_regenerated_fold0_all_figures/` (git ignores it by the
rule `metrics_long_regenerated_*`). Nothing of the paper's folder is written: its
`metrics_long.csv`, `mask_index.json`, figures, `plausibility/` and
`cross_resolution/` stay as they are.

- Do **not** run `simulation/evaluation/make_eval_figures.sh` on the new index. It
  writes into the folder of the index it is given and reads the `metrics_long.csv`
  of that folder; here that is the paper's folder and the paper's table, so it would
  draw the paper's numbers again, over the paper's figure files.
- The drivers draw the five arms of `metrics.METHODS` under their index names:
  "Cascade UNet" is U-CRC and "Proposed" is C-CRC. A "Single-stage" arm of a
  `with_single_stage` table is not drawn.
- The four figures drawn from the CSV use the (case, step) pairs that all five arms
  have (the `[common]` line). That is the default of the drivers, the one
  `make_eval_figures.sh` runs them with.
- A block that is run again draws its own files again, over those of its first run.
- For another table (the subset, or `with_single_stage`), `fold0_all` is replaced by
  the tag of that table in the three paths of a block.

From the new CSV:

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/simulation/evaluation/dice_quality_summary.py --out /fs5/p_masi/linz18/local_projects/CNISP/comparison/viz/evaluation__thick/metrics_long_regenerated_fold0_all_figures --mode thick --metrics-csv /fs5/p_masi/linz18/local_projects/CNISP/comparison/viz/evaluation__thick/metrics_long_regenerated_fold0_all.csv
```
Look at: the `[common]` line; `wrote .../metrics_long_regenerated_fold0_all_figures/dice_vs_eff_res.png` with the five arms and the number of slice-spacing buckets.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/simulation/evaluation/surface_quality_summary.py --out /fs5/p_masi/linz18/local_projects/CNISP/comparison/viz/evaluation__thick/metrics_long_regenerated_fold0_all_figures --mode thick --metrics-csv /fs5/p_masi/linz18/local_projects/CNISP/comparison/viz/evaluation__thick/metrics_long_regenerated_fold0_all.csv
```
Look at: `wrote .../surface_quality_metrics.png` (ASSD, HD95, Surface Dice at 1 mm).

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/simulation/evaluation/volume_agreement_summary.py --out /fs5/p_masi/linz18/local_projects/CNISP/comparison/viz/evaluation__thick/metrics_long_regenerated_fold0_all_figures --mode thick --ba-structure Globe --metrics-csv /fs5/p_masi/linz18/local_projects/CNISP/comparison/viz/evaluation__thick/metrics_long_regenerated_fold0_all.csv
```
Look at: `wrote .../signed_volume_error.png`; the table `arm | n | bias | LoA | CCC | signed%` of the five arms (Globe); `bias table -> .../bland_altman_bias_by_arm.csv`. With `--bland-altman` appended it writes `volume_agreement_bland_altman.png` and one panel per arm in `bland_altman_per_arm/` instead of `signed_volume_error.png`.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/simulation/evaluation/volume_stability_summary.py --out /fs5/p_masi/linz18/local_projects/CNISP/comparison/viz/evaluation__thick/metrics_long_regenerated_fold0_all_figures --mode thick --metrics-csv /fs5/p_masi/linz18/local_projects/CNISP/comparison/viz/evaluation__thick/metrics_long_regenerated_fold0_all.csv
```
Look at: `wrote .../volume_stability_by_resolution.png`; `CoV tables -> ...` (three CSVs with the numbers behind the figure).

From the masks of the new index (these two read every mask of the index again):

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/simulation/evaluation/cross_resolution_summary.py --mask-index /fs5/p_masi/linz18/local_projects/CNISP/comparison/viz/evaluation__thick/mask_index_regenerated_fold0_all.json --out /fs5/p_masi/linz18/local_projects/CNISP/comparison/viz/evaluation__thick/metrics_long_regenerated_fold0_all_figures
```
Look at: one line per arm with its sources and steps; `[cross_resolution] wrote 5 arm(s) -> .../metrics_long_regenerated_fold0_all_figures/cross_resolution/` (`by_method_overview.png`, and per arm the heatmaps and `cross_res_dice_matrix.csv`).

The last block is run from the checkout folder (the `cd` of 11.1): its qualitative figure looks for the CT under a relative path.

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/simulation/evaluation/plausibility_summary.py --mask-index /fs5/p_masi/linz18/local_projects/CNISP/comparison/viz/evaluation__thick/mask_index_regenerated_fold0_all.json --out /fs5/p_masi/linz18/local_projects/CNISP/comparison/viz/evaluation__thick/metrics_long_regenerated_fold0_all_figures/plausibility
```
Look at: `entries from mask_index (arms: ['CNISP', 'Cascade UNet', 'Proposed', 'nnUNet'])`; the progress lines; `wrote ... rows -> .../plausibility/plausibility_long.csv`; `test results -> .../plausibility_tests.csv`; `wrote` for `topology_violation_rate_has_multi_cc.png`, `topology_violation_rate_has_holes.png`, `cross_slice_continuity.png`, `cross_slice_area_stability.png` and `qualitative_comparison.png`. Options the paper's run was given (`--do-shape-reg`, `--qualitative-case <case> --qualitative-step <step>`, `--test-cases-map <json>`) are appended to this command. A second run reuses the `plausibility_long.csv` of this folder unless `--recompute` is given.

## 12. Real thick/thin pairs (E1a)

**What it is.** Checks of every pair of the pair list of real same-session thick
and thin CT series, and the tables from which the pairs are chosen. E1a makes no
selection and drops nothing. It is read only: no prediction, no image written
anywhere, nothing written under `/nfs/masi`. Everything it writes goes to
`nnunet-c/real_pairs/`, which git ignores (the pair list itself is data and is
never committed).

**Where the code is.** `nnunet-c/lib/real_pairs.py` holds the names, the
thresholds, the counts of the task text, the rules as data and the pure logic.
Five scripts in `nnunet-c/diagnostics/` use it, one per step:
`real_pairs_csv_check.py`, `real_pairs_inventory.py` (part A),
`real_pairs_alignment.py` (part B6), `real_pairs_overlap.py` (part C) and
`real_pairs_tables.py` (flags of part B, tables of part D). `real_pairs_b6_check.py`
is the check of rule B6 (12.8), `real_pairs_tilt_check.py` asks the DICOM files how the tilted
thick series are stacked (12.9), `real_pairs_counts.py` counts what is left when the tilted pairs
are excluded (12.10), `real_pairs_selection.py` writes the selection for E1b
(12.11). Each has a `--self-test`.

**Rules.** Every rule that marks a pair is data in `real_pairs.py` and is printed
by the steps that apply it, before their result. In the order of application:
B1 (projection or rendering), B2 (Valsalva, CT venography), B3 (note: fewer than
20 slices), B4 (thick slices above 6.0 mm), ISO (thin reference near-isotropic:
`thin_plane` iso and thin slice at most 0.75 mm), B6 (moved), C (the patient has
a scan in Dataset835, among the stage-2 scans of Dataset855/845, or in the CNISP
pool of `orbital_ad_v6_5_gt`, in either split). `eligible` has three values:
`yes`, `no` (with the first rule that marks the pair) and `undetermined` (no rule
marks the pair, but one could not be decided). An undetermined pair is never
counted as eligible. B5a to B5g are reported and decide nothing.

**B6 is suspended (2026-12-22).** B6 flags 135 of 177 aligned pairs as moved. Until
the check of 12.8 is read, B6 is computed, printed and written to `pairs_all.csv`
(`B6_moved`, `rule_B6`), and decides nothing: it is not in the order of
application, a pair it marks can be eligible, and a pair whose alignment was not
computed is no STOP (S6). `SUSPENDED` in `real_pairs.py` is the one place that
says so. The thresholds (1.0 mm, 1.0 degree) are unchanged.

**STOP.** S1 a path that cannot be read; S2 and S3 a header that disagrees with
the CSV by more than 0.05 mm (slice spacing, in-plane voxel); S4 the note and the
header disagree on "fewer than 20 slices"; S5 no mapping from case identifiers to
PHOTON patients for a training set; S6 a pair whose alignment could not be
computed. Where the header and the CSV decide B4 or ISO differently, that rule
is undetermined for the pair; where they give another bin, the pair stays in the
bin of the CSV and `bin_by_header` holds the other. A step with STOP items still
writes its result, prints every item and ends with exit code 2.

**Descriptions (B1, B2, B5a).** The pair list has no description column: `thick_label` and `thin_label` hold the
series number. The description of a series is read from its path in the CSV,
`<patient>/<patient>_<date>_CT/<number>-x-<description>-x-<description>/NIFTI/<patient>_<date>_CT_<number>_<DESCRIPTION>.nii.gz`:
what follows the series number in the folder named with `-x-`; the file name repeats it without its separators and
is read only where there is no such folder; `na` is no description. The sidecar's SeriesDescription is read as well
(12.3). The session of the CSV is `<patient>_<date>_CT`, the session folder; G1 compares it with the file name.

**Alignment (B6).** World coordinates are those of the NIfTI affine (RAS+ mm),
used in full, so a gantry tilt stored as a sheared affine is honoured. The thick
series stays on its own slices (in-plane samples of at most 2 mm; nothing is
interpolated between slices). The thin series is given the slice profile of the
thick one and put on a 1 mm grid. SimpleITK then finds the rigid transform
(correlation over every sample; gradient descent, then Powell with B-spline
interpolation). `moved` = translation above 1.0 mm or rotation above 1.0 degree;
numbers are thick minus thin, the rotation about the centre of the common box.
The bone centroids (HU > 300, inside the box both series cover) are reported and
decide nothing. `B6_borderline` marks a result within 0.1 mm or 0.1 degree of a
threshold, the accuracy the self-test requires on its phantoms.

Decision of 2026-12-20: this method is kept. The task text asked for both series
resampled to 2 mm. Measured on the phantom of the self-test, that read a gantry tilt
of 12 degree without any motion as a rotation of 0.34 degree, and with the thin
series on a 2 mm grid a rotation of 1.0 degree as 1.20 degree; the method above
stays within 0.01 mm and 0.06 degree of the true motion on the same phantoms. The
thresholds (1.0 mm, 1.0 degree) are those of the task text.

**Overlap (C).** Case names are read with the parsers of `statistics/`; no
second copy of a naming rule exists. Two gates: G1, every series of the pair list
is read as the patient and session the CSV names; G2, every case name of a set is
read. A set that fails a gate is `STOP` and its overlap is undetermined, never
"none". No file of the repository maps an atlas case (`atlas_<file stem>`) to a
PHOTON patient. The atlas cases of the CNISP pool (80 cases, 40 scans) and of the
test set (25 cases) are recorded as not overlapping on your statement of
2026-12-22 that no atlas case (`atlas_*` of the CNISP pool or of the test set) is
a PHOTON patient, not on a mapping; the statement is printed with every result
that uses it and is the column `C_statement` of `pairs_all.csv`. There is no
option for it: the scripts take no `--atlas-cases-are-not-photon` any more. No
model is trained on the test subjects, so they mark no pair. Rule C is decided
per patient. Which series of
a pair a scan is, is reported only: by the series key of the names, and by the
file (a scan whose image has the real path of a pair's series is that series
under any name), and by the grid (same shape and affine; another reconstruction
of the same acquisition can lie on the same grid, so `grid` without `file` is
written as such). Dataset855 and Dataset845 are built on 68 thin scans of 46
subjects (your statement of 2026-12-22; the task text had the paper's 67);
another count is a STOP of the stage-2 set.

| File in `nnunet-c/real_pairs/` | What |
|---|---|
| `PHOTON_same_session_thick_thin_CT_LOCAL.csv` | the pair list (yours) |
| `series_inventory.csv` | part A: one row per distinct `thick_path` and `thin_path` |
| `alignment/<pair_id>.json`, `alignment.log` | part B6: one record per pair, and the log of the run |
| `overlap.json`, `overlap_patients.csv`, `overlap_series.csv` | part C |
| `pairs_all.csv` | part D: one row per pair |
| `b6_check/corners.csv`, `b6_check/<pair_id>.png` | the check of B6 (12.8) |
| `tilt_check/dicom.csv`, `tilt_check/<pair_id>.png` | the stacking of the tilted thick series (12.9) |

### 12.1 Shell, branch, environment

```bash
cd /fs5/p_masi/linz18/local_projects/CNISP
```
```bash
git bundle verify <bundle>
```
Look at: `<bundle> is okay`.

```bash
git fetch <bundle> claude/serene-pascal-6ccpux
```
```bash
git merge --ff-only FETCH_HEAD
```
Look at: `Fast-forward`, with `nnunet-c/lib/real_pairs.py` and five `nnunet-c/diagnostics/real_pairs_*.py` among the files.

```bash
source /fs5/p_masi/linz18/local_projects/CNISP/.venv/bin/activate
```
```bash
export nnUNet_raw=/fs5/p_masi/linz18/EyeSegmentation/nnUNet_raw
```
```bash
export nnUNet_preprocessed=/fs5/p_masi/linz18/EyeSegmentation/nnUNet_preprocessed
```
```bash
export nnUNet_results=/fs5/p_masi/linz18/EyeSegmentation/nnUNet_results
```
Look at: nothing is printed. 12.5 needs the three exports; the other steps need only the environment.

```bash
ls -l /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/PHOTON_same_session_thick_thin_CT_LOCAL.csv
```
Look at: the pair list is there.

### 12.2 The pair list alone (reads only the CSV, writes nothing)

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_csv_check.py
```
Look at: the rules; every line of `Counts of the task text`, `Descriptions` and `D5` ends in `ok` (`DIFFERENT` is a STOP; `D5` is checked against the pair list as corrected on 2026-12-22, where `thin_slice_mm` of the iso thin series holds the slice spacing and one pair more is near-isotropic, and the counts of the task text are printed beside it); the pairs B1 to B4 mark, with the description that marks them; `Series descriptions in the paths`, every description once with its number of series; the value tables behind the bins and the thin reference; `G1 ... 398 of 398 -> PASS`, the label is the image label of the file name in 398 of 398; last line `CSV CHECK: PASS`.

### 12.3 Part A: header and sidecar of every series (reads headers and `.json` sidecars)

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_inventory.py
```
Look at: `[series] thick: 146 distinct paths` and `thin: 169 distinct paths`, with how many exist, are read and have a sidecar; `S1. Paths that do not exist or cannot be read: 0`; `A3 / S2` with the table of the series whose measured slice spacing differs from the CSV; `S3`; the geometry block (slice axis, orientation codes, tilted or oblique series, qform against sform); the sidecar block (fields found, and the keys the sidecars do have when a field of the task text is in none). Last line `SERIES INVENTORY: written, every path was read and every header agrees with the CSV`, or `written, with STOP items` above which every STOP is listed.

### 12.4 Part B6: alignment of every pair (reads the voxels; no GPU)

One pair first, in the foreground. `<pair_id>` is any `pair_id` of the CSV:

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_alignment.py --only <pair_id>
```
Look at: the rule B6 as applied; one line `[align] 1/1 <pair_id> (new): not moved` or `MOVED`, with translation, rotation, bone centroids, the correlation before and after, and the thick slices in common; `NOT COMPUTED: <reason>` instead is a STOP item (S6).

Then all pairs. Records that exist are kept, so the same command continues an interrupted run. `--threads` is the number of CPU threads of the registration (default 4):

```bash
nohup python3 -u /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_alignment.py --threads 4 > /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/alignment.log 2>&1 &
```
```bash
tail -f /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/alignment.log
```
Look at: one line per pair, `[align] i/199 <pair_id> (new|kept): ...`; after the last pair the table of minimum, quartiles and maximum of translation, rotation, largest displacement, bone centroid difference and correlation; the list of the moved pairs; the notes; the pairs that were not computed; last line `ALIGNMENT: every pair has a record` or `ALIGNMENT: records written, with STOP items`.

### 12.5 Part C: overlap with training and test data (reads case lists, splits and headers)

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_overlap.py
```
Look at: where a mapping was looked for; `G1 ... 398 of 398`; for each of `C1 stage 1`, `C2 stage 2`, `C3 CNISP` and `C4 test subjects` the files read, the counts (for stage 2: 68 scans of 46 subjects, the same scans in Dataset855 and Dataset845; for CNISP: the pool, the split computed again and the split line of the training log), the atlas cases without a mapping with their `note:` (C3 and C4: `recorded as not overlapping on your statement of 2026-12-22 ...`; C4 also `By grid: 0 of 25 test images are on the grid of a pair series`), and the table of the patients of the pair list with a scan in the set (split, the pair whose thick or thin series the scan is, the file check). Then the summary table and every STOP. Last line `OVERLAP: written; every set was read (atlas cases: the notes of C3 and C4)` or `OVERLAP: written, with STOP items`.

The three overlap files are not overwritten. To run this step again, move them away first:

```bash
mv /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/overlap.json /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/overlap_first.json
```

```bash
mv /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/overlap_patients.csv /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/overlap_patients_first.csv
```

```bash
mv /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/overlap_series.csv /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/overlap_series_first.csv
```

In the tables of `C1` to `C3`, `another name` in the column `file check` marks a scan that is a series of a pair by its file or its grid although the two names differ (Dataset835 names its cases `<...>_CT_img<k>_<description>`); that pair is then listed under `thick series of` or `thin series of`, and `overlap_series.csv` has the evidence (`file`, `grid`) in the column `series_not_by_name`. Under `C2 stage 2`: `expected: 68 scans of 46 subjects`.

### 12.6 Parts B and D: the flags of every pair and the tables (reads the results of 12.3 to 12.5)

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_tables.py
```
Look at: the line `[tables] atlas cases: recorded as not overlapping on your statement of 2026-12-22 ...`; the rules; the counts of the task text, all `ok`; `B.` the pairs each rule marks, the pairs excluded by B1 to B4 with their evidence, and what the sidecars mark beyond the CSV (path and label); `B5.` the report flags; `B6.` the line `B6 is SUSPENDED`, the moved and the borderline pairs with their numbers, and the pairs whose alignment was not computed; `C.` the overlap per set, the line `cnisp: 80 atlas cases (40 scans): recorded as not overlapping on your statement ...` and the line `test: 25 atlas cases (25 scans): recorded as not overlapping on your statement ...`; `D4a` per bin the eligible pairs and patients (and the undetermined ones); `D4b` per patient the eligible pairs in each bin; `D4c` the pairs and patients each rule removes, in the order of application (no row for B6; the line `B6 is not applied (SUSPENDED)` under the table says how many of the pairs left it marks); `D4d` per bin what each alternative would add alone; `A3.` the series whose header disagrees with the CSV; the STOP items; `Not determined`; `[tables] wrote .../pairs_all.csv (199 rows, ...)`. Last line `TABLES: written; every rule was decided for every pair` or `TABLES: written, with STOP items`.

`pairs_all.csv` is not overwritten. To make the tables again, move the first file away:

```bash
mv /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/pairs_all.csv /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/pairs_all_first.csv
```

### 12.7 What I need back

The printed output of 12.2, 12.3, 12.5, 12.6 and of the two blocks of 12.8, the seven PNG files of 12.8 (or what you see in them), and the end of the alignment log:

```bash
tail -n 120 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/alignment.log
```

### 12.8 The check of B6 (corner voxels: headers only; overlays: reads the voxels of seven pairs; no GPU)

Part a. For every pair with a tilted or oblique series, the world positions of the 8 corner voxels of each series from nibabel and from the image object the registration uses (the fixed image for the thick series, the moving image for the thin one), and the shear of each affine:

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_b6_check.py --part corners
```
Look at: the number of pairs and of distinct thick series; in the two tables the columns `oblique deg`, `shear deg`, `corners: max |object - nibabel| mm`, `slice k in slice k` and the two `shear shift mm`; under `Summary` the objects checked, the largest difference, and how many of the tilted or oblique series have a shear in the stored affine. Last line `CORNERS: the registration's image objects hold every corner voxel where nibabel puts it` or `CORNERS: STOP`.

Part b. One PNG per pair for TT0006, TT0007, TT0110, TT0015, TT0088, TT0009 and TT0119: the thin series in the world grid of the thick series with the affines as stored, on one axial, one sagittal and one coronal plane. No NIfTI is written:

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_b6_check.py --part overlays
```
Look at: per pair the line `B6:` (what the registration reported), `planes through:`, and per plane how much of it the thin series covers, the correlation as stored and with the transform of B6; `wrote .../b6_check/<pair_id>.png`. Last line `OVERLAYS: 7 figure(s) written to ...`. In each PNG, column 3 (`as stored`): grey or white is agreement, magenta is the thick series alone, green the thin series alone, dim blue is outside the thin series; column 4 is the same with the transform of B6 applied to the thin series.

Other pairs are named with `--pairs`, for example:

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_b6_check.py --part overlays --pairs TT0144 TT0011
```

Neither `corners.csv` nor a PNG is overwritten. The folder:

```bash
ls -la /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/b6_check
```

### 12.9 How the tilted thick series are stacked (DICOM tags and NIfTI headers; the overlays read voxels; no GPU)

12.8 found that every tilted series is stored as a rotated orthogonal grid, and that a tilted thick series does not coincide with its axial thin series. A CT acquired with a tilted gantry has slices that advance along the table axis: a sheared grid. This check asks the DICOM. B6 stays suspended; nothing here changes a NIfTI: the corrected geometry exists in memory only.

Part 1 needs `pydicom`. Whether it is installed:

```bash
python3 -c "import pydicom; print(pydicom.__version__)"
```
Look at: a version number. On `ModuleNotFoundError`, installing it is your decision (`pip install pydicom` in this environment); without it the next block prints which folders lie beside the NIFTI folders and stops.

Part 1. For every tilted thick series, the files beside its NIFTI folder are read with pydicom (`stop_before_pixels`, geometry tags only): ImageOrientationPatient, and ImagePositionPatient of the first and the last slice:

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_tilt_check.py --part dicom
```
Look at: the line `Folders beside their NIFTI folder`; `Rule:`; in the table `DICOM slices`, `first to last slice: x mm`, `y mm`, `z mm`, `verdict` (`table axis`: x and y within 0.1 mm, the slices advance along z; `slice normal`: an orthogonal stack; `no DICOM`), `stored affine: last slice off by mm` and `same voxel array`; the table `Per bin` (pairs with a tilted thick series, and their verdicts); `Summary`. Last line `TILT: N of M tilted thick series advance along the table axis by their DICOM; K have no DICOM that says`.

Part 2. Only for the pairs whose tilted thick series has no DICOM that settles it: one PNG per pair, the thin series in the grid of the thick series as stored and with the slice axis of the thick series turned onto the table axis (two steps, because without DICOM the step is not known):

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_tilt_check.py --part overlays
```
Look at: `shown here:` (0 when the DICOM settles every series: then there is nothing to do); per pair and plane the correlation `as stored` and under each corrected geometry; the closing table `Mean correlation over the three planes`. Last line `TILT OVERLAYS: N figure(s) written to ...`.

A pair whose DICOM settles it can still be shown by naming it; its corrected geometry is then the slice axis of the DICOM:

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_tilt_check.py --part overlays --pairs TT0015 TT0088 TT0119
```
Look at: per plane the correlation `as stored` against `slice axis of the DICOM`.

Neither `dicom.csv` nor a PNG is overwritten. I cannot read files on masi-55: send the printed output, and the PNG files themselves in the chat.

```bash
ls -la /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/tilt_check
```

### 12.10 Counts with the tilted pairs excluded (reads `pairs_all.csv` and the results it was made from; writes nothing)

Stated 2026-12-22: no per-slice comparison and no tilt correction; pairs with a tilted series are excluded instead. This is a count only. It changes no rule of `pairs_all.csv`, B6 stays suspended with its threshold, and no file is written.

The base, in this order: B1, B2, B3, B4 and ISO as `pairs_all.csv` has them; then B5e (the thick or the thin series tilted or oblique by more than 0.5 degree) excludes the pair; then a pair whose alignment was not computed for want of common coverage is excluded. On that base, per bin, pairs and patients for M1 (B6 `not moved` only) and M2 (M1 plus the pairs whose B6 result is a translation below 10 mm with a rotation below 2 degree; in E1b the thin reference would be moved by that rigid transform), each under these overlap rules:

- `C` as it is: the patient has a scan in Dataset835, among the stage-2 scans or in the CNISP pool, in either split.
- `C limited`: the patient has a scan among the stage-2 scans or in the CNISP pool (either split), or the pair's own thick or thin series is a Dataset835 scan (by name, file or grid) in the train split of fold 2. A series in the validation split only does not count: the validation split did not train `checkpoint_final`. Other Dataset835 scans of the patient do not count.
- `C limited, either split`: as `C limited`, but the pair's own Dataset835 series counts in either split. This is the overlap rule of the E1b selection (12.11).
- `no C`.

No atlas case is a PHOTON patient by your statement of 2026-12-22; the overlap rules rest on it and the count prints it.

`pairs_all.csv` must be the one the current code makes of the current `overlap.json` (series matched by file and grid). The count checks that first, cell by cell, and stops with the command to run when the file is older. An `overlap.json` written since 2026-12-22 (code `eabb80f` or later) is used as it is. If `pairs_all.csv` exists and is older, move it away:

```bash
mv /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/pairs_all.csv /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/pairs_all_before_series_match.csv
```

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_tables.py
```
Look at: `C.` the columns `pairs whose thick series is in the set` and `pairs whose thin series is in the set` (48 and 8 for `835`, 0 and 8 for `stage2`); the line `cnisp: 80 atlas cases (40 scans): recorded as not overlapping on your statement ...`; no `STOP: S5`; the last line.

The count:

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_counts.py
```
Look at: the line `[counts] ... pairs_all.csv (199 rows) is what the current code makes of ...`; the line `[counts] atlas cases ...`; the rules; `1.` the pairs and patients each step removes and what is left per bin, the line `B5e removes N pair(s)`, and `NOT DETERMINED` if a step could not be decided for a pair; `2.` B6 of the pairs of the base per bin; `3.` how many pairs have their own thick or thin series in each training set, how many of those series are in the train split, and how many were found by file or grid under another name; `4.` to `7.` per bin `M1 pairs`, `M1 patients`, `M2 pairs`, `M2 patients` under each overlap rule, with the pairs the rule marks and the pairs it cannot decide. Last line `COUNTS: printed, nothing was written; every step and rule was decided for every pair`, or the same with `NOT DETERMINED`.

Every pair of the base with its B6 numbers and its outcome under the overlap rules:

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_counts.py --list
```
Look at: the table `The pairs of the base` after the counts.

### 12.11 The selection for E1b (reads `pairs_all.csv` and the results it was made from; writes `selection.csv` and `selection_rules.txt`)

Stated 2026-12-23. No inference and no image read or written; no rule of `pairs_all.csv` changes and B6 stays suspended there. Only two files are written, both in `nnunet-c/real_pairs/`, and neither is overwritten.

- Base: B1 to B4 and ISO as `pairs_all.csv` has them, then B5e (either series tilted or oblique) excludes the pair, then a pair without common coverage is excluded: the steps of 12.10.
- Overlap: `C limited, either split` (the patient has a scan among the stage-2 scans or in the CNISP pool, or the pair's own thick or thin series is a Dataset835 scan, each in either split).
- Dice set (`dice_set`): the base pairs in M2. For a moved pair, E1b moves the thin reference by its B6 rigid transform.
- Volume set (`volume_set`): every base pair; B6 is not needed. After the E1b inference and before any comparison of methods, a pair leaves the volume set if a structure of the thin reference, or of the stage-1 prediction (Dataset835 fold 2, `checkpoint_final`) on the thick series, touches the border of its image. That rule is recorded in `selection_rules.txt` and applied in E1b.
- Bins: `3 mm`, and `4-5 mm` (the 4-4.5 mm and the 5 mm bins together).
- Sensitivity (`dice_set_C`, `volume_set_C`): the same two sets under rule `C`.
- A set with fewer than 6 patients in a bin is reported descriptively, without a test.

`selection.csv` has one row per pair of the pair list with `pair_id, patient, bin, dice_set, volume_set, dice_set_C, volume_set_C`; the four set columns hold `yes`, `no` or `undetermined`, and only `yes` is in a set. `selection_rules.txt` has the rules, the atlas statement, the sha256 of `pairs_all.csv`, of the pair list and of `selection.csv`, and the code commit.

`pairs_all.csv` must be the one the current code makes of the current results; the selection checks that first, cell by cell, and writes nothing when it is older. In that case move it away and make it again:

```bash
mv /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/pairs_all.csv /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/pairs_all_before_selection.csv
```

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_tables.py
```
Look at: the lines `cnisp: 80 atlas cases ...` and `test: 25 atlas cases ...` under the table `C.`; the last line.

The selection:

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/real_pairs_selection.py --list
```
Look at: the line `[selection] ... pairs_all.csv (199 rows, sha256 ...) is what the current code makes of ...`; the rules; `1.` pairs and patients per bin for each of the four sets, `descriptive only` where a bin has fewer than 6 patients, the pairs that are in `volume_set` and not in `volume_set_C`, and the base pairs excluded only because their own Dataset835 series is in the validation split; `2.` the Dice set: how many pairs E1b moves, the B6 notes by kind (Powell used all rounds, worse than the identity, Powell from the identity, no bone centroid) and every pair of the Dice set with its translation, rotation and note; `NOT DETERMINED` if a step could not be decided for a pair; the table of every pair with the first step that keeps it out; the two lines `[selection] wrote ...`. Last line `SELECTION: written; every step and rule was decided for every pair`, or the same with `NOT DETERMINED`.

```bash
cat /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/selection_rules.txt
```
Look at: the code commit, the three sha256 values, the atlas statement and the rules.

## 13. Where control C's prior sits along the slice axis (read only, no GPU)

`nnunet-c/diagnostics/cnisp_prior_offset.py` reads the stored test inputs of B and C
and the CNISP masks of the paper's index, and prints. It writes nothing. Run it
before section 14 (E1b).

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/cnisp_prior_offset.py
```
Look at: the table `Per case and step` (native slice spacing, iso spacing, `(native - iso) / 2`, `(a) - (b)`, `(a) - (c)`), the lines `skipped`, the table `Mean by native slice spacing` (is `mean (a)-(b)` near `(native - iso) / 2` or near 0), and the slice spacing of the stage-2 training scans (min, median, max). Paste all of it.

## 14. The five methods on the real thick/thin pairs (E1b)

Everything is written under `nnunet-c/real_pairs/e1b/` (ignored by git). Nothing is
written under `/nfs/masi`, and nothing of the main table is touched. Needs
`selection.csv` and `selection_rules.txt` of section 12, the B6 records in
`nnunet-c/real_pairs/alignment/`, the environment of section 0 and the output of
section 13.

`e1b_run.py` first resolves every path and checkpoint and stops before the GPU is
used when one is missing, when the pair list, `pairs_all.csv` or `selection.csv` is
not the file `selection_rules.txt` records, or when the iso spacing cannot be
settled (next paragraph). `<GPU>` is the id chosen after `nvidia-smi`. The first
line of a run is the commit of the code that runs (`code commit ...`).

`selection.csv` lists every pair of the pair list, and the B6 record of a pair
whose alignment was not computed (`status` `error`, e.g. no common coverage) has
no `moved` reading. Only the pairs of a Dice set need a reading, and by the
selection rules they have one; a Dice-set pair without one is not taken as a
check pair (the reason is printed) and stops `e1b_metrics.py`.

Iso spacing (decision of 2026-12-30). Every real pair is built on the plan's iso
spacing (`lib/resample.py::resolve_target_spacing`: `target_spacing` of
`corrector.yaml`, else the spacing of the 835 plan json for `3d_fullres`), not on
the value `run_corrector_predict.sh` resolves (`ISO_MM`, else `predict.iso_mm` of
`corrector.yaml`); an `ISO_MM` in the environment does not change it. Part 1 of
the check run alone is built on the voxel size of the stored test inputs of the
main evaluation, because it is compared with those files. The script prints both
in two lines `iso spacing ...` and stops when the plan's spacing is not one number,
when the `plans.json` of a stage-2 model (C-CRC, U-CRC, D1) has another spacing,
or when the stored inputs of B and C have neither the spacing the launcher
resolves nor the plan's. Every record (`<file>.json`) holds the iso spacing of its
own series; `provenance.json` holds both.

### 14.1 Check run (three parts, then it stops)

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/e1b_run.py --check --gpu <GPU>
```
Look at: the first line `code commit` (the commit of the bundle that was loaded last); the two lines `iso spacing` and the `NOTE` under them when the real pairs run with another spacing than the main evaluation; the block `files of the main evaluation that part 1 of --check reads` (the simulated case is `atlas_orbit0003_ubMask_al2_fill`, step 9; when one of these files is missing the run stops there with the list of all missing ones, before any model step, and nothing is written); part `1.` (lines `ok` / `FAIL`: the stage-1 mask on the fine grid, the stage-2 grid, the CT channel, control B's prior, U-CRC, D1 against the files of the main evaluation; for the prior, and for a prediction that is not bit-identical, the differing voxels are counted `inside`, `on the faces left out` and `after the last slice centre`, and for the prior only `inside` decides; CNISP and C-CRC with the two-fit yardstick), part `2.` (the same case with the settings of the real pairs; run only when the rule gives another k than 9 or the plan's iso spacing is not that of part 1: per method the Dice against the output of 1 and the globe centroid distance, then 1 and 2 against the ground truth of the main evaluation), part `3.` per pair (label mapping, fine grid, first and last centres of the stage-2 grid, volumes, globe centroid distances, the offset of control C's prior, Dice and centroid distance before and after B6's move for the moved pair, time per step), and the last line `CHECK RUN:`. Paste all of it, and send the PNGs of `nnunet-c/real_pairs/e1b/check/png/`. A second check run needs `--force` (an existing output is never reused). An error of one series stops the check run as it stops the full run (14.2).

### 14.2 Full run (after the go)

```bash
nohup python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/e1b_run.py --all --gpu <GPU> > /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/e1b/run_all.log 2>&1 &
```

```bash
tail -f /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/real_pairs/e1b/run_all.log
```
Look at: one line `done <pair>` per pair and the last line `FULL RUN:`. An error of one pair stops the whole run (decision of 2026-12-30), as a model command that fails does: the log then ends with `STOP: <pair>: <reason>`, or with a line `ERROR in ... of <pair>` followed by a Python traceback, and nothing is computed for the pairs after it. The pairs of the passes finished before (8 pairs per pass) are written and stay; no pair of the pass that stopped is written, and its intermediate files stay under the work folder the message names. Paste the end of the log. A globe centroid further than 1.0 mm from the stage-1 one is not an error: the pair is written and listed before the last line. After a stop or an interruption the same command with `--resume` skips the pairs whose records match the current checkpoints and commit and computes the others, starting with the pass that stopped: a pair whose error is still there stops the run again. A pair is copied to its place only when all its outputs are finished.

### 14.3 Volume set after the border rule, metrics, statistics (no GPU)

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/e1b_volume_set.py
```

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/e1b_metrics.py
```

```bash
python3 /fs5/p_masi/linz18/local_projects/CNISP/nnunet-c/diagnostics/e1b_stats.py
```
Look at: the pairs that left the volume set and why; the three analyses of the statistics (`main`, `sensitivity ('C' sets)`, `sensitivity (Dice without the pairs cut by the image border)`). Paste all of it.
