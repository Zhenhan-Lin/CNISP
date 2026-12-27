"""Single-stage control arm (Task D1): U-CRC without the mask input.

Subclass of ``nnUNetTrainer_OrbitalCascade`` (the trainer of the reported U-CRC
run, control B) that changes ONE thing: ``get_training_transforms`` returns the
stock ``nnUNetTrainer`` transforms for ``is_cascaded=False``. Trained with the plan
``nnUNetPlansFinetuneSingle`` (B's plan without ``previous_stage``), the network
sees the 1-channel degraded CT only, so the three stock cascade transforms
(MoveSegAsOneHotToData, ApplyRandomBinaryOperator, RemoveRandomConnectedComponent)
and the two prior transforms of the parent (centroid jitter, channel dropout) are
not built. Every other transform is the same object, built by the same stock code
with the same arguments.

Inherited from the parent, NOT restated here:
  * schedule (CORRECTOR_EPOCHS / CORRECTOR_LR via ``nnUNetTrainer_corrector``),
  * STRATA, batch_size = 1 + len(STRATA), oversample = len(STRATA) / batch_size,
  * the step-stratified training loader (``get_dataloaders``),
  * the periodic ``checkpoint_epoch_XXXX.pth`` copies (``on_epoch_end``), with the
    parent's off-by-one: a copy is made one epoch early and holds the
    ``checkpoint_latest`` of 50 epochs before its label. D1 uses no snapshot.

Inert here: the parent's ``_prior_aug`` / ``_jitter_max`` / ``_drop_all`` /
``_drop_each`` attributes are still set by its ``initialize()`` (and so still
appear in debug.json) but nothing reads them, because the transforms that used
them are not built.

D1 is a control, not a method: nothing in this class is a tuning knob.

Installed into nnunetv2 next to the four corrector runtime modules by
``scripts/install_single_stage_modules.py`` so ``-tr
nnUNetTrainer_OrbitalSingleStage`` can discover it.
"""

from __future__ import annotations

import os

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer_OrbitalCascade import (
    nnUNetTrainer_OrbitalCascade,
)


class nnUNetTrainer_OrbitalSingleStage(nnUNetTrainer_OrbitalCascade):

    def initialize(self):
        super().initialize()
        assert not self.is_cascaded, (
            "nnUNetTrainer_OrbitalSingleStage needs a plan without previous_stage "
            "(nnUNetPlansFinetuneSingle, built by build_single_stage_plan.py); this "
            "configuration is a cascade.")
        assert self.num_input_channels == 1, (
            f"single-stage control expects 1 input channel (degraded CT), got "
            f"{self.num_input_channels}")
        assert self.folder_with_segs_from_previous_stage is None, (
            "single-stage control must not read a previous-stage segmentation, got "
            f"{self.folder_with_segs_from_previous_stage}")

    def get_training_transforms(self, patch_size, rotation_for_DA, deep_supervision_scales,
                                mirror_axes, do_dummy_2d_data_aug, use_mask_for_norm=None,
                                is_cascaded=False, foreground_labels=None, regions=None,
                                ignore_label=None):
        assert not is_cascaded, (
            "nnUNetTrainer_OrbitalSingleStage builds the non-cascaded transforms only.")
        return nnUNetTrainer.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes,
            do_dummy_2d_data_aug, use_mask_for_norm, False, foreground_labels,
            regions, ignore_label,
        )


class nnUNetTrainer_OrbitalSingleStageScratch(nnUNetTrainer_OrbitalSingleStage):
    """Task D2: D1 from nnU-Net's own random initialisation (run_train_single_stage.sh --scratch
    passes no -pretrained_weights). Nothing is overridden; the class name gives its own results
    folder."""


class nnUNetTrainer_OrbitalSingleStageScratch1000(nnUNetTrainer_OrbitalSingleStage):
    """Task D2: the same with num_epochs = 1000. nnUNetTrainer_corrector.initialize() takes
    num_epochs from CORRECTOR_EPOCHS (a class attribute would be overwritten there), so that is
    what is set, and nothing else."""

    def initialize(self):
        os.environ["CORRECTOR_EPOCHS"] = "1000"
        super().initialize()
