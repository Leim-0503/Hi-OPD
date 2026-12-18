# Copyright (c) 2026.
"""Hierarchy-aware variant of YOLOWorldHead.

This module provides ``WeDetectHierHead``, a thin subclass of
``YOLOWorldHead`` whose only purpose is to forward the per-batch
``local_to_global`` (l2g) tensor from the data preprocessor into a
hierarchy-aware assigner (e.g. ``PathMPAssigner``) before the
standard loss computation runs.

Why a dedicated subclass:
- ``YOLOWorldHead.loss()`` accepts only ``batch_data_samples`` and forwards
  exactly two keys to ``loss_by_feat`` (``bboxes_labels`` and ``img_metas``).
  Adding the l2g forwarding directly there would pollute the baseline path.
- The V6 assigner contract (see
  ``wedetect.models.assigner.hier_soft_assigner``) requires the assigner
  to receive l2g BEFORE its ``get_targets`` is called inside ``loss_by_feat``;
  doing it here is the only correct injection site.

The subclass falls back to no-op when:
- ``batch_data_samples`` does not carry ``local_to_global`` (e.g. when the
  pipeline still uses ``RandomLoadText``), or
- the assigner does not implement ``set_batch_local_to_global`` (e.g. when
  the user keeps ``BatchTaskAlignedAssigner`` for an ablation).

Both fallbacks make this head safe to drop into any config.
"""
from __future__ import annotations
from typing import Tuple, Union

import torch
from torch import Tensor

from mmdet.registry import MODELS
from .yolo_world_head import YOLOWorldHead


@MODELS.register_module()
class WeDetectHierHead(YOLOWorldHead):
    """YOLOWorldHead + hierarchy-aware l2g side-channel forwarding."""

    def loss(self, img_feats: Tuple[Tensor], txt_feats: Tensor,
             batch_data_samples: Union[list, dict]) -> dict:
        """Standard YOLOWorld loss, but pre-set the assigner's l2g first."""
        # Only the dict-fast-path carries 'local_to_global' (set by
        # YOLOWDetDataPreprocessor + yolow_collate). The legacy list path
        # (used by some eval/predict flows) does not.
        l2g = None
        desc_w = None
        if isinstance(batch_data_samples, dict):
            l2g = batch_data_samples.get('local_to_global', None)
            desc_w = batch_data_samples.get(
                'local_descendant_weights', None)

        # Hand it to the assigner (no-op if assigner has no slot).
        assigner = getattr(self, 'assigner', None)
        if l2g is not None:
            if assigner is not None and hasattr(assigner,
                                                'set_batch_local_to_global'):
                assigner.set_batch_local_to_global(l2g)
        if desc_w is not None:
            if assigner is not None and hasattr(
                    assigner, 'set_batch_descendant_weights'):
                assigner.set_batch_descendant_weights(desc_w)

        try:
            return super().loss(img_feats, txt_feats, batch_data_samples)
        finally:
            # Clear the side channel so a stale tensor from this batch never
            # leaks into a subsequent call without a fresh setter (defence
            # in depth: PathMPAssigner also fail-fasts on missing l2g
            # when mode != 'off').
            if l2g is not None:
                if assigner is not None and hasattr(
                        assigner, 'set_batch_local_to_global'):
                    assigner.set_batch_local_to_global(None)
            if desc_w is not None:
                if assigner is not None and hasattr(
                        assigner, 'set_batch_descendant_weights'):
                    assigner.set_batch_descendant_weights(None)
