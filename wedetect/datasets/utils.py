# Copyright (c) Tencent Inc. All rights reserved.
from typing import Sequence

import os
import torch
from mmengine.dataset import COLLATE_FUNCTIONS


@COLLATE_FUNCTIONS.register_module()
def yolow_collate(data_batch: Sequence,
                  use_ms_training: bool = False) -> dict:
    """Rewrite collate_fn to get faster training speed.

    Args:
       data_batch (Sequence): Batch of data.
       use_ms_training (bool): Whether to use multi-scale training.
    """
    batch_imgs = []
    batch_bboxes_labels = []
    batch_masks = []
    for i in range(len(data_batch)):
        datasamples = data_batch[i]['data_samples']
        inputs = data_batch[i]['inputs']
        batch_imgs.append(inputs)

        gt_bboxes = datasamples.gt_instances.bboxes.tensor
        gt_labels = datasamples.gt_instances.labels
        if 'masks' in datasamples.gt_instances:
            masks = datasamples.gt_instances.masks.to(
                dtype=torch.bool, device=gt_bboxes.device)
            batch_masks.append(masks)
        batch_idx = gt_labels.new_full((len(gt_labels), 1), i)
        bboxes_labels = torch.cat((batch_idx, gt_labels[:, None], gt_bboxes),
                                  dim=1)
        batch_bboxes_labels.append(bboxes_labels)

    collated_results = {
        'data_samples': {
            'bboxes_labels': torch.cat(batch_bboxes_labels, 0)
        }
    }
    if len(batch_masks) > 0:
        collated_results['data_samples']['masks'] = torch.cat(batch_masks, 0)

    if use_ms_training:
        collated_results['inputs'] = batch_imgs
    else:
        collated_results['inputs'] = torch.stack(batch_imgs, 0)

    if hasattr(data_batch[0]['data_samples'], 'texts'):
        batch_texts = [meta['data_samples'].texts for meta in data_batch]
        collated_results['data_samples']['texts'] = batch_texts

    if os.environ.get('WEDETECT_CRASH_DEBUG_DIR'):
        img_paths = []
        img_ids = []
        ori_shapes = []
        img_shapes = []
        for meta in data_batch:
            data_sample = meta['data_samples']
            metainfo = getattr(data_sample, 'metainfo', {})
            img_paths.append(metainfo.get('img_path', None))
            img_ids.append(metainfo.get('img_id', None))
            ori_shapes.append(metainfo.get('ori_shape', None))
            img_shapes.append(metainfo.get('img_shape', None))
        collated_results['data_samples']['debug_img_paths'] = img_paths
        collated_results['data_samples']['debug_img_ids'] = img_ids
        collated_results['data_samples']['debug_ori_shapes'] = ori_shapes
        collated_results['data_samples']['debug_img_shapes'] = img_shapes

    if hasattr(data_batch[0]['data_samples'], 'is_detection'):
        # detection flag
        batch_detection = [meta['data_samples'].is_detection
                           for meta in data_batch]
        collated_results['data_samples']['is_detection'] = torch.tensor(
            batch_detection)

    # Hierarchy V6 side channel: per-image local-to-global class id map.
    # Set by HierarchyAwareLoadText (Stage B), consumed by PathMPAssigner
    # (Stage C) to translate K-dim local labels into the canonical RS153 id
    # space where the ancestor table is indexed.  Pad with -1 in the
    # transform when fewer than K canonical ids are sampled.
    if hasattr(data_batch[0]['data_samples'], 'local_to_global'):
        batch_l2g = []
        for meta in data_batch:
            l2g = meta['data_samples'].local_to_global
            if not isinstance(l2g, torch.Tensor):
                l2g = torch.as_tensor(l2g)
            batch_l2g.append(l2g.long())
        collated_results['data_samples']['local_to_global'] = torch.stack(
            batch_l2g, dim=0)

    # E4 side channel: per-image weak-positive target weight for prompt slots
    # that were explicitly injected as coarse-to-descendant candidates. Slots
    # that are regular positives/negatives/padding carry 0.
    if hasattr(data_batch[0]['data_samples'], 'local_descendant_weights'):
        batch_desc_w = []
        for meta in data_batch:
            desc_w = meta['data_samples'].local_descendant_weights
            if not isinstance(desc_w, torch.Tensor):
                desc_w = torch.as_tensor(desc_w)
            batch_desc_w.append(desc_w.float())
        collated_results['data_samples']['local_descendant_weights'] = (
            torch.stack(batch_desc_w, dim=0))

    return collated_results
