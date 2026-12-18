"""CTR-specific experimental components kept isolated from baseline code."""

from __future__ import annotations

import json
import random
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from mmcv.transforms import BaseTransform
from mmengine.dist import get_dist_info
from mmengine.runner.checkpoint import load_checkpoint
from mmdet.registry import MODELS, TASK_UTILS, TRANSFORMS

from wedetect.models.assigner.batch_task_aligned_assigner import (
    BatchTaskAlignedAssigner,
)
from wedetect.models.detectors.yolo_world import YOLOWorldDetector
from wedetect.models.dense_heads.yolo_world_head import YOLOWorldHead
from wedetect.models.dense_heads.utils import gt_instances_preprocess


@TRANSFORMS.register_module()
class CTRFixedLoadText(BaseTransform):
    """Keep category indices fixed while sampling one caption per class."""

    def __init__(self, max_num_samples: int = 80, padding_value: str = ""):
        self.max_num_samples = int(max_num_samples)
        self.padding_value = str(padding_value)

    def transform(self, results: dict) -> dict:
        class_texts = results.get("texts")
        if class_texts is None:
            raise ValueError("CTRFixedLoadText requires results['texts']")
        if len(class_texts) > self.max_num_samples:
            raise ValueError(
                f"classes={len(class_texts)} exceeds max_num_samples={self.max_num_samples}")
        sampled = []
        for prompts in class_texts:
            if not prompts:
                raise ValueError("Every CTR class must have at least one prompt")
            sampled.append(str(prompts[random.randrange(len(prompts))]))
        sampled.extend([self.padding_value] * (self.max_num_samples - len(sampled)))
        results["texts"] = sampled
        return results


@TASK_UTILS.register_module()
class CTRCoarseSoftAssigner(BatchTaskAlignedAssigner):
    """Inject weak descendant targets for replayed coarse annotations.

    This is deliberately named a soft-target baseline, not exact probability
    marginalisation. The original parent target remains active and a fixed
    total mass is distributed over its visible descendants.
    """

    def __init__(self, descendant_map: Dict[int, Sequence[int]],
                 descendant_total_weight: float = 0.3, **kwargs):
        super().__init__(**kwargs)
        self.descendant_map = {
            int(key): tuple(int(x) for x in values)
            for key, values in descendant_map.items()
        }
        self.descendant_total_weight = float(descendant_total_weight)
        if not 0.0 <= self.descendant_total_weight <= 1.0:
            raise ValueError("descendant_total_weight must be in [0,1]")

    @torch.no_grad()
    def forward(self, *args, **kwargs):
        result = super().forward(*args, **kwargs)
        labels = result["assigned_labels"]
        scores = result["assigned_scores"]
        fg = result["fg_mask_pre_prior"]
        for coarse, descendants in self.descendant_map.items():
            valid_desc = [x for x in descendants if 0 <= x < self.num_classes]
            if not valid_desc:
                continue
            mask = fg & (labels == coarse)
            if not bool(mask.any()):
                continue
            parent_strength = scores[..., coarse][mask]
            weight = self.descendant_total_weight / len(valid_desc)
            for desc in valid_desc:
                scores[..., desc][mask] = torch.maximum(
                    scores[..., desc][mask], parent_strength * weight)
        result["assigned_scores"] = scores
        return result


@MODELS.register_module()
class CTRHierarchyPartialLabelHead(YOLOWorldHead):
    """Hierarchy-compatible classification for partial taxonomy labels.

    The detector still assigns exactly one annotation to every box.  Only the
    classification loss changes:

    * ``masked``: hierarchy-related but unannotated classes are ignored;
    * ``path``: known ancestors are positive and unknown descendants ignored;
    * ``path_noancnorm``: identical to ``path`` except that ancestor positives
      do not increase the base leaf-classification normalizer;
    * ``marginal``: a coarse target supervises the noisy-OR probability of its
      visible subtree, while known ancestors remain positive.

    Box assignment, box regression, DFL, images, optimizer steps and prompts
    are otherwise identical to the Replay-1% control.
    """

    def __init__(self, *args, hierarchy_mode: str,
                 hierarchy_ancestors: Dict[int, Sequence[int]],
                 hierarchy_descendants: Dict[int, Sequence[int]], **kwargs):
        super().__init__(*args, **kwargs)
        if hierarchy_mode not in (
                "masked", "path", "path_noancnorm", "marginal"):
            raise ValueError(f"Unsupported hierarchy_mode={hierarchy_mode!r}")
        self.hierarchy_mode = hierarchy_mode
        self.hierarchy_ancestors = {
            int(key): tuple(int(x) for x in values)
            for key, values in hierarchy_ancestors.items()
        }
        self.hierarchy_descendants = {
            int(key): tuple(int(x) for x in values)
            for key, values in hierarchy_descendants.items()
        }

    def _replace_hierarchy_cls_loss(
            self, cls_scores, bbox_preds, batch_gt_instances, batch_img_metas,
            losses):
        num_imgs = len(batch_img_metas)
        gt_info = gt_instances_preprocess(batch_gt_instances, num_imgs)
        gt_labels = gt_info[:, :, :1]
        gt_bboxes = gt_info[:, :, 1:]
        pad_bbox_flag = (gt_bboxes.sum(-1, keepdim=True) > 0).float()

        flatten_cls_preds = torch.cat([
            item.permute(0, 2, 3, 1).reshape(
                num_imgs, -1, self.num_classes)
            for item in cls_scores
        ], dim=1)
        flatten_pred_bboxes = torch.cat([
            item.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            for item in bbox_preds
        ], dim=1)
        flatten_pred_bboxes = self.bbox_coder.decode(
            self.flatten_priors_train[..., :2], flatten_pred_bboxes,
            self.stride_tensor[..., 0])
        assigned = self.assigner(
            flatten_pred_bboxes.detach().type(gt_bboxes.dtype),
            flatten_cls_preds.detach().sigmoid(), self.flatten_priors_train,
            gt_labels, gt_bboxes, pad_bbox_flag)
        assigned_scores = assigned["assigned_scores"]
        assigned_labels = assigned["assigned_labels"].long()
        foreground = assigned["fg_mask_pre_prior"].bool()

        loss_elements = self.loss_cls(flatten_cls_preds, assigned_scores)
        original_normalizer = assigned_scores.sum().clamp(min=1).float()
        cls_normalizer = original_normalizer
        extra_marginal = flatten_cls_preds.sum() * 0
        loss_weight = float(getattr(self.loss_cls, "loss_weight", 1.0))

        # There are at most fourteen visible hierarchy classes, so iterating
        # over class ids is cheaper and clearer than materialising BxNx80x80.
        for label in sorted(set(self.hierarchy_ancestors)
                            | set(self.hierarchy_descendants)):
            if not 0 <= label < self.num_classes:
                continue
            selected = foreground & (assigned_labels == label)
            if not torch.any(selected):
                continue
            ancestors = [
                x for x in self.hierarchy_ancestors.get(label, ())
                if 0 <= x < self.num_classes
            ]
            descendants = [
                x for x in self.hierarchy_descendants.get(label, ())
                if 0 <= x < self.num_classes
            ]

            # Any missing related label is partial/unknown supervision, not a
            # confirmed negative.  This is the complete masked-BCE baseline.
            for related in ancestors + descendants:
                loss_elements[..., related][selected] = 0

            quality = assigned_scores[..., label]
            if self.hierarchy_mode in (
                    "path", "path_noancnorm", "marginal"):
                # A fine label logically entails every visible ancestor.
                for ancestor in ancestors:
                    ancestor_loss = F.binary_cross_entropy_with_logits(
                        flatten_cls_preds[..., ancestor], quality,
                        reduction="none") * loss_weight
                    loss_elements[..., ancestor][selected] = ancestor_loss[selected]
                    # Diagnostic mode keeps every target and BCE term exactly
                    # the same as Path-positive but preserves the original
                    # leaf-target normalizer.  This isolates the depth-driven
                    # dilution caused by counting one target again per
                    # ancestor.
                    if self.hierarchy_mode != "path_noancnorm":
                        cls_normalizer = (
                            cls_normalizer + quality[selected].sum())

            if self.hierarchy_mode == "marginal" and descendants:
                subtree = [label] + descendants
                for member in subtree:
                    loss_elements[..., member][selected] = 0
                # Stable noisy-OR: P(any subtree class) = 1 - prod(1-p_k).
                # BCE on probabilities is intentionally disallowed by AMP.
                # Keep this numerically sensitive probability-space block in
                # FP32 while leaving the rest of detector training under AMP.
                logits = flatten_cls_preds[..., subtree]
                with torch.autocast(device_type=logits.device.type,
                                    enabled=False):
                    logits_fp32 = logits.float()
                    quality_fp32 = quality.float()
                    log_none = F.logsigmoid(-logits_fp32).sum(dim=-1)
                    union_probability = (-torch.expm1(log_none)).clamp(
                        min=1e-6, max=1 - 1e-6)
                    union_loss = F.binary_cross_entropy(
                        union_probability, quality_fp32,
                        reduction="none") * loss_weight
                extra_marginal = extra_marginal + union_loss[selected].sum()

        loss_cls = (loss_elements.sum() + extra_marginal) / cls_normalizer.clamp(min=1)
        if self.world_size == -1:
            _, world_size = get_dist_info()
        else:
            world_size = self.world_size
        losses["loss_cls"] = loss_cls * num_imgs * world_size
        return losses

    def loss_by_feat(self, cls_scores, bbox_preds, bbox_dist_preds,
                     batch_gt_instances, batch_img_metas,
                     batch_gt_instances_ignore=None, region_embeds=None,
                     prompt_embeds=None):
        losses = super().loss_by_feat(
            cls_scores, bbox_preds, bbox_dist_preds, batch_gt_instances,
            batch_img_metas, batch_gt_instances_ignore,
            region_embeds=region_embeds, prompt_embeds=prompt_embeds)
        return self._replace_hierarchy_cls_loss(
            cls_scores, bbox_preds, batch_gt_instances, batch_img_metas,
            losses)


@MODELS.register_module()
class CTRFlatKDYOLOWorldDetector(YOLOWorldDetector):
    """Teacher-student KD over historical prompt logits and box distances."""

    def __init__(self, *args, teacher_model: dict, teacher_checkpoint: str,
                 kd_prompts_path: str, kd_cls_weight: float = 0.5,
                 kd_bbox_weight: float = 0.1, kd_topk: int = 200,
                 kd_path_edges: Sequence[Sequence[int]] = (),
                 kd_order_weight: float = 0.0, kd_order_margin: float = 0.0,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = MODELS.build(teacher_model)
        self.teacher_checkpoint = str(teacher_checkpoint)
        self.kd_cls_weight = float(kd_cls_weight)
        self.kd_bbox_weight = float(kd_bbox_weight)
        self.kd_topk = int(kd_topk)
        self.kd_path_edges = tuple((int(x[0]), int(x[1])) for x in kd_path_edges)
        self.kd_order_weight = float(kd_order_weight)
        self.kd_order_margin = float(kd_order_margin)
        raw = json.load(open(kd_prompts_path, "r", encoding="utf-8"))
        self.kd_prompts = [str(item[0]) for item in raw]
        if not self.kd_prompts:
            raise ValueError("KD prompt list must not be empty")
        self._ctr_teacher_loaded = False
        for parameter in self.teacher_model.parameters():
            parameter.requires_grad = False

    def init_weights(self):
        super().init_weights()
        if not self._ctr_teacher_loaded:
            load_checkpoint(
                self.teacher_model, self.teacher_checkpoint,
                map_location="cpu", strict=False)
            self._ctr_teacher_loaded = True
        self.teacher_model.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher_model.eval()
        return self

    @staticmethod
    def _flat_cls(values: Sequence[torch.Tensor]) -> torch.Tensor:
        return torch.cat([
            item.permute(0, 2, 3, 1).reshape(item.shape[0], -1, item.shape[1])
            for item in values
        ], dim=1)

    @staticmethod
    def _flat_bbox(values: Sequence[torch.Tensor]) -> torch.Tensor:
        return torch.cat([
            item.permute(0, 2, 3, 1).reshape(item.shape[0], -1, 4)
            for item in values
        ], dim=1)

    def loss(self, batch_inputs: torch.Tensor, batch_data_samples: dict):
        self.bbox_head.num_classes = self.num_train_classes
        img_feats, txt_feats = self.extract_feat(batch_inputs, batch_data_samples)
        losses = self.bbox_head.loss(img_feats, txt_feats, batch_data_samples)

        batch_size = int(batch_inputs.shape[0])
        old_texts = [list(self.kd_prompts) for _ in range(batch_size)]
        old_txt_student = self.backbone.forward_text(old_texts)
        old_k = len(self.kd_prompts)
        self.bbox_head.num_classes = old_k
        student_out = self.bbox_head(img_feats, old_txt_student)

        with torch.no_grad():
            teacher_samples = dict(batch_data_samples)
            teacher_samples["texts"] = old_texts
            teacher_img, teacher_txt = self.teacher_model.extract_feat(
                batch_inputs, teacher_samples)
            self.teacher_model.bbox_head.num_classes = old_k
            teacher_out = self.teacher_model.bbox_head(teacher_img, teacher_txt)

        student_cls = self._flat_cls(student_out[0])
        teacher_cls = self._flat_cls(teacher_out[0]).detach()
        student_bbox = self._flat_bbox(student_out[1])
        teacher_bbox = self._flat_bbox(teacher_out[1]).detach()
        teacher_prob = teacher_cls.sigmoid()
        confidence = teacher_prob.max(dim=-1).values
        topk = min(self.kd_topk, confidence.shape[1])
        picked = confidence.topk(topk, dim=1).indices
        mask = torch.zeros_like(confidence, dtype=torch.bool)
        mask.scatter_(1, picked, True)

        losses["loss_kd_cls"] = (
            F.binary_cross_entropy_with_logits(
                student_cls[mask], teacher_prob[mask], reduction="mean")
            * self.kd_cls_weight)
        losses["loss_kd_bbox"] = (
            F.smooth_l1_loss(student_bbox[mask], teacher_bbox[mask], reduction="mean")
            * self.kd_bbox_weight)

        if self.kd_order_weight > 0 and self.kd_path_edges:
            probs = student_cls.sigmoid()
            order_terms = []
            for parent, child in self.kd_path_edges:
                if parent >= old_k or child >= old_k:
                    raise ValueError(
                        f"KD path edge {(parent, child)} outside prompt count {old_k}")
                violation = F.relu(
                    probs[..., child] - probs[..., parent] + self.kd_order_margin)
                order_terms.append(violation[mask].mean())
            losses["loss_kd_path_order"] = (
                torch.stack(order_terms).mean() * self.kd_order_weight)

        self.bbox_head.num_classes = self.num_train_classes
        return losses
