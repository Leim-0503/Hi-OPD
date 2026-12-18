# Copyright (c) 2026.
"""ConvVPE encodes support boxes and learns within-class weights during training."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torchvision.ops import roi_align

from mmdet.registry import MODELS


class ConvGNAct(nn.Module):
    """Small conv block for prompt encoders."""

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, groups: int = 8) -> None:
        super().__init__()
        padding = kernel_size // 2
        num_groups = min(groups, out_channels)
        while out_channels % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False),
            nn.GroupNorm(num_groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class DWConvBlock(nn.Module):
    """Depthwise separable residual block."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dw = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                groups=channels,
                bias=False),
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(inplace=True),
        )
        self.pw = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.pw(self.dw(x))




@MODELS.register_module()
class ConvVPE(nn.Module):
    """T-Rex2-inspired convolutional visual prompt encoder.

    The module maps support boxes to classifier-space prompt embeddings. It is
    intentionally compatible with ``ConvVPEDetector``:

    - ``forward_from_bboxes`` is used during training so GT boxes condition the
      prompt directly.
    - ``forward`` keeps the old mask interface for support materialization.

    Multiple boxes for the same image/class are aggregated with a learned gate,
    giving one class-level visual prompt vector per prompt slot.
    """

    coord_channels = 8

    def __init__(self,
                 in_channels: Sequence[int] = (96, 192, 384),
                 embed_dims: int = 768,
                 hidden_channels: int = 256,
                 roi_size: int = 7,
                 context_ratio: float = 1.2,
                 max_rois_per_chunk: int = 32,
                 detach_img_feats: bool = True,
                 train_support_m_choices: Optional[Sequence[int]] = None,
                 support_dropout: float = 0.0) -> None:
        super().__init__()
        self.in_channels = tuple(int(c) for c in in_channels)
        self.embed_dims = int(embed_dims)
        self.hidden_channels = int(hidden_channels)
        self.roi_size = int(roi_size)
        self.context_ratio = float(context_ratio)
        self.max_rois_per_chunk = int(max_rois_per_chunk)
        self.detach_img_feats = bool(detach_img_feats)
        self.train_support_m_choices = None
        if train_support_m_choices is not None:
            choices = tuple(int(x) for x in train_support_m_choices)
            if not choices:
                raise ValueError("train_support_m_choices must not be empty.")
            if any(x <= 0 for x in choices):
                raise ValueError(
                    "train_support_m_choices must contain positive integers.")
            self.train_support_m_choices = choices
        self.support_dropout = float(support_dropout)
        if self.roi_size <= 0:
            raise ValueError("roi_size must be positive.")
        if self.context_ratio <= 0:
            raise ValueError("context_ratio must be positive.")
        if self.max_rois_per_chunk <= 0:
            raise ValueError("max_rois_per_chunk must be positive.")
        if not 0.0 <= self.support_dropout < 1.0:
            raise ValueError("support_dropout must be in [0, 1).")

        self.scale_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, hidden_channels, kernel_size=1, bias=False),
                nn.GroupNorm(min(8, hidden_channels), hidden_channels),
                nn.SiLU(inplace=True),
            ) for c in self.in_channels
        ])
        in_ch = hidden_channels * len(self.in_channels) + self.coord_channels
        self.stem = nn.Sequential(
            ConvGNAct(in_ch, hidden_channels),
            ConvGNAct(hidden_channels, hidden_channels),
        )
        self.blocks = nn.Sequential(
            DWConvBlock(hidden_channels),
            DWConvBlock(hidden_channels),
            DWConvBlock(hidden_channels),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels * 2),
            nn.GELU(),
            nn.Linear(hidden_channels * 2, embed_dims),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(embed_dims, max(embed_dims // 4, 64)),
            nn.GELU(),
            nn.Linear(max(embed_dims // 4, 64), 1),
        )

    def _limit_training_supports(self, batch_inds: Tensor, cls_inds: Tensor,
                                 boxes: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        if not self.training:
            return batch_inds, cls_inds, boxes
        if self.train_support_m_choices is None and self.support_dropout <= 0:
            return batch_inds, cls_inds, boxes
        if boxes.shape[0] <= 1:
            return batch_inds, cls_inds, boxes

        group_ids = batch_inds * (int(cls_inds.max().item()) + 1) + cls_inds
        keep = torch.zeros_like(group_ids, dtype=torch.bool)
        for group_id in group_ids.unique():
            member = torch.where(group_ids == group_id)[0]
            if member.numel() == 0:
                continue
            member_keep = member
            if self.support_dropout > 0 and member.numel() > 1:
                mask = torch.rand(
                    member.numel(), device=boxes.device) >= self.support_dropout
                if not mask.any():
                    mask[torch.randint(0, member.numel(), (), device=boxes.device)] = True
                member_keep = member[mask]
            if (self.train_support_m_choices is not None and
                    member_keep.numel() > 1):
                choice_idx = torch.randint(
                    0, len(self.train_support_m_choices), (),
                    device=boxes.device).item()
                max_m = int(self.train_support_m_choices[choice_idx])
                if member_keep.numel() > max_m:
                    perm = torch.randperm(member_keep.numel(), device=boxes.device)
                    member_keep = member_keep[perm[:max_m]]
            keep[member_keep] = True
        if not keep.any():
            return batch_inds[:1], cls_inds[:1], boxes[:1]
        return batch_inds[keep], cls_inds[keep], boxes[keep]

    def _project_feats(self, img_feats: Tuple[Tensor, ...]) -> Tuple[Tensor, ...]:
        if len(img_feats) != len(self.scale_projs):
            raise ValueError(
                f"ConvVPE expected {len(self.scale_projs)} feature levels, "
                f"got {len(img_feats)}.")
        if self.detach_img_feats:
            img_feats = tuple(x.detach() for x in img_feats)
        return tuple(proj(feat) for feat, proj in zip(img_feats, self.scale_projs))

    def _expand_boxes(self, boxes: Tensor) -> Tensor:
        cx = (boxes[:, 0] + boxes[:, 2]) * 0.5
        cy = (boxes[:, 1] + boxes[:, 3]) * 0.5
        w = (boxes[:, 2] - boxes[:, 0]).clamp_min(1e-6) * self.context_ratio
        h = (boxes[:, 3] - boxes[:, 1]).clamp_min(1e-6) * self.context_ratio
        out = torch.stack(
            (cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5),
            dim=1)
        return out.clamp(0.0, 1.0)

    def _roi_grid(self, boxes: Tensor) -> Tensor:
        boxes = self._expand_boxes(boxes)
        steps = (
            torch.arange(self.roi_size, device=boxes.device, dtype=boxes.dtype)
            + 0.5) / float(self.roi_size)
        gx = boxes[:, 0:1] + steps[None, :] * (boxes[:, 2:3] - boxes[:, 0:1])
        gy = boxes[:, 1:2] + steps[None, :] * (boxes[:, 3:4] - boxes[:, 1:2])
        grid_y, grid_x = torch.meshgrid(gy[0], gx[0], indexing="ij")
        grids = []
        for x, y in zip(gx, gy):
            yy, xx = torch.meshgrid(y, x, indexing="ij")
            grids.append(torch.stack((xx * 2.0 - 1.0, yy * 2.0 - 1.0), dim=-1))
        return torch.stack(grids, dim=0)

    def _roi_align_tensor(self, feat: Tensor, batch_inds: Tensor,
                          boxes: Tensor) -> Tensor:
        """ROIAlign normalized image boxes from a batched feature tensor."""
        if boxes.numel() == 0:
            return feat.new_zeros(
                (0, feat.shape[1], self.roi_size, self.roi_size))
        boxes = self._expand_boxes(boxes)
        height, width = feat.shape[-2:]
        scale = boxes.new_tensor([width, height, width, height])
        rois = torch.cat(
            (batch_inds.to(dtype=boxes.dtype).unsqueeze(1), boxes * scale),
            dim=1)
        return roi_align(
            feat,
            rois,
            output_size=(self.roi_size, self.roi_size),
            spatial_scale=1.0,
            sampling_ratio=-1,
            aligned=True)

    def _coord_features(self,
                        boxes: Tensor,
                        mask_roi: Optional[Tensor],
                        dtype: torch.dtype) -> Tensor:
        n = boxes.shape[0]
        device = boxes.device
        steps = (
            torch.arange(self.roi_size, device=device, dtype=torch.float32)
            + 0.5) / float(self.roi_size)
        yy, xx = torch.meshgrid(steps, steps, indexing="ij")
        xx = xx * 2.0 - 1.0
        yy = yy * 2.0 - 1.0
        gaussian = torch.exp(-(xx.square() + yy.square()) / 0.5)
        base = torch.stack((xx, yy, gaussian), dim=0).unsqueeze(0).repeat(n, 1, 1, 1)
        if mask_roi is None:
            mask_roi = torch.ones(
                (n, 1, self.roi_size, self.roi_size),
                device=device,
                dtype=torch.float32)
        w = (boxes[:, 2] - boxes[:, 0]).clamp_min(1e-6)
        h = (boxes[:, 3] - boxes[:, 1]).clamp_min(1e-6)
        area = (w * h).clamp(0.0, 1.0)
        aspect = torch.log(w / h).clamp(-4.0, 4.0) / 4.0
        stats = torch.stack((w, h, area, aspect), dim=1)
        stats = stats[:, :, None, None].expand(-1, -1, self.roi_size, self.roi_size)
        coord = torch.cat((base, mask_roi.float(), stats), dim=1)
        return coord.to(dtype=dtype)

    def _encode_boxes(self,
                      img_feats: Tuple[Tensor, ...],
                      batch_inds: Tensor,
                      boxes: Tensor,
                      mask_roi: Optional[Tensor] = None) -> Tensor:
        if boxes.numel() == 0:
            first = img_feats[0]
            return first.new_zeros((0, self.embed_dims))
        projected = self._project_feats(img_feats)
        out = []
        for start in range(0, boxes.shape[0], self.max_rois_per_chunk):
            end = min(start + self.max_rois_per_chunk, boxes.shape[0])
            boxes_i = boxes[start:end]
            batch_i = batch_inds[start:end]
            crops = []
            for feat in projected:
                crops.append(self._roi_align_tensor(feat, batch_i, boxes_i))
            mask_i = None if mask_roi is None else mask_roi[start:end]
            coord = self._coord_features(boxes_i, mask_i, projected[0].dtype)
            x = torch.cat(crops + [coord], dim=1)
            x = self.blocks(self.stem(x))
            x = self.pool(x).flatten(1)
            out.append(F.normalize(self.proj(x), dim=-1))
        return torch.cat(out, dim=0)

    @staticmethod
    def _boxes_from_masks(visual_masks: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        bsz, num_prompts, height, width = visual_masks.shape
        flat = visual_masks.reshape(bsz * num_prompts, height, width) > 0.5
        valid = flat.flatten(1).any(dim=1)
        if not valid.any():
            empty = visual_masks.new_zeros((0,), dtype=torch.long)
            return empty, visual_masks.new_zeros((0, 4)), valid.reshape(bsz, num_prompts)

        ys = torch.arange(height, device=visual_masks.device).view(1, height, 1)
        xs = torch.arange(width, device=visual_masks.device).view(1, 1, width)
        xs = xs.expand(flat.shape[0], height, width)
        ys = ys.expand(flat.shape[0], height, width)
        x1 = torch.where(flat, xs, width).flatten(1).min(dim=1).values.float()
        y1 = torch.where(flat, ys, height).flatten(1).min(dim=1).values.float()
        x2 = torch.where(flat, xs, -1).flatten(1).max(dim=1).values.float() + 1.0
        y2 = torch.where(flat, ys, -1).flatten(1).max(dim=1).values.float() + 1.0
        boxes = torch.stack(
            (x1 / width, y1 / height, x2 / width, y2 / height), dim=1)
        idx = valid.nonzero(as_tuple=False).flatten()
        batch_inds = torch.div(idx, num_prompts, rounding_mode="floor").long()
        return batch_inds, boxes.index_select(0, idx), valid.reshape(bsz, num_prompts)

    def forward(self, img_feats: Tuple[Tensor, ...],
                visual_masks: Tensor) -> Tensor:
        if visual_masks.ndim != 4:
            raise ValueError(
                f"visual_masks must be [B,K,H,W], got {tuple(visual_masks.shape)}")
        bsz, num_prompts = visual_masks.shape[:2]
        batch_inds, boxes, valid = self._boxes_from_masks(visual_masks)
        out = visual_masks.new_zeros((bsz, num_prompts, self.embed_dims))
        if boxes.numel() == 0:
            return out
        mask_flat = visual_masks.reshape(bsz * num_prompts, 1, *visual_masks.shape[-2:])
        valid_flat = valid.flatten()
        idx = valid_flat.nonzero(as_tuple=False).flatten()
        mask_batch_inds = torch.arange(
            idx.numel(), device=visual_masks.device, dtype=torch.long)
        mask_roi = self._roi_align_tensor(
            mask_flat.index_select(0, idx).float(), mask_batch_inds, boxes)
        feats = self._encode_boxes(img_feats, batch_inds, boxes, mask_roi=mask_roi)
        out.reshape(bsz * num_prompts, self.embed_dims).index_copy_(0, idx, feats)
        return F.normalize(out, dim=-1)

    def forward_from_bboxes(self,
                            img_feats: Tuple[Tensor, ...],
                            bboxes_labels: Tensor,
                            batch_size: int,
                            num_prompts: int,
                            input_shape: Tuple[int, int]) -> Tuple[Tensor, Tensor]:
        out = img_feats[0].new_zeros((batch_size, num_prompts, self.embed_dims))
        valid = torch.zeros(
            (batch_size, num_prompts),
            device=img_feats[0].device,
            dtype=torch.bool)
        if bboxes_labels.numel() == 0:
            return out, valid

        bboxes_labels = bboxes_labels.to(device=img_feats[0].device)
        batch_inds = bboxes_labels[:, 0].long()
        cls_inds = bboxes_labels[:, 1].long()
        keep = (
            (batch_inds >= 0) & (batch_inds < batch_size) &
            (cls_inds >= 0) & (cls_inds < num_prompts))
        if not keep.any():
            return out, valid

        batch_inds = batch_inds[keep]
        cls_inds = cls_inds[keep]
        boxes_abs = bboxes_labels[keep, 2:6].float()
        in_h, in_w = float(input_shape[0]), float(input_shape[1])
        boxes = torch.stack(
            (
                boxes_abs[:, 0] / max(in_w, 1.0),
                boxes_abs[:, 1] / max(in_h, 1.0),
                boxes_abs[:, 2] / max(in_w, 1.0),
                boxes_abs[:, 3] / max(in_h, 1.0),
            ),
            dim=1).clamp(0.0, 1.0)
        wh = boxes[:, 2:4] - boxes[:, 0:2]
        keep_box = (wh[:, 0] > 0) & (wh[:, 1] > 0)
        if not keep_box.any():
            return out, valid

        batch_inds = batch_inds[keep_box]
        cls_inds = cls_inds[keep_box]
        boxes = boxes[keep_box]
        batch_inds, cls_inds, boxes = self._limit_training_supports(
            batch_inds, cls_inds, boxes)
        instance_feats = self._encode_boxes(img_feats, batch_inds, boxes)
        group_ids = batch_inds * num_prompts + cls_inds
        for group_id in group_ids.unique():
            member = group_ids == group_id
            feats = instance_feats[member]
            weight = F.softmax(self.gate_mlp(feats).squeeze(-1), dim=0)
            pooled = torch.sum(weight[:, None] * feats, dim=0)
            b = torch.div(group_id, num_prompts, rounding_mode="floor").long()
            c = (group_id % num_prompts).long()
            out[b, c] = F.normalize(pooled, dim=-1)
            valid[b, c] = True
        return out, valid
