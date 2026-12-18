# Copyright (c) Tencent Inc. All rights reserved.
import math
import copy
from typing import List, Optional, Tuple, Union, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from mmcv.cnn import ConvModule
from mmengine.config import ConfigDict
from mmengine.model import BaseModule
from torch import Tensor
from torch.nn.modules.batchnorm import _BatchNorm

from mmengine.dist import get_dist_info
from mmengine.structures import InstanceData
from mmdet.structures import SampleList
from mmdet.utils import OptConfigType, InstanceList, OptInstanceList
from mmdet.models.utils import (multi_apply, unpack_gt_instances,
                                filter_scores_and_topk)
from mmdet.registry import MODELS
from .yolov8_head import YOLOv8HeadModule, YOLOv8Head
from .utils import gt_instances_preprocess
from mmcv.cnn.bricks import build_norm_layer


@MODELS.register_module()
class ContrastiveHead(BaseModule):
    """Contrastive Head for YOLO-World
    compute the region-text scores according to the
    similarity between image and text features
    Args:
        embed_dims (int): embed dim of text and image features
    """

    def __init__(self,
                 embed_dims: int,
                 init_cfg: OptConfigType = None,
                 use_einsum: bool = True) -> None:

        super().__init__(init_cfg=init_cfg)

        self.bias = nn.Parameter(torch.zeros([]))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.use_einsum = use_einsum

    def forward(self, x: Tensor, w: Tensor) -> Tensor:
        """Forward function of contrastive learning."""
        x = F.normalize(x, dim=1, p=2)
        w = F.normalize(w, dim=-1, p=2)

        if w.ndim == 4:
            if self.use_einsum:
                x = torch.einsum('bchw,bkmc->bkmhw', x, w)
            else:
                batch, channel, height, width = x.shape
                _, k, m, _ = w.shape
                x = x.permute(0, 2, 3, 1).reshape(batch, -1, channel)
                w = w.reshape(batch, k * m, channel).permute(0, 2, 1)
                x = torch.matmul(x, w).reshape(batch, height, width, k, m)
                x = x.permute(0, 3, 4, 1, 2)
            # At evaluation each location keeps its best support score per class.
            x = x.max(dim=2).values
            x = x * self.logit_scale.exp() + self.bias
            return x

        if self.use_einsum:
            x = torch.einsum('bchw,bkc->bkhw', x, w)
        else:
            batch, channel, height, width = x.shape
            _, k, _ = w.shape
            x = x.permute(0, 2, 3, 1)  # bchw->bhwc
            x = x.reshape(batch, -1, channel)  # bhwc->b(hw)c
            w = w.permute(0, 2, 1)  # bkc->bck
            x = torch.matmul(x, w)
            x = x.reshape(batch, height, width, k)
            x = x.permute(0, 3, 1, 2)

        x = x * self.logit_scale.exp() + self.bias
        return x


@MODELS.register_module()
class BNContrastiveHead(BaseModule):
    """ Batch Norm Contrastive Head for YOLO-World
    using batch norm instead of l2-normalization
    Args:
        embed_dims (int): embed dim of text and image features
        norm_cfg (dict): normalization params
    """

    def __init__(self,
                 embed_dims: int,
                 norm_cfg: ConfigDict,
                 init_cfg: OptConfigType = None,
                 use_einsum: bool = True) -> None:

        super().__init__(init_cfg=init_cfg)
        self.norm = build_norm_layer(norm_cfg, embed_dims)[1]
        self.bias = nn.Parameter(torch.zeros([]))
        # use -1.0 is more stable
        self.logit_scale = nn.Parameter(-1.0 * torch.ones([]))
        self.use_einsum = use_einsum

    def forward(self, x: Tensor, w: Tensor) -> Tensor:
        """Forward function of contrastive learning."""
        x = self.norm(x)
        w = F.normalize(w, dim=-1, p=2)

        if w.ndim == 4:
            if self.use_einsum:
                x = torch.einsum('bchw,bkmc->bkmhw', x, w)
            else:
                batch, channel, height, width = x.shape
                _, k, m, _ = w.shape
                x = x.permute(0, 2, 3, 1).reshape(batch, -1, channel)
                w = w.reshape(batch, k * m, channel).permute(0, 2, 1)
                x = torch.matmul(x, w).reshape(batch, height, width, k, m)
                x = x.permute(0, 3, 4, 1, 2)
            # At evaluation each location keeps its best support score per class.
            x = x.max(dim=2).values
            x = x * self.logit_scale.exp() + self.bias
            return x

        if self.use_einsum:
            x = torch.einsum('bchw,bkc->bkhw', x, w)
        else:
            batch, channel, height, width = x.shape
            _, k, _ = w.shape   
            x = x.permute(0, 2, 3, 1)  # bchw->bhwc
            x = x.reshape(batch, -1, channel)  # bhwc->b(hw)c
            w = w.permute(0, 2, 1)  # bkc->bck
            x = torch.matmul(x, w)
            x = x.reshape(batch, height, width, k)
            x = x.permute(0, 3, 1, 2)

        x = x * self.logit_scale.exp() + self.bias
        return x


@MODELS.register_module()
class RepBNContrastiveHead(BaseModule):
    """ Batch Norm Contrastive Head for YOLO-World
    using batch norm instead of l2-normalization
    Args:
        embed_dims (int): embed dim of text and image features
        norm_cfg (dict): normalization params
    """

    def __init__(self,
                 embed_dims: int,
                 num_guide_embeds: int,
                 norm_cfg: ConfigDict,
                 init_cfg: OptConfigType = None) -> None:

        super().__init__(init_cfg=init_cfg)
        self.norm = build_norm_layer(norm_cfg, embed_dims)[1]
        self.conv = nn.Conv2d(embed_dims, num_guide_embeds, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        """Forward function of contrastive learning."""
        x = self.norm(x)
        x = self.conv(x)
        return x


@MODELS.register_module()
class YOLOWorldHeadModule(YOLOv8HeadModule):
    """Head Module for YOLO-World

    Args:
        embed_dims (int): embed dim for text feautures and image features
        use_bn_head (bool): use batch normalization head
    """

    def __init__(self,
                 *args,
                 embed_dims: int,
                 use_bn_head: bool = False,
                 use_einsum: bool = True,
                 freeze_all: bool = False,
                 model_size,
                 **kwargs) -> None:
        self.embed_dims = embed_dims
        self.use_bn_head = use_bn_head
        self.use_einsum = use_einsum
        self.freeze_all = freeze_all
        self.model_size = model_size
        super().__init__(*args, **kwargs)

    def init_weights(self, prior_prob=0.01):
        """Initialize the weight and bias of PPYOLOE head."""
        super().init_weights()
        for cls_pred, cls_contrast, stride in zip(self.cls_preds,
                                                  self.cls_contrasts,
                                                  self.featmap_strides):
            cls_pred[-1].bias.data[:] = 0.0  # reset bias
            if hasattr(cls_contrast, 'bias'):
                nn.init.constant_(
                    cls_contrast.bias.data,
                    math.log(5 / self.num_classes / (640 / stride)**2))

    def _init_layers(self) -> None:
        """initialize conv layers in YOLOv8 head."""
        # Init decouple head
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.cls_contrasts = nn.ModuleList()

        reg_out_channels = max(
            (16, self.in_channels[0] // 4, self.reg_max * 4))
        cls_out_channels = max(self.in_channels[0], self.num_classes)


        # change self.in_channels
        if self.model_size == "tiny" or self.model_size == "small":
            self.in_channels = [96, 192, 384] # Small
        if self.model_size == "base":
            self.in_channels = [128, 256, 512] # Base
        if self.model_size == "large":
            self.in_channels = [192, 384, 768] # Larges


        for i in range(self.num_levels):
            self.reg_preds.append(
                nn.Sequential(
                    ConvModule(in_channels=self.in_channels[i],
                               out_channels=reg_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    ConvModule(in_channels=reg_out_channels,
                               out_channels=reg_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    nn.Conv2d(in_channels=reg_out_channels,
                              out_channels=4 * self.reg_max,
                              kernel_size=1)))
            self.cls_preds.append(
                nn.Sequential(
                    ConvModule(in_channels=self.in_channels[i],
                               out_channels=cls_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    ConvModule(in_channels=cls_out_channels,
                               out_channels=cls_out_channels,
                               kernel_size=3,
                               stride=1,
                               padding=1,
                               norm_cfg=self.norm_cfg,
                               act_cfg=self.act_cfg),
                    nn.Conv2d(in_channels=cls_out_channels,
                              out_channels=self.embed_dims,
                              kernel_size=1)))
            if self.use_bn_head:
                self.cls_contrasts.append(
                    BNContrastiveHead(self.embed_dims,
                                      self.norm_cfg,
                                      use_einsum=self.use_einsum))
            else:
                self.cls_contrasts.append(
                    ContrastiveHead(self.embed_dims,
                                    use_einsum=self.use_einsum))


        proj = torch.arange(self.reg_max, dtype=torch.float)
        self.register_buffer('proj', proj, persistent=False)

        if self.freeze_all:
            self._freeze_all()

    def _freeze_all(self):
        """Freeze the model."""
        for m in self.modules():
            if isinstance(m, _BatchNorm):
                m.eval()
            for param in m.parameters():
                param.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_all:
            self._freeze_all()

    def forward(self, img_feats: Tuple[Tensor],
                txt_feats: Tensor) -> Tuple[List]:
        """Forward features from the upstream network."""
        assert len(img_feats) == self.num_levels
        txt_feats = [txt_feats for _ in range(self.num_levels)]
        return multi_apply(self.forward_single, img_feats, txt_feats,
                           self.cls_preds, self.reg_preds, self.cls_contrasts)

    def forward_single(self, img_feat: Tensor, txt_feat: Tensor,
                       cls_pred: nn.ModuleList, reg_pred: nn.ModuleList,
                       cls_contrast: nn.ModuleList) -> Tuple:
        """Forward feature of a single scale level."""
        b, _, h, w = img_feat.shape
        cls_embed = cls_pred(img_feat)
        cls_logit = cls_contrast(cls_embed, txt_feat)
        bbox_dist_preds = reg_pred(img_feat)
        if self.reg_max > 1:
            bbox_dist_preds = bbox_dist_preds.reshape(
                [-1, 4, self.reg_max, h * w]).permute(0, 3, 1, 2)

            # Note: The get_flops script cannot handle the situation of
            #  matmul, and needs to be fixed later
            # bbox_preds = bbox_dist_preds.softmax(3).matmul(self.proj)
            bbox_preds = bbox_dist_preds.softmax(3).matmul(
                self.proj.view([-1, 1])).squeeze(-1)
            bbox_preds = bbox_preds.transpose(1, 2).reshape(b, -1, h, w)
        else:
            bbox_preds = bbox_dist_preds
        if self.training:
            return cls_logit, bbox_preds, bbox_dist_preds
        else:
            return cls_logit, bbox_preds


@MODELS.register_module()
class RepYOLOWorldHeadModule(YOLOWorldHeadModule):

    def __init__(self,
                 *args,
                 embed_dims: int,
                 num_guide: int,
                 freeze_all: bool = False,
                 **kwargs) -> None:
        super().__init__(*args,
                         embed_dims=embed_dims,
                         use_bn_head=True,
                         use_einsum=False,
                         freeze_all=freeze_all,
                         **kwargs)

        # using rep head
        cls_contrasts = []
        for _ in range(self.num_levels):
            cls_contrasts.append(
                RepBNContrastiveHead(
                    embed_dims=embed_dims,
                    num_guide_embeds=num_guide,
                    norm_cfg=self.norm_cfg
                )
            )
        self.cls_contrasts = nn.ModuleList(cls_contrasts)

    def forward_single(self, img_feat: Tensor, cls_pred: nn.ModuleList,
                       reg_pred: nn.ModuleList,
                       cls_contrast: nn.ModuleList) -> Tuple:
        """Forward features from the upstream network."""
        b, _, h, w = img_feat.shape
        cls_embed = cls_pred(img_feat)
        cls_logit = cls_contrast(cls_embed)
        bbox_dist_preds = reg_pred(img_feat)
        if self.reg_max > 1:
            bbox_dist_preds = bbox_dist_preds.reshape(
                [-1, 4, self.reg_max, h * w]).permute(0, 3, 1, 2)

            # Note: The get_flops script cannot handle the situation of
            #  matmul, and needs to be fixed later
            # bbox_preds = bbox_dist_preds.softmax(3).matmul(self.proj)
            bbox_preds = bbox_dist_preds.softmax(3).matmul(
                self.proj.view([-1, 1])).squeeze(-1)
            bbox_preds = bbox_preds.transpose(1, 2).reshape(b, -1, h, w)
        else:
            bbox_preds = bbox_dist_preds
        if self.training:
            return cls_logit, bbox_preds, bbox_dist_preds
        else:
            return cls_logit, bbox_preds

    def forward(self, img_feats: Tuple[Tensor]) -> Tuple[List]:
        assert len(img_feats) == self.num_levels
        return multi_apply(self.forward_single, img_feats, self.cls_preds,
                           self.reg_preds, self.cls_contrasts)


@MODELS.register_module()
class YOLOWorldHead(YOLOv8Head):
    """YOLO-World Head
    """

    def __init__(self,
                 world_size=-1,
                 region_prompt_contrast_weight: float = 0.0,
                 region_prompt_contrast_temperature: float = 1.0,
                 hier_consistency_loss_weight: float = 0.0,
                 hier_consistency_margin: float = 0.0,
                 hier_consistency_detach_child: bool = True,
                 *args,
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.world_size = world_size
        self.region_prompt_contrast_weight = float(
            region_prompt_contrast_weight)
        self.region_prompt_contrast_temperature = float(
            region_prompt_contrast_temperature)
        self.hier_consistency_loss_weight = float(
            hier_consistency_loss_weight)
        self.hier_consistency_margin = float(hier_consistency_margin)
        self.hier_consistency_detach_child = bool(
            hier_consistency_detach_child)
        if self.region_prompt_contrast_weight < 0:
            raise ValueError(
                "region_prompt_contrast_weight must be non-negative, got "
                f"{self.region_prompt_contrast_weight}.")
        if self.region_prompt_contrast_temperature <= 0:
            raise ValueError(
                "region_prompt_contrast_temperature must be positive, got "
                f"{self.region_prompt_contrast_temperature}.")
        if self.hier_consistency_loss_weight < 0:
            raise ValueError(
                "hier_consistency_loss_weight must be non-negative, got "
                f"{self.hier_consistency_loss_weight}.")
        if self.hier_consistency_margin < 0:
            raise ValueError(
                "hier_consistency_margin must be non-negative, got "
                f"{self.hier_consistency_margin}.")

    """YOLO World v8 head."""

    def loss(self, img_feats: Tuple[Tensor], txt_feats: Tensor,
             batch_data_samples: Union[list, dict]) -> dict:
        """Perform forward propagation and loss calculation of the detection
        head on the features of the upstream network."""

        outs = self(img_feats, txt_feats)
        # Fast version
        if len(outs) == 5:
            loss_inputs = outs[:3] + (
                batch_data_samples['bboxes_labels'],
                batch_data_samples['img_metas'])
            losses = self.loss_by_feat(
                *loss_inputs,
                region_embeds=outs[3],
                prompt_embeds=outs[4])
        else:
            loss_inputs = outs + (batch_data_samples['bboxes_labels'],
                                  batch_data_samples['img_metas'])
            losses = self.loss_by_feat(*loss_inputs)

        return losses

    def loss_and_predict(
        self,
        img_feats: Tuple[Tensor],
        txt_feats: Tensor,
        batch_data_samples: SampleList,
        proposal_cfg: Optional[ConfigDict] = None
    ) -> Tuple[dict, InstanceList]:
        """Perform forward propagation of the head, then calculate loss and
        predictions from the features and data samples.
        """
        outputs = unpack_gt_instances(batch_data_samples)
        (batch_gt_instances, batch_gt_instances_ignore,
         batch_img_metas) = outputs

        outs = self(img_feats, txt_feats)

        if len(outs) == 5:
            loss_inputs = outs[:3] + (
                batch_gt_instances, batch_img_metas,
                batch_gt_instances_ignore)
            losses = self.loss_by_feat(
                *loss_inputs,
                region_embeds=outs[3],
                prompt_embeds=outs[4])
            pred_outs = outs[:2]
        else:
            loss_inputs = outs + (batch_gt_instances, batch_img_metas,
                                  batch_gt_instances_ignore)
            losses = self.loss_by_feat(*loss_inputs)
            pred_outs = outs

        predictions = self.predict_by_feat(*pred_outs,
                                           batch_img_metas=batch_img_metas,
                                           cfg=proposal_cfg)
        return losses, predictions

    def forward(self, img_feats: Tuple[Tensor],
                txt_feats: Tensor) -> Tuple[List]:
        """Forward features from the upstream network."""
        return self.head_module(img_feats, txt_feats)

    def predict(self,
                img_feats: Tuple[Tensor],
                txt_feats: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = False) -> InstanceList:
        """Perform forward propagation of the detection head and predict
        detection results on the features of the upstream network.
        """
        batch_img_metas = [
            data_samples.metainfo for data_samples in batch_data_samples
        ]
        outs = self(img_feats, txt_feats)
        predictions = self.predict_by_feat(*outs,
                                           batch_img_metas=batch_img_metas,
                                           rescale=rescale)
        return predictions

    def aug_test(self,
                 aug_batch_feats,
                 aug_batch_img_metas,
                 rescale=False,
                 with_ori_nms=False,
                 **kwargs):
        """Test function with test time augmentation."""
        raise NotImplementedError('aug_test is not implemented yet.')

    @staticmethod
    def _flatten_prompt_bank_for_image(prompt_embed: Tensor,
                                       img_idx: Tensor) -> Tuple[Tensor, Tensor]:
        prompt_i = prompt_embed[int(img_idx.item())]
        if prompt_i.ndim == 2:
            labels = torch.arange(
                prompt_i.shape[0], device=prompt_i.device, dtype=torch.long)
            bank = prompt_i
        elif prompt_i.ndim == 3:
            num_classes, num_supports, dim = prompt_i.shape
            labels = torch.arange(
                num_classes, device=prompt_i.device,
                dtype=torch.long).repeat_interleave(num_supports)
            bank = prompt_i.reshape(num_classes * num_supports, dim)
        else:
            raise RuntimeError(
                "prompt embeddings must be [B,K,D] or [B,K,M,D], got "
                f"per-image ndim={prompt_i.ndim}.")
        valid = bank.detach().abs().sum(dim=-1) > 0
        return bank[valid], labels[valid]

    def _loss_region_prompt_contrast_from_embeddings(
            self,
            region_embeds: Sequence[Tensor],
            prompt_embeds: Sequence[Tensor],
            fg_mask_pre_prior: Tensor,
            assigned_scores: Tensor,
            assigned_scores_sum: Tensor) -> Tensor:
        """Supervised contrast between positive regions and prompt bank.

        This mirrors OpenRSD Alignment Head's extra alignment loss: TAL
        positives supply region embeddings, the current image's prompt slots
        supply text/visual support embeddings, and all same-class support slots
        are positives.
        """
        if region_embeds is None or prompt_embeds is None:
            raise RuntimeError(
                "region_prompt_contrast_weight > 0 requires head module to "
                "return region_embeds and prompt_embeds.")
        if len(region_embeds) != len(prompt_embeds):
            raise RuntimeError(
                "region_embeds and prompt_embeds must have the same number "
                f"of levels, got {len(region_embeds)} and {len(prompt_embeds)}.")
        if len(region_embeds) != len(self.num_level_priors):
            raise RuntimeError(
                "region_embeds levels do not match priors, got "
                f"{len(region_embeds)} vs {len(self.num_level_priors)}.")

        zero = assigned_scores.sum() * 0
        total = zero.float()
        start = 0
        temperature = float(self.region_prompt_contrast_temperature)
        for level, (region_l, prompt_l, num_priors) in enumerate(zip(
                region_embeds, prompt_embeds, self.num_level_priors)):
            end = start + int(num_priors)
            if prompt_l.shape[0] != region_l.shape[0]:
                raise RuntimeError(
                    f"level {level} prompt batch mismatch: "
                    f"{prompt_l.shape[0]} vs {region_l.shape[0]}.")
            if prompt_l.shape[1] != assigned_scores.shape[-1]:
                raise RuntimeError(
                    f"level {level} prompt class-slot mismatch: "
                    f"{prompt_l.shape[1]} vs assigned_scores "
                    f"{assigned_scores.shape[-1]}.")
            region_flat = region_l.permute(0, 2, 3, 1).reshape(
                region_l.shape[0], -1, region_l.shape[1])
            if region_flat.shape[1] != int(num_priors):
                raise RuntimeError(
                    f"level {level} region priors mismatch: "
                    f"{region_flat.shape[1]} vs {num_priors}.")

            mask_l = fg_mask_pre_prior[:, start:end]
            if not mask_l.any():
                start = end
                continue
            scores_l = assigned_scores[:, start:end, :].detach()
            b_inds, prior_inds = mask_l.nonzero(as_tuple=True)
            pos_scores = scores_l[b_inds, prior_inds]
            pos_labels = pos_scores.argmax(dim=-1).long()
            pos_weights = pos_scores.max(dim=-1).values.float()

            for img_idx in b_inds.unique():
                sel = b_inds == img_idx
                q = region_flat[img_idx, prior_inds[sel]].float()
                target = pos_labels[sel]
                weight = pos_weights[sel]
                bank, bank_labels = self._flatten_prompt_bank_for_image(
                    prompt_l, img_idx)
                if bank.numel() == 0:
                    raise RuntimeError(
                        f"empty prompt bank at level {level}, "
                        f"image {int(img_idx.item())}.")
                bank = bank.float()
                logits = (
                    F.normalize(q, dim=-1) @
                    F.normalize(bank, dim=-1).transpose(0, 1)
                ) / temperature
                pos_mask = target[:, None] == bank_labels[None, :]
                if not pos_mask.any(dim=1).all():
                    missing = target[~pos_mask.any(dim=1)].unique()
                    raise RuntimeError(
                        "positive region label is missing from prompt bank: "
                        f"level={level}, image={int(img_idx.item())}, "
                        f"labels={missing.detach().cpu().tolist()[:10]}.")
                neg_inf = torch.full_like(logits, -torch.inf)
                pos_logits = torch.where(pos_mask, logits, neg_inf)
                loss_vec = (
                    torch.logsumexp(logits, dim=1) -
                    torch.logsumexp(pos_logits, dim=1))
                total = total + (loss_vec * weight).sum()
            start = end
        return total / assigned_scores_sum.float()

    @staticmethod
    def _loss_hier_upward_consistency_from_l2g(
            flatten_cls_preds: Tensor,
            fg_mask_pre_prior: Tensor,
            assigned_scores: Tensor,
            assigned_scores_sum: Tensor,
            l2g: Tensor,
            ancestor_idx: Tensor,
            margin: float = 0.0,
            detach_child: bool = True,
            max_depth: int = 2) -> Tensor:
        """Penalize child logits that exceed ancestor logits on positives.

        The loss is one-way: ancestors are pulled up to match confident
        descendants, but descendant logits are detached by default so the model
        cannot satisfy the constraint by lowering fine-grained predictions.
        """
        zero = flatten_cls_preds.sum() * 0
        if not torch.any(fg_mask_pre_prior):
            return zero
        if l2g is None or ancestor_idx is None:
            return zero
        if (l2g.dim() != 2 or l2g.shape[0] != flatten_cls_preds.shape[0]
                or l2g.shape[1] != flatten_cls_preds.shape[2]):
            return zero

        positive = (assigned_scores > 0) & fg_mask_pre_prior.unsqueeze(-1)
        if not torch.any(positive):
            return zero

        l2g = l2g.to(device=flatten_cls_preds.device, dtype=torch.long)
        ancestor_idx = ancestor_idx.to(
            device=flatten_cls_preds.device, dtype=torch.long)

        b_idx, p_idx, c_idx = positive.nonzero(as_tuple=True)
        child_global = l2g[b_idx, c_idx]
        valid_child = child_global >= 0
        if not torch.any(valid_child):
            return zero

        b_idx = b_idx[valid_child]
        p_idx = p_idx[valid_child]
        c_idx = c_idx[valid_child]
        child_global = child_global[valid_child]

        anc_global = ancestor_idx[child_global]
        if max_depth > 0:
            anc_global = anc_global[:, :max_depth]
        valid_anc = anc_global >= 0
        if not torch.any(valid_anc):
            return zero

        l2g_per_pos = l2g[b_idx]
        match = ((l2g_per_pos.unsqueeze(2) == anc_global.unsqueeze(1))
                 & valid_anc.unsqueeze(1))
        valid_match = match.any(dim=1)
        if not torch.any(valid_match):
            return zero

        anc_local = match.long().argmax(dim=1)
        b_full = b_idx.unsqueeze(1).expand_as(anc_global)
        p_full = p_idx.unsqueeze(1).expand_as(anc_global)
        c_full = c_idx.unsqueeze(1).expand_as(anc_global)

        b_sel = b_full[valid_match]
        p_sel = p_full[valid_match]
        child_sel = c_full[valid_match]
        anc_sel = anc_local[valid_match]

        child_logits = flatten_cls_preds[b_sel, p_sel, child_sel]
        if detach_child:
            child_logits = child_logits.detach()
        anc_logits = flatten_cls_preds[b_sel, p_sel, anc_sel]
        violation = torch.relu(
            child_logits - anc_logits + float(margin))
        if violation.numel() == 0:
            return zero
        return (violation.square().sum() /
                assigned_scores_sum.float().clamp(min=1))

    def loss_by_feat(
            self,
            cls_scores: Sequence[Tensor],
            bbox_preds: Sequence[Tensor],
            bbox_dist_preds: Sequence[Tensor],
            batch_gt_instances: Sequence[InstanceData],
            batch_img_metas: Sequence[dict],
            batch_gt_instances_ignore: OptInstanceList = None,
            region_embeds: Optional[Sequence[Tensor]] = None,
            prompt_embeds: Optional[Sequence[Tensor]] = None) -> dict:
        """Calculate the loss based on the features extracted by the detection
        head.

        Args:
            cls_scores (Sequence[Tensor]): Box scores for each scale level,
                each is a 4D-tensor, the channel number is
                num_priors * num_classes.
            bbox_preds (Sequence[Tensor]): Box energies / deltas for each scale
                level, each is a 4D-tensor, the channel number is
                num_priors * 4.
            bbox_dist_preds (Sequence[Tensor]): Box distribution logits for
                each scale level with shape (bs, reg_max + 1, H*W, 4).
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes`` and ``labels``
                attributes.
            batch_img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            batch_gt_instances_ignore (list[:obj:`InstanceData`], optional):
                Batch of gt_instances_ignore. It includes ``bboxes`` attribute
                data that is ignored during training and testing.
                Defaults to None.
        Returns:
            dict[str, Tensor]: A dictionary of losses.
        """
        num_imgs = len(batch_img_metas)

        current_featmap_sizes = [
            cls_score.shape[2:] for cls_score in cls_scores
        ]
        # If the shape does not equal, generate new one
        if current_featmap_sizes != self.featmap_sizes_train:
            self.featmap_sizes_train = current_featmap_sizes

            mlvl_priors_with_stride = self.prior_generator.grid_priors(
                self.featmap_sizes_train,
                dtype=cls_scores[0].dtype,
                device=cls_scores[0].device,
                with_stride=True)

            self.num_level_priors = [len(n) for n in mlvl_priors_with_stride]
            self.flatten_priors_train = torch.cat(mlvl_priors_with_stride,
                                                  dim=0)
            self.stride_tensor = self.flatten_priors_train[..., [2]]

        # gt info
        gt_info = gt_instances_preprocess(batch_gt_instances, num_imgs)
        gt_labels = gt_info[:, :, :1]
        gt_bboxes = gt_info[:, :, 1:]  # xyxy
        pad_bbox_flag = (gt_bboxes.sum(-1, keepdim=True) > 0).float()

        # pred info
        flatten_cls_preds = [
            cls_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1,
                                                 self.num_classes)
            for cls_pred in cls_scores
        ]
        flatten_pred_bboxes = [
            bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            for bbox_pred in bbox_preds
        ]
        # (bs, n, 4 * reg_max)
        flatten_pred_dists = [
            bbox_pred_org.reshape(num_imgs, -1, self.head_module.reg_max * 4)
            for bbox_pred_org in bbox_dist_preds
        ]

        flatten_dist_preds = torch.cat(flatten_pred_dists, dim=1)
        flatten_cls_preds = torch.cat(flatten_cls_preds, dim=1)
        flatten_pred_bboxes = torch.cat(flatten_pred_bboxes, dim=1)
        flatten_pred_bboxes = self.bbox_coder.decode(
            self.flatten_priors_train[..., :2], flatten_pred_bboxes,
            self.stride_tensor[..., 0])

        assigned_result = self.assigner(
            (flatten_pred_bboxes.detach()).type(gt_bboxes.dtype),
            flatten_cls_preds.detach().sigmoid(), self.flatten_priors_train,
            gt_labels, gt_bboxes, pad_bbox_flag)

        assigned_bboxes = assigned_result['assigned_bboxes']
        assigned_scores = assigned_result['assigned_scores']
        fg_mask_pre_prior = assigned_result['fg_mask_pre_prior']

        assigned_scores_sum = assigned_scores.sum().clamp(min=1)

        loss_cls = self.loss_cls(flatten_cls_preds, assigned_scores).sum()
        loss_cls /= assigned_scores_sum

        # rescale bbox
        assigned_bboxes /= self.stride_tensor
        flatten_pred_bboxes /= self.stride_tensor

        # select positive samples mask
        num_pos = fg_mask_pre_prior.sum()
        loss_region_prompt_contrast = flatten_cls_preds.sum() * 0
        loss_hier_consistency = flatten_cls_preds.sum() * 0
        if num_pos > 0:
            if self.region_prompt_contrast_weight > 0:
                loss_region_prompt_contrast = (
                    self._loss_region_prompt_contrast_from_embeddings(
                        region_embeds=region_embeds,
                        prompt_embeds=prompt_embeds,
                        fg_mask_pre_prior=fg_mask_pre_prior,
                        assigned_scores=assigned_scores,
                        assigned_scores_sum=assigned_scores_sum))
            if self.hier_consistency_loss_weight > 0:
                assigner = getattr(self, 'assigner', None)
                l2g = getattr(assigner, '_batch_l2g', None)
                ancestor_idx = getattr(assigner, '_ancestor_idx', None)
                loss_hier_consistency = (
                    self._loss_hier_upward_consistency_from_l2g(
                        flatten_cls_preds=flatten_cls_preds,
                        fg_mask_pre_prior=fg_mask_pre_prior,
                        assigned_scores=assigned_scores,
                        assigned_scores_sum=assigned_scores_sum,
                        l2g=l2g,
                        ancestor_idx=ancestor_idx,
                        margin=self.hier_consistency_margin,
                        detach_child=self.hier_consistency_detach_child,
                        max_depth=2))

            # when num_pos > 0, assigned_scores_sum will >0, so the loss_bbox
            # will not report an error
            # iou loss
            prior_bbox_mask = fg_mask_pre_prior.unsqueeze(-1).repeat([1, 1, 4])
            pred_bboxes_pos = torch.masked_select(
                flatten_pred_bboxes, prior_bbox_mask).reshape([-1, 4])
            assigned_bboxes_pos = torch.masked_select(
                assigned_bboxes, prior_bbox_mask).reshape([-1, 4])
            bbox_weight = torch.masked_select(assigned_scores.sum(-1),
                                              fg_mask_pre_prior).unsqueeze(-1)
            loss_bbox = self.loss_bbox(
                pred_bboxes_pos, assigned_bboxes_pos,
                weight=bbox_weight) / assigned_scores_sum

            # dfl loss
            pred_dist_pos = flatten_dist_preds[fg_mask_pre_prior]
            assigned_ltrb = self.bbox_coder.encode(
                self.flatten_priors_train[..., :2] / self.stride_tensor,
                assigned_bboxes,
                max_dis=self.head_module.reg_max - 1,
                eps=0.01)
            assigned_ltrb_pos = torch.masked_select(
                assigned_ltrb, prior_bbox_mask).reshape([-1, 4])
            loss_dfl = self.loss_dfl(pred_dist_pos.reshape(
                -1, self.head_module.reg_max),
                                     assigned_ltrb_pos.reshape(-1),
                                     weight=bbox_weight.expand(-1,
                                                               4).reshape(-1),
                                     avg_factor=assigned_scores_sum)
        else:
            loss_bbox = flatten_pred_bboxes.sum() * 0
            loss_dfl = flatten_pred_bboxes.sum() * 0
        if self.world_size == -1:
            _, world_size = get_dist_info()
        else:
            world_size = self.world_size
        losses = dict(loss_cls=loss_cls * num_imgs * world_size,
                      loss_bbox=loss_bbox * num_imgs * world_size,
                      loss_dfl=loss_dfl * num_imgs * world_size)
        if self.region_prompt_contrast_weight > 0:
            losses["loss_region_prompt_contrast"] = (
                loss_region_prompt_contrast *
                self.region_prompt_contrast_weight *
                num_imgs * world_size)
        if self.hier_consistency_loss_weight > 0:
            losses["loss_hier_consistency"] = (
                loss_hier_consistency *
                self.hier_consistency_loss_weight *
                num_imgs * world_size)
        return losses

    def predict_by_feat(self,
                        cls_scores: List[Tensor],
                        bbox_preds: List[Tensor],
                        objectnesses: Optional[List[Tensor]] = None,
                        batch_img_metas: Optional[List[dict]] = None,
                        cfg: Optional[ConfigDict] = None,
                        rescale: bool = True,
                        with_nms: bool = True) -> List[InstanceData]:
        """Transform a batch of output features extracted by the head into
        bbox results.
        Args:
            cls_scores (list[Tensor]): Classification scores for all
                scale levels, each is a 4D-tensor, has shape
                (batch_size, num_priors * num_classes, H, W).
            bbox_preds (list[Tensor]): Box energies / deltas for all
                scale levels, each is a 4D-tensor, has shape
                (batch_size, num_priors * 4, H, W).
            objectnesses (list[Tensor], Optional): Score factor for
                all scale level, each is a 4D-tensor, has shape
                (batch_size, 1, H, W).
            batch_img_metas (list[dict], Optional): Batch image meta info.
                Defaults to None.
            cfg (ConfigDict, optional): Test / postprocessing
                configuration, if None, test_cfg would be used.
                Defaults to None.
            rescale (bool): If True, return boxes in original image space.
                Defaults to False.
            with_nms (bool): If True, do nms before return boxes.
                Defaults to True.

        Returns:
            list[:obj:`InstanceData`]: Object detection results of each image
            after the post process. Each item usually contains following keys.

            - scores (Tensor): Classification scores, has a shape
              (num_instance, )
            - labels (Tensor): Labels of bboxes, has a shape
              (num_instances, ).
            - bboxes (Tensor): Has a shape (num_instances, 4),
              the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        assert len(cls_scores) == len(bbox_preds)
        if objectnesses is None:
            with_objectnesses = False
        else:
            with_objectnesses = True
            assert len(cls_scores) == len(objectnesses)


        cfg = self.test_cfg if cfg is None else cfg
        cfg = copy.deepcopy(cfg)

        multi_label = cfg.multi_label
        multi_label &= self.num_classes > 1
        cfg.multi_label = multi_label

        num_imgs = len(batch_img_metas)
        featmap_sizes = [cls_score.shape[2:] for cls_score in cls_scores]

        # If the shape does not change, use the previous mlvl_priors
        if featmap_sizes != self.featmap_sizes:
            self.mlvl_priors = self.prior_generator.grid_priors(
                featmap_sizes,
                dtype=cls_scores[0].dtype,
                device=cls_scores[0].device)
            self.featmap_sizes = featmap_sizes
        flatten_priors = torch.cat(self.mlvl_priors)

        mlvl_strides = [
            flatten_priors.new_full(
                (featmap_size.numel() * self.num_base_priors, ), stride) for
            featmap_size, stride in zip(featmap_sizes, self.featmap_strides)
        ]
        flatten_stride = torch.cat(mlvl_strides)

        # flatten cls_scores, bbox_preds and objectness
        flatten_cls_scores = [
            cls_score.permute(0, 2, 3, 1).reshape(num_imgs, -1,
                                                  self.num_classes)
            for cls_score in cls_scores
        ]
        flatten_bbox_preds = [
            bbox_pred.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
            for bbox_pred in bbox_preds
        ]

        flatten_cls_scores = torch.cat(flatten_cls_scores, dim=1).sigmoid()
        flatten_bbox_preds = torch.cat(flatten_bbox_preds, dim=1)
        flatten_decoded_bboxes = self.bbox_coder.decode(
            flatten_priors[None], flatten_bbox_preds, flatten_stride)
    
        if with_objectnesses:
            flatten_objectness = [
                objectness.permute(0, 2, 3, 1).reshape(num_imgs, -1)
                for objectness in objectnesses
            ]
            flatten_objectness = torch.cat(flatten_objectness, dim=1).sigmoid()
        else:
            flatten_objectness = [None for _ in range(num_imgs)]
        # 8400
        # print(flatten_cls_scores.shape)
        results_list = []
        for (bboxes, scores, objectness,
             img_meta) in zip(flatten_decoded_bboxes, flatten_cls_scores,
                              flatten_objectness, batch_img_metas):
            ori_shape = img_meta['ori_shape']
            scale_factor = img_meta['scale_factor']
            if 'pad_param' in img_meta:
                pad_param = img_meta['pad_param']
            else:
                pad_param = None

            score_thr = cfg.get('score_thr', -1)
            # yolox_style does not require the following operations
            if objectness is not None and score_thr > 0 and not cfg.get(
                    'yolox_style', False):
                conf_inds = objectness > score_thr
                bboxes = bboxes[conf_inds, :]
                scores = scores[conf_inds, :]
                objectness = objectness[conf_inds]

            if objectness is not None:
                # conf = obj_conf * cls_conf
                scores *= objectness[:, None]

            if scores.shape[0] == 0:
                empty_results = InstanceData()
                empty_results.bboxes = bboxes
                empty_results.scores = scores[:, 0]
                empty_results.labels = scores[:, 0].int()
                results_list.append(empty_results)
                continue

            nms_pre = cfg.get('nms_pre', 100000)
            if cfg.multi_label is False:
                scores, labels = scores.max(1, keepdim=True)
                scores, _, keep_idxs, results = filter_scores_and_topk(
                    scores,
                    score_thr,
                    nms_pre,
                    results=dict(labels=labels[:, 0]))
                labels = results['labels']
            else:
                scores, labels, keep_idxs, _ = filter_scores_and_topk(
                    scores, score_thr, nms_pre)

            results = InstanceData(scores=scores,
                                   labels=labels,
                                   bboxes=bboxes[keep_idxs])

            if rescale:
                if pad_param is not None:
                    results.bboxes -= results.bboxes.new_tensor([
                        pad_param[2], pad_param[0], pad_param[2], pad_param[0]
                    ])
                results.bboxes /= results.bboxes.new_tensor(
                    scale_factor).repeat((1, 2))

            if cfg.get('yolox_style', False):
                # do not need max_per_img
                cfg.max_per_img = len(results)

            results = self._bbox_post_process(results=results,
                                              cfg=cfg,
                                              rescale=False,
                                              with_nms=with_nms,
                                              img_meta=img_meta)
            results.bboxes[:, 0::2].clamp_(0, ori_shape[1])
            results.bboxes[:, 1::2].clamp_(0, ori_shape[0])

            results_list.append(results)
        return results_list
