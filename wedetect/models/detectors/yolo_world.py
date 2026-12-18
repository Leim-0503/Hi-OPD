# Copyright (c) Tencent Inc. All rights reserved.
import json
import re
from typing import List, Optional, Tuple, Union
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from mmengine.logging import MessageHub
from mmdet.structures import OptSampleList, SampleList
from .yolo_detector import YOLODetector
from mmdet.registry import MODELS


@MODELS.register_module()
class YOLOWorldDetector(YOLODetector):
    """Implementation of YOLOW Series"""

    def __init__(self,
                 *args,
                 mm_neck: bool = False,
                 num_train_classes=80,
                 num_test_classes=80,
                 **kwargs) -> None:
        self.mm_neck = mm_neck
        self.num_train_classes = num_train_classes
        self.num_test_classes = num_test_classes
        super().__init__(*args, **kwargs)

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples."""
        self.bbox_head.num_classes = self.num_train_classes
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        losses = self.bbox_head.loss(img_feats, txt_feats, batch_data_samples)
        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.
        """

        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)


        # self.bbox_head.num_classes = self.num_test_classes
        self.bbox_head.num_classes = txt_feats[0].shape[0]
        results_list = self.bbox_head.predict(img_feats,
                                              txt_feats,
                                              batch_data_samples,
                                              rescale=rescale)

        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def reparameterize(self, texts: List[List[str]]) -> None:
        # encode text embeddings into the detector
        self.texts = texts
        self.text_feats = self.backbone.forward_text(texts)


    def _forward(
            self,
            batch_inputs: Tensor,
            text_feats: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.
        """

        print('EXPORT ONNX MODEL HERE!!!!')
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 text_feats)

        results = self.bbox_head.forward(img_feats, txt_feats)
        return results


    def extract_feat(
            self, batch_inputs: Tensor,
            batch_data_samples: SampleList) -> Tuple[Tuple[Tensor], Tensor]:
        """Extract features."""
        txt_feats = None
        # breakpoint()
        if batch_data_samples is None:
            texts = self.texts
            txt_feats = self.text_feats
        elif isinstance(batch_data_samples,
                        dict) and 'texts' in batch_data_samples:
            texts = batch_data_samples['texts']
        elif isinstance(batch_data_samples, list) and hasattr(
                batch_data_samples[0], 'texts'):
            texts = [data_sample.texts for data_sample in batch_data_samples]
        elif hasattr(self, 'text_feats'):
            texts = self.texts
            txt_feats = self.text_feats
        else:
            raise TypeError('batch_data_samples should be dict or list.')
        if txt_feats is not None:
            # forward image only
            img_feats = self.backbone.forward_image(batch_inputs)
        else:
            img_feats, txt_feats = self.backbone(batch_inputs, texts)
        if self.with_neck:
            if self.mm_neck:
                img_feats = self.neck(img_feats, txt_feats)
            else:
                img_feats = self.neck(img_feats)
        
        return img_feats, txt_feats


@MODELS.register_module()
class ConvVPEDetector(YOLOWorldDetector):
    """Frozen-detector visual prompt training with ConvVPE.

    This model learns a visual prompt encoder
    from current-batch GT boxes and replaces only those local prompt slots that
    have a visual mask. All detector body parameters remain frozen by default,
    and negative/padding prompt slots fall back to frozen text embeddings.
    """

    def __init__(self,
                 *args,
                 visual_prompt_encoder: dict,
                 vpe_freeze_detector: bool = True,
                 vpe_replace_weight: float = 1.0,
                 vpe_train_gate_mode: str = "random_iter",
                 vpe_train_visual_prob: float = 1.0,
                 vpe_train_text_warmup_epochs: int = 0,
                 vpe_train_epoch_cycle: Tuple[str, ...] = ("visual", "text"),
                 vpe_text_anchor_loss_weight: float = 0.0,
                 vpe_text_anchor_temperature: float = 0.1,
                 vpe_text_anchor_mse_weight: float = 0.0,
                 vpe_text_anchor_hierarchy_path: Optional[str] = None,
                 vpe_text_anchor_canonical_text_path: Optional[str] = None,
                 vpe_text_anchor_sibling_negative_weight: float = 1.0,
                 vpe_text_anchor_ancestor_negative_weight: float = 1.0,
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.visual_prompt_encoder = MODELS.build(visual_prompt_encoder)
        self.vpe_freeze_detector = bool(vpe_freeze_detector)
        self.vpe_replace_weight = float(vpe_replace_weight)
        self.vpe_train_gate_mode = str(vpe_train_gate_mode)
        self.vpe_train_visual_prob = float(vpe_train_visual_prob)
        self.vpe_train_text_warmup_epochs = int(vpe_train_text_warmup_epochs)
        self.vpe_train_epoch_cycle = tuple(
            str(item).lower() for item in vpe_train_epoch_cycle)
        self.vpe_text_anchor_loss_weight = float(vpe_text_anchor_loss_weight)
        self.vpe_text_anchor_temperature = float(vpe_text_anchor_temperature)
        self.vpe_text_anchor_mse_weight = float(vpe_text_anchor_mse_weight)
        self.vpe_text_anchor_hierarchy_path = vpe_text_anchor_hierarchy_path
        self.vpe_text_anchor_canonical_text_path = (
            vpe_text_anchor_canonical_text_path)
        self.vpe_text_anchor_sibling_negative_weight = float(
            vpe_text_anchor_sibling_negative_weight)
        self.vpe_text_anchor_ancestor_negative_weight = float(
            vpe_text_anchor_ancestor_negative_weight)
        if not 0.0 <= self.vpe_train_visual_prob <= 1.0:
            raise ValueError(
                "vpe_train_visual_prob must be in [0, 1], got "
                f"{self.vpe_train_visual_prob}.")
        if self.vpe_train_gate_mode not in {"random_iter", "epoch_cycle"}:
            raise ValueError(
                "vpe_train_gate_mode must be 'random_iter' or "
                f"'epoch_cycle', got {self.vpe_train_gate_mode!r}.")
        if self.vpe_train_text_warmup_epochs < 0:
            raise ValueError(
                "vpe_train_text_warmup_epochs must be non-negative, got "
                f"{self.vpe_train_text_warmup_epochs}.")
        if not self.vpe_train_epoch_cycle:
            raise ValueError("vpe_train_epoch_cycle must not be empty.")
        bad_modes = [
            item for item in self.vpe_train_epoch_cycle
            if item not in {"text", "visual"}
        ]
        if bad_modes:
            raise ValueError(
                "vpe_train_epoch_cycle only accepts 'text'/'visual', got "
                f"{bad_modes}.")
        if self.vpe_text_anchor_temperature <= 0:
            raise ValueError("vpe_text_anchor_temperature must be positive.")
        if self.vpe_text_anchor_loss_weight < 0:
            raise ValueError("vpe_text_anchor_loss_weight must be non-negative.")
        if self.vpe_text_anchor_mse_weight < 0:
            raise ValueError("vpe_text_anchor_mse_weight must be non-negative.")
        for name, value in (
            ("vpe_text_anchor_sibling_negative_weight",
             self.vpe_text_anchor_sibling_negative_weight),
            ("vpe_text_anchor_ancestor_negative_weight",
             self.vpe_text_anchor_ancestor_negative_weight),
        ):
            if value < 0 or value > 1:
                raise ValueError(f"{name} must be in [0, 1], got {value}.")
        hier_weight = self._build_vpe_hierarchy_weight_matrix(
            hierarchy_path=vpe_text_anchor_hierarchy_path,
            canonical_text_path=vpe_text_anchor_canonical_text_path,
            sibling_weight=self.vpe_text_anchor_sibling_negative_weight,
            ancestor_weight=self.vpe_text_anchor_ancestor_negative_weight,
        )
        if hier_weight is not None:
            self.register_buffer(
                "vpe_text_anchor_hierarchy_weights",
                hier_weight,
                persistent=False,
            )
        else:
            self.vpe_text_anchor_hierarchy_weights = None
        if self.vpe_freeze_detector:
            self._freeze_detector_except_vpe()

    @staticmethod
    def _norm_hierarchy_key(name: str) -> str:
        name = str(name).strip().lower()
        name = name.replace("w/", " with ")
        name = name.replace("/", " or ")
        name = name.replace("_", " ").replace("-", " ")
        return " ".join(name.split())

    @staticmethod
    def _parse_canonical_prompt_self(prompt: str) -> Optional[str]:
        pattern = re.compile(
            r"^a remote sensing image of (?:an?\s+)?(.+?)"
            r"(?:,\s*belonging to\s+(.+))?$")
        match = pattern.match(str(prompt))
        if match is None:
            return None
        return match.group(1).strip()

    @classmethod
    def _build_vpe_hierarchy_weight_matrix(
            cls,
            hierarchy_path: Optional[str],
            canonical_text_path: Optional[str],
            sibling_weight: float,
            ancestor_weight: float) -> Optional[Tensor]:
        if hierarchy_path is None:
            return None
        if canonical_text_path is None:
            raise ValueError(
                "vpe_text_anchor_canonical_text_path is required when "
                "vpe_text_anchor_hierarchy_path is set.")

        with open(hierarchy_path, "r", encoding="utf-8") as f:
            hierarchy = json.load(f)
        nodes = hierarchy.get("nodes")
        if not isinstance(nodes, dict):
            raise ValueError(
                f"hierarchy_path={hierarchy_path!r} must contain a dict "
                "field named 'nodes'.")

        norm_to_node = {
            cls._norm_hierarchy_key(name): name for name in nodes.keys()
        }
        with open(canonical_text_path, "r", encoding="utf-8") as f:
            canonical = json.load(f)
        if len(canonical) != 153:
            raise ValueError(
                f"canonical_text_path={canonical_text_path!r} has "
                f"{len(canonical)} entries, expected 153.")

        cid_to_node: List[str] = []
        for idx, prompts in enumerate(canonical):
            if not prompts:
                raise ValueError(f"canonical prompt entry {idx} is empty.")
            self_name = cls._parse_canonical_prompt_self(prompts[0])
            if self_name is None:
                raise ValueError(
                    f"cannot parse canonical prompt {idx}: {prompts[0]!r}")
            node = norm_to_node.get(cls._norm_hierarchy_key(self_name))
            if node is None:
                raise ValueError(
                    f"canonical class {idx}={self_name!r} does not match "
                    f"any hierarchy node in {hierarchy_path!r}.")
            cid_to_node.append(node)

        def ancestors(node_name: str) -> set:
            node = nodes[node_name]
            out = set()
            for key in ("parent", "grandparent"):
                value = node.get(key)
                if value:
                    out.add(value)
            return out

        relation = torch.ones((153, 153), dtype=torch.float32)
        for src in range(153):
            src_node = cid_to_node[src]
            src_info = nodes[src_node]
            src_parent = src_info.get("parent")
            src_anc = ancestors(src_node)
            for dst in range(153):
                if src == dst:
                    continue
                dst_node = cid_to_node[dst]
                dst_info = nodes[dst_node]
                dst_parent = dst_info.get("parent")
                dst_anc = ancestors(dst_node)
                is_ancestor_pair = (
                    dst_node in src_anc or src_node in dst_anc)
                if is_ancestor_pair:
                    relation[src, dst] = ancestor_weight
                    continue
                if (src_parent and dst_parent and
                        src_parent == dst_parent):
                    relation[src, dst] = sibling_weight
        return relation

    def _freeze_detector_except_vpe(self) -> None:
        for name, param in self.named_parameters():
            if not name.startswith("visual_prompt_encoder."):
                param.requires_grad = False
            else:
                param.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if self.vpe_freeze_detector:
            self._freeze_detector_except_vpe()
            if mode:
                for name, module in self.named_modules():
                    if name and not name.startswith("visual_prompt_encoder"):
                        module.eval()
                # Keep the head in train mode: YOLOWorldHeadModule only
                # returns bbox_dist_preds on the training path, while its
                # parameters remain frozen by _freeze_detector_except_vpe().
                self.bbox_head.train(True)
                self.visual_prompt_encoder.train(True)
        return self

    @staticmethod
    def _build_visual_masks(bboxes_labels: Tensor, batch_size: int,
                            num_prompts: int, input_shape: Tuple[int, int],
                            mask_shape: Tuple[int, int]) -> Tensor:
        """Create class-slot masks from packed YOLOW bboxes_labels.

        ``bboxes_labels`` columns are ``[batch_idx, local_label, x1, y1, x2, y2]``.
        Coordinates are in the padded model input space.
        """
        in_h, in_w = int(input_shape[0]), int(input_shape[1])
        mask_h, mask_w = int(mask_shape[0]), int(mask_shape[1])
        masks = bboxes_labels.new_zeros(
            (batch_size, num_prompts, mask_h, mask_w), dtype=torch.float32)
        if bboxes_labels.numel() == 0:
            return masks

        # Build per-instance masks for the visual prompt encoder.
        # The mask tensor is small (K=80, H=W~112 at 896 input).
        for item in bboxes_labels:
            b = int(item[0].item())
            c = int(item[1].item())
            if b < 0 or b >= batch_size or c < 0 or c >= num_prompts:
                continue
            x1, y1, x2, y2 = item[2:].float()
            mx1 = int(torch.floor(x1 / max(in_w, 1) * mask_w).item())
            my1 = int(torch.floor(y1 / max(in_h, 1) * mask_h).item())
            mx2 = int(torch.ceil(x2 / max(in_w, 1) * mask_w).item())
            my2 = int(torch.ceil(y2 / max(in_h, 1) * mask_h).item())
            mx1 = max(0, min(mask_w - 1, mx1))
            my1 = max(0, min(mask_h - 1, my1))
            mx2 = max(mx1 + 1, min(mask_w, mx2))
            my2 = max(my1 + 1, min(mask_h, my2))
            masks[b, c, my1:my2, mx1:mx2] = 1.0
        return masks

    def _apply_visual_prompts(self, img_feats: Tuple[Tensor, ...], txt_feats: Tensor,
                    batch_inputs: Tensor, batch_data_samples: Union[dict, list],
                    return_info: bool = False):
        if not isinstance(batch_data_samples, dict):
            if return_info:
                return txt_feats, None, None
            return txt_feats
        bboxes_labels = batch_data_samples.get("bboxes_labels", None)
        if bboxes_labels is None:
            if return_info:
                return txt_feats, None, None
            return txt_feats

        batch_size, num_prompts = txt_feats.shape[:2]
        if hasattr(self.visual_prompt_encoder, "forward_from_bboxes"):
            visual_feats, valid = self.visual_prompt_encoder.forward_from_bboxes(
                img_feats=img_feats,
                bboxes_labels=bboxes_labels,
                batch_size=batch_size,
                num_prompts=num_prompts,
                input_shape=batch_inputs.shape[-2:],
            )
            visual_feats = visual_feats.to(
                dtype=txt_feats.dtype, device=txt_feats.device)
            if not valid.any():
                if return_info:
                    return txt_feats, None, valid
                return txt_feats
            weight = min(max(self.vpe_replace_weight, 0.0), 1.0)
            mixed = (1.0 - weight) * txt_feats + weight * visual_feats
            out = torch.where(valid.unsqueeze(-1), mixed, txt_feats)
            out = F.normalize(out, dim=-1)
            if return_info:
                return out, visual_feats, valid
            return out

        masks = self._build_visual_masks(
            bboxes_labels=bboxes_labels,
            batch_size=batch_size,
            num_prompts=num_prompts,
            input_shape=batch_inputs.shape[-2:],
            mask_shape=img_feats[0].shape[-2:],
        ).to(device=txt_feats.device)
        valid = masks.flatten(2).sum(dim=-1) > 0
        if not valid.any():
            if return_info:
                return txt_feats, None, valid
            return txt_feats

        visual_feats = self.visual_prompt_encoder(img_feats, masks).to(
            dtype=txt_feats.dtype, device=txt_feats.device)
        weight = min(max(self.vpe_replace_weight, 0.0), 1.0)
        mixed = (1.0 - weight) * txt_feats + weight * visual_feats
        out = torch.where(valid.unsqueeze(-1), mixed, txt_feats)
        out = F.normalize(out, dim=-1)
        if return_info:
            return out, visual_feats, valid
        return out

    def _loss_vpe_text_anchor(self, visual_feats: Tensor, text_feats: Tensor,
                              valid: Tensor,
                              batch_data_samples: Union[dict, list]) -> dict:
        """InfoNCE visual-prompt to frozen text-prompt alignment.

        The class bank is the current image's sampled prompt slots. This avoids
        treating multiple natural-language prompt templates of the same class as
        false negatives, which would happen if the sentence-level text cache was
        used directly as a 831-way bank.
        """
        zero = text_feats.sum() * 0
        if (self.vpe_text_anchor_loss_weight <= 0 and
                self.vpe_text_anchor_mse_weight <= 0):
            return {}
        if visual_feats is None or valid is None or not valid.any():
            out = {}
            if self.vpe_text_anchor_loss_weight > 0:
                out["loss_vpe_text_infonce"] = zero
            if self.vpe_text_anchor_mse_weight > 0:
                out["loss_vpe_text_mse"] = zero
            return out

        v = F.normalize(visual_feats.float(), dim=-1)
        t = F.normalize(text_feats.detach().float(), dim=-1)
        b_inds, cls_inds = valid.nonzero(as_tuple=True)
        pos_v = v[b_inds, cls_inds]
        text_bank = t[b_inds]
        logits = torch.bmm(text_bank, pos_v.unsqueeze(-1)).squeeze(-1)
        logits = logits / self.vpe_text_anchor_temperature
        target = cls_inds.long()

        out = {}
        if self.vpe_text_anchor_loss_weight > 0:
            hierarchy_weights = getattr(
                self, "vpe_text_anchor_hierarchy_weights", None)
            if hierarchy_weights is None:
                loss = F.cross_entropy(logits, target)
            else:
                if not isinstance(batch_data_samples, dict):
                    raise RuntimeError(
                        "Hierarchy-aware VPE InfoNCE requires dict "
                        "batch_data_samples with local_to_global.")
                l2g = batch_data_samples.get("local_to_global", None)
                if l2g is None:
                    raise RuntimeError(
                        "Hierarchy-aware VPE InfoNCE requires "
                        "batch_data_samples['local_to_global'].")
                l2g = l2g.to(device=logits.device, dtype=torch.long)
                if l2g.shape[:2] != text_feats.shape[:2]:
                    raise RuntimeError(
                        "local_to_global shape must match text slots, got "
                        f"{tuple(l2g.shape)} vs {tuple(text_feats.shape[:2])}.")
                bank_global = l2g[b_inds]
                pos_global = l2g[b_inds, cls_inds]
                if (pos_global < 0).any():
                    bad = int((pos_global < 0).sum().item())
                    raise RuntimeError(
                        "Hierarchy-aware VPE InfoNCE received valid visual "
                        f"slots with negative global ids: {bad}.")
                safe_bank = bank_global.clamp(min=0, max=152)
                relation = hierarchy_weights.to(device=logits.device)
                weights = relation[pos_global[:, None], safe_bank]
                weights = torch.where(
                    bank_global >= 0, weights, torch.ones_like(weights))
                weights = torch.scatter(
                    weights, 1, target[:, None],
                    torch.ones_like(target[:, None], dtype=weights.dtype))
                neg_inf = torch.full_like(logits, -torch.inf)
                log_weights = torch.where(
                    weights > 0, weights.clamp_min(1e-12).log(), neg_inf)
                weighted_logits = logits + log_weights
                loss = (
                    torch.logsumexp(weighted_logits, dim=1) -
                    logits.gather(1, target[:, None]).squeeze(1)
                ).mean()
                with torch.no_grad():
                    non_target = torch.ones_like(weights, dtype=torch.bool)
                    non_target = torch.scatter(
                        non_target, 1, target[:, None],
                        torch.zeros_like(target[:, None], dtype=torch.bool))
                    valid_neg = non_target & (bank_global >= 0)
                    if valid_neg.any():
                        mean_w = weights[valid_neg].mean()
                        down_frac = (weights[valid_neg] < 1).float().mean()
                    else:
                        mean_w = zero
                        down_frac = zero
                out["vpe_text_hier_neg_weight_mean"] = zero + mean_w
                out["vpe_text_hier_downweight_frac"] = zero + down_frac
            out["loss_vpe_text_infonce"] = (
                loss * self.vpe_text_anchor_loss_weight)
            with torch.no_grad():
                acc = (logits.argmax(dim=1) == target).float().mean()
            out["vpe_text_infonce_acc"] = zero + acc
        if self.vpe_text_anchor_mse_weight > 0:
            # The checkpoint uses the historical mse key for Smooth L1.
            mse = F.smooth_l1_loss(pos_v, t[b_inds, cls_inds])
            out["loss_vpe_text_mse"] = (
                mse * self.vpe_text_anchor_mse_weight)
        return out

    def _current_train_epoch(self) -> int:
        try:
            epoch = MessageHub.get_current_instance().get_info("epoch")
        except (KeyError, RuntimeError):
            epoch = 0
        return int(epoch)

    def _should_apply_vpe_train(self, reference: Tensor) -> bool:
        if not self.training:
            return True
        if self.vpe_train_gate_mode == "epoch_cycle":
            epoch = self._current_train_epoch()
            if epoch < self.vpe_train_text_warmup_epochs:
                return False
            idx = (epoch - self.vpe_train_text_warmup_epochs) % len(
                self.vpe_train_epoch_cycle)
            return self.vpe_train_epoch_cycle[idx] == "visual"
        if self.vpe_train_visual_prob <= 0:
            return False
        if self.vpe_train_visual_prob >= 1:
            return True
        if dist.is_available() and dist.is_initialized():
            gate = torch.empty((), device=reference.device, dtype=torch.float32)
            if dist.get_rank() == 0:
                gate.bernoulli_(self.vpe_train_visual_prob)
            dist.broadcast(gate, src=0)
            return bool(gate.item() > 0.5)
        draw = torch.rand((), device=reference.device)
        return bool(draw.item() < self.vpe_train_visual_prob)

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        self.bbox_head.num_classes = self.num_train_classes
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        original_txt_feats = txt_feats
        apply_visual = self._should_apply_vpe_train(original_txt_feats)
        if apply_visual:
            txt_feats, visual_feats, valid = self._apply_visual_prompts(
                img_feats, txt_feats, batch_inputs, batch_data_samples,
                return_info=True)
        else:
            visual_feats, valid = None, None
        losses = self.bbox_head.loss(img_feats, txt_feats, batch_data_samples)
        losses["vpe_visual_active"] = (
            original_txt_feats.sum() * 0 + float(apply_visual))
        losses["vpe_gate_epoch"] = (
            original_txt_feats.sum() * 0 + float(self._current_train_epoch()))
        losses.update(
            self._loss_vpe_text_anchor(
                visual_feats, original_txt_feats, valid,
                batch_data_samples))
        return losses


@MODELS.register_module()
class SimpleYOLOWorldDetector(YOLODetector):
    """Implementation of YOLO World Series"""

    def __init__(self,
                 *args,
                 mm_neck: bool = False,
                 num_train_classes=80,
                 num_test_classes=80,
                 prompt_dim=512,
                 num_prompts=80,
                 embedding_path='',
                 reparameterized=False,
                 freeze_prompt=False,
                 use_mlp_adapter=False,
                 **kwargs) -> None:
        self.mm_neck = mm_neck
        self.num_training_classes = num_train_classes
        self.num_test_classes = num_test_classes
        self.prompt_dim = prompt_dim
        self.num_prompts = num_prompts
        self.reparameterized = reparameterized
        self.freeze_prompt = freeze_prompt
        self.use_mlp_adapter = use_mlp_adapter
        super().__init__(*args, **kwargs)

        if not self.reparameterized:
            if len(embedding_path) > 0:
                import numpy as np
                self.embeddings = torch.nn.Parameter(
                    torch.from_numpy(np.load(embedding_path)).float())
            else:
                # random init
                embeddings = nn.functional.normalize(torch.randn(
                    (num_prompts, prompt_dim)),
                                                     dim=-1)
                self.embeddings = nn.Parameter(embeddings)

            if self.freeze_prompt:
                self.embeddings.requires_grad = False
            else:
                self.embeddings.requires_grad = True

            if use_mlp_adapter:
                self.adapter = nn.Sequential(
                    nn.Linear(prompt_dim, prompt_dim * 2), nn.ReLU(True),
                    nn.Linear(prompt_dim * 2, prompt_dim))
            else:
                self.adapter = None

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples."""
        self.bbox_head.num_classes = self.num_training_classes
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        if self.reparameterized:
            losses = self.bbox_head.loss(img_feats, batch_data_samples)
        else:
            losses = self.bbox_head.loss(img_feats, txt_feats,
                                         batch_data_samples)
        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.
        """

        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)

        self.bbox_head.num_classes = self.num_test_classes
        if self.reparameterized:
            results_list = self.bbox_head.predict(img_feats,
                                                  batch_data_samples,
                                                  rescale=rescale)
        else:
            results_list = self.bbox_head.predict(img_feats,
                                                  txt_feats,
                                                  batch_data_samples,
                                                  rescale=rescale)

        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    # def _forward(
    #         self,
    #         batch_inputs: Tensor,
    #         batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
    #     """Network forward process. Usually includes backbone, neck and head
    #     forward without any post-processing.
    #     """
    #     img_feats, txt_feats = self.extract_feat(batch_inputs,
    #                                              batch_data_samples)
    #     if self.reparameterized:
    #         results = self.bbox_head.forward(img_feats)
    #     else:
    #         results = self.bbox_head.forward(img_feats, txt_feats)
    #     return results

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.
        """

        print('EXPORT ONNX MODEL HERE!!!!')
        img_feats, txt_feats = self.extract_feat(batch_inputs,
                                                 batch_data_samples)
        if self.reparameterized:
            results = self.bbox_head.forward(img_feats)
        else:
            results = self.bbox_head.forward(img_feats, txt_feats)
        return results

    def extract_feat(
            self, batch_inputs: Tensor,
            batch_data_samples: SampleList) -> Tuple[Tuple[Tensor], Tensor]:
        """Extract features."""
        # only image features
        img_feats, _ = self.backbone(batch_inputs, None)

        if not self.reparameterized:
            # use embeddings
            txt_feats = self.embeddings[None]
            if self.adapter is not None:
                txt_feats = self.adapter(txt_feats) + txt_feats
                txt_feats = nn.functional.normalize(txt_feats, dim=-1, p=2)
            txt_feats = txt_feats.repeat(img_feats[0].shape[0], 1, 1)
        else:
            txt_feats = None
        if self.with_neck:
            if self.mm_neck:
                img_feats = self.neck(img_feats, txt_feats)
            else:
                img_feats = self.neck(img_feats)
        return img_feats, txt_feats
