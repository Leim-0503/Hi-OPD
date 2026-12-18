# Copyright (c) Tencent Inc. All rights reserved.
import itertools
from typing import List, Optional, Sequence, Tuple
import torch
from torch import Tensor
from torch.nn.modules.batchnorm import _BatchNorm
from mmengine.logging import MessageHub
from mmengine.model import BaseModule
from mmdet.registry import MODELS
from mmdet.utils import OptMultiConfig, ConfigType
from transformers import (
    AutoTokenizer,
    AutoModel,
    CLIPTextConfig,
    CLIPVisionModelWithProjection,
)
from transformers import CLIPTextModelWithProjection as CLIPTP
from transformers import AutoConfig, XLMRobertaModel
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_, DropPath
import os.path as osp
import collections
import math
import re
from collections import OrderedDict


@MODELS.register_module()
class HuggingCLIPVisionBackbone(BaseModule):

    def __init__(
        self,
        model_name: str,
        frozen_modules: Sequence[str] = (),
        dropout: float = 0.0,
        training_use_cache: bool = False,
        init_cfg: OptMultiConfig = None,
    ) -> None:

        super().__init__(init_cfg=init_cfg)

        self.frozen_modules = frozen_modules
        self.training_use_cache = training_use_cache
        self.model = CLIPVisionModelWithProjection.from_pretrained(model_name)
        self._freeze_modules()

    def forward(self, image: Tensor) -> Tuple[Tensor]:

        img_feats = self.model(image, output_hidden_states=True)
        img_feats = img_feats["last_hidden_state"][:, 0, :]

        return img_feats

    def _freeze_modules(self):

        if len(self.frozen_modules) == 0:
            # not freeze
            return
        if self.frozen_modules[0] == "all":
            self.model.eval()
            for _, module in self.model.named_modules():
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
            return
        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break

    def train(self, mode=True):
        super().train(mode)
        self._freeze_modules()


class Block(nn.Module):
    r"""ConvNeXt Block. There are two equivalent implementations:
    (1) DwConv -> LayerNorm (channels_first) -> 1x1 Conv -> GELU -> 1x1 Conv; all in (N, C, H, W)
    (2) DwConv -> Permute to (N, H, W, C); LayerNorm (channels_last) -> Linear -> GELU -> Linear; Permute back
    We use (2) as we find it slightly faster in PyTorch

    Args:
        dim (int): Number of input channels.
        drop_path (float): Stochastic depth rate. Default: 0.0
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
    """

    def __init__(self, dim, drop_path=0.0, layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(
            dim, dim, kernel_size=7, padding=3, groups=dim
        )  # depthwise conv
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(
            dim, 4 * dim
        )  # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
            if layer_scale_init_value > 0
            else None
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)

        x = input + self.drop_path(x)
        return x


class LayerNorm(nn.Module):
    r"""LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(
                x, self.normalized_shape, self.weight, self.bias, self.eps
            )
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class ConvNeXt(nn.Module):
    r"""ConvNeXt
        A PyTorch impl of : `A ConvNet for the 2020s`  -
          https://arxiv.org/pdf/2201.03545.pdf

    Args:
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        depths (tuple(int)): Number of blocks at each stage. Default: [3, 3, 9, 3]
        dims (int): Feature dimension at each stage. Default: [96, 192, 384, 768]
        drop_path_rate (float): Stochastic depth rate. Default: 0.
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
        head_init_scale (float): Init scaling value for classifier weights and biases. Default: 1.
    """

    def __init__(
        self,
        in_chans=3,
        num_classes=1000,
        depths=[3, 3, 9, 3],
        dims=[96, 192, 384, 768],
        drop_path_rate=0.0,
        layer_scale_init_value=1e-6,
        head_init_scale=1.0,
    ):
        super().__init__()

        self.downsample_layers = (
            nn.ModuleList()
        )  # stem and 3 intermediate downsampling conv layers
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = (
            nn.ModuleList()
        )  # 4 feature resolution stages, each consisting of multiple residual blocks
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[
                    Block(
                        dim=dims[i],
                        drop_path=dp_rates[cur + j],
                        layer_scale_init_value=layer_scale_init_value,
                    )
                    for j in range(depths[i])
                ]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)  # final norm layer
        self.head = nn.Linear(dims[-1], num_classes)

        self.apply(self._init_weights)
        self.head.weight.data.mul_(head_init_scale)
        self.head.bias.data.mul_(head_init_scale)

        self.avgpool = nn.AvgPool2d(7, stride=1)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=0.02)
            nn.init.constant_(m.bias, 0)

    def forward(self, x, model_name):

        outputs = []
        c1 = self.downsample_layers[0](x)
        c1 = self.stages[0](c1)
        outputs.append(c1)

        c2 = self.downsample_layers[1](c1)
        c2 = self.stages[1](c2)
        outputs.append(c2)

        c3 = self.downsample_layers[2](c2)
        c3 = self.stages[2](c3)
        outputs.append(c3)

        c4 = self.downsample_layers[3](c3)
        c4 = self.stages[3](c4)
        outputs.append(c4)

        if model_name == 'xlarge':
            return c2, c3, c4
        else:
            return c1, c2, c3, c4
        


@MODELS.register_module()
class ConvNextVisionBackbone(BaseModule):

    def __init__(
        self,
        model_name: str,
        out_indices: Sequence[int] = (0, 1, 2),
        norm_eval: bool = True,
        frozen_modules: Sequence[str] = (),
        init_cfg: OptMultiConfig = None,
    ) -> None:

        super().__init__(init_cfg=init_cfg)

        self.norm_eval = norm_eval
        self.frozen_modules = frozen_modules
        self.model_name = model_name

        
        if self.model_name == "xlarge":
            self.down_mlp = nn.Conv2d(2048, 1024, kernel_size=1)

        if self.model_name == "xlarge":
            self.model = ConvNeXt(depths=[3, 3, 27, 3], dims=[256, 512, 1024, 2048])
        if self.model_name == "base":
            self.model = ConvNeXt(depths=[3, 3, 27, 3], dims=[128, 256, 512, 1024])
        if self.model_name == "large":
            self.model = ConvNeXt(depths=[3, 3, 27, 3], dims=[192, 384, 768, 1536])
        if self.model_name == "tiny":
            self.model = ConvNeXt(depths=[3, 3, 9, 3], dims=[96, 192, 384, 768])
        
        self._freeze_modules()

    def forward(self, image: Tensor) -> Tuple[Tensor]:
        if self.model_name == "xlarge":
            img_feats_1, img_feats_2, img_feats_3 = self.model(image, self.model_name)
            img_feats_3 = self.down_mlp(img_feats_3)
            img_feats = [img_feats_1, img_feats_2, img_feats_3]
            return tuple(img_feats)
        else:
            img_feats_0, img_feats_1, img_feats_2, img_feats_3 = self.model(image, self.model_name)
            img_feats = [img_feats_0, img_feats_1, img_feats_2, img_feats_3]
            return tuple(img_feats)

    # def forward(self, image: Tensor) -> Tuple[Tensor]:
    #     img_feats_1, img_feats_2, img_feats_3 = self.model(image)
    #     img_feats_3 = self.down_mlp(img_feats_3)
    #     img_feats = [img_feats_1, img_feats_2, img_feats_3]
    #     return tuple(img_feats)


   
    def _freeze_modules(self):

        if len(self.frozen_modules) == 0:
            # not freeze
            return
        if self.frozen_modules[0] == "all":
            self.model.eval()
            for _, module in self.model.named_modules():
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
            return
        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break

    def train(self, mode=True):
        super().train(mode)
        self._freeze_modules()
        if mode and self.norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, _BatchNorm):
                    m.eval()


@MODELS.register_module()
class XLMRobertaLanguageBackbone(BaseModule):

    def __init__(
        self,
        model_name: str ,
        model_size: str ,
        frozen_modules: Sequence[str] = (),
        dropout: float = 0.0,
        training_use_cache: bool = False,
        init_cfg: OptMultiConfig = None,
    ) -> None:

        super().__init__(init_cfg=init_cfg)

        self.frozen_modules = frozen_modules
        self.training_use_cache = training_use_cache
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = XLMRobertaModel(AutoConfig.from_pretrained(model_name))
        if model_size == 'base' or model_size == 'tiny':
            self.head = nn.Linear(768, 768, bias=True) # Tiny Base
        elif model_size == 'large':  
            self.head = nn.Linear(1024, 768, bias=True) # Large
        elif model_size == 'xlarge':
            self.head = nn.Linear(1024, 1024, bias=True) # XLarge

        self._freeze_modules()

    def forward_tokenizer(self, texts):
        if not hasattr(self, "text"):
            text = list(itertools.chain(*texts))
            text = self.tokenizer(text=text, return_tensors="pt", padding=True)
            self.text = text.to(device=self.model.device)
        return self.text

    def forward(self, text: List[List[str]]) -> Tensor:
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(
            num_per_batch
        ), "number of sequences not equal in batch"
        text = list(itertools.chain(*text))
        text = self.tokenizer(text=text, return_tensors="pt", padding=True)
        text = text.to(device=self.model.device)

        txt_feats = self.model(**text)["last_hidden_state"][:, 0]
        txt_feats = self.head(txt_feats)
        txt_feats = F.normalize(txt_feats, dim=-1)
        txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
    
        return txt_feats


    def _freeze_modules(self):

        if len(self.frozen_modules) == 0:
            # not freeze
            return
        if self.frozen_modules[0] == "all":
            self.model.eval()
            for _, module in self.model.named_modules():
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
            
            self.head.eval()
            for _, module in self.head.named_modules():
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
            return
        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break

    def train(self, mode=True):
        super().train(mode)
        self._freeze_modules()


@MODELS.register_module()
class CachedTextEmbeddingBackbone(BaseModule):
    """Text backbone backed by precomputed prompt embeddings."""

    def __init__(
        self,
        embedding_path: str,
        missing_policy: str = "error",
        normalize: bool = False,
        init_cfg: OptMultiConfig = None,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        if missing_policy not in {"error", "zero"}:
            raise ValueError("missing_policy must be 'error' or 'zero'")
        cache = torch.load(embedding_path, map_location="cpu", weights_only=False)
        if not isinstance(cache, dict):
            raise TypeError("Cached text embedding file must be a dict.")
        if "texts" not in cache or "embeddings" not in cache:
            raise KeyError("Cached text embedding file needs texts and embeddings.")

        embeddings = torch.as_tensor(cache["embeddings"], dtype=torch.float32)
        if embeddings.ndim != 2:
            raise ValueError("embeddings must have shape [num_texts, dim].")
        self.texts = [str(text) for text in cache["texts"]]
        self.text_to_idx = {text: idx for idx, text in enumerate(self.texts)}
        self.missing_policy = missing_policy
        self.normalize = normalize
        self.register_buffer("embeddings", embeddings, persistent=False)

    def _lookup_index(self, prompt: str) -> Optional[int]:
        return self.text_to_idx.get(str(prompt))

    def forward(self, text: List[List[str]]) -> Tensor:
        if len(text) == 0:
            return self.embeddings.new_zeros((0, 0, self.embeddings.shape[-1]))
        if isinstance(text[0], str):
            text = [text]

        grouped_prompts = (
            len(text) > 0 and len(text[0]) > 0 and
            isinstance(text[0][0], (list, tuple)))
        if grouped_prompts:
            num_per_batch = [len(t) for t in text]
            assert max(num_per_batch) == min(
                num_per_batch
            ), "number of classes not equal in batch"

            batch_feats = []
            for batch_text in text:
                class_feats = []
                for prompt_group in batch_text:
                    if len(prompt_group) == 0:
                        raise ValueError("empty prompt group in text ensemble")
                    indices = []
                    missing = []
                    for prompt in prompt_group:
                        idx = self._lookup_index(prompt)
                        if idx is None:
                            if self.missing_policy == "zero":
                                idx = 0
                            else:
                                missing.append(prompt)
                                idx = 0
                        indices.append(idx)
                    if missing:
                        preview = ", ".join(repr(x) for x in missing[:5])
                        raise KeyError(
                            f"{len(missing)} prompt(s) are missing from cached "
                            f"text embeddings. First missing prompts: {preview}. "
                            "Rebuild the cache with every train/val class_texts "
                            "json used by this run."
                        )
                    index_tensor = torch.tensor(
                        indices, dtype=torch.long, device=self.embeddings.device)
                    prompt_feats = self.embeddings.index_select(0, index_tensor)
                    if self.normalize:
                        prompt_feats = F.normalize(prompt_feats, dim=-1)
                    class_feat = prompt_feats.mean(dim=0)
                    if self.normalize:
                        class_feat = F.normalize(class_feat, dim=-1)
                    class_feats.append(class_feat)
                batch_feats.append(torch.stack(class_feats, dim=0))
            return torch.stack(batch_feats, dim=0)

        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(
            num_per_batch
        ), "number of sequences not equal in batch"

        flat_texts = list(itertools.chain(*text))
        indices = []
        missing = []
        zero_mask = []
        for prompt in flat_texts:
            idx = self._lookup_index(prompt)
            if idx is None:
                if self.missing_policy == "zero":
                    idx = 0
                    zero_mask.append(True)
                else:
                    missing.append(prompt)
                    idx = 0
                    zero_mask.append(False)
            else:
                zero_mask.append(False)
            indices.append(idx)

        if missing:
            preview = ", ".join(repr(x) for x in missing[:5])
            raise KeyError(
                f"{len(missing)} prompt(s) are missing from cached text "
                f"embeddings. First missing prompts: {preview}. Rebuild the "
                "cache with every train/val class_texts json used by this run."
            )

        index_tensor = torch.tensor(indices, dtype=torch.long, device=self.embeddings.device)
        txt_feats = self.embeddings.index_select(0, index_tensor)
        if any(zero_mask):
            mask = torch.tensor(zero_mask, dtype=torch.bool, device=txt_feats.device)
            txt_feats[mask] = 0
        if self.normalize:
            txt_feats = F.normalize(txt_feats, dim=-1)
        txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
        return txt_feats


@MODELS.register_module()
class CachedVisualPromptBackbone(CachedTextEmbeddingBackbone):
    """Visual prototype prompt backbone with optional 1024->768 projection.

    This is the single-prototype visual entry point. It keeps WeDetect's existing
    ``txt_feats`` contract unchanged: downstream neck/head still receive
    ``[B, num_classes, text_channels]`` prompt features. The source of those
    prompt features can be visual prototypes only, text embeddings only, or a
    normalized text+visual sum.

    ``embedding_path`` points to a DINO prototype cache such as
    ``proto_single.pth`` from ``tools/build_rs153_visual_prototypes.py``. That
    cache is class-name keyed (``airplane``, ``cargo truck`` ...), while the
    dataloader usually provides long RS153 prompts. Therefore this backbone
    parses the self class name from prompts like
    ``a remote sensing image of a boeing787, belonging to an airplane`` before
    lookup.
    """

    _PROMPT_CHAIN_RE = re.compile(
        r'^a remote sensing image of (?:an?\s+)?(.+?)'
        r'(?:,\s*belonging to\s+(.+))?$')

    def __init__(
        self,
        embedding_path: str,
        missing_policy: str = "zero",
        normalize: bool = True,
        output_dim: int = 768,
        projector_type: str = "mlp",
        hidden_dim: int = 1024,
        prompt_mode: str = "visual",
        text_embedding_path: Optional[str] = None,
        fusion_alpha: float = 0.5,
        learnable_alpha: bool = False,
        init_cfg: OptMultiConfig = None,
        verbose: bool = True,
    ) -> None:
        if prompt_mode not in {"visual", "text", "add"}:
            raise ValueError("prompt_mode must be one of {'visual', 'text', 'add'}")
        if projector_type not in {"none", "linear", "mlp"}:
            raise ValueError("projector_type must be one of {'none', 'linear', 'mlp'}")
        super().__init__(
            embedding_path=embedding_path,
            missing_policy=missing_policy,
            normalize=normalize,
            init_cfg=init_cfg,
        )
        self.prompt_mode = prompt_mode
        self.output_dim = output_dim
        self.projector_type = projector_type
        self.fusion_alpha = float(fusion_alpha)
        self.input_dim = int(self.embeddings.shape[-1])

        self.norm_to_idx = {self._norm_key(text): idx for idx, text in enumerate(self.texts)}
        aliases = {
            "truck with box": "truck w box",
            "truck with flatbed": "truck w flatbed",
            "truck with liquid": "truck w liquid",
            "scraper tractor": "scraper or tractor",
            "front loader bulldozer": "front loader or bulldozer",
            # HRRSD names these intersection subtypes separately, while RS153
            # keeps a single intersection support class. This is an explicit
            # visual-support alias, not a text fallback.
            "t junction": "intersection",
            "crossroad": "intersection",
        }
        for src, dst in aliases.items():
            if dst in self.norm_to_idx and src not in self.norm_to_idx:
                self.norm_to_idx[src] = self.norm_to_idx[dst]

        if projector_type == "none":
            if self.input_dim != output_dim:
                raise ValueError(
                    f"projector_type='none' requires input_dim==output_dim, "
                    f"got {self.input_dim} vs {output_dim}.")
            self.projector = nn.Identity()
        elif projector_type == "linear":
            self.projector = nn.Linear(self.input_dim, output_dim)
        else:
            self.projector = nn.Sequential(
                nn.Linear(self.input_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, output_dim),
            )

        if prompt_mode in {"text", "add"}:
            if not text_embedding_path:
                raise ValueError(
                    "text_embedding_path is required when prompt_mode is 'text' or 'add'.")
            self.text_backbone = CachedTextEmbeddingBackbone(
                embedding_path=text_embedding_path,
                missing_policy="error",
                normalize=True,
            )
        else:
            self.text_backbone = None

        if learnable_alpha:
            # sigmoid(logit_alpha) is used as the fusion weight in add mode.
            alpha = min(max(float(fusion_alpha), 1e-4), 1.0 - 1e-4)
            self.logit_alpha = nn.Parameter(
                torch.logit(torch.tensor(alpha, dtype=torch.float32)))
        else:
            self.register_buffer(
                "logit_alpha",
                torch.logit(torch.tensor(min(max(float(fusion_alpha), 1e-4), 1.0 - 1e-4))),
                persistent=False,
            )

        if verbose:
            try:
                cache = torch.load(
                    embedding_path, map_location="cpu", weights_only=False)
                code = cache.get("strategy_code", "?")
                name = cache.get("strategy_name", "?")
                has_proto = cache.get("has_proto") or []
                n_classes = int(sum(1 for x in has_proto if x)) if has_proto else -1
                print(
                    f"[CachedVisualPromptBackbone] {embedding_path} "
                    f"strategy={code}_{name} classes_with_proto={n_classes} "
                    f"visual_embeddings={tuple(self.embeddings.shape)} "
                    f"projector={projector_type}:{self.input_dim}->{output_dim} "
                    f"prompt_mode={prompt_mode}"
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    "[CachedVisualPromptBackbone] loaded "
                    f"{embedding_path} (no strategy meta: {exc})"
                )

    @staticmethod
    def _norm_key(s: str) -> str:
        s = str(s).strip().lower()
        s = s.replace('w/', ' with ')
        s = s.replace('/', ' or ')
        s = s.replace('_', ' ').replace('-', ' ')
        return ' '.join(s.split())

    @classmethod
    def _parse_prompt_self(cls, prompt: str) -> Optional[str]:
        prompt = str(prompt).strip()
        m = cls._PROMPT_CHAIN_RE.match(prompt)
        if m:
            return m.group(1).strip()

        # RS153 global prompts use several aerial/satellite templates, e.g.
        # "an aerial image of an airplane" or
        # "a bird's-eye view of a220, a type of airplane".  All visual prompt
        # caches are keyed by the self class name, so every template must be
        # parsed explicitly.  Fail-fast lookup will catch any unsupported form.
        prefixes = (
            "a remote sensing image of ",
            "a remote sensing photograph of ",
            "an aerial image of ",
            "an aerial photo of ",
            "an aerial photograph of ",
            "a satellite image of ",
            "a top-down view of ",
            "an overhead photo of ",
            "an overhead photograph of ",
            "a bird's-eye view of ",
        )
        lower = prompt.lower()
        for prefix in prefixes:
            if lower.startswith(prefix):
                rest = prompt[len(prefix):].strip()
                rest = rest.split(',', 1)[0].strip()
                rest = re.sub(r'^(?:an?|the)\s+', '', rest, flags=re.IGNORECASE)
                return rest.strip()
        return None

    def _lookup_index(self, prompt: str) -> Optional[int]:
        exact = self.text_to_idx.get(str(prompt))
        if exact is not None:
            return exact
        self_part = self._parse_prompt_self(str(prompt))
        candidates = [self_part, prompt] if self_part is not None else [prompt]
        for cand in candidates:
            idx = self.norm_to_idx.get(self._norm_key(cand))
            if idx is not None:
                return idx
        return None

    def _visual_forward(self, text: List[List[str]]) -> Tensor:
        visual_feats = super().forward(text)
        if self.normalize:
            visual_feats = F.normalize(visual_feats, dim=-1)
        visual_feats = self.projector(visual_feats)
        visual_feats = F.normalize(visual_feats, dim=-1)
        return visual_feats

    def forward(self, text: List[List[str]]) -> Tensor:
        visual_feats = self._visual_forward(text)
        if self.prompt_mode == "visual":
            return visual_feats

        assert self.text_backbone is not None
        text_feats = self.text_backbone(text).to(
            device=visual_feats.device, dtype=visual_feats.dtype)
        text_feats = F.normalize(text_feats, dim=-1)
        if self.prompt_mode == "text":
            return text_feats

        alpha = torch.sigmoid(self.logit_alpha).to(
            device=visual_feats.device, dtype=visual_feats.dtype)
        return F.normalize(text_feats + alpha * visual_feats, dim=-1)


@MODELS.register_module()
class CachedVisualMultiPromptBackbone(BaseModule):
    """Cached multi-support visual prompt backbone.

    The cache must contain ``embeddings`` with shape ``[num_classes, M, D]``.
    Forward returns ``[B, K, M, D]`` so the contrastive head can compute
    region-to-support similarities and reduce over the support dimension.
    """

    _PROMPT_CHAIN_RE = CachedVisualPromptBackbone._PROMPT_CHAIN_RE

    def __init__(
        self,
        embedding_path: str,
        missing_policy: str = "error",
        normalize: bool = True,
        init_cfg: OptMultiConfig = None,
        verbose: bool = True,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        if missing_policy != "error":
            raise ValueError(
                "CachedVisualMultiPromptBackbone only supports "
                "missing_policy='error' to avoid silent prompt misalignment.")
        cache = torch.load(embedding_path, map_location="cpu", weights_only=False)
        if not isinstance(cache, dict):
            raise TypeError("Cached multi visual prompt file must be a dict.")
        if "texts" not in cache or "embeddings" not in cache:
            raise KeyError("Cache needs 'texts' and 'embeddings'.")
        embeddings = torch.as_tensor(cache["embeddings"], dtype=torch.float32)
        if embeddings.ndim != 3:
            raise ValueError(
                "multi visual prompt embeddings must have shape [num_texts, M, dim], "
                f"got {tuple(embeddings.shape)}.")
        if embeddings.shape[1] <= 1:
            raise ValueError(
                "multi visual prompt cache must have M>1. Use CachedVisualPromptBackbone "
                "for single-prototype cache.")
        self.texts = [str(text) for text in cache["texts"]]
        if len(self.texts) != int(embeddings.shape[0]):
            raise ValueError(
                f"texts length {len(self.texts)} does not match embeddings "
                f"shape {tuple(embeddings.shape)}.")
        self.text_to_idx = {text: idx for idx, text in enumerate(self.texts)}
        self.norm_to_idx = {self._norm_key(text): idx for idx, text in enumerate(self.texts)}
        aliases = {
            "truck with box": "truck w box",
            "truck with flatbed": "truck w flatbed",
            "truck with liquid": "truck w liquid",
            "scraper tractor": "scraper or tractor",
            "front loader bulldozer": "front loader or bulldozer",
            # HRRSD names these intersection subtypes separately, while RS153
            # keeps a single intersection support class. This is an explicit
            # visual-support alias, not a text fallback.
            "t junction": "intersection",
            "crossroad": "intersection",
        }
        for src, dst in aliases.items():
            if dst in self.norm_to_idx and src not in self.norm_to_idx:
                self.norm_to_idx[src] = self.norm_to_idx[dst]
        self.normalize = bool(normalize)
        if self.normalize:
            embeddings = F.normalize(embeddings, dim=-1)
        self.register_buffer("embeddings", embeddings, persistent=False)
        if verbose:
            print(
                "[CachedVisualMultiPromptBackbone] loaded "
                f"{embedding_path} embeddings={tuple(embeddings.shape)}")

    @staticmethod
    def _norm_key(s: str) -> str:
        return CachedVisualPromptBackbone._norm_key(s)

    @classmethod
    def _parse_prompt_self(cls, prompt: str) -> Optional[str]:
        return CachedVisualPromptBackbone._parse_prompt_self(prompt)

    def _lookup_index(self, prompt: str) -> Optional[int]:
        exact = self.text_to_idx.get(str(prompt))
        if exact is not None:
            return exact
        self_part = self._parse_prompt_self(str(prompt))
        candidates = [self_part, prompt] if self_part is not None else [prompt]
        for cand in candidates:
            idx = self.norm_to_idx.get(self._norm_key(cand))
            if idx is not None:
                return idx
        return None

    def _lookup_group_index(self, prompt_group: Sequence[str]) -> int:
        if len(prompt_group) == 0:
            raise ValueError("empty prompt group in visual multi prompt input")
        indices = []
        missing = []
        for prompt in prompt_group:
            idx = self._lookup_index(str(prompt))
            if idx is None:
                missing.append(str(prompt))
            else:
                indices.append(idx)
        if missing:
            preview = ", ".join(repr(x) for x in missing[:5])
            raise KeyError(
                f"{len(missing)} prompt(s) are missing from multi visual prompt "
                f"cache. First missing prompts: {preview}.")
        unique = sorted(set(indices))
        if len(unique) != 1:
            raise ValueError(
                "Prompt ensemble maps to multiple visual classes, which is not "
                f"allowed for multi-support prompts: indices={unique}, "
                f"prompts={prompt_group!r}")
        return unique[0]

    def forward(self, text: List[List[str]]) -> Tensor:
        if len(text) == 0:
            return self.embeddings.new_zeros(
                (0, 0, self.embeddings.shape[1], self.embeddings.shape[2]))
        if isinstance(text[0], str):
            text = [text]

        grouped_prompts = (
            len(text) > 0 and len(text[0]) > 0 and
            isinstance(text[0][0], (list, tuple)))
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), \
            "number of classes not equal in batch"

        if grouped_prompts:
            batch_indices = []
            for batch_text in text:
                batch_indices.append([
                    self._lookup_group_index(prompt_group)
                    for prompt_group in batch_text
                ])
        else:
            batch_indices = []
            missing = []
            for batch_text in text:
                row = []
                for prompt in batch_text:
                    idx = self._lookup_index(str(prompt))
                    if idx is None:
                        missing.append(str(prompt))
                        idx = 0
                    row.append(idx)
                batch_indices.append(row)
            if missing:
                preview = ", ".join(repr(x) for x in missing[:5])
                raise KeyError(
                    f"{len(missing)} prompt(s) are missing from multi visual "
                    f"prompt cache. First missing prompts: {preview}.")

        index_tensor = torch.tensor(
            batch_indices, dtype=torch.long, device=self.embeddings.device)
        out = self.embeddings.index_select(0, index_tensor.reshape(-1))
        out = out.reshape(
            index_tensor.shape[0], index_tensor.shape[1],
            self.embeddings.shape[1], self.embeddings.shape[2])
        if self.normalize:
            out = F.normalize(out, dim=-1)
        return out


@MODELS.register_module()
class MultiSupportPromptBackbone(BaseModule):
    """Train-time random multi-support visual prompt backbone.

    This is the multi-support prompt source. The bank is built from
    train-only support features with one tensor per canonical class. During
    training, each sampled class draws ``M`` support embeddings at random from
    its own class bank. During evaluation, support indices are deterministic so
    prompt-number sweeps are reproducible.

    Output shape is ``[B, K, M, D]`` and is consumed by the contrastive head's
    multi-support max path. No parent/child aggregation is performed here.
    """

    _PROMPT_CHAIN_RE = CachedVisualPromptBackbone._PROMPT_CHAIN_RE

    def __init__(
        self,
        support_bank_path: str,
        train_num_prompts: Sequence[int] = (1, 2, 3, 5),
        eval_num_prompts: int = 5,
        expected_num_classes: int = 153,
        missing_policy: str = "error",
        normalize: bool = True,
        eval_sampling: str = "linspace",
        verbose: bool = True,
        init_cfg: OptMultiConfig = None,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        if missing_policy != "error":
            raise ValueError(
                "MultiSupportPromptBackbone only supports "
                "missing_policy='error' to avoid silent prompt misalignment.")
        if eval_sampling not in ("linspace", "first"):
            raise ValueError(
                "eval_sampling must be 'linspace' or 'first', "
                f"got {eval_sampling!r}.")
        if not train_num_prompts:
            raise ValueError("train_num_prompts must not be empty.")
        train_num_prompts = tuple(int(x) for x in train_num_prompts)
        if any(x <= 0 for x in train_num_prompts):
            raise ValueError(
                f"train_num_prompts must be positive, got {train_num_prompts}.")
        eval_num_prompts = int(eval_num_prompts)
        if eval_num_prompts <= 0:
            raise ValueError(
                f"eval_num_prompts must be positive, got {eval_num_prompts}.")

        cache = torch.load(support_bank_path, map_location="cpu", weights_only=False)
        if not isinstance(cache, dict):
            raise TypeError("Support bank cache must be a dict.")
        required = ("texts", "support_feats")
        for key in required:
            if key not in cache:
                raise KeyError(f"Support bank cache missing required key: {key!r}.")

        texts = [str(x) for x in cache["texts"]]
        support_feats = cache["support_feats"]
        if not isinstance(support_feats, (list, tuple)):
            raise TypeError("support_feats must be a list/tuple of class tensors.")
        if len(texts) != len(support_feats):
            raise ValueError(
                f"texts length {len(texts)} does not match support_feats length "
                f"{len(support_feats)}.")
        if expected_num_classes > 0 and len(texts) != int(expected_num_classes):
            raise ValueError(
                f"support bank has {len(texts)} classes, expected "
                f"{expected_num_classes}.")

        dim = None
        max_count = 0
        counts = []
        tensors = []
        for idx, feats in enumerate(support_feats):
            feats = torch.as_tensor(feats, dtype=torch.float32)
            if feats.ndim != 2:
                raise ValueError(
                    f"support_feats[{idx}] must have shape [N,D], "
                    f"got {tuple(feats.shape)}.")
            if feats.shape[0] <= 0:
                raise ValueError(
                    f"support_feats[{idx}] for class {texts[idx]!r} is empty.")
            if dim is None:
                dim = int(feats.shape[1])
            elif int(feats.shape[1]) != dim:
                raise ValueError(
                    f"support_feats[{idx}] dim {feats.shape[1]} does not match "
                    f"previous dim {dim}.")
            if normalize:
                feats = F.normalize(feats, dim=-1)
            tensors.append(feats)
            counts.append(int(feats.shape[0]))
            max_count = max(max_count, int(feats.shape[0]))
        if dim is None:
            raise ValueError("support bank has no classes.")

        bank = torch.zeros((len(texts), max_count, dim), dtype=torch.float32)
        for idx, feats in enumerate(tensors):
            bank[idx, :feats.shape[0]] = feats

        self.texts = texts
        self.text_to_idx = {text: idx for idx, text in enumerate(self.texts)}
        self.norm_to_idx = {self._norm_key(text): idx for idx, text in enumerate(self.texts)}
        aliases = {
            "truck with box": "truck w box",
            "truck with flatbed": "truck w flatbed",
            "truck with liquid": "truck w liquid",
            "scraper tractor": "scraper or tractor",
            "front loader bulldozer": "front loader or bulldozer",
            # HRRSD names these intersection subtypes separately, while RS153
            # keeps a single intersection support class. This is an explicit
            # visual-support alias, not a text fallback.
            "t junction": "intersection",
            "crossroad": "intersection",
        }
        for src, dst in aliases.items():
            if dst in self.norm_to_idx and src not in self.norm_to_idx:
                self.norm_to_idx[src] = self.norm_to_idx[dst]

        self.train_num_prompts = train_num_prompts
        self.eval_num_prompts = eval_num_prompts
        self.normalize = bool(normalize)
        self.eval_sampling = eval_sampling
        self.support_bank_path = str(support_bank_path)
        self.register_buffer("support_bank", bank, persistent=False)
        self.register_buffer(
            "support_counts", torch.tensor(counts, dtype=torch.long),
            persistent=False)

        if verbose:
            short_counts = torch.tensor(counts)
            print(
                "[MultiSupportPromptBackbone] loaded "
                f"{support_bank_path} classes={len(texts)} "
                f"bank={tuple(bank.shape)} train_M={self.train_num_prompts} "
                f"eval_M={self.eval_num_prompts} "
                f"count_min={int(short_counts.min())} "
                f"count_max={int(short_counts.max())}")

    @staticmethod
    def _norm_key(s: str) -> str:
        return CachedVisualPromptBackbone._norm_key(s)

    @classmethod
    def _parse_prompt_self(cls, prompt: str) -> Optional[str]:
        return CachedVisualPromptBackbone._parse_prompt_self(prompt)

    def _lookup_index(self, prompt: str) -> Optional[int]:
        exact = self.text_to_idx.get(str(prompt))
        if exact is not None:
            return exact
        self_part = self._parse_prompt_self(str(prompt))
        candidates = [self_part, prompt] if self_part is not None else [prompt]
        for cand in candidates:
            idx = self.norm_to_idx.get(self._norm_key(cand))
            if idx is not None:
                return idx
        return None

    def _lookup_group_index(self, prompt_group: Sequence[str]) -> int:
        if len(prompt_group) == 0:
            raise ValueError("empty prompt group in random visual prompt input")
        if all(str(prompt).strip() == "" for prompt in prompt_group):
            return -1
        indices = []
        missing = []
        for prompt in prompt_group:
            prompt = str(prompt)
            if prompt.strip() == "":
                continue
            idx = self._lookup_index(prompt)
            if idx is None:
                missing.append(prompt)
            else:
                indices.append(idx)
        if missing:
            preview = ", ".join(repr(x) for x in missing[:5])
            raise KeyError(
                f"{len(missing)} prompt(s) are missing from random visual "
                f"support bank. First missing prompts: {preview}.")
        unique = sorted(set(indices))
        if len(unique) != 1:
            raise ValueError(
                "Prompt ensemble maps to multiple visual classes, which is not "
                f"allowed for class-specific random support: indices={unique}, "
                f"prompts={prompt_group!r}")
        return unique[0]

    def _text_to_indices_and_padding(self, text: List[List[str]]) -> Tuple[Tensor, Tensor]:
        if len(text) == 0:
            empty = torch.empty((0, 0), dtype=torch.long, device=self.support_bank.device)
            return empty, empty.bool()
        if isinstance(text[0], str):
            text = [text]

        grouped_prompts = (
            len(text) > 0 and len(text[0]) > 0 and
            isinstance(text[0][0], (list, tuple)))
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(num_per_batch), \
            "number of classes not equal in batch"

        batch_indices = []
        batch_padding = []
        if grouped_prompts:
            for batch_text in text:
                row = []
                pad_row = []
                for prompt_group in batch_text:
                    idx = self._lookup_group_index(prompt_group)
                    pad_row.append(idx < 0)
                    row.append(0 if idx < 0 else idx)
                batch_indices.append(row)
                batch_padding.append(pad_row)
        else:
            missing = []
            for batch_text in text:
                row = []
                pad_row = []
                for prompt in batch_text:
                    prompt = str(prompt)
                    if prompt.strip() == "":
                        row.append(0)
                        pad_row.append(True)
                        continue
                    idx = self._lookup_index(prompt)
                    if idx is None:
                        missing.append(prompt)
                    else:
                        row.append(idx)
                        pad_row.append(False)
                if missing:
                    preview = ", ".join(repr(x) for x in missing[:5])
                    raise KeyError(
                        f"{len(missing)} prompt(s) are missing from random "
                        f"visual support bank. First missing prompts: {preview}.")
                batch_indices.append(row)
                batch_padding.append(pad_row)

        return (
            torch.tensor(batch_indices, dtype=torch.long, device=self.support_bank.device),
            torch.tensor(batch_padding, dtype=torch.bool, device=self.support_bank.device),
        )

    def _text_to_indices(self, text: List[List[str]]) -> Tensor:
        return self._text_to_indices_and_padding(text)[0]

    def _choose_m(self) -> int:
        if self.training:
            idx = torch.randint(
                0, len(self.train_num_prompts), (),
                device=self.support_bank.device).item()
            return int(self.train_num_prompts[idx])
        return int(self.eval_num_prompts)

    def _sample_support_indices(self, class_indices: Tensor, m: int) -> Tensor:
        flat = class_indices.reshape(-1)
        counts = self.support_counts.index_select(0, flat)
        if torch.any(counts <= 0):
            bad = flat[counts <= 0][:10].detach().cpu().tolist()
            raise RuntimeError(f"empty support bank for class indices: {bad}")
        if self.training:
            rand = torch.rand(
                (flat.shape[0], m), device=self.support_bank.device)
            return torch.floor(rand * counts[:, None].float()).long()

        positions = torch.arange(m, device=self.support_bank.device)
        if self.eval_sampling == "first":
            return positions[None, :].remainder(counts[:, None])
        if m == 1:
            return torch.zeros((flat.shape[0], 1), dtype=torch.long,
                               device=self.support_bank.device)
        scaled = positions.float()[None, :] * (counts[:, None].float() - 1.0)
        scaled = scaled / float(m - 1)
        return torch.round(scaled).long().clamp_min_(0)

    def forward(self, text: List[List[str]]) -> Tensor:
        class_indices, padding_mask = self._text_to_indices_and_padding(text)
        if class_indices.numel() == 0:
            return self.support_bank.new_zeros(
                (class_indices.shape[0], class_indices.shape[1],
                 self.eval_num_prompts, self.support_bank.shape[-1]))
        m = self._choose_m()
        flat_classes = class_indices.reshape(-1)
        support_indices = self._sample_support_indices(class_indices, m)
        out = self.support_bank[flat_classes[:, None], support_indices]
        out = out.reshape(
            class_indices.shape[0], class_indices.shape[1], m,
            self.support_bank.shape[-1])
        if padding_mask.any():
            out = out.masked_fill(padding_mask[:, :, None, None], 0)
        if self.normalize:
            out = F.normalize(out, dim=-1)
            if padding_mask.any():
                out = out.masked_fill(padding_mask[:, :, None, None], 0)
        return out


@MODELS.register_module()
class HuggingVisionBackbone(BaseModule):

    def __init__(
        self,
        model_name: str,
        out_indices: Sequence[int] = (0, 1, 2, 3),
        norm_eval: bool = True,
        frozen_modules: Sequence[str] = (),
        init_cfg: OptMultiConfig = None,
    ) -> None:

        super().__init__(init_cfg=init_cfg)

        self.norm_eval = norm_eval
        self.frozen_modules = frozen_modules
        self.model = AutoModel.from_pretrained(model_name)

        self._freeze_modules()

    def forward(self, image: Tensor) -> Tuple[Tensor]:
        encoded_dict = self.image_model(pixel_values=image, output_hidden_states=True)
        hidden_states = encoded_dict.hidden_states
        img_feats = encoded_dict.get("reshaped_hidden_states", hidden_states)
        img_feats = [img_feats[i] for i in self.image_out_indices]
        return tuple(img_feats)

    def _freeze_modules(self):
        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break

    def train(self, mode=True):
        super().train(mode)
        self._freeze_modules()
        if mode and self.norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, _BatchNorm):
                    m.eval()


@MODELS.register_module()
class HuggingCLIPLanguageBackbone(BaseModule):

    def __init__(
        self,
        model_name: str,
        frozen_modules: Sequence[str] = (),
        dropout: float = 0.0,
        training_use_cache: bool = False,
        init_cfg: OptMultiConfig = None,
    ) -> None:

        super().__init__(init_cfg=init_cfg)

        self.frozen_modules = frozen_modules
        self.training_use_cache = training_use_cache
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        clip_config = CLIPTextConfig.from_pretrained(
            model_name, attention_dropout=dropout
        )
        self.model = CLIPTP.from_pretrained(model_name, config=clip_config)
        self._freeze_modules()

    def forward_tokenizer(self, texts):
        if not hasattr(self, "text"):
            text = list(itertools.chain(*texts))
            text = self.tokenizer(text=text, return_tensors="pt", padding=True)
            self.text = text.to(device=self.model.device)
        return self.text

    def forward(self, text: List[List[str]]) -> Tensor:
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(
            num_per_batch
        ), "number of sequences not equal in batch"
        text = list(itertools.chain(*text))
        text = self.tokenizer(text=text, return_tensors="pt", padding=True)
        text = text.to(device=self.model.device)
        txt_outputs = self.model(**text)
        txt_feats = txt_outputs.text_embeds
        txt_feats = txt_feats / txt_feats.norm(p=2, dim=-1, keepdim=True)
        txt_feats = txt_feats.reshape(-1, num_per_batch[0], txt_feats.shape[-1])
        return txt_feats

    def _freeze_modules(self):

        if len(self.frozen_modules) == 0:
            # not freeze
            return
        if self.frozen_modules[0] == "all":
            self.model.eval()
            for _, module in self.model.named_modules():
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False
            return
        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break

    def train(self, mode=True):
        super().train(mode)
        self._freeze_modules()


@MODELS.register_module()
class PseudoLanguageBackbone(BaseModule):
    """Pseudo Language Backbone
    Args:
        text_embed_path (str): path to the text embedding file
    """

    def __init__(
        self,
        text_embed_path: str = "",
        test_embed_path: str = None,
        init_cfg: OptMultiConfig = None,
    ):
        super().__init__(init_cfg)
        # {text:embed}
        self.text_embed = torch.load(text_embed_path, map_location="cpu")
        if test_embed_path is None:
            self.test_embed = self.text_embed
        else:
            self.test_embed = torch.load(test_embed_path)
        self.register_buffer(
            "buff",
            torch.zeros(
                [
                    1,
                ]
            ),
        )

    def forward_cache(self, text: List[List[str]]) -> Tensor:
        if not hasattr(self, "cache"):
            self.cache = self.forward_text(text)
        return self.cache

    def forward(self, text: List[List[str]]) -> Tensor:
        if self.training:
            return self.forward_text(text)
        else:
            return self.forward_cache(text)

    def forward_text(self, text: List[List[str]]) -> Tensor:
        num_per_batch = [len(t) for t in text]
        assert max(num_per_batch) == min(
            num_per_batch
        ), "number of sequences not equal in batch"
        text = list(itertools.chain(*text))
        if self.training:
            text_embed_dict = self.text_embed
        else:
            text_embed_dict = self.test_embed
        text_embeds = torch.stack([text_embed_dict[x.split("/")[0]] for x in text])
        # requires no grad and force to float
        text_embeds = text_embeds.to(self.buff.device).requires_grad_(False).float()
        text_embeds = text_embeds.reshape(-1, num_per_batch[0], text_embeds.shape[-1])
        return text_embeds


@MODELS.register_module()
class MultiModalYOLOBackbone(BaseModule):

    def __init__(
        self,
        image_model: ConfigType,
        text_model: ConfigType,
        #  visual_prompt_model : ConfigType,
        frozen_stages: int = -1,
        with_text_model: bool = True,
        init_cfg: OptMultiConfig = None,
    ) -> None:
        super().__init__(init_cfg)
        self.with_text_model = with_text_model
        self.image_model = MODELS.build(image_model)
        # self.visual_prompt_model = MODELS.build(visual_prompt_model)
        if self.with_text_model:
            self.text_model = MODELS.build(text_model)
        else:
            self.text_model = None
        self.frozen_stages = frozen_stages
        self._freeze_stages()

    def _freeze_stages(self):
        """Freeze the parameters of the specified stage so that they are no
        longer updated."""
        if self.frozen_stages >= 0:
            for i in range(self.frozen_stages + 1):
                m = getattr(self.image_model, self.image_model.layers[i])
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False

    def train(self, mode: bool = True):
        """Convert the model into training mode while keep normalization layer
        frozen."""
        super().train(mode)
        self._freeze_stages()

    def forward(
        self, image: Tensor, text: List[List[str]]
    ) -> Tuple[Tuple[Tensor], Tensor]:
        img_feats = self.image_model(image)

        if self.with_text_model:
            txt_feats = self.text_model(text)
            return img_feats, txt_feats
        else:
            return img_feats, None

    def forward_text(self, text: List[List[str]]) -> Tensor:
        assert self.with_text_model, "forward_text() requires a text model"
        txt_feats = self.text_model(text)
        return txt_feats

    def forward_image(self, image: Tensor) -> Tuple[Tensor]:
        return self.image_model(image)

    def forward_visual_prompt(self, image: Tensor) -> Tuple[Tensor]:
        return self.visual_prompt_model(image)
