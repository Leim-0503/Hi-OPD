# Copyright (c) Tencent Inc. All rights reserved.
import json
import logging
import math
import os.path as osp
import re
from collections import defaultdict
from typing import Dict, Iterator, Optional

import torch
from mmengine.dataset import BaseDataset
from mmengine.dist import get_dist_info, sync_random_seed
from mmengine.logging import print_log
from torch.utils.data import Sampler

from mmdet.registry import DATA_SAMPLERS
from .mm_dataset import _build_source_extractor


def _norm_name(name: str) -> str:
    name = str(name).lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", name).strip()


@DATA_SAMPLERS.register_module()
class SourceClassWeightedSampler(Sampler):
    """Distributed source-balanced sampler with source-local hard class boosts.

    The source weights are normalized at source level first. Hard class
    multipliers only redistribute probability inside their source, so boosting
    DOTA hard classes does not silently steal probability mass from DIOR or the
    other RS sources.
    """

    def __init__(
        self,
        dataset: BaseDataset,
        source_meta_path: str,
        source_weights: Dict[str, float],
        class_multipliers: Optional[Dict[str, Dict[str, float]]] = None,
        source_cap_multipliers: Optional[Dict[str, float]] = None,
        default_source_weight: float = 0.0,
        shuffle: bool = True,
        seed: Optional[int] = None,
        round_up: bool = True,
    ) -> None:
        rank, world_size = get_dist_info()
        self.rank = rank
        self.world_size = world_size
        self.dataset = dataset
        self.shuffle = shuffle
        self.round_up = round_up
        self.epoch = 0
        if seed is None:
            seed = sync_random_seed()
        self.seed = seed

        self.dataset.full_init()
        self.source_meta = json.load(open(source_meta_path, "r", encoding="utf-8"))
        self.extract_source = getattr(dataset, "_extract_source", None)
        if self.extract_source is None:
            self.extract_source = _build_source_extractor(list(self.source_meta))

        self.class_names = tuple(dataset.metainfo.get("classes", ()))
        self.class_names_norm = [_norm_name(x) for x in self.class_names]
        self.source_weights = dict(source_weights)
        self.class_multipliers = {
            src: {_norm_name(k): float(v) for k, v in mapping.items()}
            for src, mapping in (class_multipliers or {}).items()
        }
        self.source_cap_multipliers = {
            src: float(v) for src, v in (source_cap_multipliers or {}).items()
        }
        self.default_source_weight = float(default_source_weight)

        self.indices = list(range(len(self.dataset)))
        self.weights, self.source_counts, self.source_weight_sums = \
            self._build_weights()

        if self.round_up:
            self.num_samples = math.ceil(len(self.dataset) / self.world_size)
            self.total_size = self.num_samples * self.world_size
        else:
            self.num_samples = math.ceil(
                (len(self.dataset) - self.rank) / self.world_size)
            self.total_size = len(self.dataset)

        if self.rank == 0:
            self._log_summary()

    def _get_img_path(self, data_info: dict) -> str:
        img_path = data_info.get("img_path", "")
        if img_path:
            return img_path
        img_id = data_info.get("img_id", "")
        return str(img_id)

    def _get_source(self, data_info: dict) -> str:
        source = data_info.get("source")
        if source:
            return source
        return self.extract_source(self._get_img_path(data_info))

    def _image_hard_multiplier(self, source: str, data_info: dict) -> float:
        per_source = self.class_multipliers.get(source)
        if not per_source:
            return 1.0

        multiplier = 1.0
        for inst in data_info.get("instances", []):
            label = inst.get("bbox_label")
            if label is None:
                continue
            label = int(label)
            if label < 0 or label >= len(self.class_names_norm):
                continue
            multiplier = max(
                multiplier,
                per_source.get(self.class_names_norm[label], 1.0),
            )

        cap = self.source_cap_multipliers.get(source)
        if cap is not None:
            multiplier = min(multiplier, cap)
        return multiplier

    def _build_weights(self):
        source_to_items = defaultdict(list)
        source_counts = defaultdict(int)
        raw_source_weight = defaultdict(float)

        for idx in self.indices:
            data_info = self.dataset.get_data_info(idx)
            try:
                source = self._get_source(data_info)
            except ValueError as exc:
                print_log(
                    f"SourceClassWeightedSampler skipped idx={idx}: {exc}",
                    logger="current",
                    level=logging.WARNING,
                )
                continue
            hard = self._image_hard_multiplier(source, data_info)
            source_to_items[source].append((idx, hard))
            source_counts[source] += 1
            raw_source_weight[source] = float(
                self.source_weights.get(source, self.default_source_weight))

        active_weight_sum = sum(
            raw_source_weight[src]
            for src, items in source_to_items.items()
            if items and raw_source_weight[src] > 0)
        if active_weight_sum <= 0:
            raise ValueError("SourceClassWeightedSampler got all-zero weights.")

        weights = torch.zeros(len(self.dataset), dtype=torch.double)
        source_weight_sums = {}
        for source, items in source_to_items.items():
            target_mass = raw_source_weight[source]
            if target_mass <= 0:
                continue
            target_mass /= active_weight_sum
            hard_sum = sum(hard for _, hard in items)
            if hard_sum <= 0:
                continue
            for idx, hard in items:
                weights[idx] = target_mass * hard / hard_sum
            source_weight_sums[source] = float(weights[[idx for idx, _ in items]].sum())

        if float(weights.sum()) <= 0:
            raise ValueError("SourceClassWeightedSampler built empty weights.")
        weights /= weights.sum()
        return weights, dict(source_counts), source_weight_sums

    def _log_summary(self) -> None:
        rows = []
        for source in sorted(self.source_counts):
            rows.append(
                f"{source}: images={self.source_counts[source]}, "
                f"target_mass={self.source_weight_sums.get(source, 0.0):.4f}")
        print_log(
            "SourceClassWeightedSampler summary:\n  " + "\n  ".join(rows),
            logger="current",
            level=logging.INFO,
        )

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        seed = self.seed + self.epoch if self.shuffle else self.seed
        g.manual_seed(seed)

        sampled = torch.multinomial(
            self.weights,
            self.total_size,
            replacement=True,
            generator=g,
        ).tolist()

        if self.round_up:
            offset = self.num_samples * self.rank
            sampled = sampled[offset:offset + self.num_samples]
        else:
            sampled = sampled[self.rank:self.total_size:self.world_size]
        return iter(sampled)

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
