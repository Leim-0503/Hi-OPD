# Copyright (c) Tencent Inc. All rights reserved.
import copy
import json
import logging
import os
import os.path as osp
import time
from typing import Callable, List, Optional, Union

from mmengine.logging import print_log
from mmengine.dataset.base_dataset import (
        BaseDataset, Compose, force_full_init)
from mmdet.registry import DATASETS


def _build_source_extractor(source_names):
    """Build a function that extracts source name from an image path.

    Mirrors wedetect.datasets.mm_dataset._build_source_extractor: sort
    source names longest-first so prefixes like ``DOTA_v2.0_`` win over
    ``DIOR_``, ``GLH_Bridge_`` win over ``GLH_``.
    """
    sorted_keys = sorted(source_names, key=len, reverse=True)

    def extract(img_path: str) -> str:
        fname = osp.basename(img_path)
        for key in sorted_keys:
            if fname.startswith(key + '_'):
                return key
        raise ValueError(
            f'Cannot extract source from filename: {fname}. '
            f'Known sources: {sorted_keys}')

    return extract


@DATASETS.register_module()
class MultiModalDataset:
    """Multi-modal dataset."""

    def __init__(self,
                 dataset: Union[BaseDataset, dict],
                 class_text_path: str = None,
                 test_mode: bool = True,
                 pipeline: List[Union[dict, Callable]] = [],
                 lazy_init: bool = False,
                 source_meta_path: Optional[str] = None) -> None:
        self.dataset: BaseDataset
        if isinstance(dataset, dict):
            self.dataset = DATASETS.build(dataset)
        elif isinstance(dataset, BaseDataset):
            self.dataset = dataset
        else:
            raise TypeError(
                'dataset must be a dict or a BaseDataset, '
                f'but got {dataset}')

        if class_text_path is not None:
            self.class_texts = json.load(open(class_text_path, 'r'))
            ori_classes = self.dataset.metainfo.get('classes', ())
            if ori_classes and len(ori_classes) != len(self.class_texts):
                raise ValueError(
                    'The number of classes in the dataset and the class text '
                    'file must be the same, but got '
                    f'{len(ori_classes)} classes and '
                    f'{len(self.class_texts)} class-text entries. Check '
                    '`metainfo=dict(classes=...)` and `class_text_path`.')
        else:
            self.class_texts = None

        # Source-aware metadata (Path B; mirrors yolo_world MultiModalDataset).
        # When provided, get_data_info attaches per-image ``source``,
        # ``task_classes`` and ``global_to_local`` so downstream transforms
        # (e.g. HierarchyAwareLoadText) can do source-local negative sampling
        # and alias auto-exempt without re-parsing JSON.
        self.source_meta = None
        self._extract_source = None
        if source_meta_path is not None:
            self.source_meta = json.load(open(source_meta_path, 'r'))
            self._extract_source = _build_source_extractor(
                list(self.source_meta.keys()))

        self.test_mode = test_mode
        self._metainfo = self.dataset.metainfo
        self.pipeline = Compose(pipeline)

        self._fully_initialized = False
        if not lazy_init:
            self.full_init()

    @property
    def metainfo(self) -> dict:
        return copy.deepcopy(self._metainfo)

    def full_init(self) -> None:
        """``full_init`` dataset."""
        if self._fully_initialized:
            return

        self.dataset.full_init()
        self._ori_len = len(self.dataset)
        self._fully_initialized = True

    def _attach_source_info(self, data_info: dict) -> None:
        """Attach per-image ``source`` / ``task_classes`` / ``global_to_local``.

        Silent no-op when source_meta is not configured. Logs a warning
        once per unknown filename so a broken source extractor doesn't
        produce 100k-line spam.
        """
        if self._extract_source is None or self.source_meta is None:
            return
        img_path = data_info.get('img_path', '')
        if not img_path:
            return
        try:
            source = self._extract_source(img_path)
        except ValueError:
            print_log(
                f'Cannot extract source from img_path={img_path}; '
                'source-aware transforms will skip this image.',
                logger='current', level=logging.WARNING)
            return
        meta = self.source_meta.get(source)
        if meta is None:
            return
        data_info['source'] = source
        data_info['task_classes'] = meta.get('class_list', [])
        data_info['global_to_local'] = meta.get('global_to_local', {})

    @force_full_init
    def get_data_info(self, idx: int) -> dict:
        """Get annotation by index."""
        data_info = self.dataset.get_data_info(idx)
        if self.class_texts is not None:
            data_info.update({'texts': self.class_texts})
        self._attach_source_info(data_info)
        return data_info

    def __getitem__(self, idx):
        if not self._fully_initialized:
            print_log(
                'Please call `full_init` method manually to '
                'accelerate the speed.',
                logger='current',
                level=logging.WARNING)
            self.full_init()

        # try:
        data_info = self.get_data_info(idx)
        debug_dir = os.environ.get('WEDETECT_CRASH_DEBUG_DIR')
        rank = os.environ.get('LOCAL_RANK', os.environ.get('RANK', '0'))
        if debug_dir:
            os.makedirs(debug_dir, exist_ok=True)
            marker = {
                'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                'pid': os.getpid(),
                'rank': rank,
                'stage': 'before_pipeline',
                'idx': int(idx),
                'img_id': data_info.get('img_id'),
                'img_path': data_info.get('img_path'),
            }
            path = osp.join(debug_dir, f'rank{rank}_last_sample.json')
            tmp_path = f'{path}.{os.getpid()}.tmp'
            with open(tmp_path, 'w', encoding='utf-8') as fp:
                json.dump(marker, fp, ensure_ascii=False, indent=2)
            os.replace(tmp_path, path)

        if hasattr(self.dataset, 'test_mode') and not self.dataset.test_mode:
            data_info['dataset'] = self
        elif not self.test_mode:
            data_info['dataset'] = self
        output = self.pipeline(data_info)
        if debug_dir:
            marker.update({'stage': 'after_pipeline'})
            path = osp.join(debug_dir, f'rank{rank}_last_sample.json')
            tmp_path = f'{path}.{os.getpid()}.tmp'
            with open(tmp_path, 'w', encoding='utf-8') as fp:
                json.dump(marker, fp, ensure_ascii=False, indent=2)
            os.replace(tmp_path, path)
        return output
        # except Exception as e:
        #     print(e)

    @force_full_init
    def __len__(self) -> int:
        return self._ori_len


@DATASETS.register_module()
class MultiModalMixedDataset(MultiModalDataset):
    """Multi-modal Mixed dataset.
    mix "detection dataset" and "caption dataset"
    Args:
        dataset_type (str): dataset type, 'detection' or 'caption'
    """
    def __init__(self,
                 dataset: Union[BaseDataset, dict],
                 class_text_path: str = None,
                 dataset_type: str = 'detection',
                 test_mode: bool = True,
                 pipeline: List[Union[dict, Callable]] = [],
                 lazy_init: bool = False,
                 source_meta_path: Optional[str] = None) -> None:
        self.dataset_type = dataset_type
        super().__init__(dataset,
                         class_text_path,
                         test_mode,
                         pipeline,
                         lazy_init,
                         source_meta_path=source_meta_path)

    @force_full_init
    def get_data_info(self, idx: int) -> dict:
        """Get annotation by index."""
        data_info = self.dataset.get_data_info(idx)
        if self.class_texts is not None:
            data_info.update({'texts': self.class_texts})
        self._attach_source_info(data_info)
        data_info['is_detection'] = 1 \
            if self.dataset_type == 'detection' else 0
        return data_info
