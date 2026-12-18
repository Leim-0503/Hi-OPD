import json
import os
import time
from typing import Any

import torch
from mmengine.dist import get_dist_info
from mmengine.hooks import Hook
from mmdet.registry import HOOKS


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() <= 32:
            return value.detach().cpu().tolist()
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
        }
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _write_json_atomic(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


@HOOKS.register_module()
class CrashDebugHook(Hook):
    """Write the last batch context per rank before each train iteration.

    Enable with ``WEDETECT_CRASH_DEBUG_DIR=/path/to/debug_dir``.  This is meant
    for native SIGSEGV/OOM-like failures where Python never raises an exception.
    """

    priority = "VERY_HIGH"

    def __init__(self, history: bool = True) -> None:
        self.history = history

    def _debug_dir(self) -> str:
        return os.environ.get("WEDETECT_CRASH_DEBUG_DIR", "")

    def before_train_iter(self,
                          runner,
                          batch_idx: int,
                          data_batch: dict | None = None) -> None:
        debug_dir = self._debug_dir()
        if not debug_dir or data_batch is None:
            return

        rank, world_size = get_dist_info()
        samples = data_batch.get("data_samples", {})
        inputs = data_batch.get("inputs")
        bboxes_labels = samples.get("bboxes_labels")

        gt_counts = []
        labels_min_max = None
        if isinstance(bboxes_labels, torch.Tensor) and bboxes_labels.numel() > 0:
            batch_ids = bboxes_labels[:, 0].long().cpu()
            batch_size = int(inputs.shape[0]) if isinstance(inputs, torch.Tensor) else (
                max(batch_ids).item() + 1)
            gt_counts = torch.bincount(
                batch_ids, minlength=batch_size).cpu().tolist()
            labels = bboxes_labels[:, 1].detach().cpu()
            labels_min_max = [int(labels.min()), int(labels.max())]

        texts = samples.get("texts", [])
        payload = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "pid": os.getpid(),
            "rank": rank,
            "world_size": world_size,
            "epoch": runner.epoch + 1,
            "iter": runner.iter,
            "batch_idx": batch_idx,
            "input_shape": list(inputs.shape) if isinstance(inputs, torch.Tensor) else _jsonable(inputs),
            "gt_counts": gt_counts,
            "gt_total": int(sum(gt_counts)) if gt_counts else 0,
            "gt_max_per_image": int(max(gt_counts)) if gt_counts else 0,
            "label_min_max": labels_min_max,
            "text_counts": [len(x) for x in texts] if isinstance(texts, list) else None,
            "debug_img_paths": _jsonable(samples.get("debug_img_paths", [])),
            "debug_img_ids": _jsonable(samples.get("debug_img_ids", [])),
            "cuda_memory_allocated_mb": (
                round(torch.cuda.memory_allocated() / 1024 / 1024, 2)
                if torch.cuda.is_available() else None),
            "cuda_memory_reserved_mb": (
                round(torch.cuda.memory_reserved() / 1024 / 1024, 2)
                if torch.cuda.is_available() else None),
        }

        last_path = os.path.join(debug_dir, f"rank{rank}_last_batch.json")
        _write_json_atomic(last_path, payload)

        if self.history:
            hist_path = os.path.join(debug_dir, f"rank{rank}_history.jsonl")
            os.makedirs(debug_dir, exist_ok=True)
            with open(hist_path, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def after_train_iter(self,
                         runner,
                         batch_idx: int,
                         data_batch: dict | None = None,
                         outputs: dict | None = None) -> None:
        debug_dir = self._debug_dir()
        if not debug_dir:
            return
        rank, _ = get_dist_info()
        payload = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "pid": os.getpid(),
            "rank": rank,
            "epoch": runner.epoch + 1,
            "iter": runner.iter,
            "batch_idx": batch_idx,
            "stage": "after_train_iter",
            "outputs": _jsonable(outputs or {}),
        }
        _write_json_atomic(
            os.path.join(debug_dir, f"rank{rank}_last_success.json"),
            payload)
