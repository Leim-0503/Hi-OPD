#!/usr/bin/env python3
"""Compute conditional ancestor recall from paired detection predictions.

The hierarchy annotation must preserve the source atomic annotation id in
``_hier_source_ann_id``. Predictions can be MMDetection pickle dumps or COCO
detection JSON files.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value)


def get_value(container: Any, key: str, default: Any = None) -> Any:
    if isinstance(container, dict):
        return container.get(key, default)
    return getattr(container, key, default)


def xywh_to_xyxy(box: list[float] | tuple[float, ...]) -> list[float]:
    x, y, width, height = (float(value) for value in box)
    return [x, y, x + width, y + height]


def load_annotation(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    data["category_ids"] = [int(item["id"]) for item in data["categories"]]
    return data


def trim_predictions(
    predictions: dict[int, list[dict[str, Any]]],
    score_thr: float,
    max_dets: int,
) -> dict[int, list[dict[str, Any]]]:
    trimmed: dict[int, list[dict[str, Any]]] = {}
    for image_id, items in predictions.items():
        kept = [item for item in items if float(item["score"]) >= score_thr]
        kept.sort(key=lambda item: float(item["score"]), reverse=True)
        trimmed[image_id] = kept[:max_dets]
    return trimmed


def load_mmdet_pickle(
    path: Path,
    annotation: dict[str, Any],
    score_thr: float,
    max_dets: int,
) -> dict[int, list[dict[str, Any]]]:
    with path.open("rb") as handle:
        raw = pickle.load(handle)

    category_ids = annotation["category_ids"]
    valid_category_ids = set(category_ids)
    predictions: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for sample in raw:
        image_id = int(get_value(sample, "img_id"))
        instances = get_value(sample, "pred_instances")
        boxes = as_numpy(get_value(instances, "bboxes", [])).reshape(-1, 4)
        scores = as_numpy(get_value(instances, "scores", [])).reshape(-1)
        labels = as_numpy(get_value(instances, "labels", [])).reshape(-1)
        if not (len(boxes) == len(scores) == len(labels)):
            raise ValueError(f"Prediction tensor length mismatch in {path}")
        for box, score, label_value in zip(boxes, scores, labels):
            label = int(label_value)
            if 0 <= label < len(category_ids):
                category_id = category_ids[label]
            elif label in valid_category_ids:
                category_id = label
            else:
                raise ValueError(
                    f"Label {label} cannot map to categories in {path}"
                )
            predictions[image_id].append(
                {
                    "bbox": [float(value) for value in box],
                    "category_id": int(category_id),
                    "score": float(score),
                }
            )
    return trim_predictions(predictions, score_thr, max_dets)


def load_coco_detections(
    path: Path,
    score_thr: float,
    max_dets: int,
) -> dict[int, list[dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if isinstance(raw, dict):
        raw = raw.get("detections", raw.get("predictions", raw.get("results")))
    if not isinstance(raw, list):
        raise TypeError(f"Expected a COCO detection list in {path}")

    predictions: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in raw:
        predictions[int(item["image_id"])].append(
            {
                "bbox": xywh_to_xyxy(item["bbox"]),
                "category_id": int(item["category_id"]),
                "score": float(item["score"]),
            }
        )
    return trim_predictions(predictions, score_thr, max_dets)


def load_predictions(
    path: Path,
    annotation: dict[str, Any],
    score_thr: float,
    max_dets: int,
) -> dict[int, list[dict[str, Any]]]:
    if path.suffix.lower() in {".pkl", ".pickle"}:
        return load_mmdet_pickle(path, annotation, score_thr, max_dets)
    return load_coco_detections(path, score_thr, max_dets)


def iou_vector(box: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    if not len(gt_boxes):
        return np.empty((0,), dtype=np.float32)
    left_top = np.maximum(box[:2], gt_boxes[:, :2])
    right_bottom = np.minimum(box[2:], gt_boxes[:, 2:])
    size = np.maximum(right_bottom - left_top, 0.0)
    intersection = size[:, 0] * size[:, 1]
    box_area = max(float(box[2] - box[0]), 0.0) * max(
        float(box[3] - box[1]), 0.0
    )
    gt_areas = np.maximum(gt_boxes[:, 2] - gt_boxes[:, 0], 0.0) * np.maximum(
        gt_boxes[:, 3] - gt_boxes[:, 1], 0.0
    )
    union = box_area + gt_areas - intersection
    return intersection / np.maximum(union, 1e-12)


def match_ground_truth(
    annotations: list[dict[str, Any]],
    predictions: dict[int, list[dict[str, Any]]],
    iou_thr: float,
) -> set[int]:
    gt_groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    pred_groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for item in annotations:
        if int(item.get("iscrowd", 0)):
            continue
        gt_groups[(int(item["image_id"]), int(item["category_id"]))].append(item)
    for image_id, items in predictions.items():
        for item in items:
            pred_groups[(image_id, int(item["category_id"]))].append(item)

    matched: set[int] = set()
    for key, gt_items in gt_groups.items():
        pred_items = sorted(
            pred_groups.get(key, []),
            key=lambda item: float(item["score"]),
            reverse=True,
        )
        if not pred_items:
            continue
        gt_boxes = np.asarray(
            [xywh_to_xyxy(item["bbox"]) for item in gt_items], dtype=np.float32
        )
        used = np.zeros(len(gt_items), dtype=bool)
        for prediction in pred_items:
            ious = iou_vector(
                np.asarray(prediction["bbox"], dtype=np.float32), gt_boxes
            )
            ious[used] = -1.0
            best = int(np.argmax(ious))
            if float(ious[best]) >= iou_thr:
                used[best] = True
                matched.add(int(gt_items[best]["id"]))
    return matched


def source_annotation_id(item: dict[str, Any]) -> int:
    return int(item.get("_hier_source_ann_id", item["id"]))


def compute_metrics(
    atomic_annotation: dict[str, Any],
    ancestor_annotation: dict[str, Any],
    atomic_predictions: dict[int, list[dict[str, Any]]],
    ancestor_predictions: dict[int, list[dict[str, Any]]],
    iou_thr: float,
) -> dict[str, Any]:
    ancestor_items = [
        item
        for item in ancestor_annotation["annotations"]
        if not int(item.get("iscrowd", 0))
    ]
    source_ids = {source_annotation_id(item) for item in ancestor_items}
    atomic_items = [
        item
        for item in atomic_annotation["annotations"]
        if int(item["id"]) in source_ids and not int(item.get("iscrowd", 0))
    ]
    atomic_ids = {int(item["id"]) for item in atomic_items}
    missing_source_ids = sorted(source_ids - atomic_ids)
    if missing_source_ids:
        sample = missing_source_ids[:10]
        raise ValueError(
            f"{len(missing_source_ids)} hierarchy source annotation ids are absent "
            f"from the atomic file; sample={sample}"
        )

    matched_atomic_ids = match_ground_truth(
        atomic_items, atomic_predictions, iou_thr
    )
    matched_ancestor_ids = match_ground_truth(
        ancestor_items, ancestor_predictions, iou_thr
    )

    eligible_relations = [
        item
        for item in ancestor_items
        if source_annotation_id(item) in matched_atomic_ids
    ]
    consistent_relations = [
        item for item in eligible_relations if int(item["id"]) in matched_ancestor_ids
    ]
    denominator = len(eligible_relations)
    numerator = len(consistent_relations)
    car = numerator / denominator if denominator else None

    eligible_source_ids = {
        source_annotation_id(item) for item in eligible_relations
    }
    consistent_source_ids = {
        source_annotation_id(item) for item in consistent_relations
    }
    instance_car = (
        len(consistent_source_ids) / len(eligible_source_ids)
        if eligible_source_ids
        else None
    )

    by_depth: dict[str, dict[str, int | float | None]] = {}
    depths = sorted({int(item.get("_hier_depth", 1)) for item in ancestor_items})
    for depth in depths:
        depth_items = [
            item
            for item in eligible_relations
            if int(item.get("_hier_depth", 1)) == depth
        ]
        depth_num = sum(int(item["id"]) in matched_ancestor_ids for item in depth_items)
        depth_den = len(depth_items)
        depth_car = depth_num / depth_den if depth_den else None
        by_depth[str(depth)] = {
            "both_recalled": depth_num,
            "atomic_recalled": depth_den,
            "CAR": depth_car,
            "ViolationRate": None if depth_car is None else 1.0 - depth_car,
        }

    return {
        "counts": {
            "atomic_gt_instances": len(atomic_items),
            "ancestor_gt_relations": len(ancestor_items),
            "atomic_recalled_instances": len(matched_atomic_ids),
            "ancestor_recalled_relations": len(matched_ancestor_ids),
            "both_recalled_relations": numerator,
            "conditional_atomic_recalled_relations": denominator,
        },
        "atomic_recall": len(matched_atomic_ids) / len(atomic_items)
        if atomic_items
        else None,
        "ancestor_recall": len(matched_ancestor_ids) / len(ancestor_items)
        if ancestor_items
        else None,
        "CAR": car,
        "ViolationRate": None if car is None else 1.0 - car,
        "instance_CAR_any_ancestor": instance_car,
        "by_depth": by_depth,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--atomic-ann", type=Path, required=True)
    parser.add_argument("--ancestor-ann", type=Path, required=True)
    parser.add_argument("--atomic-pred", type=Path, required=True)
    parser.add_argument("--ancestor-pred", type=Path, required=True)
    parser.add_argument("--iou-thr", type=float, default=0.50)
    parser.add_argument("--score-thr", type=float, default=0.05)
    parser.add_argument("--max-dets", type=int, default=600)
    parser.add_argument("--model", default="")
    parser.add_argument("--source", default="")
    parser.add_argument("--out", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    atomic_annotation = load_annotation(args.atomic_ann)
    ancestor_annotation = load_annotation(args.ancestor_ann)
    atomic_predictions = load_predictions(
        args.atomic_pred, atomic_annotation, args.score_thr, args.max_dets
    )
    ancestor_predictions = load_predictions(
        args.ancestor_pred, ancestor_annotation, args.score_thr, args.max_dets
    )
    result = {
        "model": args.model,
        "source": args.source,
        "protocol": {
            "iou_threshold": args.iou_thr,
            "score_threshold": args.score_thr,
            "max_dets_per_image_per_query_branch": args.max_dets,
            "matching": "class-aware, score-ordered one-to-one greedy matching",
            "aggregation": "micro over hierarchy GT relations",
        },
        "files": {
            "atomic_annotation": str(args.atomic_ann),
            "ancestor_annotation": str(args.ancestor_ann),
            "atomic_predictions": str(args.atomic_pred),
            "ancestor_predictions": str(args.ancestor_pred),
        },
        "metrics": compute_metrics(
            atomic_annotation,
            ancestor_annotation,
            atomic_predictions,
            ancestor_predictions,
            args.iou_thr,
        ),
    }
    serialized = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
