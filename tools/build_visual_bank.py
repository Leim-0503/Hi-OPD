#!/usr/bin/env python
"""Encode the selected training boxes with ConvVPE for five-shot inference."""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from mmdet.registry import MODELS
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the Hi-OPD visual support bank.")
    parser.add_argument("--config", default="configs/convvpe.py")
    parser.add_argument("--checkpoint", default="checkpoints/epoch_8.pth")
    parser.add_argument("--ann", default="data/rs153/annotations/instances_train.json")
    parser.add_argument("--img-root", default="data/rs153/images/train")
    parser.add_argument("--out-dir", default="work_dirs/support")
    parser.add_argument("--selected-meta", default="data/support_selection.json",
                        help="Ordered training examples for the reported visual results.")
    parser.add_argument("--img-size", type=int, default=896)
    parser.add_argument("--max-per-class", type=int, default=200)
    parser.add_argument("--min-box-size", type=float, default=4.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no-allow-scale-up",
        action="store_true",
        help="Match eval letterbox instead of train letterbox. Default uses scale-up.")
    parser.add_argument(
        "--limit-classes",
        type=int,
        default=0,
        help="Debug only: materialize the first N classes.")
    parser.add_argument(
        "--multi-prototypes",
        type=int,
        default=0,
        help="If >0, also save fixed-M multi-support prototypes per class.")
    parser.add_argument(
        "--multi-kmeans-iters",
        type=int,
        default=25,
        help="Iterations for deterministic torch cosine KMeans.")
    return parser.parse_args()


def load_coco(ann_path: Path) -> Tuple[List[dict], Dict[int, dict], Dict[int, List[dict]]]:
    with ann_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    categories = sorted(data["categories"], key=lambda x: int(x["id"]))
    images = {int(img["id"]): img for img in data["images"]}
    anns_by_cat: Dict[int, List[dict]] = defaultdict(list)
    for ann in data["annotations"]:
        if int(ann.get("iscrowd", 0)):
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 0 or h <= 0:
            raise ValueError(
                f"Invalid non-positive bbox in annotation {ann.get('id')}: "
                f"{ann['bbox']}")
        anns_by_cat[int(ann["category_id"])].append(ann)
    return categories, images, anns_by_cat


def source_of(image_info: dict) -> str:
    if image_info.get("source"):
        return str(image_info["source"])
    name = str(image_info.get("file_name", ""))
    return name.split("_", 1)[0] if "_" in name else "unknown"


def choose_source_balanced(
    anns: List[dict],
    images: Dict[int, dict],
    max_per_class: int,
    min_box_size: float,
    rng: random.Random,
) -> Tuple[List[dict], dict]:
    by_source: Dict[str, List[dict]] = defaultdict(list)
    num_before = len(anns)
    for ann in anns:
        _, _, w, h = [float(v) for v in ann["bbox"]]
        if w < min_box_size or h < min_box_size:
            continue
        img = images.get(int(ann["image_id"]))
        if img is None:
            raise KeyError(
                f"Annotation {ann.get('id')} references missing image_id="
                f"{ann.get('image_id')}")
        by_source[source_of(img)].append(ann)

    available_source_dist = {s: len(v) for s, v in sorted(by_source.items())}
    for items in by_source.values():
        rng.shuffle(items)

    if max_per_class <= 0:
        selected = [ann for s in sorted(by_source) for ann in by_source[s]]
    else:
        sources = sorted(by_source)
        if not sources:
            selected = []
        else:
            budget = {s: min(max_per_class // len(sources), len(by_source[s]))
                      for s in sources}
            leftover = max_per_class - sum(budget.values())
            while leftover > 0:
                candidates = [s for s in sources if budget[s] < len(by_source[s])]
                if not candidates:
                    break
                candidates.sort(key=lambda s: len(by_source[s]) - budget[s],
                                reverse=True)
                for s in candidates:
                    if leftover <= 0:
                        break
                    budget[s] += 1
                    leftover -= 1
            selected = []
            for s in sources:
                selected.extend(by_source[s][:budget[s]])

    selected_source_dist: Dict[str, int] = defaultdict(int)
    for ann in selected:
        selected_source_dist[source_of(images[int(ann["image_id"])])] += 1
    meta = dict(
        num_available=num_before,
        num_after_filter=sum(len(v) for v in by_source.values()),
        num_selected=len(selected),
        available_source_dist=available_source_dist,
        selected_source_dist=dict(sorted(selected_source_dist.items())),
    )
    return selected, meta


def _bbox_xywh_from_selected_item(item: dict, class_name: str) -> List[float]:
    if "bbox_xywh" in item:
        bbox = [float(v) for v in item["bbox_xywh"]]
    elif "bbox_xyxy" in item:
        x1, y1, x2, y2 = [float(v) for v in item["bbox_xyxy"]]
        bbox = [x1, y1, x2 - x1, y2 - y1]
    else:
        raise KeyError(
            f"DINO selected item for class {class_name!r} has neither "
            "bbox_xywh nor bbox_xyxy.")
    if bbox[2] <= 0 or bbox[3] <= 0:
        raise ValueError(
            f"Invalid DINO selected bbox for class {class_name!r}: {bbox}")
    return bbox


def load_dino_selected_meta(image_root: Path, 
    meta_path: Path,
    categories: List[dict],
    max_per_class: int,
    expected_total_classes: int,
) -> Tuple[Dict[int, List[dict]], dict]:
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    if int(meta.get("num_classes_total", expected_total_classes)) != expected_total_classes:
        raise ValueError(
            f"selected_meta num_classes_total={meta.get('num_classes_total')} "
            f"does not match original COCO categories={expected_total_classes}")
    missing = meta.get("missing_classes") or []
    if missing:
        raise RuntimeError(f"selected_meta has missing classes: {missing}")
    class_records = meta.get("classes")
    if not isinstance(class_records, dict):
        raise TypeError("selected_meta['classes'] must be a dict.")
    records_by_class_id = {}
    for record_key, record_value in class_records.items():
        record_class_id = int(record_value.get("class_id"))
        if record_class_id in records_by_class_id:
            old_key, _ = records_by_class_id[record_class_id]
            raise ValueError(
                f"selected_meta has duplicate class_id={record_class_id}: "
                f"{old_key!r} and {record_key!r}")
        records_by_class_id[record_class_id] = (record_key, record_value)
    if len(records_by_class_id) != expected_total_classes:
        raise ValueError(
            f"selected_meta class_id coverage={len(records_by_class_id)} "
            f"does not match expected_total_classes={expected_total_classes}")

    selected_by_cat: Dict[int, List[dict]] = {}
    class_meta: dict = {}
    for local_idx, cat in enumerate(categories):
        class_name = str(cat["name"])
        if local_idx not in records_by_class_id:
            raise KeyError(
                f"selected_meta lacks class_id={local_idx} for COCO class "
                f"{class_name!r}: {meta_path}")
        record_key, record = records_by_class_id[local_idx]
        record_class_id = int(record.get("class_id"))
        if record_class_id != local_idx:
            raise ValueError(
                f"selected_meta class_id mismatch for {class_name!r}: "
                f"record={record_class_id}, expected local_idx={local_idx}")
        items = record.get("selected_items")
        if not isinstance(items, list) or not items:
            raise RuntimeError(
                f"selected_meta has no selected_items for class {class_name!r}")
        chosen_items = items[:max_per_class] if max_per_class > 0 else items

        normalized: List[dict] = []
        selected_source_dist: Dict[str, int] = defaultdict(int)
        for item in chosen_items:
            if "image" not in item:
                raise KeyError(
                    f"DINO selected item for class {class_name!r} lacks "
                    "absolute image path field 'image'.")
            image_path = (image_root / str(item["image"])).resolve()
            if not image_path.is_absolute():
                raise ValueError(
                    f"DINO selected image path must be absolute for class "
                    f"{class_name!r}: {image_path}")
            global_id = int(item.get("global_id"))
            if global_id != local_idx:
                raise ValueError(
                    f"DINO selected global_id mismatch for class {class_name!r}: "
                    f"item={global_id}, expected={local_idx}")
            category_id = int(item.get("category_id"))
            if category_id != int(cat["id"]):
                raise ValueError(
                    f"DINO selected category_id mismatch for class {class_name!r}: "
                    f"item={category_id}, expected COCO id={cat['id']}")
            source = str(item.get("source", ""))
            if not source:
                raise KeyError(
                    f"DINO selected item for class {class_name!r} lacks source.")
            selected_source_dist[source] += 1
            normalized.append(
                dict(
                    id=int(item.get("ann_id", -1)),
                    image_id=int(item["image_id"]),
                    file_name=str(item.get("file_name", image_path.name)),
                    bbox=_bbox_xywh_from_selected_item(item, class_name),
                    category_id=category_id,
                    __image_path=str(image_path),
                    __source=source,
                    __global_id=global_id,
                ))

        selected_by_cat[local_idx] = normalized
        class_meta[class_name] = dict(
            class_id=int(cat["id"]),
            local_index=local_idx,
            selected_meta_class_id=record_class_id,
            selected_meta_key=str(record_key),
            num_available=int(record.get("num_available", -1)),
            num_selected_in_meta=int(record.get("num_selected", len(items))),
            num_selected=len(normalized),
            available_source_dist=record.get("available_source_dist", {}),
            selected_source_dist=dict(sorted(selected_source_dist.items())),
            dino_strategy=meta.get("strategy_code", ""),
        )

    return selected_by_cat, class_meta


def letterbox(
    image: np.ndarray,
    boxes_xywh: np.ndarray,
    size: int,
    allow_scale_up: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    ratio = min(size / max(h, 1), size / max(w, 1))
    if not allow_scale_up:
        ratio = min(ratio, 1.0)
    new_h = int(round(h * ratio))
    new_w = int(round(w * ratio))
    if (new_h, new_w) != (h, w):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_h = size - new_h
    pad_w = size - new_w
    top = int(round(pad_h // 2 - 0.1))
    bottom = int(pad_h - top)
    left = int(round(pad_w // 2 - 0.1))
    right = int(pad_w - left)
    if top or bottom or left or right:
        image = cv2.copyMakeBorder(
            image, top, bottom, left, right, cv2.BORDER_CONSTANT,
            value=(114, 114, 114))

    boxes = boxes_xywh.astype(np.float32).copy()
    xyxy = np.zeros_like(boxes)
    xyxy[:, 0] = boxes[:, 0] * ratio + left
    xyxy[:, 1] = boxes[:, 1] * ratio + top
    xyxy[:, 2] = (boxes[:, 0] + boxes[:, 2]) * ratio + left
    xyxy[:, 3] = (boxes[:, 1] + boxes[:, 3]) * ratio + top
    xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, size)
    xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, size)
    return image, xyxy


def preprocess_bgr(image: np.ndarray, device: torch.device) -> torch.Tensor:
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous().float()
    tensor = tensor / 255.0
    return tensor.unsqueeze(0).to(device)


def grouped_by_image(
    selected_by_cat: Dict[int, List[dict]],
) -> Dict[Union[int, str], List[Tuple[int, dict]]]:
    grouped: Dict[Union[int, str], List[Tuple[int, dict]]] = defaultdict(list)
    for cat_idx, anns in selected_by_cat.items():
        for ann in anns:
            if "__image_path" in ann:
                key: Union[int, str] = str(ann["__image_path"])
            else:
                key = int(ann["image_id"])
            grouped[key].append((cat_idx, ann))
    return grouped


def build_model(config: Path, checkpoint: Path, device: torch.device):
    cfg = Config.fromfile(str(config))
    init_default_scope(cfg.get("default_scope", "mmdet"))
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(checkpoint), map_location="cpu", strict=False)
    model.to(device)
    model.eval()
    return model


def _cosine_kmeans(feats: torch.Tensor, num_clusters: int, iters: int) -> torch.Tensor:
    """Deterministic cosine KMeans on unit-normalized features."""
    if feats.ndim != 2:
        raise ValueError(f"feats must be [N,D], got {tuple(feats.shape)}")
    n, dim = feats.shape
    if num_clusters < 2:
        raise ValueError("num_clusters must be >=2 for multi-prototype cache")
    if n < num_clusters:
        raise ValueError(
            f"Cannot build {num_clusters} prototypes from only {n} support features")
    feats = F.normalize(feats.float(), dim=-1)
    if n == num_clusters:
        return feats.clone()

    mean = F.normalize(feats.mean(dim=0, keepdim=True), dim=-1)
    first = int((feats @ mean.t()).squeeze(1).argmax().item())
    centers = [feats[first]]
    min_dist = 1.0 - (feats @ centers[0])
    for _ in range(1, num_clusters):
        idx = int(min_dist.argmax().item())
        centers.append(feats[idx])
        dist = 1.0 - (feats @ centers[-1])
        min_dist = torch.minimum(min_dist, dist)
    centers = torch.stack(centers, dim=0)

    for _ in range(max(int(iters), 1)):
        sim = feats @ centers.t()
        labels = sim.argmax(dim=1)
        new_centers = []
        used = set()
        for k in range(num_clusters):
            members = feats[labels == k]
            if members.numel() == 0:
                residual = 1.0 - (feats @ centers.t()).max(dim=1).values
                for used_idx in used:
                    residual[used_idx] = -1.0
                idx = int(residual.argmax().item())
                used.add(idx)
                new_centers.append(feats[idx])
            else:
                new_centers.append(F.normalize(members.mean(dim=0), dim=-1))
        new_centers = torch.stack(new_centers, dim=0)
        if torch.allclose(new_centers, centers, atol=1e-6, rtol=1e-5):
            centers = new_centers
            break
        centers = new_centers
    return F.normalize(centers, dim=-1)


def build_multi_prototypes(
    support_feats_by_class: List[torch.Tensor],
    num_clusters: int,
    iters: int,
) -> torch.Tensor:
    centers = []
    for class_idx, feats in enumerate(support_feats_by_class):
        if feats.ndim != 2:
            raise ValueError(
                f"support feats for class {class_idx} must be [N,D], "
                f"got {tuple(feats.shape)}")
        if feats.shape[0] < num_clusters:
            raise RuntimeError(
                f"Class index {class_idx} has only {feats.shape[0]} support "
                f"features, cannot build M={num_clusters} prototypes.")
        centers.append(_cosine_kmeans(feats, num_clusters, iters))
    return torch.stack(centers, dim=0)


@torch.no_grad()
def encode_supports(
    model,
    grouped: Dict[Union[int, str], List[Tuple[int, dict]]],
    images: Dict[int, dict],
    img_root: Path,
    class_count: int,
    img_size: int,
    allow_scale_up: bool,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    embed_dims = getattr(model.visual_prompt_encoder, "embed_dims", None)
    if embed_dims is None:
        raise AttributeError("visual_prompt_encoder must expose embed_dims.")
    sums = torch.zeros(class_count, int(embed_dims), dtype=torch.float32)
    counts = torch.zeros(class_count, dtype=torch.long)
    support_feats_by_class: List[List[torch.Tensor]] = [
        [] for _ in range(class_count)
    ]

    for image_key, items in tqdm(grouped.items(), desc="materialize visual PE"):
        first_item = items[0][1]
        if "__image_path" in first_item:
            path = Path(first_item["__image_path"])
            for _, ann in items:
                if str(ann.get("__image_path")) != str(path):
                    raise ValueError(
                        "Grouped support items contain inconsistent image paths: "
                        f"{path} vs {ann.get('__image_path')}")
        else:
            image_id = int(image_key)
            if image_id not in images:
                raise KeyError(f"Grouped support references missing image_id={image_id}")
            info = images[image_id]
            path = img_root / info["file_name"]
        if not path.exists():
            raise FileNotFoundError(f"Support image does not exist: {path}")
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"cv2.imread failed for support image: {path}")
        boxes = np.array([ann["bbox"] for _, ann in items], dtype=np.float32)
        image, xyxy = letterbox(image, boxes, img_size, allow_scale_up)
        batch_inputs = preprocess_bgr(image, device)

        img_feats = model.backbone.forward_image(batch_inputs)
        if model.with_neck:
            if getattr(model, "mm_neck", False):
                raise RuntimeError(
                    "mm_neck=True is not supported for support PE materialization.")
            img_feats = model.neck(img_feats)

        packed = torch.zeros(len(items), 6, device=device, dtype=torch.float32)
        packed[:, 1] = torch.arange(len(items), device=device, dtype=torch.float32)
        packed[:, 2:] = torch.from_numpy(xyxy).to(device=device)
        if hasattr(model.visual_prompt_encoder, "forward_from_bboxes"):
            feats, valid = model.visual_prompt_encoder.forward_from_bboxes(
                img_feats=img_feats,
                bboxes_labels=packed,
                batch_size=1,
                num_prompts=len(items),
                input_shape=(img_size, img_size),
            )
            if not bool(valid.all()):
                raise RuntimeError(
                    "ConvVPE materialization produced invalid support slots "
                    f"for image {path}: valid={valid.cpu().tolist()}")
            feats = feats[0].float().cpu()
        else:
            masks = model._build_visual_masks(
                bboxes_labels=packed,
                batch_size=1,
                num_prompts=len(items),
                input_shape=(img_size, img_size),
                mask_shape=img_feats[0].shape[-2:],
            ).to(device=device)
            feats = model.visual_prompt_encoder(img_feats, masks)[0].float().cpu()
        for i, (cat_idx, _) in enumerate(items):
            feat_i = feats[i].contiguous()
            sums[cat_idx] += feat_i
            counts[cat_idx] += 1
            support_feats_by_class[cat_idx].append(feat_i)

    embeddings = torch.zeros_like(sums)
    valid = counts > 0
    embeddings[valid] = F.normalize(sums[valid], dim=-1)
    packed_support_feats = []
    for class_idx, feats in enumerate(support_feats_by_class):
        if not feats:
            raise RuntimeError(f"No encoded support feature for class index {class_idx}")
        packed_support_feats.append(F.normalize(torch.stack(feats, dim=0), dim=-1))
    return embeddings, counts, packed_support_feats


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))
    import wedetect  # noqa: F401

    rng = random.Random(args.seed)
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device {args.device}, but CUDA is not available.")
    device = torch.device(args.device)

    ann_path = (repo_root / args.ann).resolve() if not Path(args.ann).is_absolute() else Path(args.ann)
    img_root = (repo_root / args.img_root).resolve() if not Path(args.img_root).is_absolute() else Path(args.img_root)
    config = (repo_root / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    checkpoint = (repo_root / args.checkpoint).resolve() if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    out_dir = (repo_root / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    proto_out = out_dir / "proto_single.pth"
    support_out = out_dir / "support_feats_selected.pth"
    meta_out = out_dir / "selected_meta.json"
    existing_outputs = [proto_out, support_out, meta_out]
    if args.multi_prototypes > 0:
        existing_outputs.append(out_dir / f"proto_multi_m{args.multi_prototypes}.pth")
    if any(p.exists() for p in existing_outputs):
        raise FileExistsError(
            f"Output already exists under {out_dir}. Use a new --out-dir."
            "")

    categories, images, anns_by_cat = load_coco(ann_path)
    original_class_count = len(categories)
    if args.limit_classes > 0:
        categories = categories[:args.limit_classes]
    class_names = [str(cat["name"]) for cat in categories]
    class_count = len(class_names)

    selected_meta_path = None
    selection_source = "coco_source_balanced"
    if args.selected_meta:
        selected_meta_path = (
            (repo_root / args.selected_meta).resolve()
            if not Path(args.selected_meta).is_absolute()
            else Path(args.selected_meta))
        selection_source = "dino_selected_meta"
        selected_by_cat, class_meta = load_dino_selected_meta(
            meta_path=selected_meta_path, image_root=img_root,
            categories=categories,
            max_per_class=args.max_per_class,
            expected_total_classes=original_class_count,
        )
    else:
        selected_by_cat: Dict[int, List[dict]] = {}
        class_meta = {}
        for local_idx, cat in enumerate(categories):
            anns = anns_by_cat.get(int(cat["id"]), [])
            selected, meta = choose_source_balanced(
                anns=anns,
                images=images,
                max_per_class=args.max_per_class,
                min_box_size=args.min_box_size,
                rng=rng,
            )
            selected_by_cat[local_idx] = selected
            if len(selected) == 0:
                raise RuntimeError(
                    f"No support boxes selected for class {cat['name']!r} "
                    f"(category_id={cat['id']}). Lower --min-box-size or audit data.")
            class_meta[str(cat["name"])] = dict(
                class_id=int(cat["id"]),
                local_index=local_idx,
                **meta,
            )

    grouped = grouped_by_image(selected_by_cat)
    print(
        f"selected {sum(len(v) for v in selected_by_cat.values())} supports "
        f"from {len(grouped)} images for {class_count} classes")

    model = build_model(config, checkpoint, device)
    embeddings, counts, support_feats_by_class = encode_supports(
        model=model,
        grouped=grouped,
        images=images,
        img_root=img_root,
        class_count=class_count,
        img_size=args.img_size,
        allow_scale_up=not args.no_allow_scale_up,
        device=device,
    )

    has_proto = (counts > 0).tolist()
    for name, count in zip(class_names, counts.tolist()):
        class_meta[name]["num_encoded"] = int(count)
        class_meta[name]["has_proto"] = bool(count > 0)

    out_dir.mkdir(parents=True, exist_ok=True)
    cache = dict(
        texts=class_names,
        embeddings=embeddings,
        class_id_per_text=[int(cat["id"]) for cat in categories],
        has_proto=has_proto,
        strategy_code="ConvVPE",
        strategy_name="convvpe_multiscale",
        config=str(config),
        checkpoint=str(checkpoint),
        ann=str(ann_path),
        img_root=str(img_root),
        img_size=args.img_size,
        allow_scale_up=not args.no_allow_scale_up,
        max_per_class=args.max_per_class,
        min_box_size=args.min_box_size,
        selection_source=selection_source,
        selected_meta=str(selected_meta_path) if selected_meta_path else "",
    )
    torch.save(cache, proto_out)
    torch.save(
        dict(
            texts=class_names,
            support_feats=support_feats_by_class,
            class_id_per_text=[int(cat["id"]) for cat in categories],
            support_count_per_text=[int(x) for x in counts.tolist()],
            strategy_code="ConvVPE-supports",
            strategy_name="convvpe_per_support_feats",
            source_cache=str(proto_out),
        ),
        support_out,
    )
    multi_out = ""
    if args.multi_prototypes > 0:
        multi_embeddings = build_multi_prototypes(
            support_feats_by_class,
            num_clusters=args.multi_prototypes,
            iters=args.multi_kmeans_iters,
        )
        multi_path = out_dir / f"proto_multi_m{args.multi_prototypes}.pth"
        torch.save(
            dict(
                texts=class_names,
                embeddings=multi_embeddings,
                class_id_per_text=[int(cat["id"]) for cat in categories],
                has_proto=has_proto,
                support_count_per_text=[int(x) for x in counts.tolist()],
                strategy_code="ConvVPE-supports",
                strategy_name=f"convvpe_multi_m{args.multi_prototypes}_headmax",
                source_support_feats=str(support_out),
                source_single=str(proto_out),
            ),
            multi_path,
        )
        multi_out = str(multi_path)
    with meta_out.open("w", encoding="utf-8") as f:
        json.dump(
            dict(
                version="convvpe",
                strategy="support-derived ConvVPE support features",
                config=str(config),
                checkpoint=str(checkpoint),
                ann=str(ann_path),
                img_root=str(img_root),
                img_size=args.img_size,
                allow_scale_up=not args.no_allow_scale_up,
                max_per_class=args.max_per_class,
                min_box_size=args.min_box_size,
                selection_source=selection_source,
                selected_meta=str(selected_meta_path) if selected_meta_path else "",
                support_feats=str(support_out),
                multi_prototypes=args.multi_prototypes,
                multi_kmeans_iters=args.multi_kmeans_iters,
                proto_multi=multi_out,
                num_classes=class_count,
                classes=class_meta,
            ),
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"saved visual PE cache -> {proto_out}")
    print(f"saved support features -> {support_out}")
    if multi_out:
        print(f"saved multi visual PE cache -> {multi_out}")
    print(f"saved metadata -> {meta_out}")


if __name__ == "__main__":
    main()
