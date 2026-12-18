#!/usr/bin/env python3
"""build_track_b.py — Build per-source Track B (hierarchy lift) eval files.

For each source S that has held-out val images, derive two files:

1. ``annotations/instances_val_<S>_hier.json``  — Track B ground truth (COCO).
2. ``texts/class_texts_<S>_hier.json``           — Track B prompts (PROMPT format).

Semantics (decision: PROPER-DESCENDANT + DISJOINT-FROM-TRACK-A)
---------------------------------------------------------------
Track B asks: "if the model only ever saw atomic ``boeing787``, can it find that
box when prompted with the ancestor ``airplane``?"

For every atomic GT box ``(img, cat=L)`` in S, we emit one new annotation per
**strict ancestor** ``A`` of ``L`` (i.e. ``A != L`` and ``A`` is reachable from
``L`` by walking parent links), **provided that ``A`` is NOT itself an
atomically-annotated class in S**.  This second clause is critical: if S has
atomic ``bridge`` AND atomic ``overpass``, naïvely lifting ``overpass → bridge``
into Track B would silently turn every correct atomic-bridge prediction into a
false positive (Track B's ``bridge`` GT would lack the atomic-bridge boxes).
By skipping such ancestors, Track A and Track B become disjoint at the
**prompt / category** level (an ancestor name belongs to at most one track per
source) and at the **self-lift** level (no atomic GT is re-emitted in Track B
under its own class name).  Note that the same physical bbox CAN appear in
both tracks: Track B's ancestor GTs are physical copies of the atomic GTs
under different category labels.  So "box-level disjoint" would be inaccurate;
"category + self-lift level disjoint" is the precise statement.

A class ``A`` is "testable in S" iff:

  1. ``A`` has at least one strict descendant atomically annotated in S
     (proper-descendant signal exists), AND
  2. ``A`` is NOT itself atomically annotated in S
     (Track A already covers it; Track B would conflict).

Untestable ancestors are dropped from both the COCO categories list and the
prompt list.  Atomic classes whose own name happens to also be an ancestor of
some sibling (e.g. ``bridge`` w/ child ``overpass``) are simply evaluated by
Track A only; Track B "skips" them with an entry in the report so it's
auditable.

Inputs
------
- ``annotations/instances_val.json``                    — global 153-class COCO val
- ``texts/class_texts_global.json``                     — global prompts, name-aligned
- ``data/hierarchy/rs153_class_hierarchy_v3_2level.json`` — hierarchy graph

Outputs (per source S that has ≥1 testable ancestor)
----------------------------------------------------
- ``annotations/instances_val_<S>_hier.json``
- ``texts/class_texts_<S>_hier.json``
- ``annotations/hier_eval_report.json`` (single shared report)

Usage
-----
On the remote machine::

    python tools/build_track_b.py --dry-run
    python tools/build_track_b.py --levels hier
    python tools/build_track_b.py --sources DIOR FAIR1M --levels hier
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except AttributeError:
        pass


DEFAULT_DATA_ROOT = Path("data/rs153")
DEFAULT_HIERARCHY = Path("data/hierarchy/rs153_class_hierarchy_v3_2level.json")

# Sources for which we expect a held-out val.  The script
# auto-skips any that have 0 images in the global ann or 0 testable ancestors.
DEFAULT_SOURCES = (
    "DIOR", "DOTA_v2.0", "SODA-A", "WHU_Buildings",            # always held-out
    "FAIR1M", "HRSC2016", "ShipRSImageNet", "SIMD",            
)


# ── helpers ────────────────────────────────────────────────────────────

def _norm(s: str) -> str:
    """Normalize class names so hierarchy lookup is case/punctuation-tolerant.

    Normalize RS153 source labels.
      * R3 (highest priority): ``w/``  -> ``with``  (e.g. ``Truck w/Box``)
      * R2:                    ``/``   -> ``or``    (e.g. ``Hut/Tent``)
      * lowercase + collapse ``_``/``-``/multi-space.
    """
    s = str(s).strip().lower()
    s = s.replace("w/", " with ")        # R3 must run before R2
    s = s.replace("/", " or ")           # R2
    s = s.replace("_", " ").replace("-", " ")
    return " ".join(s.split())


def load_hierarchy(path: Path) -> Dict[str, Optional[str]]:
    """Return a dict: normalized_name -> normalized_parent_name (or None)."""
    h = json.loads(path.read_text(encoding="utf-8"))
    parents: Dict[str, Optional[str]] = {}
    for name, node in h.get("nodes", {}).items():
        p = node.get("parent")
        parents[_norm(name)] = _norm(p) if p else None
    return parents


def ancestors_of(cls: str, parents: Dict[str, Optional[str]]) -> List[str]:
    """Return the strict ancestor chain of ``cls`` (closest first), excluding self.

    Cycle-safe: stops if a parent loop is detected.
    """
    chain: List[str] = []
    cur = _norm(cls)
    seen = {cur}
    while True:
        nxt = parents.get(cur)
        if not nxt or nxt in seen:
            break
        chain.append(nxt)
        seen.add(nxt)
        cur = nxt
    return chain


def name_to_prompt_map(
        global_categories: Sequence[dict],
        global_texts: Sequence[Sequence[str]]) -> Dict[str, List[str]]:
    """Build ``normalized_name -> prompt_list`` from global ann + global texts.

    The two are aligned by index (index 0 of ``global_texts`` ↔ category id 1
    in the global ann, both sourced from ``cfg['names']`` order).  We re-key by
    name to be robust to id renumbering in filtered files.
    """
    if len(global_categories) != len(global_texts):
        raise ValueError(
            f"global ann cats ({len(global_categories)}) != global texts "
            f"({len(global_texts)}); cannot align.")
    return {
        _norm(cat["name"]): list(global_texts[idx])
        for idx, cat in enumerate(global_categories)
    }


def fallback_prompt(name: str) -> List[str]:
    """Construct a default prompt for an ancestor that's not in global_texts.

    Mirrors the global template style ``"a remote sensing image of a <name>"``.
    """
    article = "an" if name[:1] in "aeiou" else "a"
    return [f"a remote sensing image of {article} {name}"]


# ── core ───────────────────────────────────────────────────────────────

def derive_track_b_for_source(
        src_name: str,
        global_ann: dict,
        parents: Dict[str, Optional[str]],
        prompt_lookup: Dict[str, List[str]],
        depth_filter: Optional[set] = None) -> Optional[dict]:
    """Build the Track B COCO + prompts payload for source ``src_name``.

    Returns ``None`` if S has 0 images or 0 testable ancestors.

    ``depth_filter``: optional set of lift depths to keep.  ``None`` (default)
    keeps every strict ancestor regardless of depth (legacy behavior, used by
    ``_hier``).  Pass e.g. ``{1}`` to only emit edges where the ancestor is
    the leaf's *direct* parent (used by ``_hier_lvl1``).  The ``skip-anc-is-
    atomic`` and ``leaf-in-hierarchy`` gates still apply.
    """
    src_images = [
        im for im in global_ann["images"] if im.get("source") == src_name
    ]
    if not src_images:
        return None

    src_image_ids = {im["id"] for im in src_images}

    # cat_id (1-indexed) -> normalized name + display name from global ann
    cat_id_to_norm = {
        c["id"]: _norm(c["name"]) for c in global_ann["categories"]
    }
    cat_id_to_display = {
        c["id"]: c["name"] for c in global_ann["categories"]
    }

    # First pass: collect S's atomic class set (all leaf names with ≥1 box in S).
    # This drives the "skip ancestors that are also atomic in S" rule below.
    s_atomic_set = set()
    for ann in global_ann["annotations"]:
        if ann["image_id"] not in src_image_ids:
            continue
        leaf_norm = cat_id_to_norm.get(ann["category_id"])
        if leaf_norm is not None:
            s_atomic_set.add(leaf_norm)

    # Second pass: walk every atomic ann in S; collect (ancestor, ann) edges.
    # Skip any ancestor that's itself in s_atomic_set — those are Track A
    # territory and including them in Track B GT would mis-score correct
    # atomic-ancestor predictions as FP (see module docstring for the
    # bridge/overpass example).
    edges: List[Tuple[str, dict, int]] = []  # (ancestor_norm, ann_ref, depth)
    leaves_per_ancestor: Dict[str, set] = defaultdict(set)
    boxes_per_ancestor: Dict[str, int] = Counter()
    edges_skipped_unknown_class = 0
    edges_skipped_anc_is_atomic = 0
    leaves_unknown = set()
    # Leaves that ARE in the hierarchy but whose ancestor chain is empty
    # (e.g. family-root nodes like ``building`` with no defined parent).
    # Distinguished from ``leaves_unknown`` for accurate audit-only reasons.
    leaves_with_no_ancestors = set()
    skipped_atomic_ancestors_with_signal: Dict[str, int] = Counter()

    for ann in global_ann["annotations"]:
        if ann["image_id"] not in src_image_ids:
            continue
        leaf_norm = cat_id_to_norm.get(ann["category_id"])
        if leaf_norm is None:
            edges_skipped_unknown_class += 1
            continue
        if leaf_norm not in parents:
            # Class is in the ann but not in the hierarchy graph.  We tolerate
            # this — it just means the leaf has no ancestors to lift to.
            leaves_unknown.add(leaf_norm)
            continue
        chain = ancestors_of(leaf_norm, parents)
        if not chain:
            # Leaf is in the hierarchy but is itself a family-root with no
            # parent edges (e.g. ``building``).  Nothing to lift to.
            leaves_with_no_ancestors.add(leaf_norm)
            continue
        for depth, anc_norm in enumerate(chain, start=1):
            if anc_norm in s_atomic_set:
                # Ancestor is also atomic in S → Track A handles it.  Don't
                # build a Track B edge.  Record it for the audit report.
                skipped_atomic_ancestors_with_signal[anc_norm] += 1
                edges_skipped_anc_is_atomic += 1
                continue
            if depth_filter is not None and depth not in depth_filter:
                # Per-level filter: skip edges whose lift distance isn't in
                # the requested set.  Does not affect ``s_atomic_set`` (which
                # is computed before any filter), so per-level outputs still
                # honor the disjoint-from-Track-A invariant.
                continue
            edges.append((anc_norm, ann, depth))
            leaves_per_ancestor[anc_norm].add(leaf_norm)
            boxes_per_ancestor[anc_norm] += 1

    if not edges:
        # No testable ancestor for S.  Build a precise multi-tag reason from
        # the per-leaf signals so the audit report explains WHY (not all 0-
        # prompt sources are 0-prompt for the same reason).
        reasons: List[str] = []
        if not s_atomic_set:
            reasons.append("no_atomic_signal")
        if edges_skipped_anc_is_atomic > 0:
            reasons.append("all_ancestors_are_atomic")
        if leaves_unknown:
            reasons.append("leaves_not_in_hierarchy")
        if leaves_with_no_ancestors:
            reasons.append("leaves_are_family_roots")
        audit_only_reason = "+".join(reasons) if reasons else "unknown"

        # Sentinel summary; caller will detect via n_testable_ancestors == 0.
        return {
            "coco": None,
            "prompts": None,
            "summary": {
                "source": src_name,
                "semantics": "proper-descendant + disjoint-from-track-a",
                "n_images": len(src_images),
                "n_atomic_classes_seen": len(s_atomic_set),
                "n_testable_ancestors": 0,
                "n_track_b_annotations": 0,
                "audit_only_reason": audit_only_reason,
                "ancestors": [],
                "leaves_not_in_hierarchy": sorted(leaves_unknown),
                "leaves_are_family_roots": sorted(leaves_with_no_ancestors),
                "ancestors_missing_prompt": [],
                "edges_skipped_unknown_class": edges_skipped_unknown_class,
                "edges_skipped_anc_is_atomic": edges_skipped_anc_is_atomic,
                "atomic_ancestors_with_descendant_signal": [
                    {
                        "name": (cat_id_to_display.get(
                            next((c["id"]
                                  for c in global_ann["categories"]
                                  if _norm(c["name"]) == a), -1),
                            a)),
                        "n_skipped_edges": int(c),
                    }
                    for a, c in sorted(
                        skipped_atomic_ancestors_with_signal.items(),
                        key=lambda kv: -kv[1],
                    )
                ],
            },
        }

    # Testable ancestors: any ancestor that survived BOTH gates
    # (has signal, AND is not in s_atomic_set).  Sorted for determinism.
    testable_ancestors = sorted(boxes_per_ancestor.keys())

    # Prefer the global ann's display casing for the ancestor name when the
    # ancestor is itself a category in the global ann.  Otherwise use the
    # normalized name as-is (the hierarchy file already uses lowercase).
    norm_to_display = {
        _norm(c["name"]): c["name"] for c in global_ann["categories"]
    }

    new_categories: List[dict] = []
    new_prompts: List[List[str]] = []
    anc_to_new_cat_id: Dict[str, int] = {}
    missing_prompt: List[str] = []

    for new_idx, anc in enumerate(testable_ancestors):
        new_cat_id = new_idx + 1
        anc_to_new_cat_id[anc] = new_cat_id
        new_categories.append({
            "id": new_cat_id,
            "name": norm_to_display.get(anc, anc),
        })
        prompt = prompt_lookup.get(anc)
        if prompt is None:
            missing_prompt.append(anc)
            prompt = fallback_prompt(anc)
        new_prompts.append(list(prompt))

    # Re-emit images in COCO format, preserving original ids so predictions
    # produced under matching image ids align across Track A and Track B.
    new_images = [
        {
            "id": im["id"],
            "file_name": im["file_name"],
            "width": im["width"],
            "height": im["height"],
            "source": im.get("source", src_name),
        }
        for im in src_images
    ]

    # Emit one annotation per (box, ancestor) edge.  ``id`` must be unique
    # across the file; ``image_id`` matches the original; ``category_id`` is
    # the new ancestor cat id.
    new_annotations: List[dict] = []
    next_ann_id = 1
    for anc_norm, ann, depth in edges:
        bbox = ann["bbox"]
        new_annotations.append({
            "id": next_ann_id,
            "image_id": ann["image_id"],
            "category_id": anc_to_new_cat_id[anc_norm],
            "bbox": list(bbox),
            "area": ann.get("area",
                            float(bbox[2]) * float(bbox[3]) if len(bbox) >= 4
                            else 0.0),
            "iscrowd": int(ann.get("iscrowd", 0)),
            "segmentation": ann.get("segmentation", []),
            # Provenance metadata, useful for debugging / Track C aggregation.
            "_hier_source_ann_id": ann["id"],
            "_hier_source_cat_id": ann["category_id"],
            "_hier_depth": depth,
        })
        next_ann_id += 1

    coco = {
        "images": new_images,
        "annotations": new_annotations,
        "categories": new_categories,
    }

    summary = {
        "source": src_name,
        "semantics": "proper-descendant + disjoint-from-track-a",
        "n_images": len(new_images),
        "n_atomic_classes_seen": len(s_atomic_set),
        "n_testable_ancestors": len(testable_ancestors),
        "n_track_b_annotations": len(new_annotations),
        "ancestors": [
            {
                "name": norm_to_display.get(anc, anc),
                "n_boxes": int(boxes_per_ancestor[anc]),
                "n_distinct_leaves": len(leaves_per_ancestor[anc]),
                "leaves": sorted(leaves_per_ancestor[anc]),
                # Full CLIP prompt actually written to class_texts_<S>_hier.json
                # — exposed in summary so dry-run can show users the exact
                # string the model will see (vs the short category name).
                "prompt": list(new_prompts[i]),
            }
            for i, anc in enumerate(testable_ancestors)
        ],
        "leaves_not_in_hierarchy": sorted(leaves_unknown),
        "ancestors_missing_prompt": missing_prompt,
        "edges_skipped_unknown_class": edges_skipped_unknown_class,
        # Audit: ancestors that WOULD have had Track B signal but were skipped
        # because they are also atomic in S (Track A territory).  Inspect this
        # to confirm the disjoint-prompt invariant is doing what you expect.
        "edges_skipped_anc_is_atomic": edges_skipped_anc_is_atomic,
        "atomic_ancestors_with_descendant_signal": [
            {
                "name": norm_to_display.get(a, a),
                "n_skipped_edges": int(c),
            }
            for a, c in sorted(
                skipped_atomic_ancestors_with_signal.items(),
                key=lambda kv: -kv[1],
            )
        ],
    }

    return {
        "coco": coco,
        "prompts": new_prompts,
        "summary": summary,
    }


# ── IO / CLI ───────────────────────────────────────────────────────────

# ── Per-level Track B definitions ──────────────────────────────────────
# Each entry maps a track-suffix to a depth filter:
#   - "hier":         all depths (formal Track B anchor)
#   - "hier_lvl1":    direct parent only (depth == 1)
#   - "hier_lvl2":    grandparent only (depth == 2)
#   - "hier_lvl3plus":depth >= 3 (long-range lift, e.g. oil tanker -> ship)
# Max hierarchy depth in v2 graph: 5 (oil tanker -> liquid cargo ship ->
# cargo -> merchant -> ship), so {3,4,5,6,7,8} comfortably covers 3+.
LEVEL_DEFS = {
    "hier":          None,                              # all depths (legacy)
    "hier_lvl1":     {1},
    "hier_lvl2":     {2},
    "hier_lvl3plus": {3, 4, 5, 6, 7, 8, 9, 10},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                   help="Merged RS153 dataset root.")
    p.add_argument("--global-ann", default="annotations/instances_val.json",
                   help="Global COCO val ann (153 cats), relative to data-root.")
    p.add_argument("--global-texts", default="texts/class_texts_global.json",
                   help="Global prompt list, relative to data-root.")
    p.add_argument("--hierarchy", type=Path, default=DEFAULT_HIERARCHY,
                   help="Hierarchy graph JSON (RS153 v3 by default).")
    p.add_argument("--sources", nargs="+", default=list(DEFAULT_SOURCES),
                   help="Sources to process; auto-skip those with no images.")
    p.add_argument("--levels", nargs="+", default=list(LEVEL_DEFS.keys()),
                   choices=list(LEVEL_DEFS.keys()),
                   help="Which Track B variants to build (default: all 4).")
    p.add_argument("--ann-out-tpl",
                   default="annotations/instances_val_{src}_{level}.json",
                   help="Track B GT output template, relative to data-root. "
                        "Must contain {src} and {level} placeholders. "
                        "{level} is one of: hier, hier_lvl1, hier_lvl2, "
                        "hier_lvl3plus.")
    p.add_argument("--prompts-out-tpl",
                   default="texts/class_texts_{src}_{level}.json",
                   help="Track B prompts output template, relative to data-root.")
    p.add_argument("--report-out",
                   default="annotations/hier_eval_report.json",
                   help="Combined per-source-per-level report path, "
                        "relative to data-root.")
    p.add_argument("--dry-run", action="store_true",
                   help="Compute and print stats but do not write files.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.data_root)

    print("=" * 72)
    print("make_hierarchy_eval — proper-descendant Track B builder")
    print("=" * 72)
    print(f"  data root: {root}")
    print(f"  hierarchy: {args.hierarchy}")
    print(f"  sources:   {', '.join(args.sources)}")
    if args.dry_run:
        print("  *** DRY RUN — no files will be written ***")
    print()

    parents = load_hierarchy(args.hierarchy)
    print(f"  hierarchy: {len(parents)} nodes loaded")

    global_ann = json.loads(
        (root / args.global_ann).read_text(encoding="utf-8"))
    global_texts = json.loads(
        (root / args.global_texts).read_text(encoding="utf-8"))
    print(f"  global ann: {len(global_ann['images'])} images, "
          f"{len(global_ann['annotations'])} anns, "
          f"{len(global_ann['categories'])} cats")

    prompt_lookup = name_to_prompt_map(global_ann["categories"], global_texts)
    print(f"  prompt lookup: {len(prompt_lookup)} entries")
    print()

    summaries: List[dict] = []  # list of {source, level, **summary}
    written_files: List[str] = []
    for src in args.sources:
        # Quick image-existence pre-check so we print one [skip] per source
        # (not 4x once per level) when the source isn't in the val set.
        n_src_images = sum(1 for im in global_ann["images"]
                           if im.get("source") == src)
        if n_src_images == 0:
            print(f"  [skip] {src}: 0 images (source not in val set)")
            continue

        print(f"\n  ── source: {src} ({n_src_images} images) ──")
        for level in args.levels:
            depth_filter = LEVEL_DEFS[level]
            result = derive_track_b_for_source(
                src, global_ann, parents, prompt_lookup,
                depth_filter=depth_filter)
            if result is None:
                # Image pre-check passed but derive returned None → shouldn't
                # happen with current logic, but be defensive.
                print(f"    [{level}] unexpected None; skipping.")
                continue

            s = result["summary"]
            s["level"] = level
            s["depth_filter"] = (
                sorted(depth_filter) if depth_filter is not None else "all")
            summaries.append(s)

            zero_prompts = (s["n_testable_ancestors"] == 0)
            tag = "audit-only" if zero_prompts else level
            reason_str = (f", reason={s['audit_only_reason']}"
                          if zero_prompts and s.get("audit_only_reason")
                          else "")
            print(f"    [{tag}] depth_filter={s['depth_filter']!s:<14s} "
                  f"prompts={s['n_testable_ancestors']:<3d} "
                  f"anns={s['n_track_b_annotations']:<6d} "
                  f"skipped_atomic_edges={s['edges_skipped_anc_is_atomic']}"
                  f"{reason_str}")
            if s["leaves_not_in_hierarchy"] and level == "hier":
                # Same for all levels; only print once (under the legacy
                # "hier" level) to reduce noise.
                print(f"        leaves outside hierarchy: "
                      f"{s['leaves_not_in_hierarchy'][:5]} "
                      f"(+{max(0, len(s['leaves_not_in_hierarchy']) - 5)})")
            if s.get("leaves_are_family_roots") and level == "hier":
                print(f"        leaves are family-roots (no ancestors): "
                      f"{s['leaves_are_family_roots'][:5]} "
                      f"(+{max(0, len(s['leaves_are_family_roots']) - 5)})")
            if s["ancestors_missing_prompt"]:
                print(f"        ancestors w/o global prompt (using fallback): "
                      f"{s['ancestors_missing_prompt']}")
            # Show first few testable ancestors per level
            preview = s["ancestors"][:6]
            for entry in preview:
                print(f"          - {entry['name']:<22s} "
                      f"boxes={entry['n_boxes']:<5d} "
                      f"leaves={entry['n_distinct_leaves']:<3d} "
                      f"({', '.join(entry['leaves'][:4])}"
                      f"{' …' if len(entry['leaves']) > 4 else ''})")

            # Stale-file purge: per-(src, level) pair.
            ann_out = root / args.ann_out_tpl.format(src=src, level=level)
            prompts_out = root / args.prompts_out_tpl.format(
                src=src, level=level)
            if zero_prompts:
                continue
            if args.dry_run:
                continue

            for p in (ann_out, prompts_out):
                if p.exists():
                    raise FileExistsError(
                        f"{p} exists; choose a fresh output directory.")

            ann_out.parent.mkdir(parents=True, exist_ok=True)
            prompts_out.parent.mkdir(parents=True, exist_ok=True)
            ann_out.write_text(
                json.dumps(result["coco"], ensure_ascii=False),
                encoding="utf-8")
            prompts_out.write_text(
                json.dumps(result["prompts"], ensure_ascii=False, indent=2)
                + "\n",
                encoding="utf-8")
            written_files.extend([str(ann_out), str(prompts_out)])
            print(f"        -> {ann_out.name}")
            print(f"        -> {prompts_out.name}")

    print()
    print("=" * 72)
    n_with_prompts = sum(1 for s in summaries if s["n_testable_ancestors"] > 0)
    audit_only_summaries = [s for s in summaries
                            if s["n_testable_ancestors"] == 0]
    n_audit_only = len(audit_only_summaries)
    n_total = len(summaries)  # = n_sources * n_levels
    print(f"Done. {n_with_prompts}/{n_total} (source, level) entries have "
          f"Track B prompts; {n_audit_only} audit-only; "
          f"wrote {len(written_files)} files.")
    if audit_only_summaries:
        print("  audit-only (source, level) by reason:")
        for s in audit_only_summaries:
            reason = s.get("audit_only_reason", "unknown")
            print(f"    - {s['source']:<20s} {s.get('level', '?'):<14s} "
                  f"reason={reason}")
    print("=" * 72)

    if not args.dry_run and summaries:
        report_path = root / args.report_out
        report_path.parent.mkdir(parents=True, exist_ok=True)
        if report_path.exists():
            raise FileExistsError(report_path)
        report_path.write_text(
            json.dumps(
                {
                    "semantics": "proper-descendant + disjoint-from-track-a",
                    "level_defs": {
                        k: (sorted(v) if v is not None else "all")
                        for k, v in LEVEL_DEFS.items()
                    },
                    "levels_built": list(args.levels),
                    "entries_processed": [
                        {"source": s["source"], "level": s["level"]}
                        for s in summaries
                    ],
                    "entries_with_prompts": [
                        {"source": s["source"], "level": s["level"]}
                        for s in summaries
                        if s["n_testable_ancestors"] > 0
                    ],
                    "entries_audit_only": [
                        {
                            "source": s["source"],
                            "level": s["level"],
                            "reason": s.get("audit_only_reason", "unknown"),
                        }
                        for s in audit_only_summaries
                    ],
                    "per_entry": summaries,
                },
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        print(f"Combined report: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
