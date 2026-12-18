# Copyright (c) 2026.
"""Hierarchy-aware text/prompt loader for WeDetect (E2 H1/V5a).

Drop-in replacement for ``wedetect.datasets.transformers.RandomLoadText``
that filters per-image negative prompts by:

  * **H1**: never sample the positive class's hierarchy ancestors or
    descendants as a negative.
  * **V5a hierarchy_auto_exempt**: when the per-image *source* labels
    BOTH endpoints of an ancestor/descendant pair (e.g. FAIR1M labels
    both ``small_vehicle`` and ``small_car``), keep the pair eligible as
    a negative -- the source's protocol already treats the two as
    mutually exclusive instances.
  * **Alias guard** (``rs153_alias_conflicts_v2.json``): block hand-curated
    alias siblings from negative pools (e.g. ``car`` vs ``small_car``)
    with the same ``hard_rule_auto_exempt`` policy.
  * Source-aware hard / source-local / global pool draws, mirroring
    YOLO-World ``GranularityAwareLoadText`` semantics.
  * Optional source-risk exclusions: classes known to be frequently present
    but incompletely labeled in a source are removed from negative pools, while
    remaining valid positives when they are annotated in the current image.

E2 mainline does **NOT** enable E6/hierarchical -- this transform only changes
the **negative pool**. Positives are NOT expanded to ancestors, GT
boxes are NOT duplicated, and the assigner (``BatchTaskAlignedAssigner``)
sees byte-identical inputs to baseline.

Per-image side channel for E6 readiness::

    results['local_to_global']  -- np.int64 array of shape (K,)
                                   where slot k holds the canonical
                                   RS-153 id (0..152) of the prompt at
                                   slot k, or -1 for padding slots.

The collation path (``yolow_collate``) and head plumbing
(``YOLOWDetDataPreprocessor`` -> ``WeDetectHierHead``) are already wired
to forward ``local_to_global`` end-to-end. E2 simply produces it; if
E6/hierarchical is later enabled by switching ``train_cfg.assigner.type`` to
``PathMPAssigner``, the pipeline turns hierarchy-aware in-place
without any further data-side changes.
"""
from __future__ import annotations

import json
import logging
import os
import random
import re
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from mmdet.registry import TRANSFORMS
from mmengine.logging import print_log


# ---------------------------------------------------------------------------
# Name normalisation -- MUST stay in sync with
# ``wedetect.models.assigner.hier_soft_assigner._norm_key`` and
# Order of replacements matters: 'w/' -> 'with' before '/' -> 'or'.
# ---------------------------------------------------------------------------

def _norm_key(s: str) -> str:
    s = str(s).strip().lower()
    s = s.replace('w/', ' with ')
    s = s.replace('/', ' or ')
    s = s.replace('_', ' ').replace('-', ' ')
    return ' '.join(s.split())


# ---------------------------------------------------------------------------
# Prompt-chain regex (copied verbatim from _compare_prompts_vs_hierarchy.py
# and hier_soft_assigner._PROMPT_CHAIN_RE so a single canonical reverse
# lookup is used everywhere).
# ---------------------------------------------------------------------------

_PROMPT_CHAIN_RE = re.compile(
    r'^a remote sensing image of (?:an?\s+)?(.+?)'
    r'(?:,\s*belonging to\s+(.+))?$')


def _parse_prompt_self(prompt: str) -> Optional[str]:
    m = _PROMPT_CHAIN_RE.match(prompt)
    if not m:
        return None
    return m.group(1).strip()


# ---------------------------------------------------------------------------
# Resource loaders.
# ---------------------------------------------------------------------------

def _load_canonical_id_to_norm(canonical_text_path: str,
                               hier_norm_set: Set[str]) -> List[str]:
    """canonical_id (0..152) -> normalised hierarchy key.

    Parses the FIRST prompt of each entry in
    ``rs153_global_class_texts.json`` (long-sentence format such as
    "a remote sensing image of a boeing787, belonging to an airplane")
    and matches the self-string against the V3 hierarchy node set via
    ``_norm_key``. Fails fast if any of the 153 prompts cannot be matched.
    """
    canonical = json.load(open(canonical_text_path, 'r', encoding='utf-8'))
    if len(canonical) != 153:
        raise ValueError(
            f'canonical_text_path={canonical_text_path!r} has '
            f'{len(canonical)} entries, expected 153.')
    out: List[str] = []
    unmatched: List[Tuple[int, str]] = []
    for i, prompts in enumerate(canonical):
        if not prompts:
            raise ValueError(f'canonical entry {i} is empty.')
        self_str = _parse_prompt_self(prompts[0])
        if self_str is None:
            raise ValueError(
                f'cannot parse canonical prompt {i!r}: {prompts[0]!r}')
        n = _norm_key(self_str)
        if n not in hier_norm_set:
            unmatched.append((i, n))
        out.append(n)
    if unmatched:
        msg = ('HierarchyAwareLoadText: canonical_id -> hierarchy node '
               f'reverse lookup failed for {len(unmatched)} class(es). '
               f'First few: {unmatched[:5]}.')
        raise ValueError(msg)
    return out


def _build_anc_desc_per_node(
        nodes: Dict[str, dict]) -> Tuple[Dict[str, Set[str]],
                                         Dict[str, Set[str]]]:
    """Compute (ancestors, descendants) per hierarchy node, in normalised form.

    V3 hierarchy stores ``parent`` / ``grandparent`` explicitly so we
    don't need a recursive walk -- direct field reads suffice.
    """
    norm_of = {k: _norm_key(k) for k in nodes.keys()}
    ancestors: Dict[str, Set[str]] = defaultdict(set)
    for k, node in nodes.items():
        for field in ('parent', 'grandparent'):
            anc = node.get(field)
            if anc is None:
                continue
            ancestors[norm_of[k]].add(_norm_key(anc))

    descendants: Dict[str, Set[str]] = defaultdict(set)
    for child_norm, anc_set in ancestors.items():
        for anc_norm in anc_set:
            descendants[anc_norm].add(child_norm)
    return dict(ancestors), dict(descendants)


def _load_alias_pairs(
        alias_conflicts_path: str) -> Dict[str, List[Tuple[str, Set[str], bool]]]:
    """Symmetrised alias-conflict pairs.

    Returns ``norm_class -> [(other_norm, exclude_sources_set,
    hard_rule_auto_exempt), ...]``.

    Per the JSON schema (``activation_policy.evaluation_order``):
        blocked = pair_in_alias
                  && !source_labels_both(pair, source)
                  && !(source in pair.exclude_sources)

    The ``hard_rule_auto_exempt`` flag carries the per-pair instruction
    so the transform can run the auto-exempt check at runtime.
    """
    conf = json.load(open(alias_conflicts_path, 'r', encoding='utf-8'))
    out: Dict[str, List[Tuple[str, Set[str], bool]]] = defaultdict(list)
    rules = conf.get('rules', [])
    symmetric = bool(conf.get('symmetric', True))
    for rule in rules:
        a = _norm_key(rule['class'])
        excl_src = set(rule.get('exclude_sources', []))
        # Auto-exempt is governed globally; per-rule there is no opt-out
        # in the v2 schema, so we always honour it.
        for b_raw in rule.get('blocks', []):
            b = _norm_key(b_raw)
            out[a].append((b, set(excl_src), True))
            if symmetric:
                out[b].append((a, set(excl_src), True))
    return dict(out)


def _load_hard_neg(hard_neg_path: str) -> Dict[str, Set[str]]:
    """Curated hard negatives. Returns ``norm_class -> {norm_other, ...}``."""
    raw = json.load(open(hard_neg_path, 'r', encoding='utf-8'))
    out: Dict[str, Set[str]] = {}
    for k, vs in raw.items():
        out[_norm_key(k)] = {_norm_key(v) for v in (vs or [])}
    return out


def _load_source_class_sets(
        source_meta_path: str) -> Dict[str, Set[str]]:
    """Return ``source -> {norm_class_in_source.class_list}``."""
    meta = json.load(open(source_meta_path, 'r', encoding='utf-8'))
    out: Dict[str, Set[str]] = {}
    for src, info in meta.items():
        cls_list = info.get('class_list', [])
        out[src] = {_norm_key(c) for c in cls_list}
    return out


# ---------------------------------------------------------------------------
# Transform.
# ---------------------------------------------------------------------------

@TRANSFORMS.register_module()
class HierarchyAwareLoadText:
    """Hierarchy-aware random text loader for WeDetect (E2 H1/V5a).

    Args:
        canonical_text_path (str): Path to ``rs153_global_class_texts.json``
            (153 entries, used to recover the canonical_id -> hierarchy
            node mapping at __init__ time).
        hierarchy_path (str): Path to V3 2-level hierarchy JSON.
        alias_conflicts_path (Optional[str]): Path to
            ``rs153_alias_conflicts_v2.json``. Disable alias guarding by
            passing ``None``.
        hard_neg_path (Optional[str]): Path to ``rs153_hard_neg_v2.json``.
            Disable curated hard negatives by passing ``None`` (then
            ``max_hard_neg`` is forced to 0).
        source_meta_path (Optional[str]): Path to
            ``rs153_source_meta.json``. When provided, source-local
            hard negatives are sampled and V5a auto-exempt is computed.
            When ``None``, source-local pool is empty and auto-exempt
            never fires.
        prompt_format (str): Format string applied to the chosen prompt
            (default ``'{}'``).
        num_neg_samples (Tuple[int, int]): Inclusive range for the random
            negative count per image. Effective count is clamped to the
            available pool size. Default ``(80, 80)``.
        max_num_samples (int): Per-image total prompt slot count K
            (positives + negatives). Default 80.
        max_hard_neg (int): Cap on negatives drawn from the curated
            hard-neg dictionary.
        max_source_neg (int): Cap on negatives drawn from the
            source-local class_list pool.
        hierarchy_auto_exempt (bool): V5a switch. When ``True`` and a
            source labels BOTH endpoints of an ancestor/descendant pair,
            the pair is NOT added to the ignore set. Default ``True``.
        padding_to_max (bool): Pad ``texts`` to ``max_num_samples`` with
            ``padding_value`` (and ``local_to_global`` to ``(K,)`` with
            -1). Default ``True``.
        padding_value (str): Padding string for empty prompt slots.
        parent_positive_inject (bool): S4 switch. When ``True``, add each
            GT class's hierarchy ancestors to the sampled prompt slots so
            hierarchical can write soft parent targets. This does not duplicate GT
            boxes and does not change GT labels except for the usual local
            prompt remap.
        parent_positive_max_depth (int): Max ancestor depth injected by S4.
            ``1`` injects direct parents only; ``2`` also injects
            grandparents.
        sibling_negative_inject (bool): S5 switch. When ``True``, source-safe
            sibling classes are injected into the negative prompt pool before
            source-local/global random negatives.
        max_sibling_neg (int): Max number of S5 sibling negatives per image.
        sibling_negative_mode (str): ``'strict'`` keeps only siblings listed
            by the current source protocol; ``'all'`` disables source
            filtering. Use ``'strict'`` for multi-source RS training.
        negative_exclude_names (Sequence[str]): Canonical class names excluded
            from all negative pools. The exclusion is applied after positive
            and ignore resolution, so annotated classes remain positive.
        source_negative_exclude_names (Dict[str, Sequence[str]]): Additional
            source-specific negative exclusions for partial-label risks.
        descendant_positive_inject (bool): E4 switch. When ``True``, add
            descendant prompts for coarse GT classes and mark those slots with
            ``local_descendant_weights`` so the assigner can write weak
            coarse-to-descendant targets.
        descendant_positive_max_depth (int): Max descendant depth injected by
            E4.
        max_descendant_pos_per_gt (int): Per-GT cap for E4 descendant slots.
        descendant_positive_total_weight (float): Total weak-positive mass
            assigned across sampled descendants of one coarse GT.
        descendant_positive_mode (str): ``'coarse_only'`` excludes descendants
            that the current source labels explicitly; ``'all'`` does not.
        text_path (Optional[str]): Optional fallback prompt JSON used
            when ``results`` does not carry ``'texts'``. Mirrors
            ``RandomLoadText`` API.

    Side effects on ``results``:
        * ``results['texts']``: List[str] of length ``max_num_samples``
          (when ``padding_to_max=True``) where the first
          ``len(positives) + len(negatives)`` entries are sampled from
          ``class_texts`` and the tail is ``padding_value``.
        * ``results['gt_bboxes_labels']`` (or ``gt_labels``): remapped
          to per-image local ids in ``[0, K)``.
        * ``results['gt_bboxes']``, ``results['gt_ignore_flags']``,
          ``results['instances']``: filtered to keep only sampled labels
          (matches ``RandomLoadText``).
        * ``results['local_to_global']``: ``np.ndarray`` of shape
          ``(max_num_samples,)``, dtype ``int64``, with -1 padding.
        * ``results['neg_sampling_stats']`` (debug, optional): per-image
          counters for ``ignore_size``, ``hard_pool``, ``source_pool``,
          ``global_pool``, ``num_pos``.
    """

    def __init__(self,
                 canonical_text_path: str,
                 hierarchy_path: str,
                 alias_conflicts_path: Optional[str] = None,
                 hard_neg_path: Optional[str] = None,
                 source_meta_path: Optional[str] = None,
                 prompt_format: str = '{}',
                 num_neg_samples: Tuple[int, int] = (80, 80),
                 max_num_samples: int = 80,
                 max_hard_neg: int = 8,
                 max_source_neg: int = 4,
                 hierarchy_auto_exempt: bool = True,
                 padding_to_max: bool = True,
                 padding_value: str = '',
                 parent_positive_inject: bool = False,
                 parent_positive_max_depth: int = 1,
                 sibling_negative_inject: bool = False,
                 max_sibling_neg: int = 8,
                 sibling_negative_mode: str = 'strict',
                 negative_exclude_names: Optional[Sequence[str]] = None,
                 source_negative_exclude_names: Optional[
                     Dict[str, Sequence[str]]] = None,
                 descendant_positive_inject: bool = False,
                 descendant_positive_max_depth: int = 1,
                 max_descendant_pos_per_gt: int = 6,
                 descendant_positive_total_weight: float = 0.3,
                 descendant_positive_mode: str = 'coarse_only',
                 text_path: Optional[str] = None,
                 record_stats: bool = False) -> None:
        self.canonical_text_path = canonical_text_path
        self.hierarchy_path = hierarchy_path
        self.alias_conflicts_path = alias_conflicts_path
        self.hard_neg_path = hard_neg_path
        self.source_meta_path = source_meta_path
        self.prompt_format = prompt_format
        self.num_neg_samples = tuple(num_neg_samples)
        self.max_num_samples = int(max_num_samples)
        self.max_hard_neg = int(max_hard_neg) if hard_neg_path else 0
        self.max_source_neg = int(max_source_neg) if source_meta_path else 0
        self.hierarchy_auto_exempt = bool(hierarchy_auto_exempt)
        self.padding_to_max = bool(padding_to_max)
        self.padding_value = padding_value
        self.parent_positive_inject = bool(parent_positive_inject)
        self.parent_positive_max_depth = int(parent_positive_max_depth)
        self.sibling_negative_inject = bool(sibling_negative_inject)
        self.max_sibling_neg = int(max_sibling_neg)
        if sibling_negative_mode not in ('strict', 'all'):
            raise ValueError(
                "sibling_negative_mode must be 'strict' or 'all', got "
                f'{sibling_negative_mode!r}.')
        self.sibling_negative_mode = sibling_negative_mode
        self.negative_exclude_names = list(negative_exclude_names or [])
        self.source_negative_exclude_names = {
            str(k): list(v or [])
            for k, v in (source_negative_exclude_names or {}).items()
        }
        self.descendant_positive_inject = bool(descendant_positive_inject)
        self.descendant_positive_max_depth = int(
            descendant_positive_max_depth)
        self.max_descendant_pos_per_gt = int(max_descendant_pos_per_gt)
        self.descendant_positive_total_weight = float(
            descendant_positive_total_weight)
        if descendant_positive_mode not in ('coarse_only', 'all'):
            raise ValueError(
                "descendant_positive_mode must be 'coarse_only' or 'all', "
                f'got {descendant_positive_mode!r}.')
        self.descendant_positive_mode = descendant_positive_mode
        self.record_stats = bool(record_stats)

        if text_path is not None:
            with open(text_path, 'r', encoding='utf-8') as f:
                self.class_texts = json.load(f)
        else:
            self.class_texts = None

        self._build_tables()

    # ------------------------------------------------------------------
    # Table construction (one-shot at __init__ time).
    # ------------------------------------------------------------------

    def _build_tables(self) -> None:
        hier = json.load(open(self.hierarchy_path, 'r', encoding='utf-8'))
        nodes: Dict[str, dict] = hier.get('nodes', {})
        if not nodes:
            raise ValueError(
                f'hierarchy_path={self.hierarchy_path!r} has no "nodes".')
        hier_norm_to_key = {_norm_key(k): k for k in nodes.keys()}
        hier_norm_set = set(hier_norm_to_key.keys())

        # canonical_id -> norm hierarchy key
        self._cid_to_norm: List[str] = _load_canonical_id_to_norm(
            self.canonical_text_path, hier_norm_set)
        # norm -> canonical_id (153 entries)
        self._norm_to_cid: Dict[str, int] = {
            n: i for i, n in enumerate(self._cid_to_norm)}

        # ancestors / descendants (norm-keyed) over hierarchy
        anc_map_by_node, desc_map_by_node = _build_anc_desc_per_node(nodes)

        # Lift to canonical id space for fast set ops.
        self._anc_gids: Dict[int, Set[int]] = defaultdict(set)
        self._anc_depth_gids: Dict[int, List[Tuple[int, int]]] = defaultdict(
            list)
        self._desc_gids: Dict[int, Set[int]] = defaultdict(set)
        self._desc_depth_gids: Dict[int, List[Tuple[int, int]]] = defaultdict(
            list)
        for cid, n in enumerate(self._cid_to_norm):
            node_key = hier_norm_to_key.get(n)
            node = nodes.get(node_key, {}) if node_key is not None else {}
            seen_anc: Set[int] = set()
            for depth, field in ((1, 'parent'), (2, 'grandparent')):
                anc_raw = node.get(field)
                if anc_raw is None:
                    continue
                anc_cid = self._norm_to_cid.get(_norm_key(anc_raw))
                if anc_cid is None or anc_cid == cid or anc_cid in seen_anc:
                    continue
                self._anc_depth_gids[cid].append((anc_cid, depth))
                self._anc_gids[cid].add(anc_cid)
                seen_anc.add(anc_cid)
            for anc_norm in anc_map_by_node.get(n, ()):
                anc_cid = self._norm_to_cid.get(anc_norm)
                if anc_cid is not None and anc_cid != cid:
                    self._anc_gids[cid].add(anc_cid)
            for desc_norm in desc_map_by_node.get(n, ()):
                desc_cid = self._norm_to_cid.get(desc_norm)
                if desc_cid is not None and desc_cid != cid:
                    self._desc_gids[cid].add(desc_cid)

        # Direct children table for S5 sibling negatives and depth-aware
        # descendants for E4 coarse-to-descendant weak positives.
        self._children_gids: Dict[int, Set[int]] = defaultdict(set)
        for child_cid, anc_depths in self._anc_depth_gids.items():
            for anc_cid, depth in anc_depths:
                self._desc_depth_gids[int(anc_cid)].append(
                    (int(child_cid), int(depth)))
                if depth == 1:
                    self._children_gids[int(anc_cid)].add(int(child_cid))

        # Alias pairs (symmetrised), in canonical id space.
        self._alias_pairs_gids: Dict[int, List[Tuple[int, Set[str]]]] = (
            defaultdict(list))
        if self.alias_conflicts_path is not None:
            alias_norm = _load_alias_pairs(self.alias_conflicts_path)
            for a_norm, blocks in alias_norm.items():
                a_cid = self._norm_to_cid.get(a_norm)
                if a_cid is None:
                    continue
                for b_norm, excl_src, _hard_auto in blocks:
                    b_cid = self._norm_to_cid.get(b_norm)
                    if b_cid is None or b_cid == a_cid:
                        continue
                    self._alias_pairs_gids[a_cid].append(
                        (b_cid, set(excl_src)))

        # Curated hard negatives, in canonical id space.
        self._hard_neg_gids: Dict[int, Set[int]] = defaultdict(set)
        if self.hard_neg_path is not None:
            hn = _load_hard_neg(self.hard_neg_path)
            unknown_keys: List[str] = []
            for k_norm, others in hn.items():
                k_cid = self._norm_to_cid.get(k_norm)
                if k_cid is None:
                    unknown_keys.append(k_norm)
                    continue
                bag: Set[int] = set()
                for o_norm in others:
                    o_cid = self._norm_to_cid.get(o_norm)
                    if o_cid is not None and o_cid != k_cid:
                        bag.add(o_cid)
                if bag:
                    self._hard_neg_gids[k_cid] = bag
            if unknown_keys:
                print_log(
                    f'HierarchyAwareLoadText: hard_neg has '
                    f'{len(unknown_keys)} unknown keys; ignoring '
                    f'(first 5: {unknown_keys[:5]}).',
                    logger='current', level=logging.WARNING)

        # Source -> set of canonical ids labelled by that source.
        self._source_class_set_gids: Dict[str, Set[int]] = {}
        if self.source_meta_path is not None:
            src_norm_sets = _load_source_class_sets(self.source_meta_path)
            for src, n_set in src_norm_sets.items():
                gid_set: Set[int] = set()
                for n in n_set:
                    cid = self._norm_to_cid.get(n)
                    if cid is not None:
                        gid_set.add(cid)
                self._source_class_set_gids[src] = gid_set

        # Classes excluded from negative pools because they are high-risk
        # partial-label objects. They can still be sampled as positives.
        self._global_negative_exclude_gids = self._names_to_gids(
            self.negative_exclude_names, field_name='negative_exclude_names')
        self._source_negative_exclude_gids: Dict[str, Set[int]] = {}
        for src, names in self.source_negative_exclude_names.items():
            self._source_negative_exclude_gids[src] = self._names_to_gids(
                names, field_name=f'source_negative_exclude_names[{src}]')

        # Stats counters (cumulative, debug only).
        self._stats = defaultdict(int)
        # Auto-exempt edges that fired at least once across the run.
        self._exempted_pairs: Set[Tuple[int, int, str, str]] = set()

    def _names_to_gids(self,
                       names: Sequence[str],
                       field_name: str) -> Set[int]:
        out: Set[int] = set()
        unknown: List[str] = []
        for name in names:
            cid = self._norm_to_cid.get(_norm_key(name))
            if cid is None:
                unknown.append(str(name))
            else:
                out.add(int(cid))
        if unknown:
            raise ValueError(
                f'HierarchyAwareLoadText: {field_name} contains unknown '
                f'class name(s): {unknown}.')
        return out

    def _negative_exclude_gids(self, source: Optional[str]) -> Set[int]:
        out = set(self._global_negative_exclude_gids)
        if source is not None:
            out.update(self._source_negative_exclude_gids.get(source, set()))
        return out

    def _compute_parent_positive_gids(self,
                                      positives: Sequence[int]) -> Set[int]:
        """Return S4 prompt-only parent positives for the GT class set."""
        if not self.parent_positive_inject:
            return set()
        out: Set[int] = set()
        positive_set = set(int(x) for x in positives)
        for pos in positive_set:
            for anc, depth in self._anc_depth_gids.get(pos, ()):
                if depth <= self.parent_positive_max_depth:
                    out.add(int(anc))
        out.difference_update(positive_set)
        return out

    def _compute_descendant_positive_gids(
            self,
            positives: Sequence[int],
            source: Optional[str]) -> Dict[int, float]:
        """Return E4 prompt-only descendant positives and their slot weights."""
        if not self.descendant_positive_inject:
            return {}
        positive_set = set(int(x) for x in positives)
        src_set: Set[int] = self._source_class_set_gids.get(source, set())
        out: Dict[int, float] = {}
        for pos in sorted(positive_set):
            candidates = [
                int(desc) for desc, depth in self._desc_depth_gids.get(pos, ())
                if depth <= self.descendant_positive_max_depth
            ]
            candidates = [
                desc for desc in candidates
                if desc != pos and desc not in positive_set
            ]
            if (self.descendant_positive_mode == 'coarse_only'
                    and source is not None):
                # If the source explicitly labels a descendant, absence of that
                # descendant is meaningful under this source protocol. Do not
                # turn it into a weak positive for a coarse parent GT.
                candidates = [desc for desc in candidates if desc not in src_set]
            if not candidates:
                continue
            candidates = sorted(set(candidates))
            if len(candidates) > self.max_descendant_pos_per_gt:
                candidates = random.sample(candidates,
                                           self.max_descendant_pos_per_gt)
            if not candidates:
                continue
            weight = self.descendant_positive_total_weight / len(candidates)
            for desc in candidates:
                out[int(desc)] = max(float(weight), out.get(int(desc), 0.0))
        return out

    # ------------------------------------------------------------------
    # Per-image ignore-set computation (the heart of H1/V5a).
    # ------------------------------------------------------------------

    def _compute_ignore_gids(self,
                             positives: Sequence[int],
                             source: Optional[str]) -> Set[int]:
        ignore: Set[int] = set()
        src_set: Set[int] = self._source_class_set_gids.get(source, set())

        for pos in positives:
            # Hierarchy ancestors / descendants (H1 base).
            for anc in self._anc_gids.get(pos, ()):
                if (self.hierarchy_auto_exempt and source is not None
                        and pos in src_set and anc in src_set):
                    self._exempted_pairs.add((pos, anc, source, 'hier_anc'))
                    self._stats['hier_anc_exempted'] += 1
                    continue
                ignore.add(anc)
            for desc in self._desc_gids.get(pos, ()):
                if (self.hierarchy_auto_exempt and source is not None
                        and pos in src_set and desc in src_set):
                    self._exempted_pairs.add((pos, desc, source, 'hier_desc'))
                    self._stats['hier_desc_exempted'] += 1
                    continue
                ignore.add(desc)

            # Alias guard with hard_rule_auto_exempt.
            for alias_gid, excl_src in self._alias_pairs_gids.get(pos, ()):
                # 1) hard_rule_auto_exempt: source labels BOTH endpoints.
                if (source is not None
                        and pos in src_set and alias_gid in src_set):
                    self._exempted_pairs.add(
                        (pos, alias_gid, source, 'alias'))
                    self._stats['alias_exempted'] += 1
                    continue
                # 2) source listed in per-rule exclude_sources.
                if source is not None and source in excl_src:
                    self._stats['alias_excl_source'] += 1
                    continue
                ignore.add(alias_gid)

        # Positives must never be in ignore (defence in depth).
        ignore.difference_update(positives)
        self._stats['ignore_size'] += len(ignore)
        return ignore

    # ------------------------------------------------------------------
    # Pool sampling.
    # ------------------------------------------------------------------

    def _sample_negatives(self,
                          positives: Set[int],
                          ignore: Set[int],
                          source: Optional[str],
                          num_neg_total: int,
                          sibling_seed_positives: Optional[Set[int]] = None
                          ) -> List[int]:
        if num_neg_total <= 0:
            self._last_sample_stats = {
                'num_hard_neg': 0,
                'num_sibling_neg': 0,
                'num_source_neg': 0,
                'num_global_neg': 0,
                'num_negative_excluded': 0,
                'sibling_gids': [],
            }
            return []

        negative_exclude = self._negative_exclude_gids(source)
        used: Set[int] = set(positives) | set(ignore)
        blocked: Set[int] = negative_exclude - set(positives)
        self._stats['negative_excluded_total'] += len(blocked)
        # 1) Curated hard negatives -- union across positives.
        hard_pool: Set[int] = set()
        for pos in positives:
            hard_pool.update(self._hard_neg_gids.get(pos, ()))
        hard_pool.difference_update(used)
        hard_pool.difference_update(blocked)
        n_hard = min(self.max_hard_neg, len(hard_pool), num_neg_total)
        hard_picked = (random.sample(list(hard_pool), n_hard)
                       if n_hard > 0 else [])
        used.update(hard_picked)
        self._stats['hard_pool_total'] += len(hard_pool)
        self._stats['hard_picked_total'] += len(hard_picked)
        remaining = num_neg_total - len(hard_picked)

        # 2) S5 source-safe sibling negatives.  These are deliberately placed
        # after curated hard negatives and before source-local/global random
        # fills so fine-grained siblings appear frequently but never override
        # hand-authored hard negative priorities.
        sibling_picked: List[int] = []
        if self.sibling_negative_inject and remaining > 0:
            seeds = sibling_seed_positives or positives
            sibling_pool: Set[int] = set()
            for pos in seeds:
                for anc, depth in self._anc_depth_gids.get(pos, ()):
                    if depth == 1:
                        sibling_pool.update(self._children_gids.get(anc, ()))
            sibling_pool.difference_update(seeds)
            sibling_pool.difference_update(used)
            sibling_pool.difference_update(blocked)
            if self.sibling_negative_mode == 'strict' and source is not None:
                sibling_pool &= self._source_class_set_gids.get(source, set())
            n_sibling = min(self.max_sibling_neg, len(sibling_pool), remaining)
            sibling_picked = (random.sample(list(sibling_pool), n_sibling)
                              if n_sibling > 0 else [])
            used.update(sibling_picked)
            self._stats['sibling_pool_total'] += len(sibling_pool)
            self._stats['sibling_picked_total'] += len(sibling_picked)
            remaining -= len(sibling_picked)

        # 3) Source-local pool.
        source_pool: Set[int] = set()
        if source is not None and remaining > 0:
            src_set = self._source_class_set_gids.get(source, set())
            source_pool = set(src_set) - used
            source_pool.difference_update(blocked)
        n_source = min(self.max_source_neg, len(source_pool), remaining)
        source_picked = (random.sample(list(source_pool), n_source)
                         if n_source > 0 else [])
        used.update(source_picked)
        self._stats['source_pool_total'] += len(source_pool)
        self._stats['source_picked_total'] += len(source_picked)
        remaining -= len(source_picked)

        # 4) Global random fill.
        global_pool: Set[int] = (set(range(153)) - used - blocked)
        n_global = min(remaining, len(global_pool))
        global_picked = (random.sample(list(global_pool), n_global)
                         if n_global > 0 else [])
        self._stats['global_pool_total'] += len(global_pool)
        self._stats['global_picked_total'] += len(global_picked)

        self._last_sample_stats = {
            'num_hard_neg': len(hard_picked),
            'num_sibling_neg': len(sibling_picked),
            'num_source_neg': len(source_picked),
            'num_global_neg': len(global_picked),
            'num_negative_excluded': len(blocked),
            'sibling_gids': [int(x) for x in sibling_picked],
        }

        return (list(hard_picked) + list(sibling_picked)
                + list(source_picked) + list(global_picked))

    # ------------------------------------------------------------------
    # Transform call.
    # ------------------------------------------------------------------

    def __call__(self, results: dict) -> dict:
        # 1) Resolve class_texts.
        class_texts = results.get(
            'texts', getattr(self, 'class_texts', None))
        if class_texts is None:
            raise ValueError(
                'HierarchyAwareLoadText: no texts found in results and no '
                'fallback ``text_path`` configured.')
        num_classes = len(class_texts)
        if num_classes != 153:
            raise ValueError(
                f'HierarchyAwareLoadText expects 153-class canonical '
                f'class_texts, got {num_classes}.')

        # 2) Resolve GT label tag (mirrors RandomLoadText).
        if 'gt_labels' in results:
            gt_label_tag = 'gt_labels'
        elif 'gt_bboxes_labels' in results:
            gt_label_tag = 'gt_bboxes_labels'
        else:
            raise ValueError('No valid labels found in results.')

        gt_positive_set: Set[int] = set(
            int(x) for x in results[gt_label_tag])
        if len(gt_positive_set) > self.max_num_samples:
            gt_positive_set = set(random.sample(
                sorted(gt_positive_set), k=self.max_num_samples))

        # 3) Resolve source (set by MultiModalDataset._attach_source_info).
        source: Optional[str] = results.get('source', None)

        # 4) Compute ignore set + optional S4 parent prompt positives +
        # sample negatives.  Only GT positives are used to compute H1 ignores;
        # injected parents are prompt-only labels and never create extra GTs.
        ignore = self._compute_ignore_gids(gt_positive_set, source)
        parent_positive_set = self._compute_parent_positive_gids(
            gt_positive_set)
        parent_capacity = max(0, self.max_num_samples - len(gt_positive_set))
        if len(parent_positive_set) > parent_capacity:
            parent_positive_set = set(random.sample(
                sorted(parent_positive_set), k=parent_capacity))
        descendant_positive_weights = self._compute_descendant_positive_gids(
            gt_positive_set, source)
        descendant_capacity = max(
            0,
            self.max_num_samples - len(gt_positive_set)
            - len(parent_positive_set))
        if len(descendant_positive_weights) > descendant_capacity:
            kept_desc = set(random.sample(
                sorted(descendant_positive_weights), k=descendant_capacity))
            descendant_positive_weights = {
                k: v for k, v in descendant_positive_weights.items()
                if k in kept_desc
            }

        descendant_positive_set = set(descendant_positive_weights)
        prompt_positive_set = (
            set(gt_positive_set) | set(parent_positive_set)
            | descendant_positive_set)

        num_neg_max = self.max_num_samples - len(prompt_positive_set)
        rng_low, rng_high = self.num_neg_samples
        num_neg_target = random.randint(rng_low, rng_high)
        num_neg_total = max(0, min(num_neg_max, num_neg_target))
        negatives = self._sample_negatives(
            prompt_positive_set, ignore, source, num_neg_total,
            sibling_seed_positives=set(gt_positive_set))

        sampled_labels: List[int] = list(prompt_positive_set) + list(negatives)
        random.shuffle(sampled_labels)

        # 5) Remap GT labels (canonical 153 id -> per-image local id).
        label2ids: Dict[int, int] = {
            int(lab): i for i, lab in enumerate(sampled_labels)}

        gt_valid_mask = np.zeros(len(results['gt_bboxes']), dtype=bool)
        labels_arr = results[gt_label_tag]
        for idx, label in enumerate(labels_arr):
            il = int(label)
            if il in label2ids:
                gt_valid_mask[idx] = True
                labels_arr[idx] = label2ids[il]
        results['gt_bboxes'] = results['gt_bboxes'][gt_valid_mask]
        results['gt_ignore_flags'] = results['gt_ignore_flags'][gt_valid_mask]
        results[gt_label_tag] = labels_arr[gt_valid_mask]

        if 'instances' in results:
            retaged: List[dict] = []
            for inst in results['instances']:
                lab = int(inst['bbox_label'])
                if lab in label2ids:
                    inst = dict(inst)
                    inst['bbox_label'] = label2ids[lab]
                    retaged.append(inst)
            results['instances'] = retaged

        # 6) Build texts (one prompt randomly chosen per slot).
        texts: List[str] = []
        for label in sampled_labels:
            cls_caps = class_texts[int(label)]
            assert len(cls_caps) > 0, f'empty class_texts at id={label}'
            cap_id = random.randrange(len(cls_caps))
            texts.append(self.prompt_format.format(cls_caps[cap_id]))

        # 7) Build local_to_global side channel (canonical id per slot).
        l2g = np.full((self.max_num_samples,), -1, dtype=np.int64)
        desc_w = np.zeros((self.max_num_samples,), dtype=np.float32)
        for i, lab in enumerate(sampled_labels):
            if i < self.max_num_samples:
                l2g[i] = int(lab)
                desc_w[i] = float(descendant_positive_weights.get(
                    int(lab), 0.0))

        if self.padding_to_max:
            num_valid = len(sampled_labels)
            num_padding = self.max_num_samples - num_valid
            if num_padding > 0:
                texts += [self.padding_value] * num_padding

        results['texts'] = texts
        results['local_to_global'] = l2g
        results['local_descendant_weights'] = desc_w

        if self.record_stats:
            results['neg_sampling_stats'] = {
                'num_gt_pos': len(gt_positive_set),
                'num_parent_pos': len(parent_positive_set),
                'num_descendant_pos': len(descendant_positive_set),
                'num_prompt_pos': len(prompt_positive_set),
                'num_neg': len(negatives),
                'ignore_size': len(ignore),
                'source': source,
            }
            results['neg_sampling_stats'].update(
                getattr(self, '_last_sample_stats', {}))

        return results
