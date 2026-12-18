# Copyright (c) 2026.
"""PathMP adds parent and grandparent targets after atomic assignment."""
from __future__ import annotations

import json
import os
import re
from typing import List, Optional, Tuple

import torch
from torch import Tensor

from mmdet.registry import TASK_UTILS
from .batch_task_aligned_assigner import BatchTaskAlignedAssigner


# ---------------------------------------------------------------------------
# Name normalisation -- mirrors GranularityAwareLoadText / V6 conventions.
# ---------------------------------------------------------------------------

def _norm_key(s: str) -> str:
    """Normalise a class name for dict lookups.

    Keep this in sync with ``HierarchyAwareLoadText._normalize_key`` and
    ``wedetect.models.assigner.hier_soft_assigner._norm_key``.  The order
    of replacements matters: 'w/' -> 'with' MUST run before '/' -> 'or'.
    """
    s = str(s).strip().lower()
    s = s.replace('w/', ' with ')   # R3 (must run before R2)
    s = s.replace('/', ' or ')      # R2
    s = s.replace('_', ' ').replace('-', ' ')
    return ' '.join(s.split())


# ---------------------------------------------------------------------------
# Canonical-name reverse lookup from rs153_global_class_texts.json.
# ---------------------------------------------------------------------------

_PROMPT_CHAIN_RE = re.compile(
    r'^a remote sensing image of (?:an?\s+)?(.+?)'
    r'(?:,\s*belonging to\s+(.+))?$')


def _parse_prompt_self(prompt: str) -> Optional[str]:
    m = _PROMPT_CHAIN_RE.match(prompt)
    if not m:
        return None
    return m.group(1).strip()


def _build_canonical_id_to_name(canonical_text_path: str,
                                hier_norm_to_key: dict) -> List[str]:
    """canonical_id (0..152) -> hierarchy node key (canonical name).

    Uses prompt-chain regex on the first prompt of each entry, then
    ``_norm_key`` to match against the hierarchy nodes' normalised keys.
    """
    canonical = json.load(open(canonical_text_path, 'r', encoding='utf-8'))
    if len(canonical) != 153:
        raise ValueError(
            f'canonical_text_path={canonical_text_path!r} has '
            f'{len(canonical)} entries, expected 153.')
    names = []
    for i, prompts in enumerate(canonical):
        if not prompts:
            raise ValueError(f'canonical entry {i} is empty.')
        self_str = _parse_prompt_self(prompts[0])
        if self_str is None:
            raise ValueError(
                f'cannot parse canonical prompt {i!r}: {prompts[0]!r}')
        key = hier_norm_to_key.get(_norm_key(self_str))
        if key is None:
            raise ValueError(
                f'canonical_id={i} self_str={self_str!r} could not be '
                'matched to any hierarchy node by _norm_key.')
        names.append(key)
    return names


def _build_canonical_id_to_name_via_source_meta(
        source_meta_path: str, hier_norm_set: set) -> List[str]:
    """Alternative: build canonical names from source_meta.json.

    Covers all 153 classes when at least one source labels each. Returns
    a list of hierarchy node keys aligned with canonical id 0..152.
    """
    meta = json.load(open(source_meta_path, 'r', encoding='utf-8'))
    cid_to_name: dict = {}
    for _src, info in meta.items():
        class_list = info.get('class_list', [])
        l2g = info.get('local_to_global', {})
        for lid_s, gid in l2g.items():
            lid = int(lid_s)
            gid = int(gid)
            if lid >= len(class_list):
                continue
            n = _norm_key(class_list[lid])
            if n not in hier_norm_set:
                continue
            cid_to_name.setdefault(gid, n)
    if len(cid_to_name) < 153:
        missing = sorted(set(range(153)) - set(cid_to_name.keys()))
        raise ValueError(
            f'source_meta_path={source_meta_path!r} only resolved '
            f'{len(cid_to_name)}/153 canonical ids; missing: {missing[:10]}.')
    return [cid_to_name[i] for i in range(153)]


# ---------------------------------------------------------------------------
# Env-gated debug + fail-fast knobs (mirror YW_V6_*).
# ---------------------------------------------------------------------------

def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, '')
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, '').strip().lower()
    if raw in ('', 'auto'):
        return default
    return raw not in ('0', 'false', 'no', 'off')


_DEBUG_LEVEL = _env_int('WD_V6_DEBUG', _env_int('YW_V6_DEBUG', 0))
_STRICT = _env_bool('WD_V6_STRICT', _env_bool('YW_V6_STRICT', True))
_LOCAL_RANK = _env_int('LOCAL_RANK', _env_int('RANK', 0))


def _is_rank0() -> bool:
    return _LOCAL_RANK == 0


# ---------------------------------------------------------------------------
# PathMPAssigner.
# ---------------------------------------------------------------------------

@TASK_UTILS.register_module()
class PathMPAssigner(BatchTaskAlignedAssigner):
    """Path multi-positive supervision on top of WeDetect TAL.

    Args:
        num_classes (int): Per-image prompt slot count (= K, e.g. 80 in
            RS-153 OV training). NOT the canonical 153 -- the parent
            class's ``F.one_hot(assigned_labels, num_classes)`` is K-wide.
        canonical_text_path (Optional[str]): Path to
            ``rs153_global_class_texts.json``. Either this OR
            ``source_meta_path`` must be supplied when ``mode != 'off'``.
        source_meta_path (Optional[str]): Path to ``rs153_source_meta.json``
            (Path B). Alternative to ``canonical_text_path``.
        hierarchy_path (str): Path to V3 2-level hierarchy JSON.
        mode (str): ``'off'`` (no change), ``'soft'`` (hierarchical, ancestor weight
            ``decay**depth``), ``'multi_pos'`` (V6b, weight 1.0), or
            ``'path_multi_pos'`` (explicit parent / grandparent weights).
        decay (float): Per-level decay for ``mode='soft'``. Default 0.5.
        parent_weight (float): Ancestor target for depth=1 when
            ``mode='path_multi_pos'``.
        grandparent_weight (float): Ancestor target for depth=2 when
            ``mode='path_multi_pos'``.
        max_depth (int): Cap on ancestor depth. V3 hierarchy has
            ``max_ancestor_depth=2``, so 2 captures everything.
        topk / alpha / beta / eps / use_ciou: Forwarded to base.
    """

    def __init__(self,
                 num_classes: int,
                 hierarchy_path: Optional[str] = None,
                 canonical_text_path: Optional[str] = None,
                 source_meta_path: Optional[str] = None,
                 mode: str = 'soft',
                 decay: float = 0.5,
                 parent_weight: float = 0.8,
                 grandparent_weight: float = 0.8,
                 max_depth: int = 2,
                 topk: int = 13,
                 alpha: float = 1.0,
                 beta: float = 6.0,
                 eps: float = 1e-7,
                 use_ciou: bool = False):
        super().__init__(num_classes=num_classes,
                         topk=topk,
                         alpha=alpha,
                         beta=beta,
                         eps=eps,
                         use_ciou=use_ciou)
        if mode not in ('off', 'soft', 'multi_pos', 'path_multi_pos'):
            raise ValueError(
                f"PathMPAssigner.mode must be one of "
                f"'off' / 'soft' / 'multi_pos' / 'path_multi_pos', "
                f"got {mode!r}.")
        self.mode = mode
        self.decay = float(decay)
        self.parent_weight = float(parent_weight)
        self.grandparent_weight = float(grandparent_weight)
        self.max_depth = int(max_depth)

        if self.mode != 'off':
            if hierarchy_path is None:
                raise ValueError(
                    'PathMPAssigner with mode != "off" requires '
                    'hierarchy_path.')
            if canonical_text_path is None and source_meta_path is None:
                raise ValueError(
                    'PathMPAssigner with mode != "off" requires one '
                    'of canonical_text_path or source_meta_path.')
            self._build_ancestor_table(
                hierarchy_path,
                canonical_text_path=canonical_text_path,
                source_meta_path=source_meta_path)

    # ------------------------------------------------------------------
    # Ancestor table: (153, max_anc_per_class) padded with -1.
    # ------------------------------------------------------------------

    def _build_ancestor_table(
            self,
            hierarchy_path: str,
            canonical_text_path: Optional[str],
            source_meta_path: Optional[str]) -> None:
        hier = json.load(open(hierarchy_path, 'r', encoding='utf-8'))
        nodes: dict = hier.get('nodes', {})
        if not nodes:
            raise ValueError(
                f'hierarchy_path={hierarchy_path!r} has no "nodes" key.')

        # Normalised key -> original hierarchy key, for canonical lookup.
        hier_norm_to_key = {_norm_key(k): k for k in nodes.keys()}
        hier_norm_set = set(hier_norm_to_key.keys())

        # canonical_id -> hierarchy node key (153 entries).
        if canonical_text_path is not None:
            canonical_names = _build_canonical_id_to_name(
                canonical_text_path, hier_norm_to_key)
        else:
            canonical_names = _build_canonical_id_to_name_via_source_meta(
                source_meta_path, hier_norm_set)

        # name -> canonical id. Store the original hierarchy key (not
        # normalised) so parent/grandparent lookups succeed in either form.
        name_to_cid: dict = {n: i for i, n in enumerate(canonical_names)}
        norm_name_to_cid: dict = {
            _norm_key(n): i for n, i in name_to_cid.items()}

        # ── Build idx_to_anc using V3's explicit parent/grandparent ──
        idx_to_anc: List[List[Tuple[int, float]]] = [
            [] for _ in range(153)
        ]
        idx_to_desc: List[List[int]] = [[] for _ in range(153)]
        edges = 0
        for cid, name in enumerate(canonical_names):
            node = nodes.get(name)
            if node is None:
                continue
            for depth, key in enumerate(['parent', 'grandparent'], start=1):
                if depth > self.max_depth:
                    break
                anc_name = node.get(key)
                if anc_name is None:
                    continue
                anc_cid = name_to_cid.get(anc_name)
                if anc_cid is None:
                    anc_cid = norm_name_to_cid.get(_norm_key(anc_name))
                if anc_cid is None or anc_cid == cid:
                    continue
                if self.mode == 'multi_pos':
                    w = 1.0
                elif self.mode == 'path_multi_pos':
                    w = (self.parent_weight if depth == 1
                         else self.grandparent_weight)
                else:
                    w = self.decay ** depth
                idx_to_anc[cid].append((int(anc_cid), float(w)))
                idx_to_desc[int(anc_cid)].append(int(cid))
                edges += 1

        if edges == 0:
            raise RuntimeError(
                'PathMPAssigner found 0 ancestor edges. Check that '
                f'hierarchy_path={hierarchy_path!r} agrees on names with '
                'canonical_text_path / source_meta_path.')

        max_anc = max((len(a) for a in idx_to_anc), default=0)
        max_anc = max(max_anc, 1)  # ensure 2-D buffer is indexable

        idx_table = torch.full((153, max_anc), -1, dtype=torch.long)
        w_table = torch.zeros((153, max_anc), dtype=torch.float32)
        for cid, ancs in enumerate(idx_to_anc):
            for k, (aidx, w) in enumerate(ancs):
                idx_table[cid, k] = aidx
                w_table[cid, k] = w

        # Buffers travel with .to(device) / .cuda().
        self.register_buffer('_ancestor_idx', idx_table, persistent=False)
        self.register_buffer('_ancestor_w', w_table, persistent=False)

        max_desc = max((len(d) for d in idx_to_desc), default=0)
        max_desc = max(max_desc, 1)
        desc_table = torch.full((153, max_desc), -1, dtype=torch.long)
        for cid, descs in enumerate(idx_to_desc):
            for k, didx in enumerate(sorted(set(descs))):
                desc_table[cid, k] = int(didx)
        self.register_buffer('_descendant_idx', desc_table, persistent=False)

        # Stats for sanity logging.
        self._edges_count = edges
        self._classes_with_anc = sum(1 for a in idx_to_anc if a)

    # ------------------------------------------------------------------
    # Per-batch local-to-global side channel.
    # ------------------------------------------------------------------

    _batch_l2g: Optional[Tensor] = None
    _batch_descendant_weights: Optional[Tensor] = None
    _l2g_missing_warned: bool = False
    _v6_debug_calls: int = 0

    def set_batch_local_to_global(self, l2g: Optional[Tensor]) -> None:
        """Set (B, K) tensor of canonical RS153 ids per local prompt slot.

        Pass ``None`` to clear (e.g. between batches when running
        eval/predict paths that skip ``WeDetectHierHead.loss``).
        """
        self._batch_l2g = l2g

    def set_batch_descendant_weights(self, weights: Optional[Tensor]) -> None:
        """Set (B, K) E4 coarse-to-descendant weak-positive slot weights."""
        self._batch_descendant_weights = weights

    # ------------------------------------------------------------------
    # Override get_targets to add ancestor soft / multi-positive weights.
    # ------------------------------------------------------------------

    def get_targets(self, gt_labels: Tensor, gt_bboxes: Tensor,
                    assigned_gt_idxs: Tensor, fg_mask_pre_prior: Tensor,
                    batch_size: int,
                    num_gt: int) -> Tuple[Tensor, Tensor, Tensor]:
        assigned_labels, assigned_bboxes, assigned_scores = super().get_targets(
            gt_labels, gt_bboxes, assigned_gt_idxs, fg_mask_pre_prior,
            batch_size, num_gt)

        # The base WeDetect assigner returns F.one_hot targets as an integer
        # tensor. hierarchical needs fractional parent targets (e.g. 0.5 / 0.25), so
        # cast before gathering ancestor weights; otherwise they are silently
        # truncated to zero.
        assigned_scores = assigned_scores.to(dtype=gt_bboxes.dtype)

        if self.mode == 'off':
            return assigned_labels, assigned_bboxes, assigned_scores

        # FAIL-FAST when l2g side channel is missing -- without it we have
        # no safe way to translate K-dim local labels to canonical ids.
        if self._batch_l2g is None:
            msg = (
                f'PathMPAssigner(mode={self.mode!r}) was invoked '
                'without a per-batch local->global map. V6 ancestor '
                'injection cannot proceed. Check, in order:\n'
                '  (1) bbox_head.type == "WeDetectHierHead" in your config '
                '(NOT YOLOWorldHead);\n'
                "  (2) train_pipeline produces results['local_to_global'] "
                'via HierarchyAwareLoadText;\n'
                "  (3) yolow_collate (wedetect/datasets/utils.py) and "
                'YOLOWDetDataPreprocessor forward local_to_global into '
                'data_samples;\n'
                'Set WD_V6_STRICT=0 to fall back to no-op for debugging.')
            if _STRICT:
                raise RuntimeError(msg)
            if not type(self)._l2g_missing_warned:
                import warnings
                warnings.warn(msg + '\n(continuing with no-op because '
                              'WD_V6_STRICT=0)',
                              RuntimeWarning, stacklevel=2)
                type(self)._l2g_missing_warned = True
            return assigned_labels, assigned_bboxes, assigned_scores

        fg_mask = fg_mask_pre_prior > 0  # (B, P)
        if not torch.any(fg_mask):
            return assigned_labels, assigned_bboxes, assigned_scores

        device = assigned_scores.device
        runtime_num_classes = assigned_scores.shape[-1]   # K (per-image prompt count)

        anc_idx_table = self._ancestor_idx.to(device)     # (153, K_anc)
        anc_w_table = self._ancestor_w.to(device).to(assigned_scores.dtype)
        K_anc = anc_idx_table.shape[1]

        l2g = self._batch_l2g.to(device=device, dtype=torch.long)  # (B, K)
        if l2g.dim() != 2 or l2g.shape[0] != assigned_scores.shape[0]:
            return assigned_labels, assigned_bboxes, assigned_scores

        b_idx, p_idx = torch.where(fg_mask)               # (N,)
        local_labels = assigned_labels[b_idx, p_idx].long()
        local_labels = local_labels.clamp_(0, runtime_num_classes - 1)

        # Translate local k -> canonical id; -1 entries are padding slots.
        g_labels = l2g[b_idx, local_labels]               # (N,)
        g_valid = g_labels >= 0
        if not torch.any(g_valid):
            return assigned_labels, assigned_bboxes, assigned_scores

        b_v = b_idx[g_valid]
        p_v = p_idx[g_valid]
        g_v = g_labels[g_valid]

        # Find local slots for any hierarchy-related canonical ids.
        l2g_per_n = l2g[b_v]                              # (N_v, K)
        ancestor_injections = 0
        descendant_injections = 0

        # V6/S4: child GT -> parent/grandparent soft targets.
        anc_global = anc_idx_table[g_v]                   # (N_v, K_anc)
        anc_w = anc_w_table[g_v]                          # (N_v, K_anc)
        match = (l2g_per_n.unsqueeze(2) == anc_global.unsqueeze(1)) & \
                (anc_global.unsqueeze(1) >= 0)            # (N_v, K, K_anc)
        valid_match = match.any(dim=1)                    # (N_v, K_anc)
        if torch.any(valid_match):
            anc_local = match.long().argmax(dim=1)        # (N_v, K_anc)
            b_full = b_v.unsqueeze(1).expand(-1, K_anc)
            p_full = p_v.unsqueeze(1).expand(-1, K_anc)
            b_sel = b_full[valid_match]
            p_sel = p_full[valid_match]
            c_sel = anc_local[valid_match]
            w_sel = anc_w[valid_match]
            existing = assigned_scores[b_sel, p_sel, c_sel]
            assigned_scores[b_sel, p_sel, c_sel] = torch.maximum(
                existing, w_sel)
            ancestor_injections = int(valid_match.sum().item())

        # E4: coarse GT -> explicitly injected descendant weak targets.
        if self._batch_descendant_weights is not None:
            desc_weights = self._batch_descendant_weights.to(
                device=device, dtype=assigned_scores.dtype)
            if (desc_weights.dim() == 2
                    and desc_weights.shape[0] == assigned_scores.shape[0]
                    and desc_weights.shape[1] == runtime_num_classes):
                desc_idx_table = self._descendant_idx.to(device)
                desc_global = desc_idx_table[g_v]
                K_desc = desc_global.shape[1]
                desc_match = (
                    (l2g_per_n.unsqueeze(2) == desc_global.unsqueeze(1))
                    & (desc_global.unsqueeze(1) >= 0))
                valid_desc = desc_match.any(dim=1)
                if torch.any(valid_desc):
                    desc_local = desc_match.long().argmax(dim=1)
                    b_full = b_v.unsqueeze(1).expand(-1, K_desc)
                    p_full = p_v.unsqueeze(1).expand(-1, K_desc)
                    b_sel = b_full[valid_desc]
                    p_sel = p_full[valid_desc]
                    c_sel = desc_local[valid_desc]
                    w_sel = desc_weights[b_sel, c_sel]
                    keep = w_sel > 0
                    if torch.any(keep):
                        b_sel = b_sel[keep]
                        p_sel = p_sel[keep]
                        c_sel = c_sel[keep]
                        w_sel = w_sel[keep]
                        existing = assigned_scores[b_sel, p_sel, c_sel]
                        assigned_scores[b_sel, p_sel, c_sel] = torch.maximum(
                            existing, w_sel)
                        descendant_injections = int(keep.sum().item())

        # ── Optional debug print: first N calls only, rank 0 only ──
        if (_DEBUG_LEVEL > 0
                and self._v6_debug_calls < _DEBUG_LEVEL
                and _is_rank0()):
            self._v6_debug_calls += 1
            n_fg = int(fg_mask.sum().item())
            n_valid_g = int(g_valid.sum().item())
            n_inject = ancestor_injections
            example = ''
            vm_nonzero = valid_match.nonzero(as_tuple=False)
            if vm_nonzero.numel() > 0:
                row, k_ = vm_nonzero[0, 0].item(), vm_nonzero[0, 1].item()
                example = (
                    f' eg: img={b_v[row].item()} prior={p_v[row].item()} '
                    f'local={local_labels[g_valid][row].item()} '
                    f'->global={g_v[row].item()} '
                    f'anc_global={anc_global[row, k_].item()} '
                    f'->local={anc_local[row, k_].item()} '
                    f'w={anc_w[row, k_].item():.3f}')
            l2g_preview = l2g[0, :min(8, l2g.shape[1])].tolist()
            print(
                f'[WD_V6_DEBUG assigner #{self._v6_debug_calls}/'
                f'{_DEBUG_LEVEL}] mode={self.mode} '
                f'l2g.shape={tuple(l2g.shape)} K_runtime={runtime_num_classes} '
                f'fg_priors={n_fg} valid_global={n_valid_g} '
                f'ancestor_injections={n_inject} '
                f'descendant_injections={descendant_injections} '
                f'l2g[0,:8]={l2g_preview}{example}',
                flush=True)

        return assigned_labels, assigned_bboxes, assigned_scores
