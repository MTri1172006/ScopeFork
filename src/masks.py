"""4D causal attention-mask builders for `scopefork` (pure NumPy + optional PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


@dataclass(frozen=True)
class ViewTokenLayout:
    """Exact token index ranges inside a tokenized sequence."""

    seq_len: int
    image_spans: List[Tuple[int, int]]          # (start, end_excl) of <|image_pad|> tokens per view
    post_image_tokens: List[int]                # T: all tokens strictly after the last image block
    image_block_ends: Optional[List[int]] = None  # end_excl including trailing <|vision_end|> if present

    def block_end(self, view_idx: int) -> int:
        if self.image_block_ends and view_idx < len(self.image_block_ends):
            return self.image_block_ends[view_idx]
        return self.image_spans[view_idx][1]

    @property
    def crop_span(self) -> Tuple[int, int]:
        """Crop span for crop-first `[S, C, G, R]` or crop-only `[S, C, *]`."""
        return self.image_spans[0]

    @property
    def global_span(self) -> Tuple[int, int]:
        """Global span for crop-first `[S, C, G, R]` (requires >=2 images)."""
        if len(self.image_spans) < 2:
            raise ValueError("Sequence does not contain a second (global) image span.")
        return self.image_spans[1]


def map_local_to_global_indices(
    local_indices: Sequence[int],
    span: Tuple[int, int],
) -> List[int]:
    """Translate local image-patch indices [0..N_vis-1] to absolute sequence indices."""
    start, end = span
    n = end - start
    out: List[int] = []
    for idx in local_indices:
        if idx < 0 or idx >= n:
            raise IndexError(f"Local visual index {idx} out of bounds for span {span} (len={n})")
        out.append(start + idx)
    return out


def build_causal_additive_bias(
    seq_len: int,
    query_indices: Sequence[int],
    blocked_key_indices: Sequence[int],
    beta: float = 1e9,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Construct additive 2D bias matrix (L, L) = causal mask - beta * 1[i in Q, j in K].

    Note: Causal masking is always preserved (`j > i` -> -inf). Rows are validated so at least
    one key remains unmasked (no softmax NaN!).
    """
    neg_inf = np.finfo(dtype).min / 2.0
    bias = np.zeros((seq_len, seq_len), dtype=dtype)
    upper = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    bias[upper] = neg_inf

    if query_indices and blocked_key_indices:
        q = np.asarray(query_indices, dtype=np.int64)
        k = np.asarray(blocked_key_indices, dtype=np.int64)
        # Apply penalty only on causal-valid entries (j <= i)
        sub_valid = k[None, :] <= q[:, None]
        if beta >= 1e8:
            # Hard mask
            for qi in q:
                row_mask = k[k <= qi]
                if row_mask.size > 0:
                    bias[qi, row_mask] = neg_inf
        else:
            for qi, vm in zip(q, sub_valid):
                ks = k[vm]
                if ks.size > 0:
                    bias[qi, ks] -= bias.dtype.type(beta)

    # Guard against fully masked rows (would yield NaN in softmax)
    for qi in query_indices:
        if np.all(bias[qi] <= neg_inf * 0.5):
            raise ValueError(f"Row {qi} is completely masked — softmax would produce NaN!")
    return bias


def build_layer_bias_schedule(
    num_layers: int,
    seq_len: int,
    query_indices: Sequence[int],
    blocked_key_indices: Sequence[int],
    active_layers: Optional[Iterable[int]] = None,
    beta: float = 1e9,
    dtype: np.dtype = np.float32,
) -> Dict[int, np.ndarray]:
    """Return dict mapping layer_id -> (L, L) additive causal attention bias.

    If `active_layers` is None, applies to ALL layers (`0 .. num_layers - 1`).
    """
    layers = list(range(num_layers)) if active_layers is None else sorted(set(active_layers))
    if not layers:
        return {}
    mat = build_causal_additive_bias(seq_len, query_indices, blocked_key_indices, beta=beta, dtype=dtype)
    return {lid: mat for lid in layers}


def build_lwrs_schedule(
    num_layers: int,
    layout: ViewTokenLayout,
    exterior_local_indices: Sequence[int],
    window_layers: Sequence[int],
    beta: float = 1e9,
    dtype: np.dtype = np.float32,
) -> Dict[int, np.ndarray]:
    """LWRS(W, beta): block/penalize T -> E only on layers in W."""
    e_abs = map_local_to_global_indices(exterior_local_indices, layout.global_span)
    return build_layer_bias_schedule(
        num_layers=num_layers,
        seq_len=layout.seq_len,
        query_indices=layout.post_image_tokens,
        blocked_key_indices=e_abs,
        active_layers=window_layers,
        beta=beta,
        dtype=dtype,
    )


def build_block_all_schedule(
    num_layers: int,
    layout: ViewTokenLayout,
    dtype: np.dtype = np.float32,
) -> Dict[int, np.ndarray]:
    """block_all sanity arm: block T -> ALL tokens of G (and its preceding text header if needed).

    To ensure exact mathematical equivalence with `crop_R`, callers pass `extra_prefix_to_block`
    (the header tokens between C and G) into `build_block_span_schedule` below!
    """
    g_start, g_end = layout.global_span
    return build_layer_bias_schedule(
        num_layers=num_layers,
        seq_len=layout.seq_len,
        query_indices=layout.post_image_tokens,
        blocked_key_indices=list(range(g_start, g_end)),
        active_layers=None,
        beta=1e9,
        dtype=dtype,
    )


def build_block_span_schedule(
    num_layers: int,
    seq_len: int,
    query_indices: Sequence[int],
    blocked_abs_indices: Sequence[int],
    beta: float = 1e9,
    dtype: np.dtype = np.float32,
) -> Dict[int, np.ndarray]:
    """Generic all-layer blocker used by `block_all` (G + header), `block_E`, `block_obj`, `excl_diag`."""
    return build_layer_bias_schedule(
        num_layers=num_layers,
        seq_len=seq_len,
        query_indices=query_indices,
        blocked_key_indices=blocked_abs_indices,
        active_layers=None,
        beta=beta,
        dtype=dtype,
    )


def build_block_all_exact_crop_R_schedule(
    num_layers: int,
    layout: ViewTokenLayout,
    dtype: np.dtype = np.float32,
) -> Dict[int, np.ndarray]:
    """Exact `crop_R` equivalence schedule on `[S, C, <|vision_end|>, (G_header, G, <|vision_end|>), R]`.

    Blocks every token strictly between `block_end(0)` and `block_end(1)` (keeping C's closing
    `<|vision_end|>`, blocking G's header, G's visual tokens, and G's closing `<|vision_end|>`)
    from being attended by T. Combined with exact copied `crop_R` M-RoPE `position_ids` for T,
    logits match `crop_R`.
    """
    c_block_end = layout.block_end(0)
    g_block_end = layout.block_end(1)
    blocked = list(range(c_block_end, g_block_end))
    return build_block_span_schedule(
        num_layers=num_layers,
        seq_len=layout.seq_len,
        query_indices=layout.post_image_tokens,
        blocked_abs_indices=blocked,
        beta=1e9,
        dtype=dtype,
    )


def build_excl_diag_schedule(
    num_layers: int,
    layout: ViewTokenLayout,
    exterior_local_indices: Sequence[int],
    block_mode: str,
    excl_clause_indices: Optional[Sequence[int]] = None,
    dtype: np.dtype = np.float32,
) -> Dict[int, np.ndarray]:
    """3x3 DiD knockout schedules for `excl_diag`.

    block_mode:
      - "none": no mask
      - "T_to_E": block all post-image tokens T -> E
      - "excl_to_E": block only exclusion-clause tokens T_excl -> E
    """
    if block_mode == "none":
        return {}
    e_abs = map_local_to_global_indices(exterior_local_indices, layout.global_span)
    if block_mode == "T_to_E":
        return build_block_span_schedule(num_layers, layout.seq_len, layout.post_image_tokens, e_abs, dtype=dtype)
    if block_mode == "excl_to_E":
        q_idx = list(excl_clause_indices or [])
        if not q_idx:
            return {}
        return build_block_span_schedule(num_layers, layout.seq_len, q_idx, e_abs, dtype=dtype)
    raise ValueError(f"Unknown excl_diag block_mode: {block_mode}")


def numpy_causal_attention_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    bias_2d: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure NumPy reference single-head/multi-head causal attention (B, H, L, D) for CPU tests."""
    d = q.shape[-1]
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) / np.sqrt(float(d))
    L = q.shape[-2]
    if bias_2d is None:
        mask = np.triu(np.ones((L, L), dtype=bool), k=1)
        scores = np.where(mask[None, None, :, :], -1e9, scores)
    else:
        scores = scores + bias_2d[None, None, :, :]
    s_max = np.max(scores, axis=-1, keepdims=True)
    exp_s = np.exp(scores - s_max)
    probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    out = np.matmul(probs, v)
    return out, probs


def replace_attention_mask_arg(kwargs: Dict[str, Any], mask_4d: Any) -> Dict[str, Any]:
    """Return updated kwargs with 4D additive mask (handles tensor and transformers-5.x dict masks)."""
    new_kwargs = dict(kwargs)
    existing = new_kwargs.get("attention_mask")
    if isinstance(existing, dict):
        new_kwargs["attention_mask"] = {k: mask_4d for k in existing}
    else:
        new_kwargs["attention_mask"] = mask_4d
    return new_kwargs


def to_torch_4d_mask(bias_2d: np.ndarray, device: Any, dtype: Any):
    """Convert (L, L) NumPy additive bias into (1, 1, L, L) PyTorch tensor for SDPA/hooks."""
    import torch

    t = torch.from_numpy(bias_2d).to(device=device, dtype=dtype)
    # Clamp extreme negative values cleanly for FP16 (-65504 min)
    if dtype == torch.float16:
        t = torch.clamp(t, min=-3.0e4)
    return t.unsqueeze(0).unsqueeze(0)
