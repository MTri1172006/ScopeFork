"""Multi-family VLM wrapper for `scopefork` (T4 FP16 SDPA / L4 BF16).

Guards every implementation trap listed in METHOD_SPEC.md:
1. Tokenizer-safe FP32 logsumexp Yes/No log-odds across Qwen3-VL, Qwen2.5-VL, SmolVLM2, InternVL3.
2. Exact image-span locator (`find_image_spans`) returning (start, end_excl) per view.
3. Per-layer 4D causal additive attention-mask hook context manager with guaranteed cleanup.
4. Deep-copy KV-cache helper (`copy_past_key_values`) before forking `{U}` and `{G, R}`.
5. Explicit `position_ids` (both 2D and 3D M-RoPE `(3, B, L)`) for `block_all` and `fork`.
6. ViT + DeepStack feature-splicing hook (`splice(I_a, E_b)`) on Qwen3-VL (with explicit flags).
"""

from __future__ import annotations

import copy
import gc
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from .masks import ViewTokenLayout, replace_attention_mask_arg, to_torch_4d_mask


def resolve_dtype(dtype_str: str) -> torch.dtype:
    s = dtype_str.lower()
    if s in ("bf16", "bfloat16"):
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if s in ("fp32", "float32"):
        return torch.float32
    return torch.float16


def get_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Locate decoder layers across Qwen3-VL, Qwen2.5-VL, SmolVLM2, and InternVL3."""
    candidates = [
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "text_model", "layers"),
        ("model", "layers"),
        ("layers",),
    ]
    for path in candidates:
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (torch.nn.ModuleList, list)) and len(cur) > 0:
            return cur
    raise AttributeError("Unable to locate LLM decoder layers on this VLM architecture.")


def get_vision_module(model: torch.nn.Module) -> torch.nn.Module:
    """Locate the visual tower / projector module outputting merged visual tokens."""
    candidates = [
        ("model", "visual"),
        ("visual",),
        ("model", "vision_model"),
        ("vision_tower",),
    ]
    for path in candidates:
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, torch.nn.Module):
            return cur
    raise AttributeError("Unable to locate vision module on this VLM architecture.")


def find_contiguous_spans(input_ids_1d: Sequence[int], token_id: int) -> List[Tuple[int, int]]:
    """Return sorted list of contiguous (start, end_excl) spans equal to `token_id`."""
    spans: List[Tuple[int, int]] = []
    n = len(input_ids_1d)
    i = 0
    while i < n:
        if int(input_ids_1d[i]) == int(token_id):
            j = i + 1
            while j < n and int(input_ids_1d[j]) == int(token_id):
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


def find_subsequence_all(seq: Sequence[int], sub: Sequence[int]) -> List[int]:
    """Return token indices of the FIRST occurrence of `sub` inside `seq`."""
    n, m = len(seq), len(sub)
    if m == 0 or m > n:
        return []
    sub_l = list(sub)
    for start in range(n - m + 1):
        if list(seq[start : start + m]) == sub_l:
            return list(range(start, start + m))
    return []


def copy_past_key_values(pkv: Any) -> Any:
    """Safely deep-copy a HuggingFace KV-cache (DynamicCache or legacy tuple-of-tuples)."""
    if pkv is None:
        return None
    # DynamicCache in transformers 4.40–5.x
    if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
        new_cache = copy.copy(pkv)
        new_cache.key_cache = [t.clone() for t in pkv.key_cache]
        new_cache.value_cache = [t.clone() for t in pkv.value_cache]
        if hasattr(pkv, "_seen_tokens"):
            new_cache._seen_tokens = int(pkv._seen_tokens)
        return new_cache
    # transformers 5.x Cache with `.layers`
    if hasattr(pkv, "layers"):
        new_cache = copy.copy(pkv)
        new_layers = []
        for layer in pkv.layers:
            nl = copy.copy(layer)
            if hasattr(layer, "keys") and torch.is_tensor(layer.keys):
                nl.keys = layer.keys.clone()
            if hasattr(layer, "values") and torch.is_tensor(layer.values):
                nl.values = layer.values.clone()
            new_layers.append(nl)
        new_cache.layers = new_layers
        return new_cache
    # Legacy tuple-of-(k, v)
    if isinstance(pkv, tuple):
        return tuple((k.clone(), v.clone()) for k, v in pkv)
    return copy.deepcopy(pkv)


def _replace_tensor_rows(
    tensor: torch.Tensor,
    target_indices: Sequence[int],
    source_tensor: torch.Tensor,
) -> torch.Tensor:
    """Out-of-place clone + index replacement along dim=0 (handles 2D or 3D visual embeds)."""
    idx = torch.as_tensor(target_indices, dtype=torch.long, device=tensor.device)
    out = tensor.clone()
    out[idx] = source_tensor[idx].to(device=out.device, dtype=out.dtype)
    return out


class ScopeForkVLM:
    """Unified VLM wrapper supporting all `scopefork` v1 arms and cost logging."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-VL-2B-Instruct",
        dtype: str = "float16",
        attn_implementation: str = "sdpa",
        device: str = "cuda:0",
        yes_candidates: Sequence[str] = ("Yes", " Yes"),
        no_candidates: Sequence[str] = ("No", " No"),
    ) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.dtype = resolve_dtype(dtype)
        self.attn_implementation = attn_implementation
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)

        load_kwargs: Dict[str, Any] = {
            "device_map": device,
            "attn_implementation": attn_implementation,
        }
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=self.dtype, **load_kwargs
            ).eval()
        except TypeError:
            load_kwargs.pop("attn_implementation", None)
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id, torch_dtype=self.dtype, **load_kwargs
            ).eval()

        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"
            if self.processor.tokenizer.pad_token_id is None:
                self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id

        self.decoder_layers = get_decoder_layers(self.model)
        self.num_layers = len(self.decoder_layers)
        self.merge_size: int = int(
            getattr(getattr(self.processor, "image_processor", None), "merge_size", 2)
        )
        self.image_token_id = self._resolve_image_token_id()
        self.vision_end_token_id = self._resolve_optional_token_id("<|vision_end|>")
        self.yes_ids = self._resolve_single_token_ids(yes_candidates)
        self.no_ids = self._resolve_single_token_ids(no_candidates)
        if not self.yes_ids or not self.no_ids:
            raise ValueError(
                f"Failed to resolve Yes/No single-token IDs: yes={self.yes_ids}, no={self.no_ids}"
            )
        self.forward_count = 0

    def _resolve_optional_token_id(self, tok: str) -> Optional[int]:
        tk = self.processor.tokenizer
        tid = tk.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid != tk.unk_token_id:
            return int(tid)
        return None

    def _resolve_image_token_id(self) -> int:
        cfg = getattr(self.model, "config", None)
        for attr in ("image_token_id", "vision_token_id"):
            val = getattr(cfg, attr, None)
            if val is not None:
                return int(val)
        proc_id = getattr(self.processor, "image_token_id", None)
        if proc_id is not None:
            return int(proc_id)
        tk = self.processor.tokenizer
        for tok in ("<|image_pad|>", "<image>"):
            tid = tk.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0:
                return tid
        raise ValueError(f"Could not resolve image_token_id for {self.model_id}")

    def _resolve_single_token_ids(self, variants: Sequence[str]) -> List[int]:
        tk = self.processor.tokenizer
        ids: List[int] = []
        for v in variants:
            enc = tk.encode(v, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in ids:
                ids.append(int(enc[0]))
        return ids

    def reset_counters(self) -> None:
        self.forward_count = 0

    def build_inputs(
        self,
        parts: Sequence[Tuple[str, Any]],
        add_generation_prompt: bool = True,
    ) -> Tuple[Dict[str, torch.Tensor], ViewTokenLayout, List[Tuple[int, int]]]:
        """Tokenize multimodal parts and extract exact image spans + per-view (Hg, Wg) grids."""
        content = [
            {"type": "text", "text": val} if kind == "text" else {"type": "image", "image": val}
            for kind, val in parts
        ]
        msgs = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        ids_list = inputs["input_ids"][0].tolist()
        img_spans = find_contiguous_spans(ids_list, self.image_token_id)
        block_ends: List[int] = []
        for _, end in img_spans:
            be = end
            if (
                self.vision_end_token_id is not None
                and be < len(ids_list)
                and int(ids_list[be]) == self.vision_end_token_id
            ):
                be += 1
            block_ends.append(be)
        last_img_end = block_ends[-1] if block_ends else 0
        post_img = list(range(last_img_end, len(ids_list)))
        layout = ViewTokenLayout(
            seq_len=len(ids_list),
            image_spans=img_spans,
            post_image_tokens=post_img,
            image_block_ends=block_ends,
        )

        grids: List[Tuple[int, int]] = []
        if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
            for row in inputs["image_grid_thw"].tolist():
                grids.append((int(row[1]) // self.merge_size, int(row[2]) // self.merge_size))
        return inputs, layout, grids

    def find_phrase_token_indices(self, input_ids_1d: Sequence[int], phrase: str) -> List[int]:
        if not phrase:
            return []
        tk = self.processor.tokenizer
        for cand in (phrase, " " + phrase):
            sub = tk.encode(cand, add_special_tokens=False)
            found = find_subsequence_all(input_ids_1d, sub)
            if found:
                return found
        return []

    def yes_no_margin_from_logits(self, last_logits_fp32: torch.Tensor) -> Tuple[float, float, float]:
        """Return (margin, p_yes, yn_prob_mass) using exact FP32 logsumexp."""
        y_lse = torch.logsumexp(last_logits_fp32[self.yes_ids], dim=-1)
        n_lse = torch.logsumexp(last_logits_fp32[self.no_ids], dim=-1)
        margin = float((y_lse - n_lse).item())
        probs = torch.softmax(last_logits_fp32, dim=-1)
        yn_mass = float((probs[self.yes_ids].sum() + probs[self.no_ids].sum()).item())
        p_yes = float(torch.sigmoid(torch.tensor(margin)).item())
        return margin, p_yes, yn_mass

    @contextmanager
    def layer_mask_hooks(self, bias_schedule: Dict[int, np.ndarray]):
        """Install per-layer 4D additive attention-mask overrides; guaranteed cleanup."""
        if not bias_schedule:
            yield
            return
        cache_4d: Dict[int, torch.Tensor] = {}
        for lid, mat in bias_schedule.items():
            cache_4d[lid] = to_torch_4d_mask(mat, device=self.model.device, dtype=self.dtype)

        handles = []

        def _make_hook(lid: int):
            mask_4d = cache_4d[lid]

            def _pre_hook(module: torch.nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
                return args, replace_attention_mask_arg(kwargs, mask_4d)

            return _pre_hook

        for lid in bias_schedule:
            handles.append(
                self.decoder_layers[lid].register_forward_pre_hook(_make_hook(lid), with_kwargs=True)
            )
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    @torch.no_grad()
    def forward_yes_no(
        self,
        parts: Sequence[Tuple[str, Any]],
        bias_schedule: Optional[Dict[int, np.ndarray]] = None,
        override_post_image_pos_from_parts: Optional[Sequence[Tuple[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Single forward pass returning margin, p_yes, yn_prob_mass, token counts, and layout."""
        inputs, layout, grids = self.build_inputs(parts, add_generation_prompt=True)
        vit_tokens_per_view = [e - s for s, e in layout.image_spans]
        prefill_tokens = int(inputs["input_ids"].shape[1])

        fwd_inputs = dict(inputs)
        if override_post_image_pos_from_parts is not None:
            # Copy exact crop_R position_ids (2D or 3D M-RoPE `(3, B, L)`) into T tokens of dual_CF
            crop_inputs, crop_lay, _ = self.build_inputs(
                override_post_image_pos_from_parts, add_generation_prompt=True
            )
            crop_pos = self._compute_position_ids(crop_inputs)
            base_pos = self._compute_position_ids(fwd_inputs)
            pos = base_pos.clone()
            dual_t = layout.post_image_tokens
            crop_t = crop_lay.post_image_tokens
            if len(dual_t) != len(crop_t):
                raise AssertionError(
                    f"Post-image token length mismatch for block_all M-RoPE copy: {len(dual_t)} vs {len(crop_t)}"
                )
            d_idx = torch.as_tensor(dual_t, dtype=torch.long, device=pos.device)
            c_idx = torch.as_tensor(crop_t, dtype=torch.long, device=crop_pos.device)
            if pos.ndim == 3:
                pos[:, :, d_idx] = crop_pos[:, :, c_idx].to(pos.device)
            else:
                pos[:, d_idx] = crop_pos[:, c_idx].to(pos.device)
            fwd_inputs["position_ids"] = pos

        with self.layer_mask_hooks(bias_schedule or {}):
            self.forward_count += 1
            out = self.model(**fwd_inputs, use_cache=False)

        last_logits = out.logits[0, -1].float()
        if not torch.isfinite(last_logits).all():
            raise FloatingPointError(f"Non-finite logits detected on {self.model_id} ({self.dtype})")
        margin, p_yes, yn_mass = self.yes_no_margin_from_logits(last_logits)
        return {
            "margin": margin,
            "p_yes": p_yes,
            "yn_prob_mass": yn_mass,
            "vit_tokens_per_view": vit_tokens_per_view,
            "prefill_tokens": prefill_tokens,
            "layout": layout,
            "grids": grids,
        }

    def _compute_position_ids(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Obtain exact 2D or 3D M-RoPE `position_ids` (passes `mm_token_type_ids` on Qwen3-VL)."""
        import inspect

        seq_len = inputs["input_ids"].shape[1]
        bsz = inputs["input_ids"].shape[0]
        device = inputs["input_ids"].device
        core = getattr(self.model, "model", self.model)
        if hasattr(core, "get_rope_index"):
            sig = inspect.signature(core.get_rope_index)
            kwargs: Dict[str, Any] = {
                "input_ids": inputs["input_ids"],
                "image_grid_thw": inputs.get("image_grid_thw"),
                "video_grid_thw": inputs.get("video_grid_thw"),
                "attention_mask": inputs.get("attention_mask"),
            }
            if "mm_token_type_ids" in sig.parameters:
                mm = inputs.get("mm_token_type_ids")
                if mm is None:
                    mm = (inputs["input_ids"] == self.image_token_id).to(dtype=torch.int32)
                kwargs["mm_token_type_ids"] = mm
            pos, _ = core.get_rope_index(**kwargs)
            return pos.to(device)
        return torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)

    @torch.no_grad()
    def forward_kv_fork(
        self,
        crop_img: Image.Image,
        global_boxed_img: Image.Image,
        unary_text: str,
        rel_text: str,
    ) -> Dict[str, Any]:
        """Encode `[S, C]` ONCE, deep-copy KV-cache, and branch into `{U}` and `{G, R}`.

        Zero 4D attention mask overhead — uses native FlashAttn/SDPA on both branches.
        """
        parts_u = [("text", "Zoomed candidate region:"), ("img", crop_img), ("text", unary_text)]
        parts_d = [
            ("text", "Zoomed candidate region:"),
            ("img", crop_img),
            ("text", "Full image (red box marks candidate region):"),
            ("img", global_boxed_img),
            ("text", rel_text),
        ]

        in_u, lay_u, _ = self.build_inputs(parts_u, add_generation_prompt=True)
        in_d, lay_d, _ = self.build_inputs(parts_d, add_generation_prompt=True)

        prefix_end = lay_u.block_end(0)
        assert lay_d.block_end(0) == prefix_end, (
            f"Prefix [S, C, vision_end] mismatch between U and dual: {lay_u.block_end(0)} vs {lay_d.block_end(0)}"
        )
        assert torch.equal(
            in_u["input_ids"][0, :prefix_end], in_d["input_ids"][0, :prefix_end]
        ), "Prefix token IDs [S, C, vision_end] differ between fork branches!"

        # Build shared prefix inputs for `[S, C, <|vision_end|>]`
        pos_u_full = self._compute_position_ids(in_u)
        pos_d_full = self._compute_position_ids(in_d)
        prefix_ids = in_u["input_ids"][:, :prefix_end]
        prefix_mask = torch.ones_like(prefix_ids)
        prefix_pos = pos_u_full[:, :, :prefix_end] if pos_u_full.ndim == 3 else pos_u_full[:, :prefix_end]

        prefix_kwargs: Dict[str, Any] = {
            "input_ids": prefix_ids,
            "attention_mask": prefix_mask,
            "position_ids": prefix_pos,
            "pixel_values": in_u["pixel_values"][: self._crop_patch_count(in_u)],
            "use_cache": True,
        }
        if "mm_token_type_ids" in in_u and in_u["mm_token_type_ids"] is not None:
            prefix_kwargs["mm_token_type_ids"] = in_u["mm_token_type_ids"][:, :prefix_end]
        if "image_grid_thw" in in_u and in_u["image_grid_thw"] is not None:
            prefix_kwargs["image_grid_thw"] = in_u["image_grid_thw"][:1]

        self.forward_count += 1
        pref_out = self.model(**prefix_kwargs)
        shared_pkv = pref_out.past_key_values

        # Deep-copy cache before forking! (Mandatory trap guard)
        pkv_u = copy_past_key_values(shared_pkv)
        pkv_d = copy_past_key_values(shared_pkv)
        del shared_pkv, pref_out

        # Branch 1: {U} only (zero exterior leakage by construction)
        u_ids = in_u["input_ids"][:, prefix_end:]
        u_pos = pos_u_full[:, :, prefix_end:] if pos_u_full.ndim == 3 else pos_u_full[:, prefix_end:]
        u_cache_pos = torch.arange(prefix_end, in_u["input_ids"].shape[1], device=u_ids.device)
        u_kwargs: Dict[str, Any] = {
            "input_ids": u_ids,
            "attention_mask": torch.ones_like(in_u["input_ids"]),
            "position_ids": u_pos,
            "cache_position": u_cache_pos,
            "past_key_values": pkv_u,
            "use_cache": False,
        }
        if "mm_token_type_ids" in in_u and in_u["mm_token_type_ids"] is not None:
            u_kwargs["mm_token_type_ids"] = in_u["mm_token_type_ids"][:, prefix_end:]
        self.forward_count += 1
        out_u = self.model(**u_kwargs)
        m_cU, p_cU, yn_u = self.yes_no_margin_from_logits(out_u.logits[0, -1].float())
        del pkv_u, out_u

        # Branch 2: {G, R} continuing from cached [S, C, <|vision_end|>]
        d_ids = in_d["input_ids"][:, prefix_end:]
        d_pos = pos_d_full[:, :, prefix_end:] if pos_d_full.ndim == 3 else pos_d_full[:, prefix_end:]
        d_cache_pos = torch.arange(prefix_end, in_d["input_ids"].shape[1], device=d_ids.device)
        d_kwargs: Dict[str, Any] = {
            "input_ids": d_ids,
            "attention_mask": torch.ones_like(in_d["input_ids"]),
            "position_ids": d_pos,
            "cache_position": d_cache_pos,
            "past_key_values": pkv_d,
            "use_cache": False,
        }
        if "mm_token_type_ids" in in_d and in_d["mm_token_type_ids"] is not None:
            d_kwargs["mm_token_type_ids"] = in_d["mm_token_type_ids"][:, prefix_end:]
        if "pixel_values" in in_d and in_d["pixel_values"] is not None:
            crop_patches = self._crop_patch_count(in_d)
            d_kwargs["pixel_values"] = in_d["pixel_values"][crop_patches:]
        if "image_grid_thw" in in_d and in_d["image_grid_thw"] is not None:
            d_kwargs["image_grid_thw"] = in_d["image_grid_thw"][1:]

        self.forward_count += 1
        out_d = self.model(**d_kwargs)
        m_d, p_d, yn_d = self.yes_no_margin_from_logits(out_d.logits[0, -1].float())
        del pkv_d, out_d

        return {
            "m_cU": m_cU,
            "m_d": m_d,
            "p_cU": p_cU,
            "p_d": p_d,
            "yn_prob_mass_u": yn_u,
            "yn_prob_mass_d": yn_d,
            "vit_tokens_per_view": [e - s for s, e in lay_d.image_spans],
            "prefill_tokens": prefix_end + u_ids.shape[1] + d_ids.shape[1],
            "prefix_tokens": prefix_end,
            "branch_u_tokens": int(u_ids.shape[1]),
            "branch_d_tokens": int(d_ids.shape[1]),
        }

    def _crop_patch_count(self, inputs: Dict[str, torch.Tensor]) -> int:
        if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
            return int(inputs["image_grid_thw"][0].prod().item())
        return 0

    @torch.no_grad()
    def extract_visual_outputs(
        self,
        parts: Sequence[Tuple[str, Any]],
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]], Dict[str, torch.Tensor], ViewTokenLayout, List[Tuple[int, int]]]:
        """Capture ViT merged output (and Qwen3-VL DeepStack feature list if returned)."""
        inputs, layout, grids = self.build_inputs(parts, add_generation_prompt=True)
        vis_mod = get_vision_module(self.model)
        captured: Dict[str, Any] = {}

        def _cap_hook(module: torch.nn.Module, args: Tuple[Any, ...], output: Any):
            # transformers 5.x Qwen3VLVisionModel -> BaseModelOutputWithDeepstackFeatures
            if hasattr(output, "pooler_output") and torch.is_tensor(output.pooler_output):
                captured["main"] = output.pooler_output.detach().clone()
                ds_feats = getattr(output, "deepstack_features", None)
                if isinstance(ds_feats, (list, tuple)):
                    captured["deepstack"] = [x.detach().clone() for x in ds_feats if torch.is_tensor(x)]
            elif isinstance(output, tuple):
                captured["main"] = output[0].detach().clone()
                if len(output) > 1 and isinstance(output[1], (list, tuple)):
                    captured["deepstack"] = [x.detach().clone() for x in output[1] if torch.is_tensor(x)]
            elif torch.is_tensor(output):
                captured["main"] = output.detach().clone()

        h = vis_mod.register_forward_hook(_cap_hook)
        try:
            self.forward_count += 1
            self.model(**inputs, use_cache=False)
        finally:
            h.remove()

        if "main" not in captured:
            raise RuntimeError(f"Vision hook captured no output on {self.model_id} (check ModelOutput fields).")
        return captured["main"], captured.get("deepstack"), inputs, layout, grids

    @torch.no_grad()
    def forward_splice(
        self,
        parts_a: Sequence[Tuple[str, Any]],
        parts_b: Sequence[Tuple[str, Any]],
        inside_local_indices_global_view: Sequence[int],
    ) -> Dict[str, Any]:
        """`splice(a, b)`: take I (in-box global) ViT + DeepStack features from `a`, E from `b`."""
        main_a, ds_a, _, lay_a, _ = self.extract_visual_outputs(parts_a)
        main_b, ds_b, in_b, lay_b, grids_b = self.extract_visual_outputs(parts_b)

        n_crop = lay_b.crop_span[1] - lay_b.crop_span[0]
        # Offset into concatenated visual feature tensor for the global view (second image)
        target_rows = [n_crop + int(i) for i in inside_local_indices_global_view]
        spliced_main = _replace_tensor_rows(main_b, target_rows, main_a)
        deepstack_spliced = False
        spliced_ds: Optional[List[torch.Tensor]] = None
        if ds_a is not None and ds_b is not None and len(ds_a) == len(ds_b) and len(ds_a) > 0:
            spliced_ds = [_replace_tensor_rows(b_t, target_rows, a_t) for a_t, b_t in zip(ds_a, ds_b)]
            deepstack_spliced = True

        vis_mod = get_vision_module(self.model)

        def _splice_hook(module: torch.nn.Module, args: Tuple[Any, ...], output: Any):
            if hasattr(output, "pooler_output") and torch.is_tensor(output.pooler_output):
                new_out = copy.copy(output)
                new_out.pooler_output = spliced_main.to(output.pooler_output.device, output.pooler_output.dtype)
                if deepstack_spliced and spliced_ds is not None and hasattr(output, "deepstack_features"):
                    orig_ds = output.deepstack_features
                    new_out.deepstack_features = [
                        s_t.to(o_t.device, o_t.dtype) for s_t, o_t in zip(spliced_ds, orig_ds)
                    ]
                return new_out
            if isinstance(output, tuple):
                if deepstack_spliced and spliced_ds is not None and len(output) > 1:
                    return (spliced_main.to(output[0].device, output[0].dtype), spliced_ds) + output[2:]
                return (spliced_main.to(output[0].device, output[0].dtype),) + output[1:]
            return spliced_main.to(output.device, output.dtype)

        h = vis_mod.register_forward_hook(_splice_hook)
        try:
            self.forward_count += 1
            out = self.model(**in_b, use_cache=False)
        finally:
            h.remove()

        margin, p_yes, yn_mass = self.yes_no_margin_from_logits(out.logits[0, -1].float())
        return {
            "margin": margin,
            "p_yes": p_yes,
            "yn_prob_mass": yn_mass,
            "deepstack_spliced": deepstack_spliced,
            "vit_tokens_per_view": [e - s for s, e in lay_b.image_spans],
            "prefill_tokens": int(in_b["input_ids"].shape[1]),
            "grids": grids_b,
        }

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
