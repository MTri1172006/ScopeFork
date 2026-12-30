"""Unified execution engine for all `scopefork` v1 arms + matched-token baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from .masks import (
    build_block_all_exact_crop_R_schedule,
    build_block_span_schedule,
    build_excl_diag_schedule,
    build_lwrs_schedule,
    map_local_to_global_indices,
)
from .models import ScopeForkVLM
from .prompts import (
    EXCL_PREFIX_EXCLUDE,
    EXCL_PREFIX_PLACEBO,
    build_crop_R_parts,
    build_crop_U_parts,
    build_dual_CF_parts,
    build_global_only_parts,
    build_order_swap_parts,
    extract_unary_query,
    make_expr_text,
    make_unary_text,
)
from .utils import (
    assert_crop_identical,
    bbox_to_token_sets,
    blur_boxes_preserving_crop,
    blur_matched_area_distractor,
    boxes_to_token_indices,
    crop_safe,
    cuda_timer,
    draw_red_box,
    expand_box,
    fit_budget,
    fork_score,
    get_peak_vram_gb,
)


@dataclass
class PreparedViews:
    """Prepared crops & boxed global views with verified bit-identical crop pixels."""

    crop_img: Image.Image
    crop_matched_img: Image.Image
    global_orig: Image.Image
    global_gt_mask: Image.Image
    global_dist_mask: Image.Image
    global_matched_orig: Image.Image
    gt_mask_area: float
    dist_mask_area: float
    candidate_box: List[float]
    expanded_box: List[float]


def prepare_views(
    image: Image.Image,
    candidate_box: Sequence[float],
    gt_boxes: Sequence[Sequence[float]],
    distractor_box: Optional[Sequence[float]],
    cfg: Dict[str, Any],
) -> PreparedViews:
    """Build C, G (orig / gt_mask / dist_mask), and matched-token views with trap assertions."""
    bcfg = cfg["budgets"]
    tok_px = int(bcfg["tok_pixels"])
    c_px = int(bcfg["crop_tokens"]) * tok_px
    g_px = int(bcfg["global_tokens"]) * tok_px
    cm_px = int(bcfg["hires_crop_tokens"]) * tok_px
    gm_px = int(bcfg["global_matched_tokens"]) * tok_px
    min_c = int(bcfg["min_crop_pixels"])
    margin = float(bcfg["expand_margin"])
    min_pad = float(bcfg["min_pad_px"])
    radius = float(bcfg["blur_radius"])
    thick = int(bcfg["box_outline_px"])

    rgb = image.convert("RGB")
    exp_box = expand_box(candidate_box, rgb.size, margin=margin, min_pad_px=min_pad)

    gt_img_raw, gt_area = blur_boxes_preserving_crop(rgb, gt_boxes, preserve_box=exp_box, radius=radius)
    if distractor_box is not None:
        target_area_px = gt_area * float(rgb.width * rgb.height)
        dist_img_raw, dist_area = blur_matched_area_distractor(
            rgb,
            distractor_box=distractor_box,
            target_area_px=target_area_px,
            preserve_box=exp_box,
            gt_boxes=gt_boxes,
            radius=radius,
        )
    else:
        dist_img_raw, dist_area = rgb.copy(), 0.0

    # Mandatory trap assertion: crop pixels MUST be bit-identical under gt_mask and dist_mask
    assert_crop_identical(gt_img_raw, dist_img_raw, exp_box)

    crop_raw = crop_safe(rgb, exp_box)
    crop_img = fit_budget(crop_raw, target_pixels=c_px, min_pixels=min_c)
    crop_matched_img = fit_budget(crop_raw, target_pixels=cm_px, min_pixels=min_c)

    g_orig = fit_budget(draw_red_box(rgb, candidate_box, thickness=thick), target_pixels=g_px)
    g_gt = fit_budget(draw_red_box(gt_img_raw, candidate_box, thickness=thick), target_pixels=g_px)
    g_dist = fit_budget(draw_red_box(dist_img_raw, candidate_box, thickness=thick), target_pixels=g_px)
    g_matched = fit_budget(draw_red_box(rgb, candidate_box, thickness=thick), target_pixels=gm_px)

    return PreparedViews(
        crop_img=crop_img,
        crop_matched_img=crop_matched_img,
        global_orig=g_orig,
        global_gt_mask=g_gt,
        global_dist_mask=g_dist,
        global_matched_orig=g_matched,
        gt_mask_area=gt_area,
        dist_mask_area=dist_area,
        candidate_box=list(candidate_box),
        expanded_box=exp_box,
    )


def _select_global_view(views: PreparedViews, mask_arm: str) -> Image.Image:
    if mask_arm == "orig":
        return views.global_orig
    if mask_arm == "gt_mask":
        return views.global_gt_mask
    if mask_arm == "dist_mask":
        return views.global_dist_mask
    raise ValueError(f"Unknown mask_arm: {mask_arm}")


def run_arm(
    vlm: ScopeForkVLM,
    arm: str,
    views: PreparedViews,
    expr: str,
    unary_phrase: Optional[str] = None,
    mask_arm: str = "orig",
    gt_boxes: Optional[Sequence[Sequence[float]]] = None,
    distractor_box: Optional[Sequence[float]] = None,
    img_wh: Optional[Tuple[int, int]] = None,
    lwrs_window: Optional[Sequence[int]] = None,
    lwrs_beta: float = 1e9,
    fork_lam: float = 0.5,
    excl_variant: str = "neutral",
    excl_block_mode: str = "none",
    prompt_style: str = "match",
    dilate_cells: int = 0,
    outline_px: int = 4,
) -> Dict[str, Any]:
    """Execute any locked Spec v1 arm and return standardized score + cost telemetry."""
    vlm.reset_counters()
    u_phrase = extract_unary_query(expr) if unary_phrase is None else unary_phrase
    g_img = _select_global_view(views, mask_arm)
    unary_gate_skipped = False

    with cuda_timer() as t:
        if arm == "crop_U":
            res = vlm.forward_yes_no(build_crop_U_parts(views.crop_img, u_phrase or expr))
            score = res["margin"]
        elif arm == "crop_R":
            res = vlm.forward_yes_no(
                build_crop_R_parts(views.crop_img, expr, excl_variant=excl_variant, prompt_style=prompt_style)
            )
            score = res["margin"]
        elif arm == "crop_matched":
            res = vlm.forward_yes_no(
                build_crop_R_parts(views.crop_matched_img, expr, excl_variant="neutral", prompt_style=prompt_style)
            )
            score = res["margin"]
        elif arm == "global_matched":
            res = vlm.forward_yes_no(
                build_global_only_parts(views.global_matched_orig, expr, prompt_style=prompt_style)
            )
            score = res["margin"]
        elif arm == "dual_CF":
            res = vlm.forward_yes_no(
                build_dual_CF_parts(views.crop_img, g_img, expr, excl_variant=excl_variant, prompt_style=prompt_style)
            )
            score = res["margin"]
        elif arm in ("order_swap", "dual_GF"):
            res = vlm.forward_yes_no(
                build_order_swap_parts(g_img, views.crop_img, expr, excl_variant=excl_variant, prompt_style=prompt_style)
            )
            score = res["margin"]
        elif arm == "fork":
            if not u_phrase.strip():
                # No clean head noun after stripping relations -> skip unary gate (s = m_d)
                unary_gate_skipped = True
                res_d = vlm.forward_yes_no(
                    build_dual_CF_parts(views.crop_img, g_img, expr, excl_variant=excl_variant, prompt_style=prompt_style)
                )
                m_d = res_d["margin"]
                res = {
                    **res_d,
                    "m_cU": None,
                    "m_d": m_d,
                    "score_poe": m_d,
                    "score_min": m_d,
                    "score_linear": m_d,
                    "unary_gate_skipped": True,
                }
                score = m_d
            else:
                fk = vlm.forward_kv_fork(
                    crop_img=views.crop_img,
                    global_boxed_img=g_img,
                    unary_text=make_unary_text(u_phrase),
                    rel_text=make_expr_text(expr, excl_variant=excl_variant, prompt_style=prompt_style),
                )
                s_poe = fork_score(fk["m_cU"], fk["m_d"], mode="poe")
                s_min = fork_score(fk["m_cU"], fk["m_d"], mode="min")
                s_lin = fork_score(fk["m_cU"], fk["m_d"], mode="linear", lam=fork_lam)
                res = {**fk, "score_poe": s_poe, "score_min": s_min, "score_linear": s_lin, "unary_gate_skipped": False}
                score = s_poe
        elif arm == "dual_no_cache_reuse":
            r_d = vlm.forward_yes_no(
                build_dual_CF_parts(views.crop_img, g_img, expr, excl_variant=excl_variant, prompt_style=prompt_style)
            )
            if not u_phrase.strip():
                unary_gate_skipped = True
                score = r_d["margin"]
                res = {
                    "m_cU": None,
                    "m_d": score,
                    "score_poe": score,
                    "score_min": score,
                    "score_linear": score,
                    "unary_gate_skipped": True,
                    "vit_tokens_per_view": r_d["vit_tokens_per_view"],
                    "prefill_tokens": r_d["prefill_tokens"],
                }
            else:
                r_u = vlm.forward_yes_no(build_crop_U_parts(views.crop_img, u_phrase))
                score = fork_score(r_u["margin"], r_d["margin"], mode="poe")
                res = {
                    "m_cU": r_u["margin"],
                    "m_d": r_d["margin"],
                    "score_poe": score,
                    "score_min": fork_score(r_u["margin"], r_d["margin"], mode="min"),
                    "score_linear": fork_score(r_u["margin"], r_d["margin"], mode="linear", lam=fork_lam),
                    "unary_gate_skipped": False,
                    "vit_tokens_per_view": r_u["vit_tokens_per_view"] + r_d["vit_tokens_per_view"],
                    "prefill_tokens": r_u["prefill_tokens"] + r_d["prefill_tokens"],
                }
        elif arm == "block_all":
            dual_parts = build_dual_CF_parts(views.crop_img, g_img, expr, excl_variant=excl_variant, prompt_style=prompt_style)
            crop_parts = build_crop_R_parts(views.crop_img, expr, excl_variant=excl_variant, prompt_style=prompt_style)
            _, dual_lay, _ = vlm.build_inputs(dual_parts, add_generation_prompt=True)
            sched = build_block_all_exact_crop_R_schedule(vlm.num_layers, dual_lay)
            res = vlm.forward_yes_no(
                dual_parts,
                bias_schedule=sched,
                override_post_image_pos_from_parts=crop_parts,
            )
            score = res["margin"]
        elif arm in ("block_E", "lwrs", "block_obj_gt", "block_obj_dist", "excl_diag"):
            dual_parts = build_dual_CF_parts(views.crop_img, g_img, expr, excl_variant=excl_variant, prompt_style=prompt_style)
            in_dual, dual_lay, grids = vlm.build_inputs(dual_parts, add_generation_prompt=True)
            g_grid = grids[1]
            wh = img_wh or views.global_orig.size
            _, e_local = bbox_to_token_sets(
                views.candidate_box, wh, g_grid, dilate_cells=dilate_cells, outline_px=outline_px
            )
            if arm == "block_E":
                e_abs = map_local_to_global_indices(e_local, dual_lay.global_span)
                sched = build_block_span_schedule(vlm.num_layers, dual_lay.seq_len, dual_lay.post_image_tokens, e_abs)
            elif arm == "lwrs":
                if not lwrs_window:
                    raise ValueError("lwrs requires non-empty `lwrs_window`.")
                sched = build_lwrs_schedule(
                    vlm.num_layers, dual_lay, e_local, window_layers=lwrs_window, beta=lwrs_beta
                )
            elif arm == "block_obj_gt":
                obj_local = boxes_to_token_indices(gt_boxes or [], wh, g_grid)
                obj_abs = map_local_to_global_indices(obj_local, dual_lay.global_span)
                sched = build_block_span_schedule(vlm.num_layers, dual_lay.seq_len, dual_lay.post_image_tokens, obj_abs)
            elif arm == "block_obj_dist":
                d_boxes = [distractor_box] if distractor_box is not None else []
                obj_local = boxes_to_token_indices(d_boxes, wh, g_grid)
                obj_abs = map_local_to_global_indices(obj_local, dual_lay.global_span)
                sched = build_block_span_schedule(vlm.num_layers, dual_lay.seq_len, dual_lay.post_image_tokens, obj_abs)
            else:  # excl_diag
                phrase = EXCL_PREFIX_EXCLUDE if excl_variant == "exclude" else (
                    EXCL_PREFIX_PLACEBO if excl_variant in ("placebo", "length_matched_placebo") else ""
                )
                excl_toks = vlm.find_phrase_token_indices(in_dual["input_ids"][0].tolist(), phrase)
                sched = build_excl_diag_schedule(
                    vlm.num_layers, dual_lay, e_local, block_mode=excl_block_mode, excl_clause_indices=excl_toks
                )
            res = vlm.forward_yes_no(dual_parts, bias_schedule=sched)
            score = res["margin"]
        elif arm.startswith("splice_"):
            # splice_dd, splice_gd, splice_dg, splice_gg
            code = arm.split("_", 1)[1]
            map_code = {"d": "dist_mask", "g": "gt_mask"}
            img_a = _select_global_view(views, map_code[code[0]])
            img_b = _select_global_view(views, map_code[code[1]])
            parts_a = build_dual_CF_parts(views.crop_img, img_a, expr, excl_variant="neutral")
            parts_b = build_dual_CF_parts(views.crop_img, img_b, expr, excl_variant="neutral")
            _, _, grids = vlm.build_inputs(parts_b, add_generation_prompt=True)
            wh = img_wh or views.global_orig.size
            i_local, _ = bbox_to_token_sets(
                views.candidate_box, wh, grids[1], dilate_cells=dilate_cells, outline_px=outline_px
            )
            res = vlm.forward_splice(parts_a, parts_b, inside_local_indices_global_view=i_local)
            score = res["margin"]
        else:
            raise ValueError(f"Unknown scopefork arm: {arm}")

    return {
        "arm": arm,
        "mask_arm": mask_arm,
        "prompt_style": prompt_style,
        "unary_gate_skipped": bool(unary_gate_skipped),
        "score": float(score),
        "raw": {k: v for k, v in res.items() if k not in ("layout", "grids")},
        "latency_ms": float(t["ms"]),
        "forward_count": int(vlm.forward_count),
        "attn_backend": vlm.attn_implementation,
        "dtype": str(vlm.dtype),
        "device": str(vlm.device),
        "peak_vram_gb": get_peak_vram_gb(),
    }
