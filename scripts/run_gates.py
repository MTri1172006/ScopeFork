#!/usr/bin/env python3
"""Run locked `scopefork` v1 Go/No-Go diagnostic gates: smoke, G0, G1, G2, G3.

Saves full per-sample JSONL (auto-resumable), summary JSON, and SHA-256 checksums.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import (
    ScopeSample,
    build_synthetic_smoke_bundle,
    load_manifest,
    partition_manifest,
)
from src.models import ScopeForkVLM
from src.scopefork import prepare_views, run_arm
from src.utils import (
    append_jsonl,
    cluster_delta_bootstrap_ci,
    cluster_paired_bootstrap_ci,
    compute_continuous_leak_ci,
    compute_delta_fpr_at_tpr,
    compute_matched_tpr_threshold,
    compute_pair_accuracy,
    compute_r_axes,
    compute_vit_share,
    fpr_at_threshold,
    load_config,
    load_jsonl_resume,
    seed_everything,
    summarize_latency_ms,
    write_checksums,
)


def _score_samples(
    vlm: ScopeForkVLM,
    samples: Sequence[ScopeSample],
    arm: str,
    mask_arm: str,
    cfg: Dict[str, Any],
    log_path: Path,
    extra_kwargs: Optional[Dict[str, Any]] = None,
    resume: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Run one (arm, mask_arm) configuration over `samples` with JSONL auto-resume."""
    tag = f"{arm}__{mask_arm}"
    if extra_kwargs:
        if extra_kwargs.get("lwrs_window"):
            ws = "-".join(str(x) for x in extra_kwargs["lwrs_window"])
            tag += f"__w{ws}_b{extra_kwargs.get('lwrs_beta', 1e9):.0e}"
        if extra_kwargs.get("prompt_style", "match") != "match":
            tag += f"__ps-{extra_kwargs['prompt_style']}"
        if extra_kwargs.get("excl_variant", "neutral") != "neutral":
            tag += f"__ev-{extra_kwargs['excl_variant']}"
        if extra_kwargs.get("excl_block_mode", "none") != "none":
            tag += f"__eb-{extra_kwargs['excl_block_mode']}"

    done = load_jsonl_resume(log_path, key_field="row_key") if resume else {}
    out: Dict[str, Dict[str, Any]] = {}
    img_cache: Dict[str, Image.Image] = {}

    for s in samples:
        rk = f"{tag}::{s.sample_id}"
        if rk in done:
            out[s.sample_id] = done[rk]
            continue
        if s.image_path not in img_cache:
            # Keep memory bounded on Kaggle host RAM
            if len(img_cache) > 8:
                img_cache.clear()
            img_cache[s.image_path] = Image.open(s.image_path).convert("RGB")
        img = img_cache[s.image_path]
        views = prepare_views(img, s.candidate_box, s.gt_boxes, s.distractor_box, cfg)
        kw = dict(extra_kwargs or {})
        rec = run_arm(
            vlm=vlm,
            arm=arm,
            views=views,
            expr=s.expr,
            unary_phrase=s.unary_phrase,
            mask_arm=mask_arm,
            gt_boxes=s.gt_boxes,
            distractor_box=s.distractor_box,
            img_wh=tuple(s.img_wh),
            fork_lam=float(cfg["verification"]["fork_lambda_dev"]),
            dilate_cells=int(cfg["budgets"]["token_box_dilate_cells"]),
            outline_px=int(cfg["budgets"]["box_outline_px"]),
            **kw,
        )
        row = {
            "row_key": rk,
            "sample_id": s.sample_id,
            "image_id": s.image_id,
            "split_role": s.split_role,
            "pair_id": s.pair_id,
            "gt_mask_area": views.gt_mask_area,
            "dist_mask_area": views.dist_mask_area,
            **rec,
        }
        append_jsonl(log_path, row)
        out[s.sample_id] = row
    return out


def _pair_scores(ctx_pairs: Sequence[Tuple[ScopeSample, ScopeSample]], res: Dict[str, Dict[str, Any]]) -> Tuple[List[float], List[float], List[str]]:
    ps, ns, cids = [], [], []
    for p_s, n_s in ctx_pairs:
        if p_s.sample_id in res and n_s.sample_id in res:
            ps.append(float(res[p_s.sample_id]["score"]))
            ns.append(float(res[n_s.sample_id]["score"]))
            cids.append(p_s.image_id)
    return ps, ns, cids


def _delta_summary(
    p_samples: Sequence[ScopeSample],
    nu_samples: Sequence[ScopeSample],
    res_p: Dict[str, Dict[str, Any]],
    res_d: Dict[str, Dict[str, Any]],
    res_g: Dict[str, Dict[str, Any]],
    target_tpr: float,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    ps = [float(res_p[s.sample_id]["score"]) for s in p_samples if s.sample_id in res_p]
    ds = [float(res_d[s.sample_id]["score"]) for s in nu_samples if s.sample_id in res_d and s.sample_id in res_g]
    gs = [float(res_g[s.sample_id]["score"]) for s in nu_samples if s.sample_id in res_d and s.sample_id in res_g]
    cids = [s.image_id for s in nu_samples if s.sample_id in res_d and s.sample_id in res_g]
    stats = compute_delta_fpr_at_tpr(ps, ds, gs, target_tpr=target_tpr)
    ci = cluster_delta_bootstrap_ci(
        ps, ds, gs, None, None, cids, target_tpr=target_tpr, n_resamples=n_boot, seed=seed, tau_a=stats["tau"]
    )
    cont = compute_continuous_leak_ci(ds, gs, cids, n_resamples=n_boot, seed=seed)
    return {
        **stats,
        "ci_lo": ci["ci_lo"],
        "ci_hi": ci["ci_hi"],
        "n_clusters": ci["n_clusters"],
        "cont_shift_dist_minus_gt": cont,
    }


def run_smoke(vlm: ScopeForkVLM, cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Zero-real-data GPU pre-flight verifying every arm, non-NaN logits, block_all==crop_R, KV-fork, and splice."""
    samples = build_synthetic_smoke_bundle(out_dir / "smoke_imgs")
    log = out_dir / "smoke.jsonl"
    if log.exists():
        log.unlink()
    checks: Dict[str, Any] = {}
    for arm in ("crop_U", "crop_R", "dual_CF", "order_swap", "fork", "block_all", "block_E", "splice_dd", "splice_gd", "splice_dg", "splice_gg"):
        mask = "dist_mask" if arm in ("order_swap", "block_E") else "orig"
        r = _score_samples(vlm, samples[:1], arm, mask, cfg, log, resume=False)
        row = r[samples[0].sample_id]
        checks[arm] = {
            "score": row["score"],
            "raw_m_cU": row["raw"].get("m_cU"),
            "raw_m_d": row["raw"].get("m_d"),
            "yn_prob_mass": row["raw"].get("yn_prob_mass", row["raw"].get("yn_prob_mass_d")),
            "latency_ms": row["latency_ms"],
            "forwards": row["forward_count"],
            "deepstack_spliced": row["raw"].get("deepstack_spliced"),
            "finite": math.isfinite(row["score"]),
        }

    block_all_diff = abs(checks["block_all"]["score"] - checks["crop_R"]["score"])
    fork_cu_diff = abs(checks["fork"]["raw_m_cU"] - checks["crop_U"]["score"])
    fork_d_diff = abs(checks["fork"]["raw_m_d"] - checks["dual_CF"]["score"])
    yn_ok = all((v["yn_prob_mass"] or 0.0) >= 0.50 for v in checks.values() if v["yn_prob_mass"] is not None)
    all_finite = all(v["finite"] for v in checks.values())
    all_ok = all_finite and yn_ok and block_all_diff < 0.05 and fork_cu_diff < 0.05 and fork_d_diff < 0.05
    return {
        "gate": "smoke",
        "pass": bool(all_ok),
        "block_all_vs_crop_R_abs_diff": block_all_diff,
        "fork_m_cU_vs_crop_U_abs_diff": fork_cu_diff,
        "fork_m_d_vs_dual_CF_abs_diff": fork_d_diff,
        "yn_mass_ok": bool(yn_ok),
        "deepstack_spliced": checks["splice_dd"]["deepstack_spliced"],
        "checks": checks,
    }


def run_g0(vlm: ScopeForkVLM, samples: Sequence[ScopeSample], cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    parts = partition_manifest(samples)
    gcfg = cfg["gates"]
    n_boot = int(gcfg["bootstrap_resamples"])
    tpr = float(cfg["verification"]["target_tpr"])
    log = out_dir / "g0.jsonl"

    r_crop = _score_samples(vlm, samples, "crop_R", "orig", cfg, log)
    r_dual_o = _score_samples(vlm, samples, "dual_CF", "orig", cfg, log)
    r_dual_d = _score_samples(vlm, parts["N_u"], "dual_CF", "dist_mask", cfg, log)
    r_dual_g = _score_samples(vlm, parts["N_u"], "dual_CF", "gt_mask", cfg, log)

    pc, nc, cids = _pair_scores(parts["CTX"], r_crop)
    pd, nd, _ = _pair_scores(parts["CTX"], r_dual_o)
    a_crop = compute_pair_accuracy(pc, nc)
    a_dual = compute_pair_accuracy(pd, nd)

    ind_crop = [1.0 if p > n else (0.5 if abs(p - n) <= 1e-7 else 0.0) for p, n in zip(pc, nc)]
    ind_dual = [1.0 if p > n else (0.5 if abs(p - n) <= 1e-7 else 0.0) for p, n in zip(pd, nd)]
    gain_ci = cluster_paired_bootstrap_ci(ind_dual, ind_crop, cids, n_resamples=n_boot, seed=cfg["seed"])

    delta_dual = _delta_summary(parts["P"], parts["N_u"], r_dual_o, r_dual_d, r_dual_g, tpr, n_boot, cfg["seed"])
    passed = (
        len(parts["CTX"]) >= int(gcfg["g0_min_pairs"])
        and gain_ci["mean"] >= float(gcfg["g0_min_dual_gain_pp"]) / 100.0
        and gain_ci["ci_lo"] > 0.0
        and delta_dual["delta"] >= float(gcfg["g0_min_delta_dual_pp"]) / 100.0
        and delta_dual["ci_lo"] > 0.0
    )
    return {
        "gate": "G0",
        "pass": bool(passed),
        "n_pairs": len(parts["CTX"]),
        "n_nu": len(parts["N_u"]),
        "A_crop": a_crop,
        "A_dual": a_dual,
        "A_gain": gain_ci,
        "delta_dual": delta_dual,
        "crop_lat": summarize_latency_ms([r["latency_ms"] for r in r_crop.values()]),
        "dual_lat": summarize_latency_ms([r["latency_ms"] for r in r_dual_o.values()]),
    }


def run_g1(vlm: ScopeForkVLM, samples: Sequence[ScopeSample], cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    parts = partition_manifest(samples)
    n_boot = int(cfg["gates"]["bootstrap_resamples"])
    tpr = float(cfg["verification"]["target_tpr"])
    log = out_dir / "g1.jsonl"

    cf_p = _score_samples(vlm, parts["P"], "dual_CF", "orig", cfg, log)
    cf_d = _score_samples(vlm, parts["N_u"], "dual_CF", "dist_mask", cfg, log)
    cf_g = _score_samples(vlm, parts["N_u"], "dual_CF", "gt_mask", cfg, log)
    gf_p = _score_samples(vlm, parts["P"], "order_swap", "orig", cfg, log)
    gf_d = _score_samples(vlm, parts["N_u"], "order_swap", "dist_mask", cfg, log)
    gf_g = _score_samples(vlm, parts["N_u"], "order_swap", "gt_mask", cfg, log)

    d_cf = _delta_summary(parts["P"], parts["N_u"], cf_p, cf_d, cf_g, tpr, n_boot, cfg["seed"])
    d_gf = _delta_summary(parts["P"], parts["N_u"], gf_p, gf_d, gf_g, tpr, n_boot, cfg["seed"])
    ratio = d_cf["delta"] / d_gf["delta"] if abs(d_gf["delta"]) > 1e-12 else float("nan")
    order_is_fix = math.isfinite(ratio) and ratio <= float(cfg["gates"]["g1_order_fix_ratio"])
    return {
        "gate": "G1",
        "order_is_fix_stop_lwrs": bool(order_is_fix),
        "delta_CF": d_cf,
        "delta_GF": d_gf,
        "ratio_CF_over_GF": ratio,
    }


def run_g2(vlm: ScopeForkVLM, samples: Sequence[ScopeSample], cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    parts = partition_manifest(samples)
    gcfg = cfg["gates"]
    n_boot = int(gcfg["bootstrap_resamples"])
    tpr = float(cfg["verification"]["target_tpr"])
    log = out_dir / "g2.jsonl"

    # (a) block_all == crop_R sanity check
    r_crop = _score_samples(vlm, samples, "crop_R", "orig", cfg, log)
    r_ball = _score_samples(vlm, samples, "block_all", "orig", cfg, log)
    agree = [
        1.0 if ((r_crop[s.sample_id]["score"] >= 0.0) == (r_ball[s.sample_id]["score"] >= 0.0)) else 0.0
        for s in samples
    ]
    agree_rate = float(np.mean(agree)) if agree else 0.0

    # (b) Dual baseline & ViT+DeepStack splice(a, b) Shapley share
    d_p = _score_samples(vlm, parts["P"], "dual_CF", "orig", cfg, log)
    d_d = _score_samples(vlm, parts["N_u"], "dual_CF", "dist_mask", cfg, log)
    d_g = _score_samples(vlm, parts["N_u"], "dual_CF", "gt_mask", cfg, log)
    delta_dual = _delta_summary(parts["P"], parts["N_u"], d_p, d_d, d_g, tpr, n_boot, cfg["seed"])

    tau = delta_dual["tau"]
    splice_fprs: Dict[str, float] = {}
    deepstack_flag = False
    for sp in ("splice_dd", "splice_gd", "splice_dg", "splice_gg"):
        sr = _score_samples(vlm, parts["N_u"], sp, "orig", cfg, log)
        scores = [float(sr[s.sample_id]["score"]) for s in parts["N_u"]]
        splice_fprs[sp] = fpr_at_threshold(scores, tau)
        deepstack_flag = deepstack_flag or any(bool(r["raw"].get("deepstack_spliced")) for r in sr.values())
    vit_share = compute_vit_share(
        splice_fprs["splice_dd"], splice_fprs["splice_gd"], splice_fprs["splice_dg"], splice_fprs["splice_gg"]
    )

    # (c) block_E + block_obj controls
    be_p = _score_samples(vlm, parts["P"], "block_E", "orig", cfg, log)
    be_d = _score_samples(vlm, parts["N_u"], "block_E", "dist_mask", cfg, log)
    be_g = _score_samples(vlm, parts["N_u"], "block_E", "gt_mask", cfg, log)
    delta_be = _delta_summary(parts["P"], parts["N_u"], be_p, be_d, be_g, tpr, n_boot, cfg["seed"])
    block_e_cut = 1.0 - (delta_be["delta"] / delta_dual["delta"]) if abs(delta_dual["delta"]) > 1e-12 else float("nan")

    bg_p = _score_samples(vlm, parts["P"], "block_obj_gt", "orig", cfg, log)
    bg_d = _score_samples(vlm, parts["N_u"], "block_obj_gt", "dist_mask", cfg, log)
    bg_g = _score_samples(vlm, parts["N_u"], "block_obj_gt", "gt_mask", cfg, log)
    delta_bobj_gt = _delta_summary(parts["P"], parts["N_u"], bg_p, bg_d, bg_g, tpr, n_boot, cfg["seed"])

    bd_p = _score_samples(vlm, parts["P"], "block_obj_dist", "orig", cfg, log)
    bd_d = _score_samples(vlm, parts["N_u"], "block_obj_dist", "dist_mask", cfg, log)
    bd_g = _score_samples(vlm, parts["N_u"], "block_obj_dist", "gt_mask", cfg, log)
    delta_bobj_dist = _delta_summary(parts["P"], parts["N_u"], bd_p, bd_d, bd_g, tpr, n_boot, cfg["seed"])

    # (d) excl_diag 3x3 DiD knockout matrix
    excl_matrix: Dict[str, Dict[str, Any]] = {}
    for ev in ("neutral", "exclude", "placebo"):
        excl_matrix[ev] = {}
        for bm in ("none", "T_to_E", "excl_to_E"):
            if ev != "exclude" and bm == "excl_to_E":
                excl_matrix[ev][bm] = None
                continue
            kw = {"excl_variant": ev, "excl_block_mode": bm}
            ep = _score_samples(vlm, parts["P"], "excl_diag", "orig", cfg, log, extra_kwargs=kw)
            ed = _score_samples(vlm, parts["N_u"], "excl_diag", "dist_mask", cfg, log, extra_kwargs=kw)
            eg = _score_samples(vlm, parts["N_u"], "excl_diag", "gt_mask", cfg, log, extra_kwargs=kw)
            excl_matrix[ev][bm] = _delta_summary(parts["P"], parts["N_u"], ep, ed, eg, tpr, n_boot, cfg["seed"])

    passed_a = agree_rate >= float(gcfg["g2_block_all_min_agree"])
    passed_b = math.isfinite(vit_share) and vit_share <= float(gcfg["g2_max_vit_share"])
    passed_c = math.isfinite(block_e_cut) and block_e_cut >= float(gcfg["g2_min_block_e_cut"])
    return {
        "gate": "G2",
        "pass_block_all_bug_check": bool(passed_a),
        "block_all_agree_rate": agree_rate,
        "vit_share": vit_share,
        "deepstack_spliced": deepstack_flag,
        "splice_fprs": splice_fprs,
        "block_E_cut": block_e_cut,
        "delta_dual": delta_dual,
        "delta_block_E": delta_be,
        "delta_block_obj_gt": delta_bobj_gt,
        "delta_block_obj_dist": delta_bobj_dist,
        "excl_diag_3x3": excl_matrix,
        "pass_lwrs_viable": bool(passed_a and passed_b and passed_c),
    }


def run_g3(vlm: ScopeForkVLM, samples: Sequence[ScopeSample], cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Screen six 4-layer windows at beta=inf, then beta in {2, 4} on best 2 windows."""
    parts = partition_manifest(samples)
    lcfg = cfg["lwrs"]
    gcfg = cfg["gates"]
    n_boot = int(gcfg["bootstrap_resamples"])
    tpr = float(cfg["verification"]["target_tpr"])
    log = out_dir / "g3.jsonl"

    r_crop = _score_samples(vlm, samples, "crop_R", "orig", cfg, log)
    r_dual_o = _score_samples(vlm, samples, "dual_CF", "orig", cfg, log)
    r_dual_d = _score_samples(vlm, parts["N_u"], "dual_CF", "dist_mask", cfg, log)
    r_dual_g = _score_samples(vlm, parts["N_u"], "dual_CF", "gt_mask", cfg, log)
    r_fork_o = _score_samples(vlm, samples, "fork", "orig", cfg, log)
    r_fork_d = _score_samples(vlm, parts["N_u"], "fork", "dist_mask", cfg, log)
    r_fork_g = _score_samples(vlm, parts["N_u"], "fork", "gt_mask", cfg, log)

    a_crop = compute_pair_accuracy(*_pair_scores(parts["CTX"], r_crop)[:2])
    a_dual = compute_pair_accuracy(*_pair_scores(parts["CTX"], r_dual_o)[:2])
    a_fork = compute_pair_accuracy(*_pair_scores(parts["CTX"], r_fork_o)[:2])
    d_dual = _delta_summary(parts["P"], parts["N_u"], r_dual_o, r_dual_d, r_dual_g, tpr, n_boot, cfg["seed"])
    d_fork = _delta_summary(parts["P"], parts["N_u"], r_fork_o, r_fork_d, r_fork_g, tpr, n_boot, cfg["seed"])
    fork_axes = compute_r_axes(d_fork["delta"], d_dual["delta"], a_fork, a_crop, a_dual)

    w_size = int(lcfg["window_size"])
    starts = [int(s) for s in lcfg["window_starts_28"] if int(s) + w_size <= vlm.num_layers]
    screen_results: List[Dict[str, Any]] = []
    for st in starts:
        win = list(range(st, st + w_size))
        kw = {"lwrs_window": win, "lwrs_beta": float(lcfg["screen_beta"])}
        wp = _score_samples(vlm, samples, "lwrs", "orig", cfg, log, extra_kwargs=kw)
        wd = _score_samples(vlm, parts["N_u"], "lwrs", "dist_mask", cfg, log, extra_kwargs=kw)
        wg = _score_samples(vlm, parts["N_u"], "lwrs", "gt_mask", cfg, log, extra_kwargs=kw)
        a_w = compute_pair_accuracy(*_pair_scores(parts["CTX"], wp)[:2])
        d_w = _delta_summary(parts["P"], parts["N_u"], wp, wd, wg, tpr, n_boot, cfg["seed"])
        axes = compute_r_axes(d_w["delta"], d_dual["delta"], a_w, a_crop, a_dual)
        screen_results.append({"window": win, "beta": float(lcfg["screen_beta"]), "A": a_w, "delta": d_w, **axes})

    screen_results.sort(key=lambda r: (r["R_sum"] if math.isfinite(r["R_sum"]) else -1e9), reverse=True)
    tuned: List[Dict[str, Any]] = list(screen_results)
    for best in screen_results[:2]:
        for beta in lcfg["finetune_betas"]:
            kw = {"lwrs_window": best["window"], "lwrs_beta": float(beta)}
            wp = _score_samples(vlm, samples, "lwrs", "orig", cfg, log, extra_kwargs=kw)
            wd = _score_samples(vlm, parts["N_u"], "lwrs", "dist_mask", cfg, log, extra_kwargs=kw)
            wg = _score_samples(vlm, parts["N_u"], "lwrs", "gt_mask", cfg, log, extra_kwargs=kw)
            a_w = compute_pair_accuracy(*_pair_scores(parts["CTX"], wp)[:2])
            d_w = _delta_summary(parts["P"], parts["N_u"], wp, wd, wg, tpr, n_boot, cfg["seed"])
            axes = compute_r_axes(d_w["delta"], d_dual["delta"], a_w, a_crop, a_dual)
            tuned.append({"window": best["window"], "beta": float(beta), "A": a_w, "delta": d_w, **axes})

    tuned.sort(key=lambda r: (r["R_sum"] if math.isfinite(r["R_sum"]) else -1e9), reverse=True)
    winner = tuned[0] if tuned else {}
    passed = (
        bool(winner)
        and math.isfinite(winner["R_sum"])
        and winner["R_sum"] >= float(gcfg["g3_min_r_sum"])
        and math.isfinite(fork_axes["R_sum"])
        and (winner["R_sum"] - fork_axes["R_sum"]) >= float(gcfg["g3_min_margin_over_fork"])
    )
    return {
        "gate": "G3",
        "pass_lwrs_wins": bool(passed),
        "recommendation": "LWRS" if passed else "KV-Fork",
        "A_crop": a_crop,
        "A_dual": a_dual,
        "delta_dual": d_dual,
        "fork": {"A": a_fork, "delta": d_fork, **fork_axes},
        "winner": winner,
        "all_candidates": tuned,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run scopefork Go/No-Go gates (smoke, G0–G3).")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--gate", default="smoke", choices=["smoke", "g0", "g1", "g2", "g3", "all"])
    parser.add_argument("--model-id", default="")
    parser.add_argument("--dtype", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--out-dir", default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["seed"]))
    model_id = args.model_id or cfg["models"]["primary_id"]
    dtype = args.dtype or cfg["models"]["dtype"]
    device = args.device or cfg["models"]["device"]
    out_dir = Path(args.out_dir or cfg["paths"]["results_dir"]) / args.gate
    out_dir.mkdir(parents=True, exist_ok=True)

    vlm = ScopeForkVLM(
        model_id=model_id,
        dtype=dtype,
        attn_implementation=cfg["models"]["attn_implementation"],
        device=device,
        yes_candidates=cfg["verification"]["yes_candidates"],
        no_candidates=cfg["verification"]["no_candidates"],
    )

    try:
        if args.gate == "smoke":
            summary = run_smoke(vlm, cfg, out_dir)
        else:
            if not args.manifest:
                raise ValueError("--manifest is required for gates g0, g1, g2, g3, all.")
            samples = load_manifest(args.manifest)
            if args.max_samples > 0:
                samples = samples[: args.max_samples]
            if args.gate == "g0":
                summary = run_g0(vlm, samples, cfg, out_dir)
            elif args.gate == "g1":
                summary = run_g1(vlm, samples, cfg, out_dir)
            elif args.gate == "g2":
                summary = run_g2(vlm, samples, cfg, out_dir)
            elif args.gate == "g3":
                summary = run_g3(vlm, samples, cfg, out_dir)
            else:
                summary = {
                    "G0": run_g0(vlm, samples, cfg, out_dir),
                    "G1": run_g1(vlm, samples, cfg, out_dir),
                    "G2": run_g2(vlm, samples, cfg, out_dir),
                    "G3": run_g3(vlm, samples, cfg, out_dir),
                }
        sum_path = out_dir / "summary.json"
        sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        write_checksums(out_dir, list(out_dir.glob("*.jsonl")) + [sum_path])
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    finally:
        vlm.unload()


if __name__ == "__main__":
    main()
