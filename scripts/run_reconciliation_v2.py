#!/usr/bin/env python3
"""Reproduce clean `reconciliation_v2` (Exp A + Exp B 2x3 Order x Prompt) and zero-GPU `posthoc_checks`.

Matches the exact evaluation executed on Kaggle T4x2 (`Qwen/Qwen3-VL-2B-Instruct`, FP16, SDPA)
that produced:
  - `results/reconciliation_v2/summary.json`
  - `results/reconciliation_v2/posthoc_checks.json`

Usage:
  1. Run scoring shards (parallel across cuda:0 and cuda:1):
       python scripts/run_reconciliation_v2.py --mode score --shard 0 --manifest manifests/dev_refcoco_v2.json --out-dir results/reconciliation_v2
       python scripts/run_reconciliation_v2.py --mode score --shard 1 --manifest manifests/dev_refcoco_v2.json --out-dir results/reconciliation_v2
  2. Aggregate summary.json + posthoc_checks.json (zero GPU):
       python scripts/run_reconciliation_v2.py --mode aggregate --manifest manifests/dev_refcoco_v2.json --out-dir results/reconciliation_v2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import ScopeSample, load_manifest, partition_manifest
from src.scopefork import prepare_views, run_arm
from src.utils import (
    append_jsonl,
    box_area,
    cluster_delta_bootstrap_ci,
    cluster_paired_bootstrap_ci,
    compute_continuous_leak_ci,
    compute_delta_fpr_at_tpr,
    compute_pair_accuracy,
    compute_r_axes,
    fork_score,
    load_config,
    load_jsonl_resume,
    seed_everything,
    summarize_latency_ms,
)


def _tag(arm: str, mask: str, ps: str = "match") -> str:
    return f"{arm}__{mask}" + (f"__ps-{ps}" if ps != "match" else "")


def _build_jobs(shard: int) -> List[Tuple[str, str, str, str]]:
    """Return list of (arm, mask, split_key, prompt_style) balanced across 2 T4 GPUs."""
    # Shard 0 (~6400 calls): Exp A core arms on P, N_u, CTX + Exp B GF prompts
    # Shard 1 (~5200 calls): Exp A fork/CF arms + Exp B CF prompts
    if shard == 0:
        return [
            ("crop_R", "orig", "CTX_all", "match"),
            ("dual_GF", "orig", "P", "match"),
            ("dual_GF", "dist_mask", "N_u", "match"),
            ("dual_GF", "gt_mask", "N_u", "match"),
            ("dual_GF", "orig", "CTX_all", "match"),
            ("dual_GF", "orig", "P", "mloc"),
            ("dual_GF", "dist_mask", "N_u", "mloc"),
            ("dual_GF", "gt_mask", "N_u", "mloc"),
            ("dual_GF", "orig", "P", "unary"),
            ("dual_GF", "dist_mask", "N_u", "unary"),
            ("dual_GF", "gt_mask", "N_u", "unary"),
        ]
    if shard == 1:
        return [
            ("dual_CF", "orig", "P", "match"),
            ("dual_CF", "dist_mask", "N_u", "match"),
            ("dual_CF", "gt_mask", "N_u", "match"),
            ("dual_CF", "orig", "CTX_all", "match"),
            ("fork", "orig", "P", "match"),
            ("fork", "dist_mask", "N_u", "match"),
            ("fork", "gt_mask", "N_u", "match"),
            ("fork", "orig", "CTX_all", "match"),
            ("dual_CF", "orig", "P", "mloc"),
            ("dual_CF", "dist_mask", "N_u", "mloc"),
            ("dual_CF", "gt_mask", "N_u", "mloc"),
            ("dual_CF", "orig", "P", "unary"),
            ("dual_CF", "dist_mask", "N_u", "unary"),
            ("dual_CF", "gt_mask", "N_u", "unary"),
        ]
    raise ValueError(f"Expected shard in {{0, 1}}, got {shard}")


def _samples_for_key(parts: Dict[str, Any], split_key: str) -> List[ScopeSample]:
    if split_key == "CTX_all":
        return [s for pair in parts["CTX"] for s in pair]
    return list(parts[split_key])


def run_score(args: argparse.Namespace) -> None:
    from src.models import ScopeForkVLM

    cfg = load_config(args.config)
    seed_everything(int(cfg.get("seed", 0)))
    samples = load_manifest(args.manifest)
    parts = partition_manifest(samples)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"gpu{args.shard}.jsonl"
    done = load_jsonl_resume(log_path, key_field="row_key")

    device = args.device or f"cuda:{args.shard}"
    vlm = ScopeForkVLM(
        model_id=str(cfg["models"]["primary_id"]),
        dtype=args.dtype,
        device=device,
        attn_implementation=str(cfg["models"].get("attn_implementation", "sdpa")),
    )

    img_cache: Dict[str, Image.Image] = {}
    for arm, mask, split_key, ps in _build_jobs(args.shard):
        tag = _tag(arm, mask, ps)
        for s in _samples_for_key(parts, split_key):
            rk = f"{tag}::{s.sample_id}"
            if rk in done:
                continue
            if s.image_path not in img_cache:
                if len(img_cache) > 8:
                    img_cache.clear()
                img_cache[s.image_path] = Image.open(s.image_path).convert("RGB")
            views = prepare_views(img_cache[s.image_path], s.candidate_box, s.gt_boxes, s.distractor_box, cfg)
            rec = run_arm(
                vlm=vlm,
                arm=arm,
                views=views,
                expr=s.expr,
                unary_phrase=s.unary_phrase,
                mask_arm=mask,
                gt_boxes=s.gt_boxes,
                distractor_box=s.distractor_box,
                img_wh=tuple(s.img_wh),
                fork_lam=float(cfg["verification"]["fork_lambda_dev"]),
                dilate_cells=int(cfg["budgets"]["token_box_dilate_cells"]),
                outline_px=int(cfg["budgets"]["box_outline_px"]),
                prompt_style=ps,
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
            done[rk] = row


def _load_rows(out_dir: Path) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    for jl in (out_dir / "gpu0.jsonl", out_dir / "gpu1.jsonl"):
        if jl.exists():
            rows.update(load_jsonl_resume(jl, key_field="row_key"))
    return rows


def aggregate(manifest_path: Path, out_dir: Path, n_resamples: int = 5000, seed: int = 0) -> None:
    samples = load_manifest(manifest_path)
    parts = partition_manifest(samples)
    rows = _load_rows(out_dir)

    def get_row(arm: str, mask: str, sid: str, ps: str = "match") -> Optional[Dict[str, Any]]:
        return rows.get(f"{_tag(arm, mask, ps)}::{sid}")

    def val(arm: str, mask: str, sid: str, ps: str = "match", field: str = "score") -> float:
        r = get_row(arm, mask, sid, ps)
        if r is None:
            raise KeyError(f"Missing row {_tag(arm, mask, ps)}::{sid}")
        return float(r["score"]) if field == "score" else float(r["raw"][field])

    def delta_block(arm: str, ps: str = "match", field: str = "score", subset: Optional[Sequence[ScopeSample]] = None) -> Dict[str, Any]:
        p_s = [val(arm, "orig", s.sample_id, ps, field) for s in parts["P"]]
        nu = list(parts["N_u"]) if subset is None else list(subset)
        d_s = [val(arm, "dist_mask", s.sample_id, ps, field) for s in nu]
        g_s = [val(arm, "gt_mask", s.sample_id, ps, field) for s in nu]
        cids = [s.image_id for s in nu]
        st = compute_delta_fpr_at_tpr(p_s, d_s, g_s, target_tpr=0.80)
        ci = cluster_delta_bootstrap_ci(
            p_s, d_s, g_s, None, None, cids,
            target_tpr=0.80, n_resamples=n_resamples, seed=seed, tau_a=st["tau"],
        )
        cont = compute_continuous_leak_ci(d_s, g_s, cids, n_resamples=n_resamples, seed=seed)
        return {**st, "ci_lo": ci["ci_lo"], "ci_hi": ci["ci_hi"], "n_clusters": ci["n_clusters"], "m_dist_minus_m_gt": cont}

    def ctx_block(arm: str, ref_arm: str = "dual_GF", field: str = "score") -> Dict[str, Any]:
        p_s = [val(arm, "orig", p.sample_id, "match", field) for p, _ in parts["CTX"]]
        n_s = [val(arm, "orig", n.sample_id, "match", field) for _, n in parts["CTX"]]
        cids = [p.image_id for p, _ in parts["CTX"]]
        a = compute_pair_accuracy(p_s, n_s)
        out: Dict[str, Any] = {"A": a}
        if arm != ref_arm or field != "score":
            rp_s = [val(ref_arm, "orig", p.sample_id, "match", "score") for p, _ in parts["CTX"]]
            rn_s = [val(ref_arm, "orig", n.sample_id, "match", "score") for _, n in parts["CTX"]]
            ind_a = [1.0 if p > n else (0.5 if abs(p - n) <= 1e-7 else 0.0) for p, n in zip(p_s, n_s)]
            ind_r = [1.0 if p > n else (0.5 if abs(p - n) <= 1e-7 else 0.0) for p, n in zip(rp_s, rn_s)]
            out["gain_vs_dual_GF"] = cluster_paired_bootstrap_ci(ind_a, ind_r, cids, n_resamples=n_resamples, seed=seed)
        return out

    def lat_block(arm: str) -> Dict[str, float]:
        lats = [
            float(r["latency_ms"])
            for k in ("P", "N_u")
            for s in parts[k]
            for r in [get_row(arm, "orig" if k == "P" else "dist_mask", s.sample_id)]
            if r is not None and "latency_ms" in r
        ]
        return summarize_latency_ms(lats)

    # --- Summary (Exp A + Exp B 2x3) ---
    gf_ctx = ctx_block("dual_GF")
    gf_del = delta_block("dual_GF", "match")
    crop_ctx = ctx_block("crop_R")
    a_crop = crop_ctx["A"]
    a_gf = gf_ctx["A"]
    d_gf = gf_del["delta"]

    exp_a: Dict[str, Any] = {
        "crop_R": {**crop_ctx, "lat_ms": lat_block("crop_R")},
        "dual_GF": {**gf_ctx, "delta": gf_del, "lat_ms": lat_block("dual_GF")},
    }
    for label, arm, field in (
        ("dual_CF", "dual_CF", "score"),
        ("fork_poe", "fork", "score_poe"),
        ("fork_min", "fork", "score_min"),
        ("fork_linear", "fork", "score_linear"),
    ):
        cb = ctx_block(arm, "dual_GF", field)
        db = delta_block(arm, "match", field)
        entry: Dict[str, Any] = {
            **cb,
            "delta": db,
            "axes_vs_GF": compute_r_axes(db["delta"], d_gf, cb["A"], a_crop, a_gf),
        }
        if field in ("score", "score_poe"):
            entry["lat_ms"] = lat_block(arm)
        exp_a[label] = entry

    exp_b: Dict[str, Any] = {}
    for arm in ("dual_GF", "dual_CF"):
        for ps in ("match", "mloc", "unary"):
            exp_b[f"{arm}__{ps}"] = delta_block(arm, ps)

    nu_rows = [get_row("dual_GF", "dist_mask", s.sample_id) for s in parts["N_u"]]
    nu_gt_rows = [get_row("dual_GF", "gt_mask", s.sample_id) for s in parts["N_u"]]
    summary = {
        "manifest": manifest_path.name,
        "n_P": len(parts["P"]),
        "n_N_u": len(parts["N_u"]),
        "n_CTX_pairs": len(parts["CTX"]),
        "mean_gt_mask_area": float(np.mean([r["gt_mask_area"] for r in nu_gt_rows if r])),
        "mean_dist_mask_area": float(np.mean([r["dist_mask_area"] for r in nu_rows if r])),
        "expA_ref_dual_GF": exp_a,
        "expB_2x3_order_x_prompt": exp_b,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # --- Post-hoc checks (paired CF-GF shift, area-matched subset, area terciles, GF+unary fork) ---
    paired_cf_gf: Dict[str, Any] = {}
    cids_nu = [s.image_id for s in parts["N_u"]]
    for ps in ("match", "mloc", "unary"):
        s_cf = [val("dual_CF", "dist_mask", s.sample_id, ps) - val("dual_CF", "gt_mask", s.sample_id, ps) for s in parts["N_u"]]
        s_gf = [val("dual_GF", "dist_mask", s.sample_id, ps) - val("dual_GF", "gt_mask", s.sample_id, ps) for s in parts["N_u"]]
        paired_cf_gf[ps] = cluster_paired_bootstrap_ci(s_cf, s_gf, cids_nu, n_resamples=n_resamples, seed=seed)

    matched_nu = []
    gt_areas, dist_areas = [], []
    for s in parts["N_u"]:
        rg = get_row("dual_GF", "gt_mask", s.sample_id)
        rd = get_row("dual_GF", "dist_mask", s.sample_id)
        if rg and rd and abs(float(rg["gt_mask_area"]) - float(rd["dist_mask_area"])) <= 0.01:
            matched_nu.append(s)
            gt_areas.append(float(rg["gt_mask_area"]))
            dist_areas.append(float(rd["dist_mask_area"]))

    area_matched = {
        "n": len(matched_nu),
        "mean_gt_area": float(np.mean(gt_areas)) if gt_areas else 0.0,
        "mean_dist_area": float(np.mean(dist_areas)) if dist_areas else 0.0,
        "results": {
            f"{arm}__{ps}": delta_block(arm, ps, subset=matched_nu)
            for arm in ("dual_GF", "dual_CF")
            for ps in ("match", "mloc")
        },
    }

    ratios = [box_area(s.gt_boxes[0]) / float(s.img_wh[0] * s.img_wh[1]) for s in parts["N_u"]]
    q1, q2 = float(np.quantile(ratios, 1.0 / 3.0)), float(np.quantile(ratios, 2.0 / 3.0))
    buckets = {
        "small": [s for s, r in zip(parts["N_u"], ratios) if r <= q1],
        "med": [s for s, r in zip(parts["N_u"], ratios) if q1 < r <= q2],
        "large": [s for s, r in zip(parts["N_u"], ratios) if r > q2],
    }
    terciles: Dict[str, Any] = {"cutoffs": [q1, q2], "groups": {}}
    for bname, bsamples in buckets.items():
        gentry: Dict[str, Any] = {
            "n": len(bsamples),
            "mean_area_ratio": float(np.mean([box_area(s.gt_boxes[0]) / float(s.img_wh[0] * s.img_wh[1]) for s in bsamples])),
        }
        for arm in ("dual_GF", "dual_CF"):
            for ps in ("match", "mloc"):
                db = delta_block(arm, ps, subset=bsamples)
                gentry[f"{arm}__{ps}"] = {
                    "delta": db["delta"],
                    "fpr_dist": db["fpr_dist"],
                    "fpr_gt": db["fpr_gt"],
                    "m_d_minus_m_g": db["m_dist_minus_m_gt"]["mean"],
                    "ci_lo": db["m_dist_minus_m_gt"]["ci_lo"],
                    "ci_hi": db["m_dist_minus_m_gt"]["ci_hi"],
                }
        terciles["groups"][bname] = gentry

    gf_fork: Dict[str, Any] = {}
    for mode in ("poe", "min", "linear"):
        def _fscore(mask: str, s: ScopeSample) -> float:
            rg = get_row("fork", mask, s.sample_id)
            m_u = rg["raw"].get("m_cU") if rg else None
            m_d = val("dual_GF", mask, s.sample_id, "match")
            if m_u is None:
                return m_d
            return float(fork_score(float(m_u), m_d, mode=mode, lam=0.5))

        p_s = [_fscore("orig", s) for s in parts["P"]]
        d_s = [_fscore("dist_mask", s) for s in parts["N_u"]]
        g_s = [_fscore("gt_mask", s) for s in parts["N_u"]]
        cp_s = [_fscore("orig", p) for p, _ in parts["CTX"]]
        cn_s = [_fscore("orig", n) for _, n in parts["CTX"]]
        rp_s = [val("dual_GF", "orig", p.sample_id, "match") for p, _ in parts["CTX"]]
        rn_s = [val("dual_GF", "orig", n.sample_id, "match") for _, n in parts["CTX"]]
        ind_f = [1.0 if p > n else (0.5 if abs(p - n) <= 1e-7 else 0.0) for p, n in zip(cp_s, cn_s)]
        ind_r = [1.0 if p > n else (0.5 if abs(p - n) <= 1e-7 else 0.0) for p, n in zip(rp_s, rn_s)]
        st = compute_delta_fpr_at_tpr(p_s, d_s, g_s, target_tpr=0.80)
        ci = cluster_delta_bootstrap_ci(
            p_s, d_s, g_s, None, None, cids_nu,
            target_tpr=0.80, n_resamples=n_resamples, seed=seed, tau_a=st["tau"],
        )
        cont = compute_continuous_leak_ci(d_s, g_s, cids_nu, n_resamples=n_resamples, seed=seed)
        gf_fork[mode] = {
            "A": compute_pair_accuracy(cp_s, cn_s),
            "gain_vs_GF": cluster_paired_bootstrap_ci(
                ind_f, ind_r, [p.image_id for p, _ in parts["CTX"]], n_resamples=n_resamples, seed=seed
            ),
            **st,
            "ci_lo": ci["ci_lo"],
            "ci_hi": ci["ci_hi"],
            "m_d_minus_m_g": cont,
        }

    posthoc = {
        "paired_CF_minus_GF_shift": paired_cf_gf,
        "area_matched_subset": area_matched,
        "by_target_area_tercile": terciles,
        "gf_plus_unary_fork": gf_fork,
    }
    (out_dir / "posthoc_checks.json").write_text(json.dumps(posthoc, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["score", "aggregate"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--dtype", type=str, default="float16")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--manifest", type=Path, default=ROOT / "manifests/dev_refcoco_v2.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/reconciliation_v2")
    args = ap.parse_args()
    if args.mode == "score":
        run_score(args)
    else:
        aggregate(args.manifest, args.out_dir)


if __name__ == "__main__":
    main()
