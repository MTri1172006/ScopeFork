#!/usr/bin/env python3
"""Frozen confirmation evaluation + matched-token & wall-clock latency parity table."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_gates import _delta_summary, _pair_scores, _score_samples
from src.datasets import load_manifest, partition_manifest
from src.models import ScopeForkVLM
from src.utils import (
    compute_pair_accuracy,
    compute_r_axes,
    compute_roc_auc,
    load_config,
    seed_everything,
    summarize_latency_ms,
    write_checksums,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen confirm evaluation for scopefork.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model-id", default="")
    parser.add_argument("--dtype", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--include-frozen-lwrs", action="store_true")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--out-dir", default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["seed"]))
    model_id = args.model_id or cfg["models"]["primary_id"]
    dtype = args.dtype or cfg["models"]["dtype"]
    device = args.device or cfg["models"]["device"]
    out_dir = Path(args.out_dir or cfg["paths"]["results_dir"]) / f"confirm_{Path(args.manifest).stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "eval.jsonl"

    samples = load_manifest(args.manifest)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    parts = partition_manifest(samples)
    tpr = float(cfg["verification"]["target_tpr"])
    n_boot = int(cfg["gates"]["bootstrap_resamples"])

    vlm = ScopeForkVLM(
        model_id=model_id,
        dtype=dtype,
        attn_implementation=cfg["models"]["attn_implementation"],
        device=device,
        yes_candidates=cfg["verification"]["yes_candidates"],
        no_candidates=cfg["verification"]["no_candidates"],
    )

    try:
        arms: List[tuple[str, Dict[str, Any]]] = [
            ("crop_R", {}),
            ("crop_matched", {}),
            ("global_matched", {}),
            ("dual_CF", {}),
            ("fork", {}),
            ("dual_no_cache_reuse", {}),
        ]
        if args.include_frozen_lwrs:
            win = cfg["lwrs"].get("frozen_window") or []
            beta = cfg["lwrs"].get("frozen_beta")
            if not win or beta is None:
                raise ValueError("lwrs.frozen_window and lwrs.frozen_beta must be set before confirm eval.")
            arms.append(("lwrs", {"lwrs_window": win, "lwrs_beta": float(beta)}))

        summary: Dict[str, Any] = {
            "model_id": model_id,
            "dtype": dtype,
            "device": device,
            "attn_backend": cfg["models"]["attn_implementation"],
            "manifest": str(args.manifest),
            "n_P": len(parts["P"]),
            "n_N_u": len(parts["N_u"]),
            "n_CTX_pairs": len(parts["CTX"]),
            "arms": {},
        }

        ref_a_crop = ref_a_dual = ref_delta_dual = None
        for arm_name, kw in arms:
            ro = _score_samples(vlm, samples, arm_name, "orig", cfg, log, extra_kwargs=kw)
            rd = _score_samples(vlm, parts["N_u"], arm_name, "dist_mask", cfg, log, extra_kwargs=kw)
            rg = _score_samples(vlm, parts["N_u"], arm_name, "gt_mask", cfg, log, extra_kwargs=kw)
            pc, nc, _ = _pair_scores(parts["CTX"], ro)
            pair_acc = compute_pair_accuracy(pc, nc)
            auc_nu = compute_roc_auc(
                [ro[s.sample_id]["score"] for s in parts["P"]],
                [ro[s.sample_id]["score"] for s in parts["N_u"]],
            )
            delta = _delta_summary(parts["P"], parts["N_u"], ro, rd, rg, tpr, n_boot, cfg["seed"])
            lats = summarize_latency_ms([r["latency_ms"] for r in ro.values()])
            prefill_toks = [r["raw"].get("prefill_tokens", 0) for r in ro.values()]
            fwds = [r.get("forward_count", 0) for r in ro.values()]
            entry = {
                "pair_accuracy_A": pair_acc,
                "roc_auc_P_vs_Nu": auc_nu,
                "delta": delta,
                "latency": lats,
                "mean_prefill_tokens": sum(prefill_toks) / max(1, len(prefill_toks)),
                "mean_forward_count": sum(fwds) / max(1, len(fwds)),
                "peak_vram_gb": max((r.get("peak_vram_gb", 0.0) for r in ro.values()), default=0.0),
            }
            if arm_name == "crop_R":
                ref_a_crop = pair_acc
            if arm_name == "dual_CF":
                ref_a_dual = pair_acc
                ref_delta_dual = delta["delta"]
            summary["arms"][arm_name] = entry

        if ref_a_crop is not None and ref_a_dual is not None and ref_delta_dual is not None:
            for arm_name, entry in summary["arms"].items():
                entry["axes"] = compute_r_axes(
                    entry["delta"]["delta"], ref_delta_dual, entry["pair_accuracy_A"], ref_a_crop, ref_a_dual
                )

        sum_path = out_dir / "summary.json"
        sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        write_checksums(out_dir, [log, sum_path])
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    finally:
        vlm.unload()


if __name__ == "__main__":
    main()
