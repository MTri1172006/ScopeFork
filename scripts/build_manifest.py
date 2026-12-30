#!/usr/bin/env python3
"""Build leak-free Dev/Confirm manifests (P, N_u, CTX_neg) with SHA-256 checksums.

Accepts a normalized annotation JSONL/JSON file (from RefCOCO, RefCOCO+, Ref-L4, or V*Bench dev)
and strictly strips every COCO image_id listed in `--exclude-image-ids-json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import (
    assert_zero_overlap,
    build_records_from_annotations,
    build_synthetic_smoke_bundle,
    load_excluded_image_ids,
    partition_manifest,
    save_manifest,
)
from src.utils import load_config, write_checksums


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free scopefork evaluation manifest.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", required=True, help="refcoco | refcoco_plus | ref_l4 | vstar_dev | synthetic")
    parser.add_argument("--annotations-json", default="", help="Normalized annotations JSON list")
    parser.add_argument("--exclude-image-ids-json", default="", help="Override config exclude JSON")
    parser.add_argument("--max-pairs", type=int, default=500)
    parser.add_argument("--max-nu", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    excl_path = args.exclude_image_ids_json or cfg.get("paths", {}).get("exclude_image_ids_json", "")
    excluded_ids = load_excluded_image_ids(excl_path) if excl_path else set()

    if args.dataset == "synthetic":
        out_dir = Path(args.out).parent / "synthetic_imgs"
        samples = build_synthetic_smoke_bundle(out_dir)
    else:
        if not args.annotations_json:
            raise ValueError("--annotations-json is required for non-synthetic datasets.")
        raw = json.loads(Path(args.annotations_json).read_text(encoding="utf-8"))
        samples = build_records_from_annotations(
            dataset_name=args.dataset,
            annotations=raw,
            excluded_ids=excluded_ids,
            max_pairs=args.max_pairs,
            max_nu=args.max_nu,
            seed=args.seed,
        )

    assert_zero_overlap(samples, excluded_ids, label=args.dataset)
    out_path = save_manifest(samples, args.out)
    write_checksums(out_path.parent, [out_path])
    parts = partition_manifest(samples)
    print(
        f"[OK] Saved {len(samples)} records to {out_path} | "
        f"P={len(parts['P'])}, N_u={len(parts['N_u'])}, CTX_pairs={len(parts['CTX'])}, "
        f"excluded_ids_loaded={len(excluded_ids)}"
    )


if __name__ == "__main__":
    main()
