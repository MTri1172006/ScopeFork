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
    build_hf_refcoco_manifest,
    build_records_from_annotations,
    build_synthetic_smoke_bundle,
    ensure_coco_instances,
    get_hf_refcoco_image_ids,
    load_coco_annotations_index,
    load_excluded_image_ids,
    partition_manifest,
    save_manifest,
)
from src.utils import load_config, write_checksums


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free scopefork evaluation manifest.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--mode",
        default="manual",
        choices=["manual", "auto_dev", "auto_confirm"],
        help="auto_dev builds RefCOCO train dev manifest; auto_confirm builds untouched confirm manifests.",
    )
    parser.add_argument("--dataset", default="refcoco", help="refcoco | refcoco_plus | ref_l4 | vstar_dev | synthetic")
    parser.add_argument("--annotations-json", default="", help="Normalized annotations JSON list (manual mode)")
    parser.add_argument("--exclude-image-ids-json", default="", help="Override config exclude JSON")
    parser.add_argument("--data-dir", default="", help="Override config data_dir")
    parser.add_argument("--max-pairs", type=int, default=450)
    parser.add_argument("--max-nu", type=int, default=450)
    parser.add_argument("--prefer-relational", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="manifests/dev_refcoco.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(args.data_dir or cfg.get("paths", {}).get("data_dir", "./data"))
    excl_path = args.exclude_image_ids_json or cfg.get("paths", {}).get("exclude_image_ids_json", "")
    excluded_ids = load_excluded_image_ids(excl_path) if excl_path else set()

    if args.mode == "auto_dev":
        ann_path = ensure_coco_instances(data_dir)
        img_info, coco_by_img = load_coco_annotations_index(ann_path)
        # Never leak validation/test images from RefCOCO, RefCOCO+, or RefCOCOg into dev
        val_test_ids = (
            get_hf_refcoco_image_ids("jxu124/refcoco", ("validation", "test"))
            | get_hf_refcoco_image_ids("jxu124/refcocoplus", ("validation", "test"))
            | get_hf_refcoco_image_ids("jxu124/refcocog", ("validation", "test"))
        )
        excl = excluded_ids | val_test_ids
        samples = build_hf_refcoco_manifest(
            hf_name="jxu124/refcoco",
            split="train",
            dataset_tag="refcoco_dev",
            data_dir=data_dir,
            excluded_ids=excl,
            img_info=img_info,
            coco_by_img=coco_by_img,
            max_pairs=args.max_pairs,
            max_nu=args.max_nu,
            seed=args.seed,
            prefer_relational=args.prefer_relational,
        )
        out_path = save_manifest(samples, args.out)
        write_checksums(out_path.parent, [out_path])
        parts = partition_manifest(samples)
        print(
            f"[OK auto_dev] Saved {len(samples)} records to {out_path} | "
            f"P={len(parts['P'])}, N_u={len(parts['N_u'])}, CTX_pairs={len(parts['CTX'])}, "
            f"excluded_val_test_ids={len(excl)}"
        )
        return

    if args.mode == "auto_confirm":
        ann_path = ensure_coco_instances(data_dir)
        img_info, coco_by_img = load_coco_annotations_index(ann_path)
        out_dir = Path(args.out).parent if str(args.out).endswith(".json") else Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        written = []
        for hf_name, tag in [
            ("jxu124/refcoco", "refcoco_confirm"),
            ("jxu124/refcocoplus", "refcoco_plus_confirm"),
        ]:
            samples = build_hf_refcoco_manifest(
                hf_name=hf_name,
                split="validation",
                dataset_tag=tag,
                data_dir=data_dir,
                excluded_ids=excluded_ids,
                img_info=img_info,
                coco_by_img=coco_by_img,
                max_pairs=args.max_pairs,
                max_nu=args.max_nu,
                seed=args.seed,
                prefer_relational=(tag == "refcoco_confirm" and args.prefer_relational),
            )
            p = save_manifest(samples, out_dir / f"{tag}.json")
            written.append(p)
            parts = partition_manifest(samples)
            print(
                f"[OK auto_confirm:{tag}] Saved {len(samples)} records to {p} | "
                f"P={len(parts['P'])}, N_u={len(parts['N_u'])}, CTX_pairs={len(parts['CTX'])}"
            )
        write_checksums(out_dir, written)
        return

    if args.dataset == "synthetic":
        out_dir = Path(args.out).parent / "synthetic_imgs"
        samples = build_synthetic_smoke_bundle(out_dir)
    else:
        if not args.annotations_json:
            raise ValueError("--annotations-json is required in manual mode for non-synthetic datasets.")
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
