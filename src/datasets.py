"""RAM-safe dataset loaders, strict COCO deduplication, and N_u / P / CTX manifest builder."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from PIL import Image, ImageDraw

from .prompts import extract_unary_query, is_relational_or_superlative
from .utils import box_iou, clip_box, match_distractor_box_area


@dataclass
class ScopeSample:
    """Single canonical evaluation record stored in JSON manifests."""

    sample_id: str
    dataset: str                  # "refcoco" | "refcoco_plus" | "ref_l4" | "vstar_dev" | "synthetic"
    split_role: str               # "P" (positive) | "N_u" (no-head-noun IoU=0) | "CTX_neg" (same-class wrong)
    image_id: str
    image_path: str
    img_wh: List[int]
    expr: str                     # Full referring expression R
    unary_phrase: str             # Frozen parsed unary query U
    is_relational: bool
    candidate_box: List[float]
    gt_boxes: List[List[float]]
    distractor_box: Optional[List[float]]
    pair_id: Optional[str] = None # Links (P, CTX_neg) pairs for threshold-free A


def load_excluded_image_ids(path: Optional[str]) -> Set[str]:
    """Load COCO image_ids already seen in HARI-AAG Phases 1-2 or LoRA training."""
    if not path:
        return set()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Exclusion file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        # Accept {"image_ids": [...]} or {"excluded": [...]}
        items = data.get("image_ids") or data.get("excluded") or []
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError(f"Unsupported exclusion JSON format: {type(data)}")
    return {str(x) for x in items}


def assert_zero_overlap(
    samples: Sequence[ScopeSample],
    excluded_ids: Set[str],
    label: str = "confirm",
) -> None:
    """Hard zero-leakage assertion between confirm manifest and excluded IDs."""
    if not excluded_ids:
        return
    overlap = {str(s.image_id) for s in samples}.intersection(excluded_ids)
    if overlap:
        raise AssertionError(
            f"[{label}] DATA LEAKAGE DETECTED: {len(overlap)} overlapping image_ids! "
            f"Examples: {sorted(list(overlap))[:5]}"
        )


def partition_manifest(
    samples: Sequence[ScopeSample],
) -> Dict[str, Any]:
    """Partition flat manifest records into P, N_u, and paired CTX tuples."""
    pos_by_pair: Dict[str, ScopeSample] = {}
    neg_by_pair: Dict[str, ScopeSample] = {}
    positives: List[ScopeSample] = []
    n_u: List[ScopeSample] = []

    for s in samples:
        if s.split_role == "P":
            positives.append(s)
            if s.pair_id:
                pos_by_pair[s.pair_id] = s
        elif s.split_role == "N_u":
            n_u.append(s)
        elif s.split_role == "CTX_neg" and s.pair_id:
            neg_by_pair[s.pair_id] = s

    ctx_pairs: List[Tuple[ScopeSample, ScopeSample]] = []
    for pid in sorted(set(pos_by_pair.keys()).intersection(neg_by_pair.keys())):
        ctx_pairs.append((pos_by_pair[pid], neg_by_pair[pid]))

    return {
        "P": positives,
        "N_u": n_u,
        "CTX": ctx_pairs,
    }


def save_manifest(samples: Sequence[ScopeSample], out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(s) for s in samples]
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_manifest(path: str | Path) -> List[ScopeSample]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [ScopeSample(**r) for r in raw]


def build_synthetic_smoke_bundle(out_dir: str | Path) -> List[ScopeSample]:
    """Create 2 tiny synthetic RGB scenes (zero real benchmark data) for pre-flight GPU verification.

    Scene 1: red circle on left (GT) + blue square on right (distractor) + green triangle bottom (N_u).
    Tests yes/no prob mass, non-NaN FP16 logits, block_all == crop_R, KV-fork, and splice hooks.
    """
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    img_path = d / "synthetic_smoke.png"
    w, h = 640, 480
    img = Image.new("RGB", (w, h), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    gt_box = [40, 60, 140, 160]          # Red circle (target)
    same_class_neg = [440, 60, 540, 160] # Red circle #2 (smaller or right -> CTX_neg for "leftmost")
    diff_obj_neg = [40, 320, 140, 420]   # Blue square (N_u: lacks "red circle")
    dist_box = [440, 320, 540, 420]      # Green square (matched-area distractor)

    draw.ellipse(gt_box, fill=(220, 30, 30))
    draw.ellipse(same_class_neg, fill=(220, 30, 30))
    draw.rectangle(diff_obj_neg, fill=(30, 60, 220))
    draw.rectangle(dist_box, fill=(30, 180, 60))
    img.save(img_path)

    expr = "the leftmost red circle"
    u_phrase = extract_unary_query(expr)
    return [
        ScopeSample(
            sample_id="syn_P_0",
            dataset="synthetic",
            split_role="P",
            image_id="syn_0",
            image_path=str(img_path),
            img_wh=[w, h],
            expr=expr,
            unary_phrase=u_phrase,
            is_relational=True,
            candidate_box=[float(x) for x in gt_box],
            gt_boxes=[[float(x) for x in gt_box]],
            distractor_box=[float(x) for x in dist_box],
            pair_id="syn_pair_0",
        ),
        ScopeSample(
            sample_id="syn_CTX_0",
            dataset="synthetic",
            split_role="CTX_neg",
            image_id="syn_0",
            image_path=str(img_path),
            img_wh=[w, h],
            expr=expr,
            unary_phrase=u_phrase,
            is_relational=True,
            candidate_box=[float(x) for x in same_class_neg],
            gt_boxes=[[float(x) for x in gt_box]],
            distractor_box=[float(x) for x in dist_box],
            pair_id="syn_pair_0",
        ),
        ScopeSample(
            sample_id="syn_Nu_0",
            dataset="synthetic",
            split_role="N_u",
            image_id="syn_0",
            image_path=str(img_path),
            img_wh=[w, h],
            expr=expr,
            unary_phrase=u_phrase,
            is_relational=True,
            candidate_box=[float(x) for x in diff_obj_neg],
            gt_boxes=[[float(x) for x in gt_box]],
            distractor_box=[float(x) for x in dist_box],
            pair_id=None,
        ),
    ]


def build_records_from_annotations(
    dataset_name: str,
    annotations: Sequence[Dict[str, Any]],
    excluded_ids: Set[str],
    max_pairs: int = 500,
    max_nu: int = 500,
    seed: int = 0,
) -> List[ScopeSample]:
    """Build clean (P, CTX_neg, N_u) records from normalized per-image annotation dicts.

    Expected schema per item in `annotations`:
        {
          "image_id": str,
          "image_path": str,
          "img_wh": [w, h],
          "expr": str,
          "category": str,
          "gt_box": [x1, y1, x2, y2],
          "all_boxes": [{"box": [x1,y1,x2,y2], "category": str}, ...]
        }
    Strict hygiene:
      - Drops any `image_id` in `excluded_ids`.
      - `CTX_neg`: same category, IoU(cand, gt) == 0.
      - `N_u`: DIFFERENT category (guarantees crop lacks target head noun!), IoU(cand, gt) == 0.
      - Matched-area `distractor_box`: real non-GT box disjoint from both candidate and GT.
    """
    rng = random.Random(seed)
    items = [a for a in annotations if str(a["image_id"]) not in excluded_ids]
    rng.shuffle(items)

    out: List[ScopeSample] = []
    n_pairs = 0
    n_nu = 0

    for idx, item in enumerate(items):
        if n_pairs >= max_pairs and n_nu >= max_nu:
            break
        wh = (int(item["img_wh"][0]), int(item["img_wh"][1]))
        gt = clip_box(item["gt_box"], wh)
        cat = str(item["category"]).lower().strip()
        expr = str(item["expr"]).strip()
        u_phrase = extract_unary_query(expr)
        is_rel = is_relational_or_superlative(expr)
        all_boxes = item.get("all_boxes", [])
        raw_pool = [clip_box(b["box"], wh) for b in all_boxes]

        same_cls = [
            clip_box(b["box"], wh)
            for b in all_boxes
            if str(b.get("category", "")).lower().strip() == cat and box_iou(b["box"], gt) == 0.0
        ]
        diff_cls = [
            clip_box(b["box"], wh)
            for b in all_boxes
            if str(b.get("category", "")).lower().strip() != cat and box_iou(b["box"], gt) == 0.0
        ]

        pair_id = f"{dataset_name}_pair_{idx}" if (same_cls and n_pairs < max_pairs) else None
        if pair_id is not None:
            sc_neg = rng.choice(same_cls)
            d_box_p = match_distractor_box_area([gt], gt, raw_pool, wh)
            d_box_sc = match_distractor_box_area([gt], sc_neg, raw_pool, wh)
            out.append(
                ScopeSample(
                    sample_id=f"{dataset_name}_P_{idx}",
                    dataset=dataset_name,
                    split_role="P",
                    image_id=str(item["image_id"]),
                    image_path=str(item["image_path"]),
                    img_wh=list(wh),
                    expr=expr,
                    unary_phrase=u_phrase,
                    is_relational=is_rel,
                    candidate_box=gt,
                    gt_boxes=[gt],
                    distractor_box=d_box_p,
                    pair_id=pair_id,
                )
            )
            out.append(
                ScopeSample(
                    sample_id=f"{dataset_name}_CTX_{idx}",
                    dataset=dataset_name,
                    split_role="CTX_neg",
                    image_id=str(item["image_id"]),
                    image_path=str(item["image_path"]),
                    img_wh=list(wh),
                    expr=expr,
                    unary_phrase=u_phrase,
                    is_relational=is_rel,
                    candidate_box=sc_neg,
                    gt_boxes=[gt],
                    distractor_box=d_box_sc,
                    pair_id=pair_id,
                )
            )
            n_pairs += 1

        if diff_cls and n_nu < max_nu:
            nu_neg = rng.choice(diff_cls)
            d_box_nu = match_distractor_box_area([gt], nu_neg, raw_pool, wh)
            if d_box_nu is not None:
                out.append(
                    ScopeSample(
                        sample_id=f"{dataset_name}_Nu_{idx}",
                        dataset=dataset_name,
                        split_role="N_u",
                        image_id=str(item["image_id"]),
                        image_path=str(item["image_path"]),
                        img_wh=list(wh),
                        expr=expr,
                        unary_phrase=u_phrase,
                        is_relational=is_rel,
                        candidate_box=nu_neg,
                        gt_boxes=[gt],
                        distractor_box=d_box_nu,
                        pair_id=None,
                    )
                )
                n_nu += 1

    assert_zero_overlap(out, excluded_ids, label=dataset_name)
    return out
