"""RAM-safe dataset loaders, strict COCO deduplication, and N_u / P / CTX manifest builder."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from PIL import Image, ImageDraw

from .prompts import extract_unary_query, is_relational_or_superlative
from .utils import box_iou, clip_box, expand_box, match_distractor_box_area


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
    expand_margin: float = 0.10,
    min_pad_px: float = 24.0,
) -> List[ScopeSample]:
    """Build clean (P, CTX_neg, N_u) records from normalized per-image annotation dicts.

    Strict expanded-crop hygiene (Spec v1 post-audit):
      - Drops any `image_id` in `excluded_ids`.
      - `CTX_neg`: same category, AND expanded crop `expand_box(cand)` does NOT touch GT (`IoU == 0.0`).
      - `N_u`: DIFFERENT category, AND expanded crop `expand_box(cand)` intersects NO GT or same-category box!
      - Matched-area `distractor_box`: real non-GT box disjoint (`IoU == 0.0`) from BOTH `expand_box(cand)` and GT.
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
        same_cat_all = [
            clip_box(b["box"], wh)
            for b in all_boxes
            if str(b.get("category", "")).lower().strip() == cat
        ]
        if not same_cat_all:
            same_cat_all = [gt]

        same_cls: List[List[float]] = []
        diff_cls: List[List[float]] = []
        for b in all_boxes:
            bb = clip_box(b["box"], wh)
            bcat = str(b.get("category", "")).lower().strip()
            exp_bb = expand_box(bb, wh, margin=expand_margin, min_pad_px=min_pad_px)
            if bcat == cat:
                if box_iou(exp_bb, gt) == 0.0:
                    same_cls.append(bb)
            else:
                if box_iou(exp_bb, gt) == 0.0 and all(box_iou(exp_bb, sc) == 0.0 for sc in same_cat_all):
                    diff_cls.append(bb)

        pair_id = f"{dataset_name}_pair_{idx}" if (same_cls and n_pairs < max_pairs) else None
        if pair_id is not None:
            sc_neg = rng.choice(same_cls)
            exp_gt = expand_box(gt, wh, margin=expand_margin, min_pad_px=min_pad_px)
            exp_sc = expand_box(sc_neg, wh, margin=expand_margin, min_pad_px=min_pad_px)
            d_box_p = match_distractor_box_area([gt], gt, raw_pool, wh, avoid_boxes=[exp_gt])
            d_box_sc = match_distractor_box_area([gt], sc_neg, raw_pool, wh, avoid_boxes=[exp_sc])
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
            exp_nu = expand_box(nu_neg, wh, margin=expand_margin, min_pad_px=min_pad_px)
            d_box_nu = match_distractor_box_area([gt], nu_neg, raw_pool, wh, avoid_boxes=[exp_nu])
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


# ---------------------------------------------------------------------------
# Automatic HuggingFace + Threaded COCO Manifest Downloaders (1-Click Colab/Kaggle)
# ---------------------------------------------------------------------------

COCO_INSTANCES_HF_URL = (
    "https://huggingface.co/datasets/openflamingo/eval_benchmark/resolve/"
    "287b8dbaea1d27cdd8007060c184a37e7ecdeb73/mscoco_karpathy/annotations/instances_train2014.json"
)
COCO_ANNOT_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"


def ensure_coco_instances(data_dir: str | Path) -> Path:
    import urllib.request
    import zipfile

    ann_path = Path(data_dir) / "coco" / "instances_train2014.json"
    if ann_path.exists() and ann_path.stat().st_size > 1_000_000:
        return ann_path
    ann_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ann_path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(COCO_INSTANCES_HF_URL, tmp)
        tmp.replace(ann_path)
        return ann_path
    except Exception:
        zip_path = ann_path.parent / "annotations_trainval2014.zip"
        urllib.request.urlretrieve(COCO_ANNOT_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            with zf.open("annotations/instances_train2014.json") as src, open(ann_path, "wb") as dst:
                dst.write(src.read())
        return ann_path


def load_coco_annotations_index(
    instances_path: str | Path,
) -> Tuple[Dict[int, Tuple[int, int, str]], Dict[int, List[Tuple[int, str, List[float]]]]]:
    from collections import defaultdict

    raw = json.loads(Path(instances_path).read_text(encoding="utf-8"))
    cat_names = {int(c["id"]): str(c["name"]) for c in raw.get("categories", [])}
    img_info: Dict[int, Tuple[int, int, str]] = {
        int(im["id"]): (int(im["width"]), int(im["height"]), str(im["file_name"]))
        for im in raw["images"]
    }
    by_img: Dict[int, List[Tuple[int, str, List[float]]]] = defaultdict(list)
    for ann in raw["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w <= 2.0 or h <= 2.0:
            continue
        cid = int(ann["category_id"])
        by_img[int(ann["image_id"])].append((cid, cat_names.get(cid, str(cid)), [x, y, x + w, y + h]))
    return img_info, by_img


def download_coco_images(
    file_names: Sequence[str],
    img_dir: str | Path,
    max_workers: int = 16,
) -> Set[str]:
    import concurrent.futures
    import urllib.request

    d = Path(img_dir)
    d.mkdir(parents=True, exist_ok=True)
    missing = [fn for fn in sorted(set(file_names)) if not (d / fn).exists()]

    def _fetch(fn: str) -> Optional[str]:
        dest = d / fn
        split = "val2014" if "val2014" in fn else "train2014"
        url = f"http://images.cocodataset.org/{split}/{fn}"
        try:
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dest)
            return fn
        except Exception:
            return None

    if missing:
        try:
            from tqdm import tqdm

            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                list(tqdm(ex.map(_fetch, missing), total=len(missing), desc="DownloadCOCO"))
        except ImportError:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                list(ex.map(_fetch, missing))
    return {fn for fn in file_names if (d / fn).exists() and (d / fn).stat().st_size > 1000}


def _extract_hf_expr(row: Dict[str, Any]) -> str:
    for key in ("raw", "caption", "sentence", "question", "expr"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    sents = row.get("sentences")
    if isinstance(sents, list) and sents:
        first = sents[0]
        if isinstance(first, dict):
            return str(first.get("raw") or first.get("sent") or "").strip()
        if isinstance(first, str):
            return first.strip()
    return ""


def _extract_hf_image_id(row: Dict[str, Any]) -> Optional[int]:
    if row.get("image_id") is not None:
        try:
            return int(row["image_id"])
        except Exception:
            pass
    fn = str(row.get("file_name") or "")
    digits = "".join(ch for ch in fn.rsplit("_", 1)[-1] if ch.isdigit())
    return int(digits) if digits else None


def get_hf_refcoco_image_ids(hf_name: str, splits: Sequence[str] = ("validation", "test")) -> Set[str]:
    from datasets import load_dataset

    ds_dict = load_dataset(hf_name)
    ids: Set[str] = set()
    for sp in splits:
        names = [sp]
        if sp == "validation" and "val" in ds_dict:
            names = ["val"]
        elif sp == "test" and sp not in ds_dict:
            names = [k for k in ("testA", "testB") if k in ds_dict]
        for nm in names:
            if nm not in ds_dict:
                continue
            for row in ds_dict[nm]:
                iid = _extract_hf_image_id(row)
                if iid is not None:
                    ids.add(str(iid))
    return ids


def build_hf_refcoco_manifest(
    hf_name: str,
    split: str,
    dataset_tag: str,
    data_dir: str | Path,
    excluded_ids: Set[str],
    img_info: Dict[int, Tuple[int, int, str]],
    coco_by_img: Dict[int, List[Tuple[int, str, List[float]]]],
    max_pairs: int = 450,
    max_nu: int = 450,
    seed: int = 0,
    prefer_relational: bool = False,
) -> List[ScopeSample]:
    """Build clean (P, CTX_neg, N_u) manifest directly from HuggingFace RefCOCO / RefCOCO+."""
    from datasets import concatenate_datasets, load_dataset

    ds_dict = load_dataset(hf_name)
    if split in ds_dict:
        ds = ds_dict[split]
    elif split == "validation" and "val" in ds_dict:
        ds = ds_dict["val"]
    elif split == "test" and "testA" in ds_dict:
        ds = concatenate_datasets([ds_dict[k] for k in ("testA", "testB") if k in ds_dict])
    else:
        raise KeyError(f"Split {split} not found in {hf_name}; available={list(ds_dict.keys())}")

    img_dir = Path(data_dir) / "coco" / "images"
    raw_anns: List[Dict[str, Any]] = []
    seen_img_expr: Set[Tuple[int, str]] = set()
    for row in ds:
        img_id = _extract_hf_image_id(row)
        if img_id is None or str(img_id) in excluded_ids or img_id not in img_info:
            continue
        expr = _extract_hf_expr(row)
        bb = row.get("bbox")
        if not expr or not bb or len(bb) < 4:
            continue
        if prefer_relational and not is_relational_or_superlative(expr):
            continue
        key = (img_id, expr.lower())
        if key in seen_img_expr:
            continue
        seen_img_expr.add(key)

        w, h, fn = img_info[img_id]
        # VERIFIED across refcoco, refcocoplus, refcocog: jxu124/* bbox is [x1, y1, x2, y2] (xyxy)!
        x1, y1, x2, y2 = [float(v) for v in bb[:4]]
        gt_xyxy = clip_box([x1, y1, x2, y2], (w, h))
        objs = coco_by_img.get(img_id, [])
        cat_raw = row.get("category_id")
        cat_name = ""
        best_same_cat_iou = 0.0
        if cat_raw is not None:
            same_boxes = [b for cid, _, b in objs if cid == int(cat_raw)]
            if same_boxes:
                best_same_cat_iou = max(box_iou(gt_xyxy, b) for b in same_boxes)
                for cid, cname, _ in objs:
                    if cid == int(cat_raw):
                        cat_name = cname
                        break
        assert best_same_cat_iou > 0.99, (
            f"Bbox format/alignment failure on {hf_name} [{split}] image_id={img_id} "
            f"gt_xyxy={gt_xyxy} best_same_cat_iou={best_same_cat_iou:.4f} (expected > 0.99!)"
        )
        if not cat_name:
            continue
        raw_anns.append(
            {
                "image_id": str(img_id),
                "image_path": str(img_dir / fn),
                "file_name": fn,
                "img_wh": [w, h],
                "expr": expr,
                "category": cat_name,
                "gt_box": gt_xyxy,
                "all_boxes": [{"box": b, "category": cn} for _, cn, b in objs],
            }
        )

    # Pre-filter to records with enough boxes before downloading images to keep download fast
    samples = build_records_from_annotations(
        dataset_name=dataset_tag,
        annotations=raw_anns,
        excluded_ids=excluded_ids,
        max_pairs=max_pairs,
        max_nu=max_nu,
        seed=seed,
    )
    needed_fns = sorted({Path(s.image_path).name for s in samples})
    avail = download_coco_images(needed_fns, img_dir)
    kept = [s for s in samples if Path(s.image_path).name in avail]
    assert_zero_overlap(kept, excluded_ids, label=dataset_tag)
    return kept
