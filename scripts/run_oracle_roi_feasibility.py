#!/usr/bin/env python3
"""Preregistered Oracle-ROI Feasibility Check on Relational Questions (V*Bench + HR-Bench 4K cross).

100% self-contained inside `ScopeFork` (zero dependency on `HARI-AAG`).
Designed to run via Kaggle `Save & Run All (Commit)` so all raw JSONLs, manifests,
visual check grid, and summary JSON persist permanently and GPU stops automatically.

V*Bench (craigwu/vstar_bench, n=191: 115 direct_attributes + 76 relative_position) — 8 arms:
  1. global_low                 (512 tok)
  2. global_matched             (1,536 tok — matched-token higher-res global baseline)
  3. native_3400                (3,400 tok — native reference)
  4. gtc_all_union              (Global 512 + UnionCrop(top-1 grounded box per object, 1024))
  5. gtc_all_separate_labeled   (Global 512 w/ numbered colored boxes + K sep crops, 1024//K ea, [0..1000] coords)
  6. oracle_union               (Global 512 + UnionCrop(all GT boxes expanded 10%/24px, 1024))
  7. oracle_separate_labeled    (Global 512 w/ numbered colored GT boxes + K sep crops, 1024//K ea, [0..1000] coords)
  8. oracle_crops_only_coords   (K sep GT crops, 1536//K ea, [0..1000] coords, zero global tokens)

HR-Bench 4K cross (DreamMr/HR-Bench, hr_bench_4k.parquet, 100 qids x 4 cycles = 400 rows) — 5 arms:
  global_low, global_matched, native_3400, gtc_all_union, gtc_all_separate_labeled
  (has_gt_bboxes: false; grounded once per unique qid and reused across all 4 cycles).

Locked Gate (Claude Round 6):
  best_oracle - best_baseline >= +10.0 pp AND image-clustered 95% CI lo > +5.0 pp
  (reported on overall n=191, relative_position n=76, and direct_attributes n=115).
"""

from __future__ import annotations

import argparse
import base64
import gc
import glob
import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import (
    append_jsonl,
    box_area,
    box_iou,
    clip_box,
    crop_safe,
    expand_box,
    fit_budget,
    load_jsonl_resume,
    seed_everything,
    summarize_latency_ms,
)

# Frozen visual budgets (tok_pixels = 1024 -> ~32x32 px per merged visual token on Qwen3-VL-2B)
TOK_PIXELS = 1024
BUDGET_GLOBAL_LOW = 512
BUDGET_ZOOM_SHARE = 1024
BUDGET_MATCHED_TOTAL = BUDGET_GLOBAL_LOW + BUDGET_ZOOM_SHARE  # 1,536
BUDGET_NATIVE = 3400
BUDGET_VERIFY_CROP = 256
MIN_CROP_PIXELS = 224 * 224

VSTAR_ARMS: List[str] = [
    "global_low",
    "global_matched",
    "native_3400",
    "gtc_all_union",
    "gtc_all_separate_labeled",
    "oracle_union",
    "oracle_separate_labeled",
    "oracle_crops_only_coords",
]
VSTAR_BASELINES: List[str] = [
    "global_low",
    "global_matched",
    "native_3400",
    "gtc_all_union",
    "gtc_all_separate_labeled",
]
VSTAR_ORACLES: List[str] = [
    "oracle_union",
    "oracle_separate_labeled",
    "oracle_crops_only_coords",
]
HR4K_ARMS: List[str] = [
    "global_low",
    "global_matched",
    "native_3400",
    "gtc_all_union",
    "gtc_all_separate_labeled",
]

BOX_COLORS: List[Tuple[int, int, int]] = [
    (255, 40, 40),    # 1: red
    (30, 144, 255),   # 2: dodger blue
    (0, 210, 80),     # 3: green
    (255, 195, 0),    # 4: yellow
    (200, 60, 255),   # 5: purple
    (0, 220, 220),    # 6: cyan
]

_ATTR_WORDS = {
    "color", "colour", "red", "blue", "green", "yellow", "white", "black",
    "orange", "purple", "pink", "brown", "gray", "grey", "silver", "gold",
    "golden", "dark", "light", "material", "shape", "size", "left", "right",
    "front", "behind", "above", "below", "top", "bottom", "leather", "fabric",
    "rubber", "plastic", "metal", "wood", "wooden", "glass", "straw",
    "number", "text", "word", "letter", "name", "type", "kind",
}
_IMG_EXTS = (".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG", ".webp")


# ---------------------------------------------------------------------------
# Pure Helpers (CPU unit-tested)
# ---------------------------------------------------------------------------

def deterministic_shuffle_options(options: Sequence[str], key: str) -> Tuple[List[str], str]:
    """Deterministically shuffle MCQ options where index 0 is the ground-truth option."""
    rng = random.Random(key)
    order = list(range(len(options)))
    rng.shuffle(order)
    shuffled = [str(options[i]) for i in order]
    gt_letter = "ABCDEF"[order.index(0)]
    return shuffled, gt_letter


def strip_option_prefix(text: str) -> str:
    return re.sub(r"^\s*\(?[A-F]\)?[.:)]\s*", "", str(text).strip())


def format_box_1000(box: Sequence[float], img_wh: Tuple[int, int]) -> str:
    w, h = max(1.0, float(img_wh[0])), max(1.0, float(img_wh[1]))
    x1 = max(0, min(1000, int(round(1000.0 * float(box[0]) / w))))
    y1 = max(0, min(1000, int(round(1000.0 * float(box[1]) / h))))
    x2 = max(0, min(1000, int(round(1000.0 * float(box[2]) / w))))
    y2 = max(0, min(1000, int(round(1000.0 * float(box[3]) / h))))
    return f"[{x1}, {y1}, {x2}, {y2}]"


def union_boxes(boxes: Sequence[Sequence[float]], img_wh: Tuple[int, int], margin: float = 0.0, min_pad_px: float = 0.0) -> List[float]:
    x1 = min(float(b[0]) for b in boxes)
    y1 = min(float(b[1]) for b in boxes)
    x2 = max(float(b[2]) for b in boxes)
    y2 = max(float(b[3]) for b in boxes)
    if margin > 0.0 or min_pad_px > 0.0:
        return expand_box([x1, y1, x2, y2], img_wh, margin=margin, min_pad_px=min_pad_px)
    return clip_box([x1, y1, x2, y2], img_wh)


def split_crop_token_budget(total_tokens: int, num_crops: int) -> int:
    """Split a crop token budget evenly across K crops (min 128 tok/crop)."""
    k = max(1, int(num_crops))
    return max(128, int(total_tokens) // k)


def draw_labeled_boxes(img: Image.Image, boxes: Sequence[Sequence[float]], img_wh: Optional[Tuple[int, int]] = None) -> Image.Image:
    """Draw numbered colored bounding boxes (1..K) onto a copy of `img`."""
    vis = img.copy().convert("RGB")
    draw = ImageDraw.Draw(vis)
    w, h = vis.size
    lw = max(3, int(round(max(w, h) / 280.0)))
    for i, b in enumerate(boxes):
        color = BOX_COLORS[i % len(BOX_COLORS)]
        bx = clip_box(b, (w, h))
        for t in range(lw):
            draw.rectangle(
                [max(0, bx[0] - t), max(0, bx[1] - t), min(w - 1, bx[2] + t), min(h - 1, bx[3] + t)],
                outline=color,
            )
        tag = str(i + 1)
        tx = int(max(0, min(w - 18, bx[0] + 2)))
        ty = int(max(0, min(h - 18, bx[1] - 18 if bx[1] >= 18 else bx[1] + 2)))
        draw.rectangle([tx, ty, tx + 16, ty + 16], fill=color)
        draw.text((tx + 4, ty + 2), tag, fill=(255, 255, 255))
    return vis


def format_mcq_question(question: str, options: Sequence[str]) -> str:
    letters = "ABCDEF"
    body = question.strip() + "\n" + "\n".join(
        f"{letters[i]}. {strip_option_prefix(opt)}" for i, opt in enumerate(options)
    )
    return body + "\nAnswer with the option's letter from the given choices directly."


def build_arm_parts(
    arm: str,
    img: Image.Image,
    question: str,
    options: Sequence[str],
    grounded_boxes: Sequence[Sequence[float]],
    grounded_labels: Sequence[str],
    gt_boxes_exp: Sequence[Sequence[float]],
    tok_pixels: int = TOK_PIXELS,
) -> List[Tuple[str, Any]]:
    """Build multimodal content list for any locked feasibility arm."""
    w, h = img.size
    q_text = format_mcq_question(question, options)

    def _fit(im: Image.Image, tokens: int, min_px: int = 0) -> Image.Image:
        return fit_budget(im, target_pixels=int(tokens * tok_pixels), min_pixels=min_px)

    if arm == "global_low":
        return [("img", _fit(img, BUDGET_GLOBAL_LOW)), ("text", q_text)]
    if arm == "global_matched":
        return [("img", _fit(img, BUDGET_MATCHED_TOTAL)), ("text", q_text)]
    if arm == "native_3400":
        return [("img", _fit(img, BUDGET_NATIVE)), ("text", q_text)]

    if arm == "gtc_all_union":
        if not grounded_boxes:
            return [("img", _fit(img, BUDGET_MATCHED_TOTAL)), ("text", q_text)]
        ub = union_boxes(grounded_boxes, (w, h))
        crop = _fit(crop_safe(img, ub), BUDGET_ZOOM_SHARE, min_px=MIN_CROP_PIXELS)
        return [
            ("text", "Full image:"),
            ("img", _fit(img, BUDGET_GLOBAL_LOW)),
            ("text", f"Zoomed region covering detected target(s) at {format_box_1000(ub, (w, h))}:"),
            ("img", crop),
            ("text", q_text),
        ]

    if arm == "gtc_all_separate_labeled":
        if not grounded_boxes:
            return [("img", _fit(img, BUDGET_MATCHED_TOTAL)), ("text", q_text)]
        marked = _fit(draw_labeled_boxes(img, grounded_boxes), BUDGET_GLOBAL_LOW)
        per_tok = split_crop_token_budget(BUDGET_ZOOM_SHARE, len(grounded_boxes))
        parts: List[Tuple[str, Any]] = [
            ("text", "Full image (numbered colored boxes mark candidate regions):"),
            ("img", marked),
        ]
        for i, bx in enumerate(grounded_boxes):
            lbl = grounded_labels[i] if i < len(grounded_labels) else f"object {i + 1}"
            parts.append(("text", f"Region {i + 1} ('{lbl}') at {format_box_1000(bx, (w, h))} in 0-1000 coordinates:"))
            parts.append(("img", _fit(crop_safe(img, bx), per_tok, min_px=MIN_CROP_PIXELS)))
        parts.append(("text", q_text))
        return parts

    if arm == "oracle_union":
        ub = union_boxes(gt_boxes_exp, (w, h))
        crop = _fit(crop_safe(img, ub), BUDGET_ZOOM_SHARE, min_px=MIN_CROP_PIXELS)
        return [
            ("text", "Full image:"),
            ("img", _fit(img, BUDGET_GLOBAL_LOW)),
            ("text", f"Zoomed oracle target region at {format_box_1000(ub, (w, h))}:"),
            ("img", crop),
            ("text", q_text),
        ]

    if arm == "oracle_separate_labeled":
        marked = _fit(draw_labeled_boxes(img, gt_boxes_exp), BUDGET_GLOBAL_LOW)
        per_tok = split_crop_token_budget(BUDGET_ZOOM_SHARE, len(gt_boxes_exp))
        parts = [
            ("text", "Full image (numbered colored boxes mark target regions):"),
            ("img", marked),
        ]
        for i, bx in enumerate(gt_boxes_exp):
            parts.append(("text", f"Region {i + 1} at {format_box_1000(bx, (w, h))} in 0-1000 coordinates:"))
            parts.append(("img", _fit(crop_safe(img, bx), per_tok, min_px=MIN_CROP_PIXELS)))
        parts.append(("text", q_text))
        return parts

    if arm == "oracle_crops_only_coords":
        per_tok = split_crop_token_budget(BUDGET_MATCHED_TOTAL, len(gt_boxes_exp))
        parts = []
        for i, bx in enumerate(gt_boxes_exp):
            parts.append(("text", f"Region {i + 1} at {format_box_1000(bx, (w, h))} in 0-1000 coordinates (full image = [0, 0, 1000, 1000]):"))
            parts.append(("img", _fit(crop_safe(img, bx), per_tok, min_px=MIN_CROP_PIXELS)))
        parts.append(("text", q_text))
        return parts

    raise ValueError(f"Unknown arm: {arm}")


def box_cover_gt(cand_xyxy: Sequence[float], gt_xyxy: Sequence[float]) -> float:
    ix1 = max(float(cand_xyxy[0]), float(gt_xyxy[0]))
    iy1 = max(float(cand_xyxy[1]), float(gt_xyxy[1]))
    ix2 = min(float(cand_xyxy[2]), float(gt_xyxy[2]))
    iy2 = min(float(cand_xyxy[3]), float(gt_xyxy[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ga = box_area(gt_xyxy)
    return inter / ga if ga > 0.0 else 0.0


def exact_mcnemar_pvalue(n_a_only: int, n_b_only: int) -> float:
    n = n_a_only + n_b_only
    if n == 0:
        return 1.0
    k = min(n_a_only, n_b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return float(min(1.0, 2.0 * tail))


def clustered_paired_acc_ci(
    acc_a: Sequence[float],
    acc_b: Sequence[float],
    cluster_ids: Sequence[Any],
    n_resamples: int = 5000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Paired cluster bootstrap CI for mean(A - B) plus exact McNemar counts/p-value."""
    a = np.asarray(acc_a, dtype=np.float64)
    b = np.asarray(acc_b, dtype=np.float64)
    assert a.size == b.size and a.size > 0
    diff = a - b

    groups: Dict[Any, List[int]] = {}
    for i, cid in enumerate(cluster_ids):
        groups.setdefault(cid, []).append(i)
    uniq = sorted(groups.keys())
    cmeans = np.array([diff[groups[c]].mean() for c in uniq], dtype=np.float64)
    k = cmeans.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_resamples, k))
    boot = cmeans[idx].mean(axis=1)

    n_a_only = int(((a > 0.5) & (b <= 0.5)).sum())
    n_b_only = int(((b > 0.5) & (a <= 0.5)).sum())
    return {
        "acc_a": float(a.mean()),
        "acc_b": float(b.mean()),
        "diff": float(diff.mean()),
        "cluster_diff": float(cmeans.mean()),
        "ci_lo": float(np.quantile(boot, 0.025)),
        "ci_hi": float(np.quantile(boot, 0.975)),
        "n_rows": int(a.size),
        "n_clusters": int(k),
        "n_a_only": n_a_only,
        "n_b_only": n_b_only,
        "mcnemar_p": exact_mcnemar_pvalue(n_a_only, n_b_only),
    }


def compute_circular_eval(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute CircularEval (all 4 cycles correct for a qid) and row-level mean accuracy."""
    by_qid: Dict[Any, List[float]] = {}
    for r in rows:
        by_qid.setdefault(r["qid"], []).append(float(r["correct"]))
    n_q = len(by_qid)
    circ_hits = [1.0 if len(v) == 4 and all(x > 0.5 for x in v) else 0.0 for v in by_qid.values()]
    row_vals = [float(r["correct"]) for r in rows]
    return {
        "n_qids": n_q,
        "n_rows": len(row_vals),
        "row_acc": float(np.mean(row_vals)) if row_vals else 0.0,
        "circular_eval_acc": float(np.mean(circ_hits)) if circ_hits else 0.0,
        "circular_eval_hits": int(sum(circ_hits)),
    }


# ---------------------------------------------------------------------------
# Grounding & Dataset Building
# ---------------------------------------------------------------------------

def _find_image(folder: Path, stem: str) -> Optional[Path]:
    for ext in _IMG_EXTS:
        p = folder / (stem + ext)
        if p.exists():
            return p
    return None


def _target_extraction_prompt(question: str) -> str:
    return (
        "Extract the physical OBJECTS that must be located to answer the question. "
        "Output only object nouns (include a short qualifier only if it identifies the object, "
        "like 'red car' when two cars exist). Never output colors, materials, or answer choices alone. "
        "1 to 3 items, comma-separated.\n\n"
        "Q: What is the color of the woman's scarf?\nA: woman's scarf\n"
        "Q: What is the material of the glove?\nA: glove\n"
        "Q: Is the dog on the left or right side of the bench?\nA: dog, bench\n"
        "Q: What is the color of the clock?\nA: clock\n\n"
        f"Q: {question}\nA:"
    )


def _parse_target_phrases(raw_text: str, max_phrases: int = 3) -> List[str]:
    first_line = raw_text.strip().split("\n")[0]
    first_line = re.sub(r"^A:\s*", "", first_line, flags=re.IGNORECASE)
    items = [x.strip(" .\n\"'`-") for x in first_line.split(",")]
    clean: List[str] = []
    for item in items:
        if not item or item.lower() in _ATTR_WORDS:
            continue
        if item.lower() not in {c.lower() for c in clean}:
            clean.append(item)
        if len(clean) >= max_phrases:
            break
    return clean


def _xywh_to_xyxy_checked(bbox: Sequence[float], img_wh: Tuple[int, int], ctx: str) -> List[float]:
    w, h = img_wh
    x, y, bw, bh = [float(v) for v in bbox[:4]]
    if bw <= 0 or bh <= 0:
        raise ValueError(f"Non-positive V*Bench xywh bbox {bbox} at {ctx}")
    x1, y1, x2, y2 = x, y, x + bw, y + bh
    if x1 < -2.0 or y1 < -2.0 or x2 > w + 2.0 or y2 > h + 2.0:
        raise ValueError(f"V*Bench GT bbox out of bounds {bbox} -> {[x1,y1,x2,y2]} for wh={img_wh} at {ctx}")
    return clip_box([x1, y1, x2, y2], img_wh)


def _nms_keep_order(cands: List[Dict[str, Any]], iou_thresh: float = 0.70, max_pool: int = 8) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    for c in cands:
        if all(box_iou(c["box"], k["box"]) < iou_thresh for k in kept):
            kept.append(c)
            if len(kept) >= max_pool:
                break
    return kept


def _build_overlapping_tiles(img: Image.Image, k: int = 2, overlap: float = 0.15) -> List[Tuple[str, Image.Image, float, float]]:
    w, h = img.size
    tw, th = w / k, h / k
    tiles: List[Tuple[str, Image.Image, float, float]] = []
    for i in range(k):
        for j in range(k):
            x1 = max(0.0, (j - overlap) * tw)
            y1 = max(0.0, (i - overlap) * th)
            x2 = min(float(w), (j + 1 + overlap) * tw)
            y2 = min(float(h), (i + 1 + overlap) * th)
            tiles.append((f"t{i}{j}", img.crop((int(x1), int(y1), int(x2), int(y2))), x1, y1))
    return tiles


def _load_florence(model_id: str, device: str):
    import torch
    from transformers import AutoProcessor

    dtype = torch.float16
    proc = AutoProcessor.from_pretrained(model_id)
    try:
        from transformers import Florence2ForConditionalGeneration

        try:
            model = Florence2ForConditionalGeneration.from_pretrained(model_id, dtype=dtype).to(device).eval()
        except TypeError:
            model = Florence2ForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    except ImportError:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, trust_remote_code=True
        ).to(device).eval()
    return proc, model, dtype


def _florence_pool(proc, model, dtype, device: str, img: Image.Image, phrase: str) -> List[Dict[str, Any]]:
    import torch

    task = "<OPEN_VOCABULARY_DETECTION>"
    w, h = img.size

    def _run_batch(imgs: Sequence[Image.Image], phs: Sequence[str]) -> List[List[List[float]]]:
        texts = [task + ph for ph in phs]
        inputs = proc(text=texts, images=list(imgs), padding=True, return_tensors="pt").to(device, dtype)
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=128, num_beams=3, do_sample=False)
        decoded = proc.batch_decode(ids, skip_special_tokens=False)
        out_boxes: List[List[List[float]]] = []
        for txt, im in zip(decoded, imgs):
            parsed = proc.post_process_generation(txt, task=task, image_size=im.size)
            bxs = parsed.get(task, {}).get("bboxes", [])
            out_boxes.append([[float(x) for x in b] for b in bxs])
        return out_boxes

    raw_cands: List[Dict[str, Any]] = []
    for b in _run_batch([img], [phrase])[0]:
        eb = expand_box(b, (w, h), margin=0.10, min_pad_px=24.0)
        area = box_area(eb) / max(1.0, float(w * h))
        if area < 0.50:
            raw_cands.append({"box": [round(v, 2) for v in eb], "area": area, "src": "global"})

    tiles = _build_overlapping_tiles(img, k=2, overlap=0.15)
    try:
        tile_res = _run_batch([t[1] for t in tiles], [phrase] * len(tiles))
    except (RuntimeError, ValueError):
        torch.cuda.empty_cache()
        tile_res = [_run_batch([t[1]], [phrase])[0] for t in tiles]

    for (tag, _, x_off, y_off), tboxes in zip(tiles, tile_res):
        for b in tboxes:
            mapped = [b[0] + x_off, b[1] + y_off, b[2] + x_off, b[3] + y_off]
            eb = expand_box(mapped, (w, h), margin=0.10, min_pad_px=24.0)
            area = box_area(eb) / max(1.0, float(w * h))
            if area < 0.50:
                raw_cands.append({"box": [round(v, 2) for v in eb], "area": area, "src": tag})

    return _nms_keep_order(raw_cands, iou_thresh=0.70, max_pool=8)


def _render_oracle_bbox_grid(records: Sequence[Dict[str, Any]], out_path: Path) -> None:
    rel = [r for r in records if r["category"] == "relative_position"][:10]
    dir_a = [r for r in records if r["category"] == "direct_attributes"][:10]
    chosen = rel + dir_a

    tw, th = 320, 240
    cols, rows = 4, 5
    sheet = Image.new("RGB", (cols * tw, rows * th), (24, 24, 24))
    ds = ImageDraw.Draw(sheet)

    for idx, rec in enumerate(chosen[: cols * rows]):
        im = Image.open(rec["image_path"]).convert("RGB")
        w, h = im.size
        d = ImageDraw.Draw(im)
        lw = max(3, int(round(max(w, h) / 220.0)))
        # Green = GT expanded, Blue = grounded top-1 boxes
        for gb in rec["gt_boxes_exp"]:
            d.rectangle(gb, outline=(0, 255, 0), width=lw)
        for pb in rec["grounded_boxes"]:
            d.rectangle(pb, outline=(30, 144, 255), width=lw)
        im.thumbnail((tw - 4, th - 20), Image.Resampling.LANCZOS)
        r_i, c_i = divmod(idx, cols)
        sheet.paste(im, (c_i * tw + 2, r_i * th + 18))
        tag = "REL" if rec["category"] == "relative_position" else "DIR"
        lbl = f"{tag} {rec['sample_id'].split('/')[-1]} | k={len(rec['grounded_boxes'])} | hit={int(rec['top1_all_gt_covered'])}"
        ds.text((c_i * tw + 4, r_i * th + 3), lbl, fill=(255, 255, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="JPEG", quality=82, optimize=True)
    print(f"[OK] Saved visual grid: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)


def _download_and_prepare_hr4k_cross(data_dir: Path) -> List[Dict[str, Any]]:
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    hr_dir = data_dir / "hr_bench"
    pq_path = hr_dir / "hr_bench_4k.parquet"
    if not pq_path.exists():
        print("[build] Downloading DreamMr/HR-Bench hr_bench_4k.parquet...", flush=True)
        snapshot_download(
            "DreamMr/HR-Bench", repo_type="dataset", local_dir=str(hr_dir), allow_patterns=["hr_bench_4k.parquet"]
        )

    img_dir = data_dir / "hr_imgs" / "4k_cross"
    img_dir.mkdir(parents=True, exist_ok=True)

    meta_cols = ["cycle_category", "category", "question", "A", "B", "C", "D", "answer"]
    df = pd.read_parquet(pq_path, columns=meta_cols)
    df["qid"] = (df["cycle_category"] == 0).cumsum() - 1
    obs_cats = sorted(df["category"].astype(str).unique().tolist())
    print(f"[build] HR-Bench 4K observed categories: {obs_cats}", flush=True)

    cross_mask = df["category"].astype(str).str.lower().str.contains("cross|fcp", regex=True)
    cross_df = df[cross_mask].copy()
    if cross_df.empty:
        raise RuntimeError(f"No cross-instance rows matched in HR-Bench 4K! Observed categories: {obs_cats}")
    cross_qids = sorted(int(q) for q in cross_df["qid"].unique().tolist())
    cross_qid_set = set(cross_qids)
    print(f"[build] HR-Bench 4K cross: {len(cross_qids)} qids, {len(cross_df)} rows", flush=True)

    # Stream images with PyArrow batches so host RAM stays low
    need_decode = not all((img_dir / f"{q:03d}.jpg").exists() for q in cross_qids)
    if need_decode:
        pf = pq.ParquetFile(pq_path)
        cur_qid = -1
        for batch in pf.iter_batches(batch_size=8, columns=["cycle_category", "image"]):
            cycs = batch.column("cycle_category").to_pylist()
            imgs = batch.column("image").to_pylist()
            for cyc_val, b64_img in zip(cycs, imgs):
                if int(cyc_val) == 0:
                    cur_qid += 1
                if cur_qid in cross_qid_set:
                    p = img_dir / f"{cur_qid:03d}.jpg"
                    if not p.exists():
                        with open(p, "wb") as f:
                            f.write(base64.b64decode(b64_img))
        del pf

    items: List[Dict[str, Any]] = []
    for _, row in cross_df.iterrows():
        qid = int(row["qid"])
        cyc = int(row["cycle_category"])
        opts = [str(row["A"]), str(row["B"]), str(row["C"]), str(row["D"])]
        gt = str(row["answer"]).strip().upper()
        ip = img_dir / f"{qid:03d}.jpg"
        assert ip.exists(), f"Missing decoded HR-4K image: {ip}"
        items.append({
            "sample_id": f"hr4k_cross/{qid:03d}/c{cyc}",
            "qid": qid,
            "image_id": f"hr4k_cross/{qid:03d}",
            "cycle": cyc,
            "category": str(row["category"]),
            "image_path": str(ip),
            "question": str(row["question"]),
            "options": opts,
            "gt": gt,
            "has_gt_bboxes": False,
        })
    del df, cross_df
    gc.collect()
    return items


def _score_mcq(vlm, parts: Sequence[Tuple[str, Any]], num_options: int = 4) -> Dict[str, Any]:
    import torch

    inputs, layout, _ = vlm.build_inputs(parts, add_generation_prompt=True)
    vis_tokens = 0
    if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
        vis_tokens = int(inputs["image_grid_thw"].prod(dim=-1).sum().item() // (vlm.merge_size ** 2))

    tk = vlm.processor.tokenizer
    letters = "ABCDEF"[:num_options]
    letter_id_groups: List[List[int]] = []
    for L in letters:
        grp: List[int] = []
        for var in (L, f" {L}"):
            enc = tk.encode(var, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in grp:
                grp.append(int(enc[0]))
        if not grp:
            raise ValueError(f"Could not resolve single-token ID for option {L}")
        letter_id_groups.append(grp)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = vlm.model(**inputs, use_cache=False).logits[0, -1].float()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000.0

    full_probs = torch.softmax(logits, dim=-1)
    all_letter_ids = sorted({tid for g in letter_id_groups for tid in g})
    abcd_mass = float(full_probs[all_letter_ids].sum().item())

    grp_logits = torch.stack([torch.logsumexp(logits[g], dim=0) for g in letter_id_groups])
    probs = torch.softmax(grp_logits, dim=0).cpu().tolist()
    pred_idx = int(np.argmax(probs))
    return {
        "pred": letters[pred_idx],
        "probs": [round(float(x), 6) for x in probs],
        "abcd_mass": round(abcd_mass, 6),
        "vis_tokens": vis_tokens,
        "latency_ms": round(lat_ms, 2),
    }


def _select_top1_per_phrase(
    vlm,
    img: Image.Image,
    phrases: Sequence[str],
    pools: Dict[str, List[Dict[str, Any]]],
) -> Tuple[List[List[float]], List[str], List[float], bool]:
    """Tight-crop unary verification per phrase -> select top-1 box per mentioned object."""
    sel_boxes: List[List[float]] = []
    sel_labels: List[str] = []
    sel_margins: List[float] = []
    all_trusted = True

    for ph in phrases:
        pool = pools.get(ph, [])
        if not pool:
            all_trusted = False
            continue
        best_m = -1e9
        best_box: Optional[List[float]] = None
        for c in pool:
            bx = c["box"]
            crop = fit_budget(crop_safe(img, bx), target_pixels=BUDGET_VERIFY_CROP * TOK_PIXELS, min_pixels=MIN_CROP_PIXELS)
            parts = [
                ("text", "Zoomed candidate region:"),
                ("img", crop),
                ("text", f"Is there a '{ph}' clearly visible in this zoomed image? Answer Yes or No."),
            ]
            res = vlm.forward_yes_no(parts)
            m = float(res["margin"])
            if m > best_m:
                best_m = m
                best_box = [round(float(v), 2) for v in bx]
        if best_box is not None:
            sel_boxes.append(best_box)
            sel_labels.append(ph)
            sel_margins.append(round(best_m, 4))
            if best_m <= 0.0:
                all_trusted = False
    return sel_boxes, sel_labels, sel_margins, all_trusted


def run_build(args: argparse.Namespace) -> None:
    import torch
    from huggingface_hub import snapshot_download
    from src.models import ScopeForkVLM

    seed_everything(int(args.seed))
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    man_dir = Path(args.manifests_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    man_dir.mkdir(parents=True, exist_ok=True)

    # 1. V*Bench download & deterministic loading
    vstar_dir = data_dir / "vstar_bench"
    if not (vstar_dir / "direct_attributes").exists():
        print("[build] Downloading craigwu/vstar_bench...", flush=True)
        snapshot_download("craigwu/vstar_bench", repo_type="dataset", local_dir=str(vstar_dir))

    vstar_raw: List[Dict[str, Any]] = []
    for cat in ("direct_attributes", "relative_position"):
        folder = vstar_dir / cat
        for jp in sorted(glob.glob(str(folder / "*.json"))):
            stem = Path(jp).stem
            ip = _find_image(folder, stem)
            if ip is None:
                continue
            ann = json.loads(Path(jp).read_text(encoding="utf-8"))
            if not ann.get("bbox"):
                continue
            shuffled, gt_letter = deterministic_shuffle_options(ann["options"], f"{args.seed}-{cat}-{stem}")
            with Image.open(ip) as im:
                wh = list(im.size)
            gt_xyxy = [_xywh_to_xyxy_checked(g, tuple(wh), f"{cat}/{stem}") for g in ann["bbox"]]
            gt_exp = [expand_box(g, tuple(wh), margin=0.10, min_pad_px=24.0) for g in gt_xyxy]
            vstar_raw.append({
                "sample_id": f"{cat}/{stem}",
                "image_id": f"{cat}/{stem}",
                "category": cat,
                "image_path": str(ip),
                "img_wh": wh,
                "question": ann["question"],
                "options": shuffled,
                "gt": gt_letter,
                "gt_boxes_xyxy": [[round(v, 2) for v in g] for g in gt_xyxy],
                "gt_boxes_exp": [[round(v, 2) for v in g] for g in gt_exp],
            })
    print(f"[build] Loaded {len(vstar_raw)} V*Bench samples.", flush=True)

    # 2. HR-Bench 4K cross download & PyArrow streaming decode
    hr_items = _download_and_prepare_hr4k_cross(data_dir)
    hr_uniq_imgs: Dict[int, Dict[str, Any]] = {}
    for it in hr_items:
        if it["qid"] not in hr_uniq_imgs:
            with Image.open(it["image_path"]) as im:
                wh = list(im.size)
            hr_uniq_imgs[it["qid"]] = {
                "qid": it["qid"],
                "image_path": it["image_path"],
                "img_wh": wh,
                "question": it["question"],
            }

    # 3. Extract target phrases with Qwen3-VL-2B
    model_id = "Qwen/Qwen3-VL-2B-Instruct"
    print(f"[build] Extracting phrases with {model_id} on {args.device}...", flush=True)
    vlm = ScopeForkVLM(model_id=model_id, dtype="float16", attn_implementation="sdpa", device=args.device)

    def _extract_phrases(q: str) -> List[str]:
        msgs = [{"role": "user", "content": [{"type": "text", "text": _target_extraction_prompt(q)}]}]
        inp = vlm.processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(args.device)
        with torch.no_grad():
            oid = vlm.model.generate(**inp, max_new_tokens=32, do_sample=False)
        txt = vlm.processor.batch_decode(oid[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        phs = _parse_target_phrases(txt, max_phrases=3)
        return phs if phs else [q.strip("?").split()[-1]]

    for r in vstar_raw:
        r["phrases"] = _extract_phrases(r["question"])
    for qid, rec in hr_uniq_imgs.items():
        rec["phrases"] = _extract_phrases(rec["question"])

    del vlm
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Run Florence-2-base full pool on V*Bench (191) and HR-4K cross (100 unique images)
    print("[build] Running Florence-2-base full-pool grounding...", flush=True)
    fl_proc, fl_model, fl_dtype = _load_florence("florence-community/Florence-2-base", args.device)

    vstar_pools: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for i, r in enumerate(vstar_raw):
        im = Image.open(r["image_path"]).convert("RGB")
        vstar_pools[r["sample_id"]] = {ph: _florence_pool(fl_proc, fl_model, fl_dtype, args.device, im, ph) for ph in r["phrases"]}
        if (i + 1) % 50 == 0 or (i + 1) == len(vstar_raw):
            print(f"[build] Florence V*Bench {i + 1}/{len(vstar_raw)}", flush=True)

    hr_pools: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
    hr_qids = sorted(hr_uniq_imgs.keys())
    for i, qid in enumerate(hr_qids):
        rec = hr_uniq_imgs[qid]
        im = Image.open(rec["image_path"]).convert("RGB")
        hr_pools[qid] = {ph: _florence_pool(fl_proc, fl_model, fl_dtype, args.device, im, ph) for ph in rec["phrases"]}
        if (i + 1) % 25 == 0 or (i + 1) == len(hr_qids):
            print(f"[build] Florence HR-4K cross {i + 1}/{len(hr_qids)}", flush=True)

    del fl_model, fl_proc
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Tight-crop unary verification to select top-1 grounded box per mentioned object
    print("[build] Verifying candidate pools with tight-crop unary Qwen3-VL-2B...", flush=True)
    vlm = ScopeForkVLM(model_id=model_id, dtype="float16", attn_implementation="sdpa", device=args.device)

    for r in vstar_raw:
        im = Image.open(r["image_path"]).convert("RGB")
        sel_b, sel_l, sel_m, trusted = _select_top1_per_phrase(vlm, im, r["phrases"], vstar_pools[r["sample_id"]])
        all_pool_boxes = [c["box"] for ph in r["phrases"] for c in vstar_pools[r["sample_id"]].get(ph, [])]
        pool_all_gt = all(any(box_cover_gt(pb, gt) >= 0.5 for pb in all_pool_boxes) for gt in r["gt_boxes_xyxy"])
        top1_all_gt = all(any(box_cover_gt(sb, gt) >= 0.5 for sb in sel_b) for gt in r["gt_boxes_xyxy"])
        r["grounded_boxes"] = sel_b
        r["grounded_labels"] = sel_l
        r["grounded_margins"] = sel_m
        r["grounded_trusted"] = trusted
        r["pool_all_gt_covered"] = bool(pool_all_gt)
        r["top1_all_gt_covered"] = bool(top1_all_gt)

    hr_ground_by_qid: Dict[int, Dict[str, Any]] = {}
    for qid in hr_qids:
        rec = hr_uniq_imgs[qid]
        im = Image.open(rec["image_path"]).convert("RGB")
        sel_b, sel_l, sel_m, trusted = _select_top1_per_phrase(vlm, im, rec["phrases"], hr_pools[qid])
        hr_ground_by_qid[qid] = {
            "phrases": rec["phrases"],
            "grounded_boxes": sel_b,
            "grounded_labels": sel_l,
            "grounded_margins": sel_m,
            "grounded_trusted": trusted,
        }

    del vlm
    gc.collect()
    torch.cuda.empty_cache()

    for it in hr_items:
        g = hr_ground_by_qid[it["qid"]]
        it.update(g)

    # Save manifests + visual audit grid
    vstar_man = man_dir / "vstar_oracle_roi.json"
    hr_man = man_dir / "hr4k_cross_oracle_roi.json"
    vstar_man.write_text(json.dumps(vstar_raw, indent=2) + "\n", encoding="utf-8")
    hr_man.write_text(json.dumps(hr_items, indent=2) + "\n", encoding="utf-8")
    _render_oracle_bbox_grid(vstar_raw, out_dir / "oracle_roi_bbox_grid.jpg")

    rel = [r for r in vstar_raw if r["category"] == "relative_position"]
    print(
        f"[OK build] V*Bench={len(vstar_raw)} (rel={len(rel)}) | "
        f"pool_all_gt={np.mean([r['pool_all_gt_covered'] for r in vstar_raw]):.3f}, "
        f"top1_all_gt={np.mean([r['top1_all_gt_covered'] for r in vstar_raw]):.3f}, "
        f"rel_top1_all_gt={np.mean([r['top1_all_gt_covered'] for r in rel]):.3f} | "
        f"HR4K_cross={len(hr_items)} rows ({len(hr_qids)} qids)",
        flush=True,
    )


def run_score(args: argparse.Namespace) -> None:
    from src.models import ScopeForkVLM

    man_dir = Path(args.manifests_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"shard{args.shard}.jsonl"
    done = load_jsonl_resume(log_path, key_field="row_key")

    vstar_recs: List[Dict[str, Any]] = json.loads((man_dir / "vstar_oracle_roi.json").read_text(encoding="utf-8"))
    hr_recs: List[Dict[str, Any]] = json.loads((man_dir / "hr4k_cross_oracle_roi.json").read_text(encoding="utf-8"))

    # Balanced shard by unique image_id / qid
    v_my = [r for i, r in enumerate(vstar_recs) if i % args.num_shards == args.shard]
    hr_qids = sorted({r["qid"] for r in hr_recs})
    my_qids = {q for i, q in enumerate(hr_qids) if i % args.num_shards == args.shard}
    hr_my = [r for r in hr_recs if r["qid"] in my_qids]

    vlm = ScopeForkVLM(
        model_id="Qwen/Qwen3-VL-2B-Instruct",
        dtype="float16",
        attn_implementation="sdpa",
        device=args.device,
    )

    t0 = time.perf_counter()
    n_new = 0
    for idx, r in enumerate(v_my):
        img = Image.open(r["image_path"]).convert("RGB")
        for arm in VSTAR_ARMS:
            rk = f"vstar::{r['sample_id']}::{arm}"
            if rk in done:
                continue
            parts = build_arm_parts(
                arm=arm,
                img=img,
                question=r["question"],
                options=r["options"],
                grounded_boxes=r["grounded_boxes"],
                grounded_labels=r["grounded_labels"],
                gt_boxes_exp=r["gt_boxes_exp"],
            )
            res = _score_mcq(vlm, parts, num_options=len(r["options"]))
            row = {
                "row_key": rk,
                "benchmark": "vstar",
                "sample_id": r["sample_id"],
                "image_id": r["image_id"],
                "category": r["category"],
                "arm": arm,
                "gt": r["gt"],
                "correct": int(res["pred"] == r["gt"]),
                "grounded_trusted": r["grounded_trusted"],
                "top1_all_gt_covered": r["top1_all_gt_covered"],
                "n_gt_boxes": len(r["gt_boxes_exp"]),
                "n_grounded_boxes": len(r["grounded_boxes"]),
                **res,
            }
            append_jsonl(log_path, row)
            done[rk] = row
            n_new += 1
        if (idx + 1) % 20 == 0 or (idx + 1) == len(v_my):
            print(f"[shard {args.shard}] V*Bench {idx + 1}/{len(v_my)} | new={n_new} | {time.perf_counter()-t0:.1f}s", flush=True)

    img_cache: Dict[str, Image.Image] = {}
    for idx, r in enumerate(hr_my):
        if r["image_path"] not in img_cache:
            if len(img_cache) > 2:
                img_cache.clear()
            img_cache[r["image_path"]] = Image.open(r["image_path"]).convert("RGB")
        img = img_cache[r["image_path"]]
        for arm in HR4K_ARMS:
            rk = f"hr4k_cross::{r['sample_id']}::{arm}"
            if rk in done:
                continue
            parts = build_arm_parts(
                arm=arm,
                img=img,
                question=r["question"],
                options=r["options"],
                grounded_boxes=r["grounded_boxes"],
                grounded_labels=r["grounded_labels"],
                gt_boxes_exp=[],
            )
            res = _score_mcq(vlm, parts, num_options=len(r["options"]))
            row = {
                "row_key": rk,
                "benchmark": "hr4k_cross",
                "sample_id": r["sample_id"],
                "qid": r["qid"],
                "cycle": r["cycle"],
                "category": r["category"],
                "arm": arm,
                "gt": r["gt"],
                "correct": int(res["pred"] == r["gt"]),
                "grounded_trusted": r["grounded_trusted"],
                "n_grounded_boxes": len(r["grounded_boxes"]),
                **res,
            }
            append_jsonl(log_path, row)
            done[rk] = row
            n_new += 1
        if (idx + 1) % 40 == 0 or (idx + 1) == len(hr_my):
            print(f"[shard {args.shard}] HR4K_cross {idx + 1}/{len(hr_my)} | new={n_new} | {time.perf_counter()-t0:.1f}s", flush=True)


def aggregate(man_dir: Path, out_dir: Path, publish_dir: Optional[Path] = None, n_resamples: int = 5000, seed: int = 0) -> Dict[str, Any]:
    vstar_recs: List[Dict[str, Any]] = json.loads((man_dir / "vstar_oracle_roi.json").read_text(encoding="utf-8"))
    hr_recs: List[Dict[str, Any]] = json.loads((man_dir / "hr4k_cross_oracle_roi.json").read_text(encoding="utf-8"))

    all_rows: List[Dict[str, Any]] = []
    for fp in sorted(out_dir.glob("shard*.jsonl")):
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    all_rows.append(json.loads(line))

    v_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    h_rows_by_arm: Dict[str, List[Dict[str, Any]]] = {a: [] for a in HR4K_ARMS}
    for row in all_rows:
        if row["benchmark"] == "vstar":
            v_map[(row["arm"], row["sample_id"])] = row
        elif row["benchmark"] == "hr4k_cross":
            h_rows_by_arm[row["arm"]].append(row)

    def _vstar_subset_report(subset: Sequence[Dict[str, Any]], label: str) -> Dict[str, Any]:
        sids = [r["sample_id"] for r in subset]
        cids = [r["image_id"] for r in subset]
        arm_stats: Dict[str, Any] = {}
        for arm in VSTAR_ARMS:
            rs = [v_map[(arm, sid)] for sid in sids]
            arm_stats[arm] = {
                "n": len(rs),
                "acc": float(np.mean([x["correct"] for x in rs])),
                "hits": int(sum(x["correct"] for x in rs)),
                "mean_vis_tokens": float(np.mean([x["vis_tokens"] for x in rs])),
                "mean_abcd_mass": float(np.mean([x["abcd_mass"] for x in rs])),
                "lat_ms": summarize_latency_ms([x["latency_ms"] for x in rs]),
            }
        best_base = max(VSTAR_BASELINES, key=lambda a: (arm_stats[a]["acc"], -arm_stats[a]["mean_vis_tokens"]))
        best_orc = max(VSTAR_ORACLES, key=lambda a: (arm_stats[a]["acc"], -arm_stats[a]["mean_vis_tokens"]))

        comps: Dict[str, Any] = {}
        for orc in VSTAR_ORACLES:
            oa = [v_map[(orc, sid)]["correct"] for sid in sids]
            for ref in sorted({best_base, "gtc_all_union", "gtc_all_separate_labeled"}):
                ra = [v_map[(ref, sid)]["correct"] for sid in sids]
                comps[f"{orc}__vs__{ref}"] = clustered_paired_acc_ci(oa, ra, cids, n_resamples=n_resamples, seed=seed)

        gate_c = comps[f"{best_orc}__vs__{best_base}"]
        gate_pass = bool(gate_c["diff"] >= 0.10 and gate_c["ci_lo"] > 0.05)

        return {
            "label": label,
            "n_samples": len(subset),
            "grounder_recall": {
                "pool_all_gt_covered": float(np.mean([r["pool_all_gt_covered"] for r in subset])),
                "top1_all_gt_covered": float(np.mean([r["top1_all_gt_covered"] for r in subset])),
                "trusted_rate": float(np.mean([r["grounded_trusted"] for r in subset])),
            },
            "arms": arm_stats,
            "best_baseline": best_base,
            "best_oracle": best_orc,
            "comparisons": comps,
            "locked_gate_ge_10pp_cilo_gt_5pp": {"pass": gate_pass, **gate_c},
        }

    vstar_report = {
        "overall": _vstar_subset_report(vstar_recs, "overall"),
        "relative_position": _vstar_subset_report([r for r in vstar_recs if r["category"] == "relative_position"], "relative_position"),
        "direct_attributes": _vstar_subset_report([r for r in vstar_recs if r["category"] == "direct_attributes"], "direct_attributes"),
    }

    # HR-Bench 4K cross (no GT bboxes)
    hr_arm_stats: Dict[str, Any] = {}
    h_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for arm in HR4K_ARMS:
        rs = h_rows_by_arm[arm]
        ce = compute_circular_eval(rs)
        hr_arm_stats[arm] = {
            **ce,
            "mean_vis_tokens": float(np.mean([x["vis_tokens"] for x in rs])),
            "mean_abcd_mass": float(np.mean([x["abcd_mass"] for x in rs])),
            "lat_ms": summarize_latency_ms([x["latency_ms"] for x in rs]),
        }
        for x in rs:
            h_by_key[(arm, x["sample_id"])] = x

    hr_sids = [r["sample_id"] for r in hr_recs]
    hr_qids = [r["qid"] for r in hr_recs]
    hr_comps = {
        f"{a}__vs__global_matched": clustered_paired_acc_ci(
            [h_by_key[(a, s)]["correct"] for s in hr_sids],
            [h_by_key[("global_matched", s)]["correct"] for s in hr_sids],
            hr_qids, n_resamples=n_resamples, seed=seed,
        )
        for a in ("gtc_all_union", "gtc_all_separate_labeled", "native_3400")
    }
    hr_comps["gtc_all_separate_labeled__vs__gtc_all_union"] = clustered_paired_acc_ci(
        [h_by_key[("gtc_all_separate_labeled", s)]["correct"] for s in hr_sids],
        [h_by_key[("gtc_all_union", s)]["correct"] for s in hr_sids],
        hr_qids, n_resamples=n_resamples, seed=seed,
    )

    summary = {
        "experiment": "oracle_roi_feasibility_vstar_hr4k_cross",
        "model": "Qwen/Qwen3-VL-2B-Instruct",
        "grounder": "florence-community/Florence-2-base",
        "dtype": "float16",
        "vstar": vstar_report,
        "hr4k_cross": {
            "has_gt_bboxes": False,
            "n_qids": len({r["qid"] for r in hr_recs}),
            "n_rows": len(hr_recs),
            "trusted_rate_qids": float(np.mean([r["grounded_trusted"] for r in hr_recs])),
            "arms": hr_arm_stats,
            "comparisons_row_level_qid_clustered": hr_comps,
        },
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Write gzipped clean per-row JSONLs
    v_gz = out_dir / "vstar_rows.jsonl.gz"
    h_gz = out_dir / "hr4k_cross_rows.jsonl.gz"
    with gzip.open(v_gz, "wt", encoding="utf-8") as fv, gzip.open(h_gz, "wt", encoding="utf-8") as fh:
        for row in all_rows:
            if row["benchmark"] == "vstar":
                fv.write(json.dumps(row, ensure_ascii=False) + "\n")
            elif row["benchmark"] == "hr4k_cross":
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    chk_files = [
        man_dir / "vstar_oracle_roi.json",
        man_dir / "hr4k_cross_oracle_roi.json",
        out_dir / "summary.json",
        v_gz,
        h_gz,
        out_dir / "oracle_roi_bbox_grid.jpg",
    ]
    chk_lines = [
        f"{hashlib.sha256(fp.read_bytes()).hexdigest()}  {fp.name}"
        for fp in chk_files if fp.exists()
    ]
    chk_path = out_dir / "checksums.sha256"
    chk_path.write_text("\n".join(chk_lines) + "\n", encoding="utf-8")

    if publish_dir is not None:
        publish_dir.mkdir(parents=True, exist_ok=True)
        archive = publish_dir / "oracle_roi_feasibility_archive.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(man_dir / "vstar_oracle_roi.json", arcname="manifests/vstar_oracle_roi.json")
            tf.add(man_dir / "hr4k_cross_oracle_roi.json", arcname="manifests/hr4k_cross_oracle_roi.json")
            for fp in (out_dir / "summary.json", v_gz, h_gz, out_dir / "oracle_roi_bbox_grid.jpg", chk_path):
                if fp.exists():
                    tf.add(fp, arcname=f"results/oracle_roi_feasibility/{fp.name}")
        shutil.copy2(out_dir / "summary.json", publish_dir / "oracle_roi_summary.json")
        if (out_dir / "oracle_roi_bbox_grid.jpg").exists():
            shutil.copy2(out_dir / "oracle_roi_bbox_grid.jpg", publish_dir / "oracle_roi_bbox_grid.jpg")
        print(f"ARCHIVE_READY: {archive} ({archive.stat().st_size / (1024*1024):.2f} MB)", flush=True)

    print("SUMMARY_DONE", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run_all(args: argparse.Namespace) -> None:
    t0 = time.time()
    man_dir = Path(args.manifests_dir)
    out_dir = Path(args.out_dir)
    publish_dir = Path(args.publish_dir) if args.publish_dir else None

    args.device = "cuda:0"
    run_build(args)

    script = str(Path(__file__).resolve())
    procs = []
    for wid in range(args.num_gpus):
        cmd = [
            sys.executable, script,
            "--mode", "score",
            "--shard", str(wid),
            "--num-shards", str(args.num_gpus),
            "--device", f"cuda:{wid}",
            "--data-dir", str(args.data_dir),
            "--manifests-dir", str(man_dir),
            "--out-dir", str(out_dir),
        ]
        procs.append(subprocess.Popen(cmd))
    codes = [p.wait() for p in procs]
    if any(c != 0 for c in codes):
        raise RuntimeError(f"Scoring worker(s) failed: {codes}")

    aggregate(man_dir, out_dir, publish_dir=publish_dir)
    print(f"TOTAL_ELAPSED_MIN: {(time.time() - t0)/60:.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["build", "score", "aggregate", "run_all"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--num-gpus", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-dir", type=Path, default=Path("/kaggle/working/data"))
    ap.add_argument("--manifests-dir", type=Path, default=ROOT / "manifests")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/oracle_roi_feasibility")
    ap.add_argument("--publish-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "build":
        run_build(args)
    elif args.mode == "score":
        run_score(args)
    elif args.mode == "aggregate":
        aggregate(args.manifests_dir, args.out_dir, publish_dir=args.publish_dir)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
