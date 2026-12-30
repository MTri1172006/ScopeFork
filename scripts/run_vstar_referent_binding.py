#!/usr/bin/env python3
"""Preregistered 6-Prompt V*Bench Referent-Binding Experiment (Global-First, ScopeFork).

Implements Claude Round 5's single decisive test on V*Bench (~323 pos / ~615 neg boxes)
using ScopeFork's verified Global-First (`dual_GF = [S, G, C, R]`) pipeline and 6 locked prompts:
  - `match`:     "Does the marked candidate crop match the target '{expr}'? Answer Yes or No."
  - `mloc`:      "Does this zoomed image clearly show the specific '{expr}'? Answer Yes or No."
  - `swap1`:     "Does this zoomed image match the target '{expr}'? Answer Yes or No."
  - `swap2`:     "Does the marked candidate crop clearly show the specific '{expr}'? Answer Yes or No."
  - `excl_mloc`: exclude prefix + `mloc`
  - `placebo`:   length-matched neutral placebo prefix + `mloc`

Modes:
  --mode build       Download craigwu/vstar_bench, extract phrases (Qwen3-VL-2B) & boxes (Florence-2-base),
                     save manifests/vstar_referent_binding.json + 4x5 bbox_check_grid.jpg with assertions.
  --mode score       Score shard {0,1} (sharded by image_id) with auto-resumable JSONL.
                     Supports --bench-first N to time the first N boxes before full launch.
  --mode aggregate   Compute metrics at primary TPR=0.75 (+0.7276, 0.80 sensitivities), normalized shift
                     with joint image-clustered bootstrap CIs, and the 3 locked pass/fail tests.
"""

from __future__ import annotations

import argparse
import copy
import gc
import glob
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.scopefork import prepare_views, run_arm
from src.utils import (
    append_jsonl,
    box_area,
    box_iou,
    clip_box,
    compute_delta_fpr_at_tpr,
    compute_matched_tpr_threshold,
    expand_box,
    load_config,
    load_jsonl_resume,
    seed_everything,
    summarize_latency_ms,
    write_checksums,
)

# Locked 6-prompt specification: (tag, prompt_style, excl_variant)
LOCKED_PROMPTS: List[Tuple[str, str, str]] = [
    ("match", "match", "neutral"),
    ("mloc", "mloc", "neutral"),
    ("swap1", "swap1", "neutral"),
    ("swap2", "swap2", "neutral"),
    ("excl_mloc", "mloc", "exclude"),
    ("placebo", "mloc", "placebo"),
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


def _nms_boxes(cands: List[Dict[str, Any]], iou_thresh: float = 0.70, max_pool: int = 8) -> List[Dict[str, Any]]:
    # Preserve insertion order (global pass first, then tiles), matching HARI-AAG nms_boxes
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


def _box_cover_gt(cand_xyxy: Sequence[float], gt_xyxy: Sequence[float]) -> float:
    """Intersection / area(GT) — exact HARI-AAG positive-hit criterion for tiny V*Bench targets."""
    ix1 = max(float(cand_xyxy[0]), float(gt_xyxy[0]))
    iy1 = max(float(cand_xyxy[1]), float(gt_xyxy[1]))
    ix2 = min(float(cand_xyxy[2]), float(gt_xyxy[2]))
    iy2 = min(float(cand_xyxy[3]), float(gt_xyxy[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    g_area = box_area(gt_xyxy)
    return inter / g_area if g_area > 0.0 else 0.0


def _pick_pool_distractor(
    cand_box: Sequence[float],
    all_boxes: Sequence[Sequence[float]],
    gt_boxes: Sequence[Sequence[float]],
    gt_area_px: float,
    img_wh: Tuple[int, int],
) -> Optional[List[float]]:
    best: Optional[List[float]] = None
    best_diff = float("inf")
    for b in all_boxes:
        bc = clip_box(b, img_wh)
        if box_iou(bc, cand_box) > 0.0:
            continue
        if any(box_iou(bc, g) > 0.0 for g in gt_boxes):
            continue
        diff = abs(box_area(bc) - gt_area_px)
        if diff < best_diff:
            best_diff = diff
            best = bc
    return best


def _render_bbox_check_grid(records: Sequence[Dict[str, Any]], out_path: Path) -> None:
    """Render 4x5 contact sheet of 20 images (10 pos, 10 neg+distractor) for mandatory visual audit."""
    pos_imgs: Dict[str, List[Dict[str, Any]]] = {}
    neg_imgs: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        if r["is_pos"]:
            pos_imgs.setdefault(r["image_id"], []).append(r)
        else:
            neg_imgs.setdefault(r["image_id"], []).append(r)

    chosen: List[Tuple[str, Dict[str, Any]]] = []
    for iid in sorted(pos_imgs.keys())[:10]:
        chosen.append(("POS", pos_imgs[iid][0]))
    for iid in sorted(neg_imgs.keys()):
        if len(chosen) >= 20:
            break
        if any(x[1]["image_id"] == iid for x in chosen):
            continue
        chosen.append(("NEG", neg_imgs[iid][0]))
    # Fill remaining if fewer than 20 unique images
    if len(chosen) < 20:
        for iid in sorted(neg_imgs.keys()):
            if len(chosen) >= 20:
                break
            chosen.append(("NEG", neg_imgs[iid][0]))

    tw, th = 320, 240
    cols, rows = 4, 5
    sheet = Image.new("RGB", (cols * tw, rows * th), (24, 24, 24))
    draw_sheet = ImageDraw.Draw(sheet)

    for idx, (kind, rec) in enumerate(chosen[: cols * rows]):
        im = Image.open(rec["image_path"]).convert("RGB")
        w, h = im.size
        d = ImageDraw.Draw(im)
        lw = max(3, int(round(max(w, h) / 220.0)))
        # Green = GT, Blue = POS cand, Red = NEG cand, Yellow = Distractor
        for gb in rec["gt_boxes"]:
            d.rectangle(gb, outline=(0, 255, 0), width=lw)
        if rec["is_pos"]:
            d.rectangle(rec["candidate_box"], outline=(0, 140, 255), width=lw)
        else:
            d.rectangle(rec["candidate_box"], outline=(255, 40, 40), width=lw)
            if rec.get("distractor_box"):
                d.rectangle(rec["distractor_box"], outline=(255, 220, 0), width=lw)
        im.thumbnail((tw - 4, th - 20), Image.Resampling.LANCZOS)
        r_i, c_i = divmod(idx, cols)
        ox, oy = c_i * tw + 2, r_i * th + 18
        sheet.paste(im, (ox, oy))
        label = f"{kind} {rec['image_id'].split('/')[-1]} | {rec['phrase'][:14]} | cov={rec.get('max_gt_cover', rec['max_gt_iou']):.2f} iou={rec['max_gt_iou']:.2f}"
        draw_sheet.text((c_i * tw + 4, r_i * th + 3), label, fill=(255, 255, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="JPEG", quality=82, optimize=True)
    print(f"[OK] Saved visual audit grid: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def _load_florence(model_id: str, dtype_str: str, device: str):
    import torch
    from transformers import AutoProcessor

    dtype = torch.float16 if "16" in dtype_str and "b" not in dtype_str else (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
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


def _florence_ground_pool(proc, model, dtype, device: str, img: Image.Image, phrase: str, k: int = 2, overlap: float = 0.15, expand_margin: float = 0.10, min_pad_px: float = 24.0, max_area_ratio: float = 0.50, nms_iou_thresh: float = 0.70, max_pool: int = 8) -> List[Dict[str, Any]]:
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
    # Global pass
    for b in _run_batch([img], [phrase])[0]:
        eb = expand_box(b, (w, h), margin=expand_margin, min_pad_px=min_pad_px)
        area = box_area(eb) / max(1.0, float(w * h))
        if area < max_area_ratio:
            raw_cands.append({"box": eb, "raw_box": clip_box(b, (w, h)), "area": area, "src": "global"})

    # 2x2 overlapping tiles
    tiles = _build_overlapping_tiles(img, k=k, overlap=overlap)
    try:
        tile_res = _run_batch([t[1] for t in tiles], [phrase] * len(tiles))
    except (RuntimeError, ValueError):
        torch.cuda.empty_cache()
        tile_res = [_run_batch([t[1]], [phrase])[0] for t in tiles]

    for (tag, _, x_off, y_off), tboxes in zip(tiles, tile_res):
        for b in tboxes:
            mapped = [b[0] + x_off, b[1] + y_off, b[2] + x_off, b[3] + y_off]
            eb = expand_box(mapped, (w, h), margin=expand_margin, min_pad_px=min_pad_px)
            area = box_area(eb) / max(1.0, float(w * h))
            if area < max_area_ratio:
                raw_cands.append({"box": eb, "raw_box": clip_box(mapped, (w, h)), "area": area, "src": tag})

    return _nms_boxes(raw_cands, iou_thresh=nms_iou_thresh, max_pool=max_pool)


def run_build(args: argparse.Namespace) -> None:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoProcessor

    cfg = load_config(args.config)
    seed_everything(int(cfg.get("seed", 0)))

    data_dir = Path(args.data_dir)
    vstar_dir = data_dir / "vstar_bench"
    if not (vstar_dir / "direct_attributes").exists():
        print("[build] Downloading craigwu/vstar_bench...")
        snapshot_download("craigwu/vstar_bench", repo_type="dataset", local_dir=str(vstar_dir))

    samples: List[Dict[str, Any]] = []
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
            samples.append({
                "id": f"{cat}/{stem}",
                "category": cat,
                "image": ip,
                "question": ann["question"],
                "bbox_xywh": ann["bbox"],
            })
    print(f"[build] Loaded {len(samples)} V*Bench images with GT bboxes.")

    # Step 1: Extract target phrases with Qwen3-VL-2B-Instruct (text-only prompt matching HARI-AAG)
    vlm_id = str(cfg["models"]["primary_id"])
    dtype = torch.float16
    print(f"[build] Extracting phrases with {vlm_id} on {args.device}...")
    q_proc = AutoProcessor.from_pretrained(vlm_id)
    try:
        q_model = AutoModelForImageTextToText.from_pretrained(vlm_id, dtype=dtype, device_map=args.device).eval()
    except TypeError:
        q_model = AutoModelForImageTextToText.from_pretrained(vlm_id, torch_dtype=dtype, device_map=args.device).eval()

    phrases_by_id: Dict[str, List[str]] = {}
    for s in samples:
        msgs = [{"role": "user", "content": [{"type": "text", "text": _target_extraction_prompt(s["question"])}]}]
        inp = q_proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(args.device)
        with torch.no_grad():
            out_ids = q_model.generate(**inp, max_new_tokens=32, do_sample=False)
        gen = out_ids[:, inp["input_ids"].shape[1]:]
        txt = q_proc.batch_decode(gen, skip_special_tokens=True)[0]
        phs = _parse_target_phrases(txt, max_phrases=3)
        if not phs:
            phs = [s["question"].strip("?").split()[-1]]
        phrases_by_id[s["id"]] = phs

    del q_model, q_proc
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: Run Florence-2-base full-pool grounding
    fl_id = "florence-community/Florence-2-base"
    print(f"[build] Running {fl_id} full-pool grounding on {args.device}...")
    fl_proc, fl_model, fl_dtype = _load_florence(fl_id, args.dtype, args.device)

    records: List[Dict[str, Any]] = []
    n_pos, n_neg = 0, 0
    for idx_s, s in enumerate(samples):
        img = Image.open(s["image"]).convert("RGB")
        w, h = img.size
        gt_xyxy = [_xywh_to_xyxy_checked(g, (w, h), s["id"]) for g in s["bbox_xywh"]]
        gt_area_px = sum(box_area(g) for g in gt_xyxy)

        pools: List[Tuple[str, List[Dict[str, Any]]]] = []
        all_boxes: List[List[float]] = []
        for ph in phrases_by_id[s["id"]]:
            pool = _florence_ground_pool(fl_proc, fl_model, fl_dtype, args.device, img, ph)
            pools.append((ph, pool))
            all_boxes.extend([c["box"] for c in pool])

        if len(all_boxes) < 3:
            extra = _florence_ground_pool(
                fl_proc, fl_model, fl_dtype, args.device, img, "object",
                k=2, overlap=0.15, expand_margin=0.05, min_pad_px=12.0, max_area_ratio=0.35,
            )
            all_boxes.extend([c["box"] for c in extra])

        box_idx = 0
        for ph, pool in pools:
            for c in pool:
                b = clip_box(c["box"], (w, h))
                gcov = max(_box_cover_gt(b, g) for g in gt_xyxy)
                giou = max(box_iou(b, g) for g in gt_xyxy)
                if gcov >= 0.5:
                    records.append({
                        "sample_id": f"{s['id']}::b{box_idx}",
                        "image_id": s["id"],
                        "image_path": str(s["image"]),
                        "category": s["category"],
                        "question": s["question"],
                        "phrase": ph,
                        "candidate_box": [round(v, 2) for v in b],
                        "gt_boxes": [[round(v, 2) for v in g] for g in gt_xyxy],
                        "distractor_box": None,
                        "is_pos": True,
                        "max_gt_cover": round(float(gcov), 4),
                        "max_gt_iou": round(float(giou), 4),
                        "img_wh": [w, h],
                    })
                    n_pos += 1
                    box_idx += 1
                elif giou == 0.0:
                    db = _pick_pool_distractor(b, all_boxes, gt_xyxy, gt_area_px, (w, h))
                    if db is None:
                        continue
                    records.append({
                        "sample_id": f"{s['id']}::b{box_idx}",
                        "image_id": s["id"],
                        "image_path": str(s["image"]),
                        "category": s["category"],
                        "question": s["question"],
                        "phrase": ph,
                        "candidate_box": [round(v, 2) for v in b],
                        "gt_boxes": [[round(v, 2) for v in g] for g in gt_xyxy],
                        "distractor_box": [round(v, 2) for v in db],
                        "is_pos": False,
                        "max_gt_cover": 0.0,
                        "max_gt_iou": 0.0,
                        "img_wh": [w, h],
                    })
                    n_neg += 1
                    box_idx += 1

        if (idx_s + 1) % 25 == 0 or (idx_s + 1) == len(samples):
            print(f"[build] {idx_s + 1}/{len(samples)} imgs | pos={n_pos} neg={n_neg}", flush=True)

    del fl_model, fl_proc
    gc.collect()
    torch.cuda.empty_cache()

    # Mandatory geometric assertions
    pos_covs = [r["max_gt_cover"] for r in records if r["is_pos"]]
    pos_ious = [r["max_gt_iou"] for r in records if r["is_pos"]]
    neg_ious = [max(box_iou(r["candidate_box"], g) for g in r["gt_boxes"]) for r in records if not r["is_pos"]]
    assert pos_covs and min(pos_covs) >= 0.5, f"pos_cover_min failed: {min(pos_covs) if pos_covs else None}"
    assert neg_ious and max(neg_ious) == 0.0, f"neg_gt_iou_max failed: {max(neg_ious) if neg_ious else None}"
    for r in records:
        w, h = r["img_wh"]
        for bx in [r["candidate_box"], *r["gt_boxes"]] + ([r["distractor_box"]] if r["distractor_box"] else []):
            assert 0.0 <= bx[0] < bx[2] <= w and 0.0 <= bx[1] < bx[3] <= h, f"Out-of-bounds box {bx} vs {r['img_wh']}"

    man_path = Path(args.manifest)
    man_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _render_bbox_check_grid(records, out_dir / "bbox_check_grid.jpg")

    n_imgs_neg = len({r["image_id"] for r in records if not r["is_pos"]})
    n_imgs_pos = len({r["image_id"] for r in records if r["is_pos"]})
    print(
        f"[OK build] Saved {len(records)} boxes to {man_path} | "
        f"pos={n_pos} ({n_imgs_pos} imgs), neg={n_neg} ({n_imgs_neg} imgs) | "
        f"pos_cover_min={min(pos_covs):.4f}, pos_iou_min={min(pos_ious):.4f}, neg_gt_iou_max={max(neg_ious):.6f}"
    )


def run_score(args: argparse.Namespace) -> None:
    from src.models import ScopeForkVLM

    base_cfg = load_config(args.config)
    seed_everything(int(base_cfg.get("seed", 0)))
    records: List[Dict[str, Any]] = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    # Shard cleanly by image_id so both GPUs share balanced work with zero image overlap
    uniq_imgs = sorted({r["image_id"] for r in records})
    if args.bench_first > 0:
        my_records = records[: args.bench_first]
        log_path = Path(args.out_dir) / "bench_probe.jsonl"
    else:
        my_imgs = {iid for i, iid in enumerate(uniq_imgs) if i % 2 == args.shard}
        my_records = [r for r in records if r["image_id"] in my_imgs]
        log_path = Path(args.out_dir) / f"gpu{args.shard}.jsonl"

    done = load_jsonl_resume(log_path, key_field="row_key")
    device = args.device or f"cuda:{args.shard}"
    vlm = ScopeForkVLM(
        model_id=str(base_cfg["models"]["primary_id"]),
        dtype=args.dtype,
        attn_implementation=str(base_cfg["models"].get("attn_implementation", "sdpa")),
        device=device,
    )

    img_cache: Dict[str, Image.Image] = {}
    t_start = time.perf_counter()
    n_new_calls = 0
    for idx_r, r in enumerate(my_records):
        masks = ("orig",) if r["is_pos"] else ("dist_mask", "gt_mask")
        needed = [
            (ptag, ps, ev, m)
            for (ptag, ps, ev) in LOCKED_PROMPTS
            for m in masks
            if f"{ptag}__{m}::{r['sample_id']}" not in done
        ]
        if not needed:
            continue

        if r["image_path"] not in img_cache:
            if len(img_cache) > 4:
                img_cache.clear()
            img_cache[r["image_path"]] = Image.open(r["image_path"]).convert("RGB")
        img = img_cache[r["image_path"]]
        w, h = img.size

        # NO double expansion (candidate_box is already expanded once by Florence pool builder)
        # Scale blur radius cleanly for high-res V*Bench images (matching HARI-AAG Step A)
        cfg_i = copy.deepcopy(base_cfg)
        cfg_i["budgets"]["expand_margin"] = 0.0
        cfg_i["budgets"]["min_pad_px"] = 0.0
        cfg_i["budgets"]["blur_radius"] = max(25.0, float(round(0.04 * max(w, h))))

        views = prepare_views(img, r["candidate_box"], r["gt_boxes"], r["distractor_box"], cfg_i)
        for ptag, ps, ev, m in needed:
            rk = f"{ptag}__{m}::{r['sample_id']}"
            rec = run_arm(
                vlm=vlm,
                arm="dual_GF",
                views=views,
                expr=r["phrase"],
                unary_phrase=r["phrase"],
                mask_arm=m,
                gt_boxes=r["gt_boxes"],
                distractor_box=r["distractor_box"],
                img_wh=(w, h),
                excl_variant=ev,
                prompt_style=ps,
                dilate_cells=int(cfg_i["budgets"]["token_box_dilate_cells"]),
                outline_px=int(cfg_i["budgets"]["box_outline_px"]),
            )
            row = {
                "row_key": rk,
                "prompt_tag": ptag,
                "mask_arm": m,
                "sample_id": r["sample_id"],
                "image_id": r["image_id"],
                "is_pos": r["is_pos"],
                "gt_mask_area": views.gt_mask_area,
                "dist_mask_area": views.dist_mask_area,
                **rec,
            }
            append_jsonl(log_path, row)
            done[rk] = row
            n_new_calls += 1

        if (idx_r + 1) % 25 == 0 or (idx_r + 1) == len(my_records):
            elapsed = time.perf_counter() - t_start
            print(f"[shard {args.shard}] {idx_r + 1}/{len(my_records)} boxes | new_calls={n_new_calls} | elapsed={elapsed:.1f}s", flush=True)

    elapsed = time.perf_counter() - t_start
    if args.bench_first > 0 and n_new_calls > 0:
        total_calls = sum(len(LOCKED_PROMPTS) * (1 if r["is_pos"] else 2) for r in records)
        sec_per_call = elapsed / n_new_calls
        eta_1gpu = total_calls * sec_per_call
        print(
            f"[BENCH] {n_new_calls} calls in {elapsed:.1f}s ({sec_per_call:.3f}s/call) | "
            f"Full dataset={total_calls} calls -> ETA 1xT4={eta_1gpu/60:.1f} min, 2xT4={eta_1gpu/120:.1f} min"
        )


def _joint_norm_shift_bootstrap(
    pos_by_p: Dict[str, np.ndarray],
    pos_cids: Sequence[str],
    dist_by_p: Dict[str, np.ndarray],
    gt_by_p: Dict[str, np.ndarray],
    neg_cids: Sequence[str],
    n_resamples: int = 5000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Joint image-clustered bootstrap over pos & neg scores so sep(p) = mean(m_pos) - mean(m_gt) is resampled together."""
    uniq = sorted(set(pos_cids) | set(neg_cids))
    k = len(uniq)
    idx_map = {c: i for i, c in enumerate(uniq)}
    prompt_names = list(pos_by_p.keys())

    # Pre-aggregate per-cluster sums & counts for O(1) vectorized bootstrap
    p_cnt = np.zeros(k, dtype=np.float64)
    n_cnt = np.zeros(k, dtype=np.float64)
    for c in pos_cids:
        p_cnt[idx_map[c]] += 1.0
    for c in neg_cids:
        n_cnt[idx_map[c]] += 1.0

    p_sum: Dict[str, np.ndarray] = {}
    g_sum: Dict[str, np.ndarray] = {}
    d_sum: Dict[str, np.ndarray] = {}
    for pname in prompt_names:
        ps = np.zeros(k, dtype=np.float64)
        gs = np.zeros(k, dtype=np.float64)
        ds = np.zeros(k, dtype=np.float64)
        for v, c in zip(pos_by_p[pname], pos_cids):
            ps[idx_map[c]] += float(v)
        for vg, vd, c in zip(gt_by_p[pname], dist_by_p[pname], neg_cids):
            ii = idx_map[c]
            gs[ii] += float(vg)
            ds[ii] += float(vd)
        p_sum[pname], g_sum[pname], d_sum[pname] = ps, gs, ds

    def _stats_from_weights(w: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        # w shape: (B, k)
        tp = np.maximum(w @ p_cnt, 1e-12)
        tn = np.maximum(w @ n_cnt, 1e-12)
        raw_s, sep_s, norm_s = {}, {}, {}
        for pname in prompt_names:
            mp = (w @ p_sum[pname]) / tp
            mg = (w @ g_sum[pname]) / tn
            md = (w @ d_sum[pname]) / tn
            rs = md - mg
            sp = mp - mg
            raw_s[pname] = rs
            sep_s[pname] = sp
            norm_s[pname] = np.where(np.abs(sp) > 1e-6, rs / sp, np.nan)
        return raw_s, sep_s, norm_s

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(n_resamples, k))
    w_boot = np.zeros((n_resamples, k), dtype=np.float64)
    for b in range(n_resamples):
        w_boot[b] = np.bincount(draws[b], minlength=k)
    w_pt = np.ones((1, k), dtype=np.float64)

    raw_pt, sep_pt, norm_pt = _stats_from_weights(w_pt)
    raw_bt, sep_bt, norm_bt = _stats_from_weights(w_boot)

    def _ci(pt: np.ndarray, bt: np.ndarray) -> Dict[str, float]:
        fin = bt[np.isfinite(bt)]
        return {
            "mean": float(pt[0]),
            "ci_lo": float(np.quantile(fin, 0.025)) if fin.size else float("nan"),
            "ci_hi": float(np.quantile(fin, 0.975)) if fin.size else float("nan"),
            "n_clusters": int(k),
        }

    per_prompt = {
        pn: {
            "raw_shift": _ci(raw_pt[pn], raw_bt[pn]),
            "sep_pos_minus_gt": _ci(sep_pt[pn], sep_bt[pn]),
            "norm_shift": _ci(norm_pt[pn], norm_bt[pn]),
        }
        for pn in prompt_names
    }

    # 2x2 factorial contrasts on normalized shift
    ref_pt = 0.5 * ((norm_pt["mloc"] - norm_pt["swap2"]) + (norm_pt["swap1"] - norm_pt["match"]))
    ref_bt = 0.5 * ((norm_bt["mloc"] - norm_bt["swap2"]) + (norm_bt["swap1"] - norm_bt["match"]))
    pred_pt = 0.5 * ((norm_pt["mloc"] - norm_pt["swap1"]) + (norm_pt["swap2"] - norm_pt["match"]))
    pred_bt = 0.5 * ((norm_bt["mloc"] - norm_bt["swap1"]) + (norm_bt["swap2"] - norm_bt["match"]))
    diff_rp_pt = ref_pt - pred_pt
    diff_rp_bt = ref_bt - pred_bt

    excl_pt = norm_pt["excl_mloc"] - norm_pt["placebo"]
    excl_bt = norm_bt["excl_mloc"] - norm_bt["placebo"]

    return {
        "per_prompt": per_prompt,
        "factorial_norm_shift": {
            "referent_effect": _ci(ref_pt, ref_bt),
            "predicate_effect": _ci(pred_pt, pred_bt),
            "referent_minus_predicate": _ci(diff_rp_pt, diff_rp_bt),
        },
        "excl_minus_placebo_norm_shift": _ci(excl_pt, excl_bt),
    }


def _paired_delta_diff_ci(
    pos_a: np.ndarray,
    dist_a: np.ndarray,
    gt_a: np.ndarray,
    pos_b: np.ndarray,
    dist_b: np.ndarray,
    gt_b: np.ndarray,
    neg_cids: Sequence[str],
    target_tpr: float,
    n_resamples: int = 5000,
    seed: int = 0,
) -> Dict[str, float]:
    """Paired image-clustered bootstrap CI for Δ(A) - Δ(B) at matched TPR."""
    tau_a = compute_matched_tpr_threshold(pos_a, target_tpr=target_tpr)
    tau_b = compute_matched_tpr_threshold(pos_b, target_tpr=target_tpr)
    da = (dist_a >= tau_a).astype(np.float64) - (gt_a >= tau_a).astype(np.float64)
    db = (dist_b >= tau_b).astype(np.float64) - (gt_b >= tau_b).astype(np.float64)
    diff = da - db
    groups: Dict[str, List[int]] = {}
    for i, c in enumerate(neg_cids):
        groups.setdefault(c, []).append(i)
    uniq = sorted(groups.keys())
    cmeans = np.array([diff[groups[c]].mean() for c in uniq], dtype=np.float64)
    k = cmeans.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_resamples, k))
    boot = cmeans[idx].mean(axis=1)
    return {
        "mean": float(cmeans.mean()),
        "box_mean": float(diff.mean()),
        "ci_lo": float(np.quantile(boot, 0.025)),
        "ci_hi": float(np.quantile(boot, 0.975)),
        "n_clusters": int(k),
    }


def aggregate(manifest_path: Path, out_dir: Path, n_resamples: int = 5000, seed: int = 0) -> None:
    records: List[Dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))
    pos_recs = [r for r in records if r["is_pos"]]
    neg_recs = [r for r in records if not r["is_pos"]]

    rows: Dict[str, Dict[str, Any]] = {}
    for jl in (out_dir / "gpu0.jsonl", out_dir / "gpu1.jsonl"):
        if jl.exists():
            rows.update(load_jsonl_resume(jl, key_field="row_key"))

    def _arr(ptag: str, m: str, recs: Sequence[Dict[str, Any]]) -> np.ndarray:
        vals = []
        for r in recs:
            rk = f"{ptag}__{m}::{r['sample_id']}"
            if rk not in rows:
                raise KeyError(f"Missing scored row: {rk}")
            vals.append(float(rows[rk]["score"]))
        return np.asarray(vals, dtype=np.float64)

    pos_cids = [r["image_id"] for r in pos_recs]
    neg_cids = [r["image_id"] for r in neg_recs]
    pos_by_p = {pt: _arr(pt, "orig", pos_recs) for pt, _, _ in LOCKED_PROMPTS}
    dist_by_p = {pt: _arr(pt, "dist_mask", neg_recs) for pt, _, _ in LOCKED_PROMPTS}
    gt_by_p = {pt: _arr(pt, "gt_mask", neg_recs) for pt, _, _ in LOCKED_PROMPTS}

    gt_areas = np.array([float(rows[f"match__gt_mask::{r['sample_id']}"]["gt_mask_area"]) for r in neg_recs])
    dist_areas = np.array([float(rows[f"match__dist_mask::{r['sample_id']}"]["dist_mask_area"]) for r in neg_recs])
    matched_idx = [i for i in range(len(neg_recs)) if abs(gt_areas[i] - dist_areas[i]) <= 0.005]

    shift_stats = _joint_norm_shift_bootstrap(
        pos_by_p, pos_cids, dist_by_p, gt_by_p, neg_cids, n_resamples=n_resamples, seed=seed
    )

    by_tpr: Dict[str, Any] = {}
    for tpr in (0.75, 0.7276, 0.80):
        tkey = f"tpr_{tpr:.4f}"
        pmap: Dict[str, Any] = {}
        for pt, _, _ in LOCKED_PROMPTS:
            st = compute_delta_fpr_at_tpr(pos_by_p[pt], dist_by_p[pt], gt_by_p[pt], target_tpr=tpr)
            # Image-clustered CI for delta
            tau = st["tau"]
            ind = (dist_by_p[pt] >= tau).astype(np.float64) - (gt_by_p[pt] >= tau).astype(np.float64)
            groups: Dict[str, List[int]] = {}
            for i, c in enumerate(neg_cids):
                groups.setdefault(c, []).append(i)
            uniq = sorted(groups.keys())
            cmeans = np.array([ind[groups[c]].mean() for c in uniq], dtype=np.float64)
            rng = np.random.default_rng(seed)
            boot = cmeans[rng.integers(0, cmeans.size, size=(n_resamples, cmeans.size))].mean(axis=1)
            pmap[pt] = {
                **st,
                "cluster_delta": float(cmeans.mean()),
                "ci_lo": float(np.quantile(boot, 0.025)),
                "ci_hi": float(np.quantile(boot, 0.975)),
                "n_clusters": int(cmeans.size),
            }
        by_tpr[tkey] = {
            "prompts": pmap,
            "mloc_minus_match_delta": _paired_delta_diff_ci(
                pos_by_p["mloc"], dist_by_p["mloc"], gt_by_p["mloc"],
                pos_by_p["match"], dist_by_p["match"], gt_by_p["match"],
                neg_cids, target_tpr=tpr, n_resamples=n_resamples, seed=seed,
            ),
            "excl_minus_placebo_delta": _paired_delta_diff_ci(
                pos_by_p["excl_mloc"], dist_by_p["excl_mloc"], gt_by_p["excl_mloc"],
                pos_by_p["placebo"], dist_by_p["placebo"], gt_by_p["placebo"],
                neg_cids, target_tpr=tpr, n_resamples=n_resamples, seed=seed,
            ),
        }

    # Area-matched subset summary (|gt - dist| <= 0.005)
    am_recs = [neg_recs[i] for i in matched_idx]
    am_cids = [neg_cids[i] for i in matched_idx]
    am_dist = {pt: dist_by_p[pt][matched_idx] for pt, _, _ in LOCKED_PROMPTS}
    am_gt = {pt: gt_by_p[pt][matched_idx] for pt, _, _ in LOCKED_PROMPTS}
    am_shift = _joint_norm_shift_bootstrap(pos_by_p, pos_cids, am_dist, am_gt, am_cids, n_resamples=n_resamples, seed=seed) if am_recs else {}

    # 3 locked pass/fail rules (primary TPR=0.75)
    rep = by_tpr["tpr_0.7500"]["mloc_minus_match_delta"]
    fact = shift_stats["factorial_norm_shift"]
    exc_d = by_tpr["tpr_0.7500"]["excl_minus_placebo_delta"]
    exc_n = shift_stats["excl_minus_placebo_norm_shift"]

    rule_replication_pass = bool(rep["mean"] >= 0.04 and rep["ci_lo"] > 0.0)
    rule_referent_pass = bool(
        abs(fact["referent_effect"]["mean"]) > abs(fact["predicate_effect"]["mean"])
        and fact["referent_minus_predicate"]["ci_lo"] > 0.0
    )
    rule_exclusion_pass = bool(exc_d["mean"] > 0.0 and exc_d["ci_lo"] > 0.0 and exc_n["ci_lo"] > 0.0)

    summary = {
        "experiment": "vstar_referent_binding_6prompt_GF",
        "manifest": manifest_path.name,
        "n_pos": len(pos_recs),
        "n_neg": len(neg_recs),
        "n_pos_images": len(set(pos_cids)),
        "n_neg_images": len(set(neg_cids)),
        "mean_gt_mask_area": float(gt_areas.mean()),
        "mean_dist_mask_area": float(dist_areas.mean()),
        "area_matched_n_tol_0p005": len(am_recs),
        "latency_ms": summarize_latency_ms([float(r["latency_ms"]) for r in rows.values() if "latency_ms" in r]),
        "shift_analysis": shift_stats,
        "by_tpr": by_tpr,
        "area_matched_shift_analysis": am_shift,
        "locked_rules_primary_tpr_0p75": {
            "replication_mloc_minus_match_ge_4pp": {"pass": rule_replication_pass, **rep},
            "referent_binding_ref_gt_pred_norm_shift": {"pass": rule_referent_pass, **fact},
            "exclusion_backfire_excl_gt_placebo": {"pass": rule_exclusion_pass, "delta_diff": exc_d, "norm_shift_diff": exc_n},
        },
    }
    out_file = out_dir / "summary.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_checksums(out_dir, [out_file, manifest_path, out_dir / "bbox_check_grid.jpg"])
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["build", "score", "aggregate"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--dtype", type=str, default="float16")
    ap.add_argument("--bench-first", type=int, default=0)
    ap.add_argument("--data-dir", type=Path, default=Path("/kaggle/working/data"))
    ap.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    ap.add_argument("--manifest", type=Path, default=ROOT / "manifests/vstar_referent_binding.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/vstar_referent_binding")
    args = ap.parse_args()
    if args.mode == "build":
        args.device = args.device or "cuda:0"
        run_build(args)
    elif args.mode == "score":
        run_score(args)
    else:
        aggregate(args.manifest, args.out_dir)


if __name__ == "__main__":
    main()
