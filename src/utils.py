"""Core utilities: config loading, bbox/token geometry, blur controls, stats, and JSONL resume."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


# ---------------------------------------------------------------------------
# Reproducibility & Config
# ---------------------------------------------------------------------------

def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if val == "" or val.lower() in ("null", "none", "~"):
        return None
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(x) for x in inner.split(",")]
    try:
        if any(c in val for c in (".", "e", "E")):
            return float(val)
        return int(val)
    except ValueError:
        return val


def _simple_yaml_load(text: str) -> Dict[str, Any]:
    """Minimal indentation-based YAML parser fallback when PyYAML is not installed."""
    root: Dict[str, Any] = {}
    stack: List[Tuple[int, Any]] = [(-1, root)]
    for raw_line in text.splitlines():
        # Strip inline comments outside quotes
        in_quote: Optional[str] = None
        chars: List[str] = []
        for ch in raw_line:
            if ch in ('"', "'"):
                if in_quote is None:
                    in_quote = ch
                elif in_quote == ch:
                    in_quote = None
            elif ch == "#" and in_quote is None:
                break
            chars.append(ch)
        line = "".join(chars).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        content = line.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if content.startswith("- "):
            item = _parse_scalar(content[2:])
            if isinstance(parent, list):
                parent.append(item)
            continue

        if ":" in content:
            key, rest = content.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            if rest == "":
                # Peek next non-empty line to decide list vs dict
                new_container: Any = {}
                next_is_list = False
                lines = text.splitlines()
                cur_idx = lines.index(raw_line) if raw_line in lines else -1
                if cur_idx >= 0:
                    for nxt in lines[cur_idx + 1 :]:
                        ns = nxt.split("#", 1)[0].strip()
                        if ns:
                            next_is_list = ns.startswith("- ")
                            break
                if next_is_list:
                    new_container = []
                if isinstance(parent, dict):
                    parent[key] = new_container
                    stack.append((indent, new_container))
            else:
                if isinstance(parent, dict):
                    parent[key] = _parse_scalar(rest)
    return root


def load_config(path: str | Path) -> Dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text) or {}
    except ImportError:
        return _simple_yaml_load(text)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Bounding Box & Image / Token Geometry
# ---------------------------------------------------------------------------

def clip_box(box: Sequence[float], img_wh: Tuple[int, int]) -> List[float]:
    w, h = img_wh
    x1 = max(0.0, min(float(w - 1), float(box[0])))
    y1 = max(0.0, min(float(h - 1), float(box[1])))
    x2 = max(x1 + 1.0, min(float(w), float(box[2])))
    y2 = max(y1 + 1.0, min(float(h), float(box[3])))
    return [x1, y1, x2, y2]


def box_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def expand_box(
    box: Sequence[float],
    img_wh: Tuple[int, int],
    margin: float = 0.10,
    min_pad_px: float = 24.0,
) -> List[float]:
    bw = max(1.0, float(box[2]) - float(box[0]))
    bh = max(1.0, float(box[3]) - float(box[1]))
    px = max(min_pad_px, bw * margin)
    py = max(min_pad_px, bh * margin)
    return clip_box([box[0] - px, box[1] - py, box[2] + px, box[3] + py], img_wh)


def crop_safe(img: Image.Image, box: Sequence[float]) -> Image.Image:
    w, h = img.size
    x1 = max(0, min(w - 1, int(round(float(box[0])))))
    y1 = max(0, min(h - 1, int(round(float(box[1])))))
    x2 = max(x1 + 1, min(w, int(round(float(box[2])))))
    y2 = max(y1 + 1, min(h, int(round(float(box[3])))))
    return img.crop((x1, y1, x2, y2))


def fit_budget(
    img: Image.Image,
    target_pixels: int,
    min_pixels: int = 0,
    round_multiple: int = 32,
) -> Image.Image:
    """Resize image preserving aspect ratio to match a pixel/token budget."""
    w, h = img.size
    area = max(1, w * h)
    desired = max(area, min_pixels) if target_pixels <= 0 else target_pixels
    if min_pixels > 0:
        desired = max(desired, min_pixels)
    scale = math.sqrt(desired / float(area))
    nw = max(round_multiple, int(round(w * scale / round_multiple)) * round_multiple)
    nh = max(round_multiple, int(round(h * scale / round_multiple)) * round_multiple)
    if (nw, nh) == (w, h):
        return img.copy()
    return img.resize((nw, nh), Image.Resampling.BICUBIC)


def draw_red_box(
    img: Image.Image,
    box: Sequence[float],
    thickness: int = 4,
    color: Tuple[int, int, int] = (255, 0, 0),
) -> Image.Image:
    out = img.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    x1, y1, x2, y2 = [int(round(v)) for v in clip_box(box, img.size)]
    for t in range(max(1, thickness)):
        draw.rectangle(
            [max(0, x1 - t), max(0, y1 - t), min(img.width - 1, x2 + t), min(img.height - 1, y2 + t)],
            outline=color,
        )
    return out


def blur_boxes_preserving_crop(
    img: Image.Image,
    blur_boxes: Sequence[Sequence[float]],
    preserve_box: Sequence[float],
    radius: float = 15.0,
) -> Tuple[Image.Image, float]:
    """Gaussian-blur `blur_boxes` outside `preserve_box`, returning (image, masked_area_ratio)."""
    base = img.convert("RGB")
    blurred = base.filter(ImageFilter.GaussianBlur(radius=radius))
    w, h = base.size
    mask = Image.new("L", (w, h), 0)
    mdraw = ImageDraw.Draw(mask)
    for b in blur_boxes:
        bx1, by1, bx2, by2 = [int(round(v)) for v in clip_box(b, (w, h))]
        mdraw.rectangle([bx1, by1, bx2, by2], fill=255)
    # Never alter candidate crop pixels
    px1, py1, px2, py2 = [int(round(v)) for v in clip_box(preserve_box, (w, h))]
    mdraw.rectangle([px1, py1, px2, py2], fill=0)

    out = Image.composite(blurred, base, mask)
    mask_arr = np.asarray(mask, dtype=np.uint8)
    ratio = float((mask_arr > 0).mean())
    return out, ratio


def blur_matched_area_distractor(
    img: Image.Image,
    distractor_box: Sequence[float],
    target_area_px: float,
    preserve_box: Sequence[float],
    gt_boxes: Sequence[Sequence[float]],
    radius: float = 15.0,
) -> Tuple[Image.Image, float]:
    """Center-scale `distractor_box` to match `target_area_px` while keeping crop & GT unblurred."""
    base = img.convert("RGB")
    blurred = base.filter(ImageFilter.GaussianBlur(radius=radius))
    w, h = base.size
    dx1, dy1, dx2, dy2 = [float(v) for v in clip_box(distractor_box, (w, h))]
    cx, cy = 0.5 * (dx1 + dx2), 0.5 * (dy1 + dy2)
    cur_w = max(1.0, dx2 - dx1)
    cur_h = max(1.0, dy2 - dy1)
    aspect = max(0.3, min(3.0, cur_w / cur_h))
    area = max(1.0, float(target_area_px))
    bw = math.sqrt(area * aspect)
    bh = area / max(1.0, bw)
    scaled = clip_box([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], (w, h))

    mask = Image.new("L", (w, h), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rectangle([int(round(v)) for v in scaled], fill=255)
    # Never blur candidate crop or any GT box
    px1, py1, px2, py2 = [int(round(v)) for v in clip_box(preserve_box, (w, h))]
    mdraw.rectangle([px1, py1, px2, py2], fill=0)
    for g in gt_boxes:
        gx1, gy1, gx2, gy2 = [int(round(v)) for v in clip_box(g, (w, h))]
        mdraw.rectangle([gx1, gy1, gx2, gy2], fill=0)

    out = Image.composite(blurred, base, mask)
    mask_arr = np.asarray(mask, dtype=np.uint8)
    return out, float((mask_arr > 0).mean())


def assert_crop_identical(
    img_a: Image.Image,
    img_b: Image.Image,
    candidate_box: Sequence[float],
) -> None:
    """Hard trap guard: candidate crop pixels MUST be bit-identical under gt_mask and dist_mask."""
    ca = np.asarray(crop_safe(img_a, candidate_box))
    cb = np.asarray(crop_safe(img_b, candidate_box))
    if ca.shape != cb.shape or not np.array_equal(ca, cb):
        raise AssertionError(
            f"Candidate crop pixels differ between views! shapes={ca.shape} vs {cb.shape}"
        )


def bbox_to_token_sets(
    box_xyxy: Sequence[float],
    img_wh: Tuple[int, int],
    grid_hw: Tuple[int, int],
    dilate_cells: int = 0,
    outline_px: int = 0,
) -> Tuple[List[int], List[int]]:
    """Partition global visual tokens 0..Hg*Wg-1 into (I, E).

    I: tokens whose spatial footprint touches `box_xyxy` (optionally expanded by `outline_px`
       to include the red bounding-box outline and `dilate_cells`).
    E: strictly exterior tokens (complement of I).
    """
    w, h = img_wh
    gh, gw = grid_hw
    x1 = float(box_xyxy[0]) - outline_px
    y1 = float(box_xyxy[1]) - outline_px
    x2 = float(box_xyxy[2]) + outline_px
    y2 = float(box_xyxy[3]) + outline_px

    cx1 = max(0, min(gw - 1, int(math.floor(gw * max(0.0, x1) / max(1, w))) - dilate_cells))
    cy1 = max(0, min(gh - 1, int(math.floor(gh * max(0.0, y1) / max(1, h))) - dilate_cells))
    cx2 = max(cx1 + 1, min(gw, int(math.ceil(gw * min(float(w), x2) / max(1, w))) + dilate_cells))
    cy2 = max(cy1 + 1, min(gh, int(math.ceil(gh * min(float(h), y2) / max(1, h))) + dilate_cells))

    inside: List[int] = []
    exterior: List[int] = []
    for r in range(gh):
        for c in range(gw):
            idx = r * gw + c
            if cy1 <= r < cy2 and cx1 <= c < cx2:
                inside.append(idx)
            else:
                exterior.append(idx)
    return inside, exterior


def boxes_to_token_indices(
    boxes_xyxy: Sequence[Sequence[float]],
    img_wh: Tuple[int, int],
    grid_hw: Tuple[int, int],
) -> List[int]:
    """Union of token indices touched by any box in `boxes_xyxy`."""
    idx_set: Set[int] = set()
    for b in boxes_xyxy:
        inside, _ = bbox_to_token_sets(b, img_wh, grid_hw, dilate_cells=0, outline_px=0)
        idx_set.update(inside)
    return sorted(idx_set)


def match_distractor_box_area(
    gt_boxes: Sequence[Sequence[float]],
    candidate_box: Sequence[float],
    pool_boxes: Sequence[Sequence[float]],
    img_wh: Tuple[int, int],
    avoid_boxes: Optional[Sequence[Sequence[float]]] = None,
) -> Optional[List[float]]:
    """Select a real non-GT box disjoint from candidate, GT (and optional `avoid_boxes`), matching GT area."""
    target_area = sum(box_area(b) for b in gt_boxes)
    extra = list(avoid_boxes) if avoid_boxes else []
    best_box: Optional[List[float]] = None
    best_diff = float("inf")
    for pb in pool_boxes:
        if box_iou(pb, candidate_box) > 0.0:
            continue
        if any(box_iou(pb, gb) > 0.0 for gb in gt_boxes):
            continue
        if any(box_iou(pb, ab) > 0.0 for ab in extra):
            continue
        diff = abs(box_area(pb) - target_area)
        if diff < best_diff:
            best_diff = diff
            best_box = clip_box(pb, img_wh)
    return best_box


# ---------------------------------------------------------------------------
# Statistical Metrics (Spec v1: N_u Leakage, P Operating Point, CTX Pair Acc)
# ---------------------------------------------------------------------------

def sigmoid(x: float) -> float:
    xc = max(-40.0, min(40.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


def log_sigmoid(x: float) -> float:
    """Numerically stable log(sigmoid(x))."""
    xf = float(x)
    if xf >= 0.0:
        return -math.log1p(math.exp(-xf))
    return xf - math.log1p(math.exp(xf))


def fork_score(
    m_cU: float,
    m_d: float,
    mode: str = "poe",
    lam: float = 0.5,
) -> float:
    """KV-Fork fusion scores: `poe` (primary), `min`, or `linear` (ablations)."""
    if mode == "poe":
        return log_sigmoid(m_cU) + log_sigmoid(m_d)
    if mode == "min":
        return min(float(m_cU), float(m_d))
    if mode == "linear":
        return float(lam) * float(m_cU) + (1.0 - float(lam)) * float(m_d)
    raise ValueError(f"Unknown fork mode: {mode}")


def compute_matched_tpr_threshold(
    pos_scores: Sequence[float],
    target_tpr: float = 0.80,
) -> float:
    """Return threshold τ such that fraction(score >= τ) ≈ target_tpr (at least target_tpr)."""
    arr = np.asarray(pos_scores, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    s = np.sort(arr)[::-1]
    k = max(1, min(s.size, int(math.ceil(target_tpr * s.size))))
    return float(s[k - 1])


def fpr_at_threshold(neg_scores: Sequence[float], tau: float) -> float:
    arr = np.asarray(neg_scores, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float((arr >= tau).mean())


def compute_delta_fpr_at_tpr(
    pos_scores_clean: Sequence[float],
    neg_dist_scores: Sequence[float],
    neg_gt_scores: Sequence[float],
    target_tpr: float = 0.80,
) -> Dict[str, float]:
    """Compute Δ = FPR_dist - FPR_gt on N_u at the arm's TPR=target_tpr operating point on P."""
    tau = compute_matched_tpr_threshold(pos_scores_clean, target_tpr=target_tpr)
    achieved_tpr = fpr_at_threshold(pos_scores_clean, tau)
    fpr_dist = fpr_at_threshold(neg_dist_scores, tau)
    fpr_gt = fpr_at_threshold(neg_gt_scores, tau)
    return {
        "tau": tau,
        "achieved_tpr": achieved_tpr,
        "fpr_dist": fpr_dist,
        "fpr_gt": fpr_gt,
        "delta": fpr_dist - fpr_gt,
    }


def compute_pair_accuracy(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
) -> float:
    """Threshold-free pair accuracy A on CTX (correct, same-class wrong) pairs; ties = 0.5."""
    assert len(pos_scores) == len(neg_scores)
    if not pos_scores:
        return 0.0
    p = np.asarray(pos_scores, dtype=np.float64)
    n = np.asarray(neg_scores, dtype=np.float64)
    wins = (p > n).astype(np.float64)
    ties = np.isclose(p, n, atol=1e-7).astype(np.float64) * 0.5
    return float((wins + ties).mean())


def compute_r_axes(
    delta_m: float,
    delta_dual: float,
    a_m: float,
    a_crop: float,
    a_dual: float,
) -> Dict[str, float]:
    """Two-axis normalized scoping/context frontier."""
    eps = 1e-12
    r_leak = 1.0 - (delta_m / delta_dual) if abs(delta_dual) > eps else float("nan")
    denom_ctx = a_dual - a_crop
    r_ctx = (a_m - a_crop) / denom_ctx if abs(denom_ctx) > eps else float("nan")
    return {
        "R_leak": float(r_leak),
        "R_ctx": float(r_ctx),
        "R_sum": float(r_leak + r_ctx) if (math.isfinite(r_leak) and math.isfinite(r_ctx)) else float("nan"),
    }


def compute_vit_share(
    f_dd: float,
    f_gd: float,
    f_dg: float,
    f_gg: float,
) -> float:
    """Exact Shapley decomposition of ViT-vs-LLM leakage share from `splice(I_a, E_b)`.

    ViT share = 0.5 * [F(d,d) - F(g,d) + F(d,g) - F(g,g)] / [F(d,d) - F(g,g)]
    """
    total = float(f_dd) - float(f_gg)
    if abs(total) < 1e-12:
        return float("nan")
    vit_contrib = 0.5 * ((float(f_dd) - float(f_gd)) + (float(f_dg) - float(f_gg)))
    return vit_contrib / total


def compute_roc_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact Mann-Whitney U ROC-AUC without requiring sklearn."""
    p = np.asarray(pos_scores, dtype=np.float64)
    n = np.asarray(neg_scores, dtype=np.float64)
    if p.size == 0 or n.size == 0:
        return float("nan")
    diff = p[:, None] - n[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (p.size * n.size))


def cluster_paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Optional[Sequence[float]],
    cluster_ids: Sequence[Any],
    n_resamples: int = 5000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Image-clustered paired bootstrap CI for mean(A - B) (or mean(A) if values_b is None)."""
    a = np.asarray(values_a, dtype=np.float64)
    d = a if values_b is None else a - np.asarray(values_b, dtype=np.float64)
    if d.size == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_clusters": 0}

    groups: Dict[Any, List[int]] = {}
    for i, cid in enumerate(cluster_ids):
        groups.setdefault(cid, []).append(i)
    uniq = list(groups.keys())
    cluster_means = np.array([d[groups[c]].mean() for c in uniq], dtype=np.float64)
    k = cluster_means.size

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_resamples, k))
    boot = cluster_means[idx].mean(axis=1)
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return {"mean": float(cluster_means.mean()), "ci_lo": lo, "ci_hi": hi, "n_clusters": int(k)}


def compute_continuous_leak_ci(
    neg_dist_scores: Sequence[float],
    neg_gt_scores: Sequence[float],
    neg_clusters: Sequence[Any],
    n_resamples: int = 5000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Image-clustered paired bootstrap CI for continuous shift mean(m_dist - m_gt) on N_u."""
    return cluster_paired_bootstrap_ci(
        neg_dist_scores, neg_gt_scores, neg_clusters, n_resamples=n_resamples, seed=seed, alpha=alpha
    )


def exact_sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial sign test p-value."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return float(min(1.0, 2.0 * tail))


def cluster_delta_bootstrap_ci(
    pos_scores: Sequence[float],
    neg_dist_a: Sequence[float],
    neg_gt_a: Sequence[float],
    neg_dist_b: Optional[Sequence[float]],
    neg_gt_b: Optional[Sequence[float]],
    neg_clusters: Sequence[Any],
    target_tpr: float = 0.80,
    n_resamples: int = 5000,
    seed: int = 0,
    tau_a: Optional[float] = None,
    tau_b: Optional[float] = None,
) -> Dict[str, float]:
    """Image-clustered bootstrap CI for Δ_a (or Δ_a - Δ_b) at fixed matched-TPR thresholds."""
    ta = compute_matched_tpr_threshold(pos_scores, target_tpr) if tau_a is None else tau_a
    hit_da = (np.asarray(neg_dist_a) >= ta).astype(np.float64)
    hit_ga = (np.asarray(neg_gt_a) >= ta).astype(np.float64)
    ind = hit_da - hit_ga
    if neg_dist_b is not None and neg_gt_b is not None:
        tb = tau_b if tau_b is not None else ta
        hit_db = (np.asarray(neg_dist_b) >= tb).astype(np.float64)
        hit_gb = (np.asarray(neg_gt_b) >= tb).astype(np.float64)
        ind = ind - (hit_db - hit_gb)
    return cluster_paired_bootstrap_ci(ind, None, neg_clusters, n_resamples=n_resamples, seed=seed)


# ---------------------------------------------------------------------------
# JSONL Auto-Resume & Latency/VRAM Logging
# ---------------------------------------------------------------------------

def load_jsonl_resume(path: str | Path, key_field: str = "sample_id") -> Dict[str, Dict[str, Any]]:
    p = Path(path)
    done: Dict[str, Dict[str, Any]] = {}
    if not p.exists():
        return done
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if key_field in rec:
                    done[str(rec[key_field])] = rec
            except json.JSONDecodeError:
                continue
    return done


def append_jsonl(path: str | Path, record: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def summarize_latency_ms(samples_ms: Sequence[float]) -> Dict[str, float]:
    if not samples_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.quantile(arr, 0.50)),
        "p95_ms": float(np.quantile(arr, 0.95)),
    }


@contextmanager
def cuda_timer():
    """Synchronized wall-clock timer in milliseconds."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass
    t0 = time.perf_counter()
    box = {"ms": 0.0}
    try:
        yield box
    finally:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass
        box["ms"] = (time.perf_counter() - t0) * 1000.0


def get_peak_vram_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    except ImportError:
        pass
    return 0.0


def write_checksums(directory: str | Path, files: Iterable[str | Path]) -> Path:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    out = d / "checksums.sha256"
    lines: List[str] = []
    for fp in files:
        p = Path(fp)
        if p.exists() and p.is_file():
            lines.append(f"{sha256_file(p)}  {p.name}")
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out
