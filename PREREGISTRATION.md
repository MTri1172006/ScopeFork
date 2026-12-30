# Preregistration — `scopefork` v1 Go/No-Go Gates & Confirmation Protocol

- **Status:** Committed **prior** to running any `scopefork` GPU experiment.
- **Dev vs. Confirm Split Hygiene:**
  - **Dev (exploratory only):** `V*Bench` and any COCO `image_id` previously examined in `HARI-AAG` Phases 1–2 or `CMI-LoRA` training. Never report `V*Bench` as a confirmation result.
  - **Confirm (untouched):** Fresh **`RefCOCO`** (positional/spatial relations such as *leftmost/rightmost/top/bottom*), **`RefCOCO+`** (non-location multi-instance attributes/comparatives), and **`Ref-L4`** (Objects365 subset), reported **separately**. Every COCO `image_id` listed in `--exclude-image-ids-json` (Phases 1–2 & LoRA train) is stripped programmatically and asserted disjoint (`0` overlap). Manifests + SHA-256 checksums must be committed before running confirm evaluation.

---

## 1. Locked Go/No-Go Diagnostic Gates (`Qwen/Qwen3-VL-2B-Instruct`, `<1h` each)

Time one batch before scaling any gate; `G3` is the gate most likely to exceed 1 hour.

| Gate | Exact Test | Locked Pass Criterion | On Fail / Stop Rule |
| :--- | :--- | :--- | :--- |
| **`G0` (Premise)** | `crop_R` vs `dual_CF` on `CTX` pairs ($\ge 400$ paired) and `N_u` negatives | $A_{\text{dual}} - A_{\text{crop}} \ge 5.0\text{ pp}$ **and** $\Delta_{\text{dual}} \ge 4.0\text{ pp}$ (both image-clustered 95% CI lower bounds $> 0$) | **Stop method work** (context or leakage premise not supported). |
| **`G1` (Order Swap)** | `dual_CF` (`[S,C,G,R]`) vs `order_swap` (`[S,G,C,R]`) on `P` + `N_u` | Report ratio $\Delta(\text{CF}) / \Delta(\text{GF})$ | If $\Delta(\text{CF})/\Delta(\text{GF}) \le 0.40$: **ordering is the fix; stop `LWRS`**. |
| **`G2` (Causal Route)** | (a) `block_all` vs `crop_R` agreement; (b) `splice(a,b)` ViT+DeepStack share; (c) `block_E` all layers + `block_obj` (`GT` vs matched distractor) + `excl_diag` (3×3 DiD) | (a) $\ge 99.5\%$ decision agreement; (b) $\text{ViT share} \le 0.40$; (c) `block_E` cuts $\Delta$ by $\ge 60\%$ | Mismatch in (a) is an **implementation bug** — fix before proceeding. Otherwise **drop `LWRS`** and report route decomposition. |
| **`G3` (Layer Window)** | On dev only: screen six 4-layer windows `[0..3], [4..7], [8..11], [12..15], [16..19], [20..23]` at $\beta=\infty$, then test $\beta \in \{2, 4\}$ on the best 2 windows | $R_{\text{leak}} + R_{\text{ctx}} \ge 1.30$ (95% CI lo $> 1.0$) **and** beats `fork` ($s_{\text{poe}}$) by $\ge +0.10$ (paired 95% CI lo $> 0$) | **`fork` is the recommendation**; do not tune extra windows or betas post-hoc. |

---

## 2. Confirmation Protocol (If G3 Passes)

1. Freeze the single winning `(W, β)` in `configs/default.yaml` (`lwrs.frozen_window`, `lwrs.frozen_beta`).
2. Run **one** frozen configuration across untouched `RefCOCO`, `RefCOCO+`, and `Ref-L4` confirm manifests (never re-tune per benchmark).
3. Replicate on **`Qwen/Qwen2.5-VL-7B-Instruct`** (Colab L4 BF16 or T4×2 FP16 sharded).
4. Always report matched-token baselines (`global_matched`, `crop_matched`, `dual_no_cache_reuse`) on the **same device and dtype** with p50/p95 wall-clock latency and peak VRAM.

---

## 3. Deviations Log

1. **2026-12-30 (`INVALID_BBOX_BUG` — commit `fc5a032` outputs quarantined):** During Round 3 cross-check, Claude identified that `src/datasets.py` parsed `jxu124/refcoco` bboxes as `[x, y, w, h]` instead of `[x1, y1, x2, y2]` (`xyxy`), inflating positive boxes and corrupting crops, red boxes, GT blur, and negative filtering. All `fc5a032` outputs (`g0_summary.json`, `g1_summary.json`, `phase2a_summary.json`) are quarantined under `results/invalid_fc5a032/` and **excluded from all claims**. Secondary hygiene fixes applied simultaneously: (a) enforce expanded-crop disjointness for `N_u` (no GT or same-category intersection) and `CTX_neg` (no GT intersection); (b) fix `extract_unary_query` edge cases and skip Branch 1 (`s = m_d`) when no clean head noun remains; (c) switch canonical dual reference to `dual_GF` (`[S, G, C, R]`) matching HARI-AAG; (d) add paired continuous shift `m_dist − m_gt` alongside matched-TPR `Δ`.
2. **2026-12-30 (`G0_FAIL_GLOBAL_FIRST_REFCOCO` — `reconciliation_v2` + `posthoc_checks`):** Clean `reconciliation_v2` (`dev_refcoco_v2.json`, live-verified `xyxy IoU=1.000`, `P=400, N_u=400, CTX=400`, `Qwen/Qwen3-VL-2B-Instruct` FP16 SDPA on Kaggle T4×2) archived under `results/reconciliation_v2/{summary,posthoc_checks}.json` with runner `scripts/run_reconciliation_v2.py`. **Official gate ruling:** Under canonical Global-First ordering `dual_GF` (`[S,G,C,R]`, `match` prompt), `A = 97.25%` (`+21.63 pp` over `crop_R`) and `Δ = +1.75 pp [+0.26, +3.26]` (`+1.41 pp` on exact area-matched `n=283`, continuous shift `m_dist − m_gt = +0.820`), which **fails the locked 4.0 pp `G0` bar** on RefCOCO `N_u`. In contrast, `dual_CF` raises leakage sharply (`match`: `Δ = +8.25 pp`, `mloc`: `Δ = +21.50 pp`; paired `CF−GF` shift `+0.145` for `match`, `+0.682` for `mloc`). Both shift and `Δ` **increase** with target GT area tercile (`small 0.069 -> med 0.113 -> large 0.243`). `G3`, `LWRS`, `7B`, and confirm runs on RefCOCO are **HELD** pending Round 5 strategic review. Read-only cross-audit of prior `HARI-AAG` results (unmodified) shows `V*Bench` `323/615` already exhibits `+0.29 pp` (`+0.109` shift) under GF `match`-style (`zeroshot_vstar_summary.json`) vs `+6.97 pp` (`+0.902`) under GF `mloc` and `+13.48 pp` (`+1.072`) under `excl_mloc` (`step_a_summary.json`), while `Ref-L4` (`zeroshot_refl4_summary.json`, same-class/hard negatives, `direct_grounding_acc_iou50=0.7267`) shows `+9.13 pp` (`+1.289` shift) even under GF `match`-style. *(Note: `HARI-AAG/scripts/build_cmi_datasets.py:106` uses `_to_xyxy` as `xywh` for `jxu124/*` splits — user alerted; do not cite old `HARI-AAG` `RefCOCO+` numbers.)*
3. **2026-12-30 (`PREREGISTERED_VSTAR_REFERENT_BINDING` — Round 5 locked before running):** Per Claude Round 5 verdict, run `scripts/run_vstar_referent_binding.py` on `craigwu/vstar_bench` (`191` images, `Qwen/Qwen3-VL-2B-Instruct` FP16 SDPA, `Florence-2-base` full-pool boxes, mandatory 20-image visual bbox contact-sheet check, no double expansion, `blur_radius = max(25, round(0.04*max(w,h)))`) under canonical **Global-First** (`dual_GF = [S,G,C,R]`) with **6 locked prompts** (`match`, `mloc`, `swap1`, `swap2`, `excl_mloc`, `placebo`). **Locked primary operating point:** `TPR = 0.75` (sensitivities `0.7276`, `0.80`). **Normalized continuous shift:** `(m_dist − m_gt) / (mean(m_pos) − mean(m_gt))` with joint image-clustered bootstrap (5,000 resamples, `seed=0`). **Three locked pass/fail rules:** (a) **Replication:** `Δ(mloc) − Δ(match) ≥ 4.0 pp` with paired image-clustered 95% CI lo `> 0` (at `TPR=0.75`); (b) **Referent binding:** `|Ref_effect| > |Pred_effect|` on normalized shift with `Ref_effect − Pred_effect` 95% CI lo `> 0`, where `Ref_effect = 0.5*((mloc−swap2)+(swap1−match))` and `Pred_effect = 0.5*((mloc−swap1)+(swap2−match))`; (c) **Exclusion backfire:** `Δ(excl_mloc) − Δ(placebo) > 0` and normalized shift `excl_mloc − placebo > 0` (both 95% CI lo `> 0`). *(Honesty note: Kaggle idle session reset wiped `/kaggle/working/ScopeFork/results/reconciliation_v2/{gpu0,gpu1}.jsonl` and `dev_refcoco_v2.json` before download; `summary.json` and `posthoc_checks.json` remain committed under `30f9198`/`20b63bf`.)*

*(Append any further hardware/IO/parser deviations here with timestamp, commit SHA, and confirmation of zero prompt/threshold/metric changes.)*
