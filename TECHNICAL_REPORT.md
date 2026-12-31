# Technical Report: Preregistered Audit of Dual-View Visual Re-Injection, Region-Scoping Leakage, and Oracle-ROI Headroom in `Qwen3-VL-2B-Instruct`

- **Repository:** `MTri1172006/ScopeFork` (`main`, branch audited through `ae8b5d5`)
- **Date:** 2026-12-31
- **Model & Grounder:** `Qwen/Qwen3-VL-2B-Instruct` (FP16, SDPA) + `florence-community/Florence-2-base` (FP16)
- **Hardware:** Kaggle Tesla T4 × 2 (one device per worker shard; no cross-device mixing inside any table)
- **Status:** **CLOSED** — Both experimental lines failed their locked Go/No-Go gates; GPU experiments formally halted.
- **Companion Documents:** [PREREGISTRATION.md](./PREREGISTRATION.md) | [METHOD_SPEC.md](./METHOD_SPEC.md)

---

## Executive Summary

This report documents a preregistered, multi-round experimental audit investigating whether **dual-view visual re-injection** (supplying a low-resolution global image alongside a zoomed candidate crop) suffers from exploitable **region-scoping leakage** or leaves large **relational oracle-ROI headroom** once data-loading bugs, prompt-referent mismatches, operating-point thresholds, and matched visual-token budgets are controlled.

Across three clean GPU studies on `Qwen/Qwen3-VL-2B-Instruct`, **all locked Go/No-Go gates failed**:

1. **Critical data-loader bug discovered & quarantined:** The HuggingFace `jxu124/{refcoco,refcocoplus,refcocog}` datasets store bounding boxes in **`xyxy`** format (`mean IoU = 1.0000` vs. COCO `instances_train2014.json` across all 6 splits), not `xywh` (`IoU ≈ 0.39–0.40`). All earlier `fc5a032` outputs were quarantined under `results/invalid_fc5a032/`, and a matching `xywh` bug was flagged (read-only) in the prior `HARI-AAG` codebase (`scripts/build_cmi_datasets.py:106`).
2. **Region-scoping leakage fails Gate `G0` under Global-First ordering (`RefCOCO`):** Under canonical `[S, G, C, R]` (`dual_GF`, `match` prompt, `P = N_u = CTX = 400`), dual-view delivers a **`+21.63 pp`** pair-accuracy gain over `crop_R` (`97.25%` vs. `75.38%`), while matched-TPR false-positive leakage is only **`Δ = +1.75 pp [+0.26, +3.26]`** (`+1.41 pp` on exact area-matched `n = 283`) — failing the locked `4.0 pp` `G0` bar.
3. **Old `HARI-AAG` leakage ladder (`+0.29 → +6.97 → +13.48 pp`) does not replicate (`V*Bench` 6-prompt factorial):** With visually verified `V*Bench` boxes (`284` pos / `730` neg, `730/730` area-matched within `0.005`), **all 3 preregistered rules failed** at primary `TPR = 0.75`: `mloc − match = +0.18 pp [−0.78, +1.14]`, referent effect (`−0.0075`) was weaker than predicate effect (`+0.0351`), and explicit exclusion reduced normalized shift below the length-matched neutral placebo (`−0.0511 [−0.0630, −0.0400]`). Because `0.185%` blurred GT area corresponds to `~1` visual token in a `512`-token global view, this null carries a floor-effect caveat.
4. **Relational `Oracle-ROI` feasibility gate fails (`V*Bench` + `HR-Bench 4K cross`):** At matched `~1,532` visual tokens, `gtc_all_union` (`86.84%`) **ties** `oracle_union` (`86.84%`, `0.00 pp`) on `V*Bench relative_position` (`n = 76`). Post-hoc restriction to the `54/76` items with *both* GT objects annotated gives `oracle_union = 53/54` vs. `gtc_all_union = 47/54` (`+11.1 pp [+1.9, +22.2]`, still failing `CI lo > +5 pp`, with `5/7` misses due to detector recall). On `HR-Bench 4K cross` (`100 qids × 4 cycles = 400 rows`), `gtc_all_union` (`61.0%` row / `46.0%` CircularEval) exceeds `gtc_all_separate_labeled` (`56.0%` / `44.0%`), but the `qid`-clustered difference is **not statistically significant** (`exact sign test p = 0.0614`, CI includes `0`).

**Bottom line:** This body of work is **not** a Q1-journal method paper; it is a disciplined negative/methodological record suitable for a **4–6 page technical report** for supervisor review before selecting a new research direction with larger headroom on stronger (`7B–8B+`) models.

---

## 1. Data-Loader Bug Audit & Engineering Fixes

### 1.1 `xyxy` vs. `xywh` Verification on `jxu124/refcoco*`

During cross-audit of commit `fc5a032`, Claude flagged a bounding-box parsing mismatch. Live verification on Kaggle against official COCO `instances_train2014.json` (`n = 300` annotations per split) confirmed:

- **All 6 splits** (`jxu124/{refcoco, refcocoplus, refcocog}` × `{train, validation}`) are exact **`xyxy`** (`mean IoU = 1.0000`, `100.0% > 0.99`).
- Treating them as `xywh` (`[x, y, x+w, y+h]`) yields `mean IoU = 0.3929–0.4043` (`1.0–2.3% > 0.99`), inflating boxes, corrupting crops, red overlays, GT blur masks, and negative disjointness.

**Impact on prior work (read-only warning):**
- `D:\Research\HARI-AAG\scripts\build_cmi_datasets.py:106` (`_to_xyxy`) converts `jxu124/*` bboxes as `[x, y, x+a, y+b]` (`xywh`). This explains why `HARI-AAG`'s archived `zeroshot_refcocoplus_summary.json` recorded `direct_grounding_acc_iou50 = 0.1733`, versus `0.7267` on `Ref-L4`. **Prior `HARI-AAG` `RefCOCO+` numbers (including `+16.08 pp` leakage) must not be cited.** The `HARI-AAG` repository was kept strictly untouched.

### 1.2 Fixes Enforced in `ScopeFork` (`fc5a032` → `ec08cf9` → `7ea53df`)

- **Bbox & hygiene assertions (`ec08cf9`):** Exact `xyxy` parsing with `assert best_same_cat_iou > 0.99`; expanded-crop disjointness for `N_u` and `CTX_neg`; `avoid_boxes` in `match_distractor_box_area`; `extract_unary_query` edge-case fixes (`"second from left" → ""`, `"tallest" → ""`, `"person left of the woman" → "person"`) with unary-gate skip when `U == ""`.
- **`transformers==5.20.2` Qwen3-VL fixes (`fc5a032`):** Handled `BaseModelOutputWithDeepstackFeatures` (`.pooler_output` + `.deepstack_features`), explicit `mm_token_type_ids` for `Qwen3VLModel.get_rope_index`, and `<|vision_end|>=151653` span boundary (`ViewTokenLayout.image_block_ends`). Smoke equivalence verified: `block_all` vs. `crop_R` max abs diff = `0.0` (and `99.78%` decision agreement on 900 real items prior to quarantine); `fork` branch differences `≤ 0.03125`; `P(Yes or No) = 0.995–0.99999`.
- **Quarantine:** Invalid `fc5a032` outputs (`g0_summary.json`, `g1_summary.json`, `phase2a_summary.json`) are retained under `results/invalid_fc5a032/` and excluded from all claims.
- **CPU test suite:** `python tests/test_core.py` passes **25/25** unit tests.

---

## 2. Clean `RefCOCO` Reconciliation (`reconciliation_v2` + `posthoc_checks`)

**Setup:** `dev_refcoco_v2.json` (`P = 400`, `N_u = 400`, `CTX_pairs = 400`; `383–393` image clusters; `5,896` val/test COCO image IDs excluded). `Qwen/Qwen3-VL-2B-Instruct`, FP16 SDPA, Tesla T4×2 (`4,260.5 s`). `unary_gate_skip_rate = 0.04`. Overall mask areas: `mean_gt = 0.1429` vs. `mean_dist = 0.1210` (`2.2 pp` gap, addressed via area-matched subset below). Operating point locked at `TPR = 0.80` on clean `P`.
Source files: [summary.json](./results/reconciliation_v2/summary.json), [posthoc_checks.json](./results/reconciliation_v2/posthoc_checks.json), [run_reconciliation_v2.py](./scripts/run_reconciliation_v2.py).

### Table 1 — `RefCOCO` Exp A (`match` prompt, canonical reference `dual_GF = [S, G, C, R]`)

| Arm | `A` (`CTX`, n=400) | Gain vs `dual_GF` [95% CI] | `Δ = FPR_d − FPR_g` [95% CI] | `m_d − m_g` [95% CI] | Mean lat |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `crop_R` (`[S,C,R]`) | 75.38% | **−21.63 pp** [−25.95, −17.43] | — | — | 154.8 ms |
| **`dual_GF`** (`[S,G,C,R]`) | **97.25%** | ref | **+1.75 pp** [+0.26, +3.26] | +0.820 [+0.660, +0.980] | 508.1 ms |
| `dual_CF` (`[S,C,G,R]`) | 94.75% | −2.54 pp [−4.58, −0.51] | +8.25 pp [+5.35, +11.62] | +0.964 [+0.808, +1.126] | 582.7 ms |
| `fork_poe` (`CF` branch 2) | 94.75% | −2.42 pp [−4.33, −0.64] | 0.00 pp [−0.78, +0.78] | +0.684 [+0.566, +0.802] | 515.7 ms |
| `fork_linear` (`λ=0.5`, `CF`) | 95.75% | −1.40 pp [−3.18, +0.25] | +0.25 pp [−0.52, +1.31] | +0.483 [+0.405, +0.564] | — |
| `fork_min` (`CF` branch 2) | 92.25% | −4.83 pp [−7.38, −2.54] | 0.00 pp [−1.04, +1.04] | +0.013 [−0.017, +0.044] | — |
| `GF + unary fork (poe)` | 96.75% | −0.38 pp [−1.78, +1.02] | +0.25 pp [−0.52, +1.05] | +0.697 [+0.561, +0.832] | — |
| `GF + unary fork (linear)` | 96.50% | −0.64 pp [−2.04, +0.76] | −0.25 pp [−0.78, 0.00] | +0.411 [+0.331, +0.491] | — |
| `GF + unary fork (min)` | 94.25% | −2.80 pp [−4.96, −0.89] | +0.25 pp [−0.52, +1.05] | +0.051 [+0.000, +0.099] | — |

**Gate `G0` Ruling:** Under canonical Global-First ordering (`dual_GF`, `match`), context benefit is large (`+21.63 pp`), but leakage is **`+1.75 pp < 4.0 pp`**, so **`G0` FAILS**. `G3`/`LWRS`/`7B`/confirm runs on `RefCOCO` were halted.

### Table 2 — `RefCOCO` Exp B (2×3 Order × Prompt, `N_u = 400`, `383` clusters, `TPR = 0.80`)

| Condition | `fpr_dist` | `fpr_gt` | `Δ` [95% CI] | `m_d − m_g` [95% CI] | Paired `CF − GF` shift [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dual_GF__match` | 3.00% | 1.25% | +1.75 pp [+0.26, +3.26] | +0.820 [+0.660, +0.980] | — |
| `dual_CF__match` | 10.00% | 1.75% | +8.25 pp [+5.35, +11.62] | +0.964 [+0.808, +1.126] | +0.145 [+0.047, +0.244] |
| `dual_GF__mloc` | 2.25% | 0.25% | +2.00 pp [+0.78, +3.66] | +1.090 [+0.927, +1.256] | — |
| `dual_CF__mloc` | 25.25% | 3.75% | +21.50 pp [+16.84, +25.33] | +1.771 [+1.578, +1.963] | **+0.682** [+0.541, +0.825] |
| `dual_GF__unary`\* | 51.25% | 8.00% | +43.25 pp [+37.86, +48.30] | +2.908 [+2.650, +3.169] | — |
| `dual_CF__unary`\* | 66.25% | 14.50% | +51.75 pp [+46.48, +56.92] | +3.064 [+2.792, +3.342] | +0.156 [+0.066, +0.250] |

\* *`unary` asks `"clearly visible in this image?"` without scoping to the crop; this is ambiguous referent wording, not region leakage.*

**Key post-hoc checks (`posthoc_checks.json`):**
- **Area-matched subset (`|gt − dist| ≤ 0.01`, `n = 283`, `mean_gt = 0.1079`, `mean_dist = 0.1079`):** `GF+match` `Δ = +1.41 pp [+0.36, +2.92]` (shift `+0.779`); `GF+mloc` `Δ = +2.12 pp [+0.73, +4.01]` (`+1.076`); `CF+match` `+7.42 pp` (`+0.832`); `CF+mloc` `+19.79 pp` (`+1.614`). The 2.2 pp mask-area gap explains only a minor fraction.
- **By target GT area tercile (cutoffs `0.0890`, `0.1477`):** Continuous shift increases with area (`GF+match`: `+0.510 → +0.841 → +1.100`; `GF+mloc`: `+0.893 → +1.141 → +1.233`), confounded with larger blur dose; however, global-first `Δ` remains flat (`1, 4, 2` net items for `match`; `2, 3, 3` for `mloc`). Note that the `small` tercile averages `6.9%` of image area (~`20–37×` larger than `V*Bench` targets).
- **Threshold amplification:** The large `CF/GF` FPR ratios (`4.7×` / `10.8×`) exaggerate much smaller continuous logit-shift ratios (`1.2×` / `1.6×`), though the paired `CF − GF` shift is statistically positive on `mloc` (`+0.682`).

---

## 3. Preregistered 6-Prompt `V*Bench` Referent-Binding Audit

To test whether the old `HARI-AAG` `V*Bench` ladder (`match` `+0.29 pp` → `mloc` `+6.97 pp` → `excl_mloc` `+13.48 pp`) replicates inside clean `ScopeFork` Global-First code and whether **referring words** drive leakage, we preregistered a 2×2 Referent × Predicate factorial plus `excl_mloc` vs. length-matched neutral `placebo` (`PREREGISTRATION.md` Entry #3).

**Setup:** `craigwu/vstar_bench` (`191` images), `Florence-2-base` full pool (`box_cover_gt ≥ 0.5` matching `HARI-AAG`, insertion-order NMS), `pos = 284` (`171` imgs), `neg = 730` (`167` imgs; `190` combined clusters), `pos_cover_min = 0.5200`, `neg_gt_iou_max = 0.000000`. **`730/730` negatives matched within `0.005` area tolerance** (`mean_gt = 0.001852`, `mean_dist = 0.001887`). All 20 images in [bbox_check_grid.jpg](./results/vstar_referent_binding/bbox_check_grid.jpg) (`SHA-256: c79c50dd990c…`) were visually audited with zero `xyxy`/`xywh` mixup. Primary operating point locked at **`TPR = 0.75`** (`p50 latency = 560.5 ms`). Normalized shift = `(m_dist − m_gt) / (mean(m_pos) − mean(m_gt))` with joint image-clustered bootstrap (`5,000` resamples).
Source file: [summary.json](./results/vstar_referent_binding/summary.json), [run_vstar_referent_binding.py](./scripts/run_vstar_referent_binding.py).

### Table 3 — `V*Bench` 6-Prompt Global-First Results (`TPR = 0.75`, `expr = phrase`)

| Prompt | `fpr_dist` | `fpr_gt` | `box Δ` | `cluster Δ` [95% CI] | `raw shift` [95% CI] | `sep (pos−gt)` | `norm shift` [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `match` | 7.12% | 6.99% | +0.14 pp | +0.25 pp [−0.42, +1.12] | +0.061 [−0.047, +0.167] | 4.985 | +0.0123 [−0.0098, +0.0329] |
| `mloc` | 7.12% | 6.71% | +0.41 pp | +0.43 pp [−0.16, +1.21] | +0.246 [+0.135, +0.366] | 6.163 | +0.0399 [+0.0226, +0.0578] |
| `swap1` (mloc ref + match pred) | 7.26% | 7.67% | −0.41 pp | −0.39 pp [−0.87, 0.00] | −0.016 [−0.132, +0.097] | 5.572 | −0.0028 [−0.0243, +0.0170] |
| `swap2` (match ref + mloc pred) | 6.85% | 6.71% | +0.14 pp | +0.28 pp [−0.26, +1.00] | +0.242 [+0.132, +0.359] | 6.075 | +0.0398 [+0.0224, +0.0572] |
| `excl_mloc` | 5.34% | 5.34% | 0.00 pp | 0.00 pp [0.00, 0.00] | +0.075 [−0.035, +0.191] | **7.441** | +0.0101 [−0.0048, +0.0250] |
| `placebo` | 6.58% | 6.58% | 0.00 pp | −0.02 pp [−0.30, +0.22] | +0.391 [+0.279, +0.515] | 6.392 | **+0.0612** [+0.0447, +0.0788] |

*Sensitivity checks:* At `TPR = 0.7276`, `mloc − match` cluster `Δ = +0.22 pp [−0.75, +1.20]` and `excl − placebo = +0.09 pp [0.00, +0.26]`. At `TPR = 0.8000`, `mloc − match = +0.96 pp [+0.02, +2.11]` and `excl − placebo = −0.20 pp [−0.62, +0.18]`.

**All 3 locked rules FAILED at `TPR = 0.75`:**
1. **Replication (`mloc − match ≥ 4.0 pp`):** **FAIL** — `cluster diff = +0.18 pp [−0.78, +1.14]` (box `+0.27 pp`).
2. **Referent binding (`Ref > Pred` on `norm_shift`):** **FAIL** — `Ref_effect = −0.0075 [−0.0132, −0.0019]` vs. `Pred_effect = +0.0351 [+0.0222, +0.0493]`; `Ref − Pred = −0.0426 [−0.0580, −0.0284]`.
3. **Exclusion backfire (`excl_mloc − placebo > 0`):** **FAIL** — `Δ diff = +0.02 pp [−0.22, +0.30]`, `norm_shift diff = −0.0511 [−0.0630, −0.0400]`.

**Interpretation & caveat:** Because the irrelevant `placebo` sentence produced the largest normalized shift (`+0.0612`), the predicate and exclusion differences likely reflect ordinary wording sensitivity rather than a targeted referent-binding mechanism. Moreover, on a `512`-token global view, `0.185%` blurred GT area spans only **`~0.95` visual tokens** — so the `V*Bench` null could be a **floor effect**. If anyone extends this negative result to a workshop submission, a 5-minute positive control (`global_only`, `"Is there a {phrase} in this image?"`, original vs. GT-blurred) should be run first. **Per Round 6 audit, the `ScopeFork`/region-leakage line is formally CLOSED.**

---

## 4. Preregistered `Oracle-ROI` Feasibility Check (`V*Bench` + `HR-Bench 4K cross`)

Following Round 6, we ran one clean, standalone feasibility check (`scripts/run_oracle_roi_feasibility.py`, zero `HARI-AAG` imports) via Kaggle **`Save & Run All (Commit)`** (`scriptVersionId=390719883`, `74.59 min`, `6/6` SHA-256 verified) to measure whether relational multi-object questions retain a `≥ +10 pp` (`95% CI lo > +5 pp`) oracle-ROI gap over `ground-then-crop` all mentioned objects (`gtc_all_*`) at matched `~1,532` visual tokens. Visual audit of all 20 images in [oracle_roi_bbox_grid.jpg](./results/oracle_roi_feasibility/oracle_roi_bbox_grid.jpg) confirmed zero `xyxy`/`xywh` mixup.

Source files: [summary.json](./results/oracle_roi_feasibility/summary.json), [vstar_rows.jsonl.gz](./results/oracle_roi_feasibility/vstar_rows.jsonl.gz), [hr4k_cross_rows.jsonl.gz](./results/oracle_roi_feasibility/hr4k_cross_rows.jsonl.gz), [vstar_oracle_roi.json](./manifests/vstar_oracle_roi.json), [hr4k_cross_oracle_roi.json](./manifests/hr4k_cross_oracle_roi.json).

### Table 4 — `V*Bench` 8-Arm Matched-Budget Feasibility (`Qwen3-VL-2B-Instruct`, FP16 SDPA)

Grounder recall (`all GT covered ≥ 0.5`): `overall` pool `82.2%` / top-1 `78.0%`; `rel_pos` pool `73.7%` / top-1 `64.5%`; `direct_attr` pool `87.8%` / top-1 `87.0%`.

| Arm | `overall` (n=191) | `rel_pos` (n=76) | `direct_attr` (n=115) | Mean `vis_tok` | `p50 lat` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `global_low` | 59.69% (114) | 68.42% (52) | 53.91% (62) | 508 | 299 ms |
| `global_matched` | 69.11% (132) | 71.05% (54) | 67.83% (78) | 1,536 | 1,268 ms |
| `native_3400` | 76.96% (147) | 75.00% (57) | 78.26% (90) | 3,405 | 4,520 ms |
| `gtc_all_union` | **87.96% (168)** | **86.84% (66)** | 88.70% (102) | 1,533 | 1,161 ms |
| `gtc_all_separate_labeled` | 81.15% (155) | 68.42% (52) | **89.57% (103)** | 1,532 | 1,132 ms |
| `oracle_union` | **94.24% (180)** | **86.84% (66)** | 99.13% (114) | 1,532 | 1,163 ms |
| `oracle_separate_labeled` | 89.01% (170) | 72.37% (55) | **100.00% (115)** | 1,532 | 1,125 ms |
| `oracle_crops_only_coords` | 83.25% (159) | 60.53% (46) | 98.26% (113) | 1,538 | 1,220 ms |

- **Locked Gate (`best_oracle − best_baseline ≥ +10.0 pp` AND `95% CI lo > +5.0 pp`):**
  - `overall`: **FAIL** — `oracle_union − gtc_all_union = +6.28 pp [+0.52, +12.04]` (`21–9`, `p = 0.043`).
  - `relative_position`: **FAIL (exact tie)** — `oracle_union − gtc_all_union = 0.00 pp [−10.53, +10.53]` (`8–8`, `p = 1.00`).
  - `direct_attributes`: **PASS** — `oracle_separate_labeled (100.0%) − gtc_all_separate_labeled (89.57%) = +10.43 pp [+5.22, +16.52]` (`12–0`, `p = 0.00049`), driven purely by single-object grounding recall (`top1 = 87.0%`, `15/115` missed).

### Table 5 — `HR-Bench 4K cross` (`100 qids × 4 cycles = 400 rows`, `has_gt_bboxes = false`)

| Arm | Row acc | CircularEval (100 qids) | Mean `vis_tok` | `p50 lat` |
| :--- | :---: | :---: | :---: | :---: |
| `global_low` | 53.00% | 42.0% | 518 | 277 ms |
| `global_matched` | 55.00% | 39.0% | 1,532 | 1,183 ms |
| `native_3400` | 57.50% | 42.0% | 3,381 | 4,219 ms |
| `gtc_all_union` | **61.00%** | **46.0%** | 1,540 | 1,074 ms |
| `gtc_all_separate_labeled` | 56.00% | 44.0% | 1,539 | 1,031 ms |

- `gtc_all_union − global_matched`: `+6.00 pp [−0.50, +12.50]` (`50–26`, row-level McNemar `p = 0.0079`).
- `gtc_all_separate_labeled − gtc_all_union`: `−5.00 pp [−10.25, +0.25]` (`17–37`, row-level McNemar `p = 0.0091`; **see Round 7 clustering correction below**).

### 4.1 Round 7 Audit Corrections & Prior-Work Overlap

Direct recomputation from the persisted `.jsonl.gz` rows (`4ecc5bc`) surfaced two essential corrections:

1. **One-box annotations in `V*Bench relative_position`:** Exactly **`22/76`** items annotate only **1** GT object; on those 22 items, `oracle_union` scores `13/22`, *below* `global_low` (`16/22`). On the **`54/76`** items with both objects annotated (post-hoc), `oracle_union` scores **`53/54`** vs. `gtc_all_union = 47/54` (`+11.1 pp [+1.9, +22.2]`) — still failing the locked `CI lo > +5.0 pp` criterion, and `5/7` errors are detector recall misses. On those 54 two-box items, `oracle_separate_labeled` scores `39/54` (`0` wins, `14` losses vs. `oracle_union`), though the arms also differ in drawn boxes, text labels, and image count.
2. **`HR-Bench 4K cross` clustering correction:** Row-level McNemar (`p = 0.0091`) treated 4 rotations of the same question as independent. Aggregating to the `qid` level yields `9` wins / `20` losses / `71` ties (`exact sign test p = 0.0614`), `95% CI [−10.25, +0.25]` includes `0`, and CircularEval differs by only `2` questions (`46` vs. `44`) — **not** a statistically significant replication.
3. **Prior work:** *VisLens* (`arXiv:2608.30705`) already ablated union vs. separate crops (union better on `V*Bench`, separate better on `HR-Bench` especially at 8K). Equal-budget zoom methods are likewise crowded (*LookZoom*, `arXiv:2610.32664`; *Look Again, Then Trust*, `arXiv:2612.05322`).

---

## 5. Reproducibility Ledger, Limitations & Next-Step Guidance

| Study | Commit | Summary & Visual Audit | Raw Per-Item JSONL | Manifest |
| :--- | :---: | :--- | :---: | :---: |
| Quarantined `fc5a032` | `ec08cf9` | `results/invalid_fc5a032/*.json` (excluded) | — | — |
| `RefCOCO` `reconciliation_v2` | `30f9198` / `20b63bf` | `summary.json`, `posthoc_checks.json` | Lost (idle reset) | Lost (idle reset) |
| `V*Bench` 6-prompt audit | `caaf89f` | `summary.json`, `bbox_check_grid.jpg` | Lost (idle reset) | Lost (idle reset) |
| `Oracle-ROI` feasibility | `4ecc5bc` / `ae8b5d5` | `summary.json`, `oracle_roi_bbox_grid.jpg` (6/6 SHA-256) | **Persisted** (`.jsonl.gz`) | **Persisted** (`.json`) |

### Key Limitations
- Single compact backbone (`Qwen/Qwen3-VL-2B-Instruct`, FP16); no multi-family or `7B–8B+` replication.
- Raw per-item outputs for `reconciliation_v2` and `vstar_referent_binding` were lost to Kaggle interactive idle timeouts prior to switching to `Save & Run All`.
- Possible `V*Bench` floor effect (`0.185%` GT ≈ `~1` visual token in a `512`-token global view).
- No Q1-level methodological novelty demonstrated in either line.

### Recommended Next Step Before New Compute
1. **Present this report to your supervisor/lab** as a clean, preregistered closure of the `HARI-AAG` / `ScopeFork` dual-view leakage and relational ROI-selection lines.
2. **If targeting a Q1 venue next**, start from a task where **`7B–8B` models still exhibit ≥ 10–15 pp headroom *above* `gtc_all_union`** (e.g., dense charts/diagrams/tables, multi-object counting, remote sensing, or multi-image needle-in-a-haystack), and run all future Kaggle jobs exclusively via **`Save & Run All (Commit)`** in clean notebooks to guarantee raw-data persistence and automatic GPU shutdown.
