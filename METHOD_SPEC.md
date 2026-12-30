# `scopefork` v1 — Method Specification

> **Research Question:** *How should a Vision-Language Model scope a re-injected zoomed crop alongside a boxed global view so that exterior target evidence does not leak into identity verification, while preserving global context needed for relational and superlative judgments?*

This specification was finalized after two rounds of adversarial Area-Chair critique (deep literature audit + causal/systems cross-examination on Claude Sonnet 5.6, 2026-12-30). It deliberately narrows the problem from generic mid-CoT re-injection (where raw visual-attention decay failed our MMStar audit and entropy-triggered re-perception is already crowded) to **region-scoping causality and control during dual-view verification**.

---

## 1. Verified Empirical Starting Point (From Prior `D:\Research\` Work)

1. **MMStar / Week 3 negative results (`Qwen3-VL-2B`, `n=500`):** Visual attention decays `−63%` across CoT, but identically for correct and wrong answers (`p=0.412`, `AUC 0.51–0.53`). Naive pooled re-feed (`−1.1 pp`, truncation `8.2%→39%`), uniform/top-5 attention boost (`−1.2` to `−2.8 pp` vs random boost `+1.2 pp`), VCD (`0` to `−3 pp`), and textual cue lookback (`0.0 pp`) all failed.
2. **HARI-AAG causal discovery (`Dec 2026`):** Under a matched-area real-object distractor-blur control (`dist_mask 0.356%` vs `gt_mask 0.352%`), out-of-box target visibility in a boxed global view inflates wrong-box FPR by **`+5.8` to `+10.4 pp`** under crop-scoped `mloc` in 3/4 VLMs (`+3.4` to `+15.9 pp` under `unary` in 4/4 VLMs), **`+16.08 pp`** on multi-instance `RefCOCO+`, and **`+9.13 pp`** on `Ref-L4`.
3. **Explicit-exclusion backfire (`Qwen3-VL-2B`, 323 pos + 615 neg):** Prepending *"Judge only the zoomed crop. Ignore anything elsewhere in the full image."* **doubles** matched-TPR leakage (`+6.97 → +13.48 pp`, `p=0.00018`) and cuts `TPR@5%FPR` (`64.4% → 51.1% → 46.1%`).
4. **Phase 2 mitigation kill result:** `CMI-LoRA` triggered `FAIL_KILL` due to unbounded linear logit-hinge saturation (`−174.4` in `bf16`); `Symmetric L2` confirmed the invariance–comparison tradeoff (`−17.8 pp` on `RefCOCO+` superlatives vs `0.841` `V*Bench` AUC).

---

## 2. Why Earlier Candidates Were Rejected / Narrowed

| Earlier Candidate | Verdict | Reason (Novelty & Mechanistic Critique) |
| :--- | :---: | :--- |
| **`V-Scope` (4D full view isolation)** | Rejected as pitched | In `[Global, Crop, Q]`, `Q` still reads Global directly. Blocking that too just rebuilds `crop-only` at `(k+1)×` compute. Also crowded by cross-image masking (Delimiter Scaling ICLR 2026, RSCD, CRG ECCV 2024, ReCLIP ACL 2022). |
| **`DualTrace` (entropy mid-CoT tiering)** | Killed | Attention decay does not predict errors (MMStar audit); `ReGround`'s 98% entropy-collapse trigger is nearly a constant; entropy-triggered re-perception is crowded (EVRI CVPR 2026F, SEED). |
| **`LeakScrub` (10-img 2-color head probe)** | Demoted to analysis | 10-image color probe isolates color-copy heads, not identity-verification heads; sparse head sets are crowded (Retrieval Heads Meet Vision, Gaze Heads `arXiv:2606.14703`). |
| **`scopefork` (`LWRS` vs `KV-Fork` + `splice`)** | **Locked v1** | Cleanly separates **where leakage enters** (crop-order vs ViT+DeepStack mixing vs LLM `T→E` layer window vs exclusion-clause backfire) and tests **single-pass `LWRS`** head-to-head against **`KV-Fork`** on a threshold-free scoping/context frontier. |

---

## 3. Formal Notation & All v1 Arms

Let:
- $S$: system/prefix tokens.
- $C$: zoomed candidate crop image tokens (identical pixels under `gt_mask` and `dist_mask` — asserted programmatically!).
- $G = I \cup E$: boxed global image tokens partitioned into:
  - $I$: global tokens whose patch footprint touches the candidate box or its red outline.
  - $E$: global tokens strictly outside $I$ (exterior scene tokens).
- $U$: unary query (head noun + intrinsic attributes from a **frozen parser**, zero positional/superlative words).
- $R$: full referring/question expression.
- $T$: all post-image tokens (text tokens after the last image block).
- $m = \operatorname{logsumexp}_{t \in \{\text{"Yes"},\text{" Yes"}\}} z_t - \operatorname{logsumexp}_{t \in \{\text{"No"},\text{" No"}\}} z_t$ (FP32, tokenizer-safe).

### Arm Definitions

| Arm | Token Sequence & Intervention | Output Score / Purpose |
| :--- | :--- | :--- |
| **`crop_U`** | `[S, C, U]` | $m_{cU}$ (zero exterior leakage by construction) |
| **`crop_R`** | `[S, C, R]` | Crop-only reference ($R_{\text{leak}}=1, R_{\text{ctx}}=0$) |
| **`dual_CF`** | `[S, C, G, R]` (crop-first causal order) | $m_d$, dual reference ($R_{\text{leak}}=0, R_{\text{ctx}}=1$) |
| **`order_swap`** | `[S, G, C, R]` (global-first causal order) | Gate G1: tests crop contamination by $G$ |
| **`fork`** | Encode `cache[S, C]` once, **copy KV-cache**, run `{U}` and `{G, R}` with explicit `position_ids` | Primary: $s_{\text{poe}} = \log\sigma(m_{cU}) + \log\sigma(m_d)$. Ablations: $\min(m_{cU}, m_d)$ and $\lambda m_{cU} + (1-\lambda) m_d$ ($\lambda$ dev-only) |
| **`lwrs(W, β)`** | `dual_CF`, subtract $\beta \cdot \mathbb{1}[l \in W,\, i \in T,\, j \in E]$ from attention logits (causal) | Tests if identity leakage and context use separate LLM layer windows |
| **`block_all`** | `dual_CF`, block $T \to G$ at all layers, **using `crop_R` `position_ids` for $T$** | Sanity check: must agree with `crop_R` on $\ge 99.5\%$ of decisions |
| **`block_E`** | `dual_CF`, block $T \to E$ at all layers | Upper bound on LLM-side $T \to E$ intervention |
| **`block_obj`** | `dual_CF`, block $T \to \text{GT tokens}$ vs $T \to \text{matched distractor tokens}$ | Clean causal replacement for weak random-set mask control |
| **`splice(a, b)`** | Inject ViT (and **DeepStack** on Qwen3-VL) features of $I$ from image $a$ and $E$ from image $b$, $a,b \in \{\text{dist}, \text{gt}\}$ | Exact Shapley decomposition of ViT-vs-LLM leakage origin within **one** model |
| **`excl_diag`** | $\{ \text{neutral}, \text{exclude}, \text{length-matched placebo} \} \times \{ \text{no block}, T \not\to E, T_{\text{excl}} \not\to E \}$ | 3×3 DiD knockout explaining why explicit exclusion doubles leakage |
| **Matched-Token Baselines** | `global_matched` (`C+G` pixels in $G$), `crop_matched` (`C+G` pixels in $C$), `dual_no_cache_reuse` | Mandatory compute & latency parity checks from day 1 |

### Exact ViT-Share Formula (Shapley Decomposition)

With $F(a, b) = \mathrm{FPR}$ on clean $N_u$ under `splice(a, b)`:
$$\text{ViT share} = \frac{\frac{1}{2}\big[(F(d,d) - F(g,d)) + (F(d,g) - F(g,g))\big]}{F(d,d) - F(g,g)}$$

Note: `splice` avoids confounding ViT architecture with LLM, pretraining data, or token budget (and note `SmolVLM2` uses image splitting by default unless disabled).

---

## 4. Clean Evaluation Axes (Fixing the Superlative Measurement Flaw)

> On superlative or same-class negatives, blurring GT can **change what the right relational answer is**, so $\Delta$ is NOT clean leakage there.

We strictly separate evaluation sets:
- **`N_u`**: `IoU = 0` wrong boxes whose crop contains **no** head-noun instance. Used **exclusively** for leakage:
  $$\Delta = \mathrm{FPR}_{\text{dist}} - \mathrm{FPR}_{\text{gt}} \quad \text{at threshold } \tau \text{ yielding } \mathrm{TPR} = 0.80 \text{ on clean } P.$$
- **`P`**: Correct boxes (`IoU >= 0.50`). Used to calibrate each arm's $\mathrm{TPR}=0.80$ operating point.
- **`CTX`**: Paired `(correct, same-class wrong)` instances on relational/positional/superlative expressions (**`RefCOCO`** for positional relations like `leftmost` — NOT `RefCOCO+`, where location words were taboo!). Scored by threshold-free **pair accuracy $A$** (ties $= 0.5$).

Two-axis normalized frontier:
$$R_{\text{leak}} = 1 - \frac{\Delta_m}{\Delta_{\text{dual}}}, \qquad R_{\text{ctx}} = \frac{A_m - A_{\text{crop}}}{A_{\text{dual}} - A_{\text{crop}}}$$
All uncertainty intervals use **image-clustered paired bootstrap** (`5,000` resamples, `seed=0`).

---

## 5. Implementation Traps Explicitly Guarded Against

1. **Deep-copy KV-cache before forking** (`copy_past_key_values` in `src/models.py`) so branch `{U}` never mutates `{G, R}`'s cached tensors in place.
2. **Explicit `position_ids` per branch** (`crop_R` position IDs for `block_all` and `fork` branch `{U}` — including 3D M-RoPE `(3, B, L)` on Qwen2.5-VL / Qwen3-VL!).
3. **Per-layer additive 4D attention mask hooks** (avoiding silent no-ops or decode-step mask loss) and **explicitly pinned `transformers==5.20.2`**.
4. **DeepStack feature splicing on Qwen3-VL** (swapping both main ViT outputs and intermediate `deepstack_visual_embeds` slices for $I$ vs $E$).
5. **Exact pixel equality assertion** verifying `crop` pixels are bit-identical under `gt_mask` and `dist_mask` (`assert_crop_identical`).
6. **Hardware/dtype discipline**: Keep every reported table on one device and dtype; log ViT tokens/view, LLM prefill tokens, forward counts, attention backend, peak VRAM, and p50/p95 wall-clock latency from day 1.

---

## 6. Outcome Framing (Publishable Either Way)

- **If `G3` passes (`LWRS` wins):** Mechanistic decomposition + single-pass training-free method; credible **CVPR/NeurIPS/ICLR** candidate if replicated on untouched confirm splits + `Qwen2.5-VL-7B`.
- **If `G3` fails (`KV-Fork` wins):** Rigorous causal analysis paper explaining *where* exterior evidence enters (order vs ViT/DeepStack vs LLM layers vs exclusion-clause backfire), with `KV-Fork` as the zero-mask Pareto baseline (**TMLR / Q1 journal** or workshop-to-track).
- **If neither improves $A$ over `dual`:** Establishes **same-class region binding** as an explicit open problem with locked diagnostic evidence.
