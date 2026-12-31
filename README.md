# `scopefork`: Region-Scoping Diagnostics & View-Scoped Verification for VLMs

> **Project Status (`2026-12-31` — CLOSED):** Both preregistered experimental lines (**`ScopeFork` region-scoping leakage** and **relational `Oracle-ROI` feasibility**) failed their locked Go/No-Go gates cleanly on `Qwen/Qwen3-VL-2B-Instruct`. GPU experiments are formally stopped. See **[TECHNICAL_REPORT.md](./TECHNICAL_REPORT.md)** for the full 4–6 page audit report, verified tables, loader-bug disclosure, and reproducibility ledger.

Standalone, training-free-first research codebase implementing **Spec v1** for diagnosing and mitigating **Dual-View Region-Scoping Leakage** in compact Vision-Language Models (`Qwen3-VL-2B/4B`, `Qwen2.5-VL-7B`, `SmolVLM2-2.2B`, `InternVL3-2B`) on **Kaggle T4×2 (FP16 SDPA)** and **Google Colab L4 (BF16)**.

See [TECHNICAL_REPORT.md](./TECHNICAL_REPORT.md) for final findings, [METHOD_SPEC.md](./METHOD_SPEC.md) for the exact mathematical specification, and [PREREGISTRATION.md](./PREREGISTRATION.md) for the locked `G0–G3` Go/No-Go gates and dated audit corrections.

---

## Repository Layout

```text
scopefork/
├── configs/default.yaml            # Frozen defaults (models, budgets, G0–G3 thresholds)
├── src/
│   ├── utils.py                    # Geometry, I/E token mapping, matched-area blur, stats, JSONL resume
│   ├── prompts.py                  # U/R prompts, neutral/exclude/placebo (excl_diag), orderings
│   ├── masks.py                    # 4D causal masks: lwrs(W,β), block_all, block_E, block_obj, excl_diag
│   ├── models.py                   # Multi-family VLM wrapper, KV-cache fork, ViT+DeepStack splice, mask hooks
│   ├── scopefork.py                # All Spec v1 arms + matched-token parity baselines
│   └── datasets.py                 # RAM-safe loaders, strict COCO ID dedup, N_u / P / CTX partitioning
├── scripts/
│   ├── build_manifest.py           # Leak-free Dev/Confirm manifest builder + SHA-256
│   ├── run_gates.py                # G0, G1, G2 (incl. splice & excl_diag), G3 runner
│   ├── run_eval.py                 # Frozen confirm eval + latency/VRAM/token parity table
│   └── run_parallel_t4x2.py        # 2-GPU Kaggle T4x2 shard-parallel launcher + merger
├── notebooks/
│   └── kaggle_colab_runner.ipynb   # Ready-to-run Kaggle T4x2 / Colab L4 notebook
├── tests/test_core.py              # CPU-only unittest suite (no GPU/weights needed)
├── METHOD_SPEC.md
├── PREREGISTRATION.md
├── requirements.txt
└── .gitignore
```

---

## Local Verification (CPU, No GPU Required)

```powershell
cd D:\Research\scopefork
python tests/test_core.py
```

---

## Push to GitHub (After Creating Your Repo)

```powershell
cd D:\Research\scopefork
git remote add origin https://github.com/MTri1172006/ScopeFork.git
git push -u origin main
```

---

## Quickstart on Kaggle T4×2 (FP16) or Colab L4 (BF16)

```bash
git clone https://github.com/MTri1172006/ScopeFork.git
cd ScopeFork
pip install -q -r requirements.txt
python tests/test_core.py

# 1. Synthetic zero-data smoke check (always run first)
python scripts/run_gates.py --config configs/default.yaml --gate smoke

# 2. Build leak-free RefCOCO dev manifest (auto-downloads COCO annotations + needed JPEGs only)
python scripts/build_manifest.py --config configs/default.yaml --mode auto_dev --prefer-relational --max-pairs 450 --max-nu 450 --out manifests/dev_refcoco.json

# 3. Run G0 -> G1 -> G2 -> G3 (or shard across Kaggle T4x2)
python scripts/run_gates.py --config configs/default.yaml --manifest manifests/dev_refcoco.json --gate g0 --dtype float16
python scripts/run_parallel_t4x2.py --config configs/default.yaml --manifest manifests/dev_refcoco.json --gate g2 --num-gpus 2
```

For **Colab L4 (24 GB)**, pass `--dtype bfloat16` (or edit `models.dtype` in `configs/default.yaml`). Always keep each reported table on a single device and dtype.
