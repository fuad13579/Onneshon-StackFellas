# Onneshon — StackFellas

**RUET CSE Fest 2k27 AI Datathon (`অন্বেষণ`)** — Bangla 5-Option Visual Question Answering (VQA)

> **Final Result:** **67th Place on the Public Leaderboard (`0.845491`)** and **62nd Place on the Private Leaderboard (`0.835276`)**.

---

## Solution Overview

We progressed from `0.625633` (`Qwen3.5-9B` zero-shot) to **`0.845491` Public / `0.835276` Private** (`509 / 596 = 0.85403` Fold-0 CV, `0.45000` NLL) by combining:
- **Direct 5-way `[A–E]` logit scoring** at the answer-token boundary (`logsumexp` over bare and space-prefixed option tokens, `enable_thinking=False`).
- **Anti-bias QLoRA fine-tuning** with on-the-fly 5-way option permutation + 5-way cross-entropy loss and **2× cyclic option TTA** (`[0,1,2,3,4]` and `[2,3,4,0,1]`).
- **Cross-family VLM scaling:** `Gemma 4 26B-A4B` (FT + ZS), `Qwen3-VL-8B` (`896px` Vision+Language FT), `Gemma 4 E4B` (`560`-token Vision+Language FT), `Qwen3.8-27B` ZS, and **selective hard-row `Gemma 4 31B-it` inference**.
- **Two-branch CPU meta-ensemble:** `50/50` log-odds pool of Joint `(w, T)` Log-Odds Optimization and a 5-seed × 5-fold grouped `CatBoostRanker (depth=3, QuerySoftMax)` stacker, followed by damped Sinkhorn prior alignment (`α = 0.50`).

We provide the full technical write-up in [docs/approach.md](docs/approach.md), provenance details in [docs/experiments.md](docs/experiments.md), and early run records in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

---

## Team & Ownership

| Owner | Track | Deliverables |
|---|---|---|
| Fuad | Integration & Modeling | Baselines, Gemma 4 / Qwen3-VL / 31B pipelines, CPU stacking & Sinkhorn ensemble |
| Shahriar | Data & Validation | EDA, data cleaning, locked Fold-0 validation split |
| Tahmeed | Qwen3.8-27B / Qwen3.5-4B | Zero-shot / training runs and Fold-0 probabilities |
| Imtiaz | Gemma 4 E4B / 26B | Training, adapters, and Fold-0 probabilities |

---

## Repository Layout

- `src/`: Core data, evaluation, prediction, and submission helpers
- `scripts/`: Pure-CPU calibration, nested CV blending, CatBoost/LightGBM/LogReg stacking, and final integration scripts
- `kernels/` & `notebooks/`: Kaggle GPU training/inference scripts and exploratory notebooks
- `docs/`: [Full approach write-up](docs/approach.md), [experiment notes](docs/experiments.md), and submission notes

*(Competition datasets, images, model checkpoints, and submission CSVs are excluded via `.gitignore`.)*
