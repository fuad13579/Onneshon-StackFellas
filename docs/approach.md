# Approach & Solution Architecture

**Competition:** অন্বেষণ | RUET CSE Fest 2k27 AI Datathon (`ruet-cse-fest-2-k-27-datathon`) — Bangla 5-option Visual Question Answering (VQA)  
**Final Placement:** **67th Public Leaderboard (`0.845491`)** | **62nd Private Leaderboard (`0.835276`)**  
**Final Fold-0 CV:** **`0.85403` (`509 / 596`)**, OOF Multiclass NLL **`0.45000`**

---

## 1. Problem & Validation Protocol

- **Dataset:** `2,976` labeled training rows and `3,947` test rows across 5 multiple-choice labels (`A, B, C, D, E`).
- **Locked Validation Split:** Single canonical Fold-0 split (`596` validation rows, `2,380` training rows where `fold != 0`) verified by SHA-256 checksum (`9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c`) across every training, inference, and blending script.
- **Text & Image Normalization:** Applied Unicode `NFC` normalization to all Bangla questions and options (preserving valid Bengali ZWJ/ZWNJ conjuncts) and aspect-ratio preserving RGB resizing (`560` soft tokens for Gemma 4; `896px` max side for Qwen3-VL).
- **Hardware Constraint:** All training and inference ran on Kaggle `T4 x2` (`16 GB` × 2, Turing FP16 / 4-bit NF4).

---

## 2. Core Technical Pipeline

### A. Direct 5-Way Logit Extraction (`enable_thinking=False`)
Instead of autoregressive generation (`model.generate()`), every model scores a prompt ending right at the answer boundary (`সঠিক উত্তর (শুধুমাত্র A, B, C, D অথবা E):`) in a single forward pass:
- Extracts last-token logits for bare `"A".."E"` and leading-space `" A".." E"` single-token IDs, combining them via `torch.logsumexp`.
- Verified with a 5-row pre-flight answer-boundary sanity check before every run.

### B. Anti-Bias QLoRA Fine-Tuning & 2× Cyclic Option TTA
Early zero-shot Qwen baselines heavily over-predicted option `B` (`~30.5%` on test vs. `~20.8%` in training GT). We eliminated positional bias structurally:
1. **On-the-Fly Option Permutation:** On every training sample in every epoch, the 5 option texts are randomly shuffled across slots `A–E` and the target index `y ∈ {0..4}` is remapped accordingly.
2. **5-Way Option Cross-Entropy Loss:** Trained directly on the `(B, 5)` answer-boundary logit tensor with `F.cross_entropy(logits_5, y, label_smoothing=0.05)` instead of noisy full-sequence causal LM loss.
3. **2× Cyclic Option TTA:** Inference averages canonical `[0, 1, 2, 3, 4]` logits with cyclically shifted `[2, 3, 4, 0, 1]` logits un-permuted via `[3, 4, 0, 1, 2]`.

### C. Model Portfolio & Visual Scaling
| Model | Role | Visual Budget | Fold-0 Acc (`Hits/596`) |
|---|---|---|---:|
| `Gemma 4 31B-it` *(4-bit ZS, selective hard rows)* | High-capacity dense anchor | `560` soft tokens | `0.81400` (`407/500` running; full Fold-0 integrated) |
| `Gemma 4 26B-A4B-it` *(4-bit QLoRA FT, Pass 1)* | Primary fine-tuned MoE | `560` soft tokens | `0.80201` (`478/596`, NLL `0.57509`) |
| `Gemma 4 26B-A4B-it` *(4-bit ZS, 2× TTA)* | Strong zero-shot MoE | `560` soft tokens | `0.78523` (`468/596`, NLL `0.61553`) |
| `Qwen3-VL-8B-Instruct` *(4-bit Vision+Lang FT, 2× TTA)* | Cross-family high-res FT | `896px` max side | `0.72651` (`433/596`, NLL `0.74735`) |
| `Gemma 4 E4B-it` *(4-bit Vision+Lang FT, 2× TTA)* | Lightweight Gemma FT | `560` soft tokens | `0.69631` (`415/596`, NLL `0.83316`) |
| `Qwen3.8-27B` *(4-bit ZS)* | Auxiliary zero-shot | `576px` max side | `0.65436` (`390/596`, NLL `1.00191`) |

### D. Selective Hard-Row Routing (`Gemma 4 31B-it`)
Scoring all `3,947` test rows with dense `31B` on `T4 x2` would have exceeded our remaining time budget. Instead, `Gemma 4 31B-it` scored all `596` Fold-0 rows plus the lowest-margin test rows (`margin < 0.65` from our existing ensemble), leaving high-confidence rows untouched and integrating seamlessly via an `evaluated_mask`.

### E. Two-Branch Meta-Ensemble + Damped Sinkhorn
1. **Branch 1 — Joint `(w, T)` Log-Odds Pooling:** Per-model temperatures `T_m ∈ [0.5, 2.5]` and simplex weights `w_m` fitted via regularized Nelder-Mead inside stratified 5-fold nested CV.
2. **Branch 2 — 5-Seed × 5-Fold `CatBoostRanker(depth=3, QuerySoftMax)`:** Trained on `596 × 5 = 2,980` candidate `(question, option)` rows using `55` leak-free features (in-fold calibrated probabilities/logits, top-1/2 margins, entropy, model support counts, inter-model disagreement, and Pass 1/Pass 2 TTA consistency).
3. **50/50 Pool + Damped Sinkhorn (`α = 0.50`):** Combined Branch 1 and Branch 2 in log-odds space and applied damped Sinkhorn prior alignment (`α = 0.50`) toward the leak-free `fold != 0` training GT class prior (`[0.21849, 0.20798, 0.20000, 0.20504, 0.16849]`).

---

## 3. Verified Progression

| Milestone | Fold-0 CV | Public LB | Private LB |
|---|---:|---:|---:|
| `Qwen3.5-9B` FP16 ZS (`576px`) | `0.60403` (`360/596`) | `0.625633` | — |
| `Qwen3.8-27B` + `Qwen3.5-9B` (`50/50` ZS) | `0.67450` (`402/596`) | `0.667173` | `0.654840` |
| + `Gemma 4 E4B` (`280` tok FT, `2× TTA`) | `0.71477` (`426/596`) | `0.715298` | `0.692346` |
| `Gemma 4 E4B` (`560` tok Vision+Lang FT) + Temp Blend | `0.72987` (`435/596`) | `0.728470` | `0.727825` |
| `Gemma 4 26B-A4B ZS` + `Qwen3-VL-8B FT` + `Gemma E4B FT` | `0.81376` (`485/596`) | `0.814083` | `0.803852` |
| + `Gemma 4 26B-A4B FT` + `CatBoost QuerySoftMax` + Damped Sinkhorn | `0.83389` (`497/596`) | `0.828267` | `0.822098` |
| **Final (`+ Gemma 4 31B-it` Selective Hard-Row Integration)** | **`0.85403` (`509/596`)** | **`0.845491`** | **`0.835276`** |

---

## 4. What We Tested and Rejected (CV-Gated)

Every change had to strictly beat our current best in out-of-fold CV before submission:
- **Early Full Sinkhorn (`α = 1.0`) on `0.67450` baseline:** Dropped CV (`0.67450 -> 0.66107`); rejected in favor of structural option-permutation training and only re-introduced later as damped `α = 0.50` after verifying `+2` net rows (`495 -> 497/596`).
- **Selective CoT (`enable_thinking=True`) on `Qwen3.8-27B @ 896px`:** `0/120` cleanly parsed within `256` tokens (`53.9 s/row`) due to Bengali token bloat.
- **`Mistral-Small-3.2-24B` ZS (`1024px`):** Scored `86/150` (`57.33%`) vs. `120/150` (`80.00%`) for our ensemble on the same Fold-0 rows; stopped early.
- **`Qwen3.8-27B @ 896px` (`2× TTA`):** Improved standalone (`0.65436 -> 0.70302`), but lowered nested 5-fold CV (`485–486/596` vs. `487–489/596` 3M core).
- **Bucket-Specific Hierarchical Temperatures & Extra Option-Text Features:** `22`-row Math bucket was too small for per-bucket temperature fitting and extra text features lowered stacker accuracy (`497 -> 494/596`).
