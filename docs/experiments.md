# Experiments

| Run | Owner | Checkpoint and settings | Split checksum | Fold-0 accuracy | Artifact version |
|---|---|---|---|---|---|
| `qwen35_9b_zs` | Fuad | `Qwen/Qwen3.5-9B` FP16 zero-shot, `enable_thinking=False`, direct `A–E` logit scoring | `9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c` | `0.60403` (`360/596`) | `fuadbinsattar/onneshon-qwen9b-zs-outputs` (Public LB `0.625633`, ref `59506467`) |
| `qwen38_27b_zs` | Fuad | `unsloth/Qwen3.8-27B-unsloth-bnb-4bit` 4-bit FP16-compute zero-shot (`576px`), `enable_thinking=False` | `9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c` | `0.65436` (`390/596`) standalone; `0.67450` (`402/596`) 50/50 centered blend w/ 9B | `fuadbinsattar/onneshon-qwen38-27b-zs-outputs` (Public LB `0.667173`, ref `59559712`) |
| `gemma4_e4b_280_ft_f0` | Fuad | `unsloth/gemma-4-E4B-it-unsloth-bnb-4bit` QLoRA (`280` soft tokens, language-only LoRA, `576px`, `epochs=2`, `lr=1.5e-4`, option permutation + 2x cyclic TTA) + `0.45/0.15/0.40` unscaled centered logit blend | `9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c` | `0.63758` (`380/596`) canon; `0.65772` (`392/596`) 2x TTA; `0.71477` (`426/596`, Inner 5F `0.70638`) 3-model blend | `fuadbinsattar/onneshon-gemma4-e4b-ft-f0-outputs` (`best_lora @ epoch_2.0`; Public LB `0.715298`, ref `59616039`) |
| `trackb_896_cot_probe_f0` | Fuad | Fold-0 ablation on 120 lowest-margin rows w/ `Qwen3.8-27B` @ `896px`: Pass A (`enable_thinking=False`) vs Pass B (`enable_thinking=True`, `max_new_tokens=256`) | `9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c` | Pass A `896px` No-Think: `0.71980` (`429/596`, NLL `0.75971`); Pass B CoT: `0/120` parsed (`53.9s/row`) | `fuadbinsattar/onneshon-trackb-selective-cot-probe-f0` v1 (`outputs/outputs_trackb_probe_f0/`) |
| `gemma4_e4b_560_temp_blend` | Fuad | `unsloth/gemma-4-E4B-it` 4-bit QLoRA (`max_soft_tokens=560`, vision+language LoRA `39.48M` params, `lr=1e-4`, `epochs=2`, 2x cyclic TTA `[0,1,2,3,4]` & `[2,3,4,0,1]`) + per-model temperature scaling (`T_G560=1.087812`, `T_27B=1.644890`, `T_9B=1.404253`) + Nelder-Mead NLL weights (`0.568773 / 0.362226 / 0.069001`, ~`57/36/7`) | `9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c` | `0.65940` (`393/596`) canon; `0.69631` (`415/596`) 2x TTA; **`0.72987` (`435/596`, NLL `0.75926`; Inner 5F `0.72651`, `433/596`, NLL `0.76201`)** | Kernel `fuadbinsattar/onneshon-gemma4-e4b-560-vision-ft-f0` v1 (`gemma4_e4b_560_adapter @ epoch_2.0`), `error_audit_work/gemma560/{oof,test}_gemma4_e4b_560_f0.npz`, `submissions/submission_gemma560_3model_blend.csv` (**Public LB `0.728470`**, ref `59651922`) |

---

## Provenance Record: `gemma4_e4b_560_temp_blend` (Submission `59651922` — Public LB `0.728470`)

> **Attribution Note:** Relative to the previous `426/596` (`0.71477` Fold-0 CV / `0.715298` Public LB) submission (`59616039`), this release modified the **Gemma 4 E4B visual token budget & adapter (`280` -> `560` soft tokens with vision+language LoRA)**, **per-model NLL temperature scaling**, and **Nelder-Mead NLL ensemble weights (`57 / 36 / 7`)** together. Accordingly, the `+9` Fold-0 row gain (`426 -> 435/596`, Inner 5-fold `421 -> 433/596`) and `+0.013172` Public LB gain (`0.715298 -> 0.728470`) belong to the **combined configuration**.

- **Split Checksum (`folds.csv` SHA-256):** `9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c` (`596` Fold-0 OOF rows, `3,947` Test rows).
- **Gemma Adapter Version & Training Config:**
  - **Kaggle Kernel:** `fuadbinsattar/onneshon-gemma4-e4b-560-vision-ft-f0` (v1, `2026-12-09 21:44:48 UTC`)
  - **Adapter Checkpoint:** `/kaggle/working/gemma4_e4b_560_adapter` selected at `best_tag = epoch_2.0` (`val_ce = 0.87812`, canonical Fold-0 `393/596 = 0.65940`)
  - **Base Checkpoint & Stack:** `unsloth/gemma-4-E4B-it` (4-bit QLoRA, `Unsloth 2026.12.5`, `Transformers 5.17.0`, `PEFT 0.22.0`, `PyTorch 2.11.0+cu130`)
  - **Visual Token Budget & LoRA Scope:** `processor.image_processor.max_soft_tokens = 560`, `39,481,344 / 6,308,103,456` trainable parameters (`0.626%`, vision + language layers), `epochs = 2`, `effective_batch_size = 8`, `lr = 1.0e-4`, `weight_decay = 0.01`, `label_smoothing = 0.05`, on-the-fly 5-way option permutation.
  - **Archived `.npz` Artifacts:** `error_audit_work/gemma560/oof_gemma4_e4b_560_f0.npz` and `error_audit_work/gemma560/test_gemma4_e4b_560_f0.npz`.
- **Two Cyclic Option Permutations (2x TTA):**
  - **Pass 1 (`pass1_option_order`, canonical):** `perm = [0, 1, 2, 3, 4]`, `inv_perm = [0, 1, 2, 3, 4]` (Fold-0 standalone: `393/596 = 0.65940`, standalone `T_pass1 = 1.173409`).
  - **Pass 2 (`pass2_option_order`, cyclic shift `+2 mod 5`):** `perm = [2, 3, 4, 0, 1]`, `inv_perm = [3, 4, 0, 1, 2]` — displays original `[C, D, E, A, B]` in slots `[A, B, C, D, E]`, then un-permutes via `raw_logits[:, [3, 4, 0, 1, 2]]` back to canonical `[A, B, C, D, E]` (Fold-0 standalone: `401/596 = 0.67282`, standalone `T_pass2 = 1.152182`).
  - **TTA Aggregation:** `tta_logits = 0.5 * (pass1_logits + pass2_logits)` in canonical `[A, B, C, D, E]` column order (Fold-0 standalone: `415/596 = 0.69631`).
- **Exact Per-Model Temperatures ($T_m$, fitted by NLL on row-centered Fold-0 OOF logits):**
  - `Gemma 4 E4B 560-tok FT (2x TTA)`: **`T_G560 = 1.087812`** (`1.087811335574353` in `.npz`)
  - `Qwen3.8-27B 4-bit ZS (576px)`: **`T_27B = 1.644890`**
  - `Qwen3.5-9B FP16 ZS`: **`T_9B = 1.404253`**
- **Exact `57 / 36 / 7` Ensemble Weights (`z_blend = sum_m w_m * ((l_m - mean(l_m)) / T_m)`):**
  - **Exported Full Fold-0 Nelder-Mead NLL Weights:**
    - `w_Gemma560 = 0.568773` (`56.88%` / `~57%`)
    - `w_27B = 0.362226` (`36.22%` / `~36%`)
    - `w_9B = 0.069001` (`6.90%` / `~7%`)
  - **Stratified 5-Fold Inner-CV Mean Weights (`100.00%` test prediction agreement, `3,947/3,947`):**
    - `w_Gemma560 = 0.569215 ± 0.0222`
    - `w_27B = 0.362420 ± 0.0123`
    - `w_9B = 0.068365 ± 0.0294`
