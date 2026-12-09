# অন্বেষণ (Onneshon) experiment log

## Locked protocol

- **Competition** — RUET CSE Fest 2k27 AI Datathon (`ruet-cse-fest-2-k-27-datathon`). Bangla five-option VQA with 2,976 training and 3,947 test samples. The onsite cap is 10,000 samples in 12.00 hours on two T4 GPUs.
- **Split** — Validation uses the 596 Fold-0 rows. The locked `folds.csv` SHA-256 is `9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c`. The local kernel attaches `fuadbinsattar/onneshon-stackfellas-locked-folds`.
- **Preprocessing and inference** — Apply Unicode NFC normalization and audit ZWJ/ZWNJ separately. Use T4-compatible FP16 or 4-bit inference and run each model sequentially in an isolated subprocess. Blend five-way logits in canonical A–E order after subtracting each row's mean from its five scores. Share artifacts through private Kaggle datasets.

## Verified experiment progression

Public leaderboard scores are team-reported. Prediction counts in the table are for the 3,947 test rows in A–E order. NLL is mean multiclass negative log likelihood on Fold-0.

| Run | Configuration | Kaggle artifacts | Image budget and option order | Ensemble weights | Fold-0 CV | Inner 5-fold CV | Public LB | 10k onsite estimate | Fold-0 NLL | Test predictions A–E | Best epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Qwen3.5-9B FP16 zero-shot | `qwen-3-5-9b-zs-fold-0-test-runs-data-set` | 576 px, canonical A–E, `enable_thinking=False` | 1.00 × 9B | 0.60403 (360/596) | N/A | 0.625633 | 2.18 h (0.7832 s/sample) | 1.04606 | 695, 1176, 854, 628, 594 | N/A |
| 2 | Qwen3.8-27B 4-bit zero-shot + Qwen3.5-9B FP16 zero-shot | `onneshon-qwen27b-zs-outputs` + `qwen-3-5-9b-zs-fold-0-test-runs-data-set` | 576 px, canonical A–E, `enable_thinking=False` | Row-centered 0.50 × 27B + 0.50 × 9B | 0.67450 (402/596). Standalone 27B 0.65436 (390/596). | N/A | 0.667173 | 8.20 h (6.03 h + 2.18 h, components rounded) | 0.90096 | 658, 1203, 918, 617, 551 | N/A |
| 3 | Cross-family blend of 27B and 9B zero-shot + Gemma 4 E4B QLoRA | `onneshon-qwen27b-zs-outputs` + `qwen-3-5-9b-zs-fold-0-test-runs-data-set` + `onneshon-gemma4-e4b-ft-f0-outputs` (`best_lora`) | 576 px. Qwen uses canonical A–E with `enable_thinking=False`. Gemma shuffles `options_bn` on the fly during training with five-way logit cross-entropy, then scores with two-pass cyclic option TTA. | Row-centered 0.45 × 27B + 0.15 × 9B + 0.40 × Gemma4_TTA | 0.71477 (426/596), +0.04027 and +24 rows vs. Run 2 | 0.70638 (421/596) | 0.715298, +0.048125 vs. Run 2. CV minus LB −0.00053. | 9.43 h (6.03 h + 2.18 h + 1.23 h, components rounded). Gemma dual-GPU 2× TTA at 0.441 s/sample. Headroom 2.57 h. | 0.77901 | 711, 1064, 897, 677, 598 | 2.0 (`epoch_2.0`) |
| | | | | | | | | | | | |

The local kernel manifest gives the exact Qwen attachment slugs `fuadbinsattar/onneshon-qwen9b-zs-outputs` and `fuadbinsattar/onneshon-qwen38-27b-zs-outputs`. The Gemma output manifest gives `fuadbinsattar/onneshon-gemma4-e4b-ft-f0-outputs`. The table preserves the artifact names used in the run record.

The saved Gemma metrics record 380/596 (0.63758) with canonical options, 383/596 (0.64262) with shifted options, and 392/596 (0.65772) with two-pass TTA. The best checkpoint's canonical validation cross-entropy was 0.973. Training took 102.59 minutes across two epochs. The inner five-fold result evaluates blend-weight selection within the 596 validation rows. It uses mean weights of 0.43/0.15/0.42 in 27B/9B/Gemma order. The fixed blend weights scored 426/596 on those same 596 rows.

Local sources include `run_metrics_gemma4_e4b_ft.json`, `train_history.json`, `run_metrics_qwen38_27b_zs.json`, the 9B notebook's saved run output, and the submission CSVs. Run 1 and Run 2 NLL were recomputed from the archived Fold-0 logits and labels. Their Fold-0 A–E prediction counts were 110, 169, 125, 101, 91 and 110, 174, 144, 87, 81, respectively.

## Fold-0 error audit summary

The team assigned one primary category to each of the 194 Run 2 misses.

| Team audit category | Misses | Share |
|---|---:|---:|
| 576 px visual blurring, Bangla OCR, and small details | 48 | 24.7% |
| Two-hop visual reasoning with Bangladesh world knowledge (`enable_thinking=False`) | 31 | 16.0% |
| Local rural or cultural visual concepts before fine-tuning | 24 | 12.4% |
| Fine-grained spatial reasoning, counting, and general scenes | 91 | 46.9% |

The team audit reported that 83.0% of missed images had a side of at least 1,000 px and recorded a median of 1,200 × 800 px. The local audit has dimensions for 172 of 194 misses, of which 161 meet that threshold, with median dimensions of 1,200 × 799 px. The error labels describe suspected failure modes.

The team reported 93.2% accuracy at margins of 0.80–1.00 and 32.6%–36.8% in selected low-margin comparisons below 0.50. On the archived logits, the top-two probability gap reproduces 93.2% (233/250) at margins of 0.80–1.00 and gives 41.9% (109/260) across all rows below 0.50. The original low-margin bin definitions are TBD. The margin results motivate evaluating second-pass routing on the hardest approximately 15–20% of rows.

## Planned next runs

Use the blank row in the progression table for the next completed run. Planned experiments are 896 px vision-unfrozen Qwen3.5-9B/4B LoRA, selective `enable_thinking=True` routing, and multi-fold or pseudo-label runs.
