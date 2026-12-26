# Kaggle submission preservation record

Recorded December 12, 2026. Scores below are from the Kaggle submission history. Final selection and private scores were unavailable when this record was created.

| Kaggle reference | Public accuracy | Fold 0 | Recipe |
|---|---:|---|---|
| `59766108` | **0.845491** | 509/596, NLL 0.45000 | Gemma 31B on selected rows. Five-model joint log-odds and five-seed CatBoost QuerySoftMax, pooled 50/50 in log space, then damped Sinkhorn. |
| `59752136` | 0.828267 | 497/596, NLL 0.49006 | Four-model joint log-odds with Gemma 26B FT, pooled 50/50 with four-model CatBoost QuerySoftMax, then damped Sinkhorn. |
| `59766699` | 0.820668 | 490/596 | Gemma 26B FT at 560 visual tokens. Two cyclic passes with three extra passes on 562 test disagreements. Kaggle description reports offline T4 x2 inference in 9 h 28 min. |
| `59693530` | 0.814083 | 485/596 | Gemma 26B ZS / Qwen3-VL 8B FT / Gemma E4B FT at 56/34/10, two cyclic passes per model. |

## We preserve the run as submitted

- We keep the selected saved Kaggle notebook versions, their code and run logs, and the exact model and dataset input versions. We keep all training notebooks, adapters, checkpoint files, processor/tokenizer files, and dependency versions.
- We preserve the emitted CSVs, Fold-0 and test logits and probabilities, ordered IDs, A–E mapping, calibration parameters, and routing masks. We preserve the CatBoost training configuration, seeds, and code. The [experiment log](experiments.md) has earlier runs and settings.
- We keep the artifacts and notebooks unchanged. We use copies for later experiments. We store competition inputs, derived exports, and restricted weights privately, consistent with the rulebook.
- The locked split has 596 validation IDs and 2,380 training IDs. Split SHA-256 is `9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c`.

## Best submission dependencies

| Component | Local location or verified reference |
|---|---|
| Final and fallback CSVs | `submissions/submission_final_gemma31b.csv`, `submissions/submission_best_sinkhorn_cpu.csv` |
| Gemma 31B inference code and notebook | `onneshon_gemma4_31b_hardrows.py`, `onneshon_gemma4_31b_hardrows.ipynb`, `kernels/onneshon-gemma4-31b-hardrows-zs/` |
| Gemma 31B outputs | `gemma4_31b_pass1_oof.npz`, `gemma4_31b_hard_test.npz`. The test archive's `evaluated_mask` identifies all 1,200 scored rows. |
| Ensemble and stacker code | `integrate_gemma31b_and_export.py`, `blend_4model_cpu.py`, `stack_fold0_cpu.py`, `stack_compare_all_cpu.py`, `export_g26ft_ensemble.py`, `blend_with_gemma31b_cpu.py` |
| Locked ensemble branch exports | `oof_4m_g26ft.npz`, `test_4m_g26ft.npz`, `oof_catboost_4m.npz`, `test_catboost_4m.npz` |
| Core model exports and run metadata | `error_audit_work/gemma26b_ft/`, `error_audit_work/gemma26b/`, `error_audit_work/qwen3_vl_8b_896/`, `error_audit_work/gemma560/`, `error_audit_work/qwen38_27b_zs/` |
| Local adapter copies | `error_audit_work/gemma560/gemma4_e4b_560_adapter/` and `outputs/outputs_gemma4_f0/gemma4_e4b_ft_f0/best_lora/`. We select the adapter tied to the run provenance. |
| Local training sources | `kernels/onneshon-qwen3-vl-8b-896-vision-ft-f0/`, `kernels/onneshon-gemma4-e4b-560-vision-ft-f0/`, `kernels/onneshon-gemma4-e4b-ft-f0/` |
| Gemma 26B FT base and adapter provenance | `error_audit_work/gemma26b_ft/run_meta.json` records the exact Kaggle base attachment and adapter SHA-256. The metadata and prediction files do not contain the adapter weights. |
| Selective 5× source exports | Original 2× and selective 5× OOF and test NPZ files are in `E:/Downloads/`, outside this checkout. We keep the original private Kaggle run and its training adapter, notebook, and metadata. |

## Reproduction details still to verify

- The 31B run configuration records Internet enabled. A clean offline end-to-end run remains unverified. The 1,200-row test pass took about 1 h 36 min based on archive timestamps, excluding upstream work.
- The archived 31B mask is authoritative for the saved CSV. The local `outputs/routing/hard_rows.csv` and current stack's lowest-margin slice each differ from it. We preserve the original selector and its inputs if located. We include the upstream selector's inference in the end-to-end runtime.
- We keep the exact Kaggle versions and files for weights held outside this checkout, especially the 31B base, Qwen checkpoints and adapter, and the Gemma 26B training notebook and adapter. This local inventory does not establish a complete offline package or a second copy of the remote artifacts.
- The multi-loss CatBoost experiment tied 509/596 with OOF NLL 0.44805256. It took 573.8 seconds on CPU and did not produce a submission.

## Local SHA-256 checksums

- 9fc234a5192f04d9d9ef276e5363b306855100d3f72449499aa6e09641ebf232  submission_final_gemma31b.csv
- 173b77697299fd63ad88566c4bbc0917a9e0fbad2b0c57814f9d514ebc4e6cde  submission_best_sinkhorn_cpu.csv
- 80da74231565bbd1ca66cf235eb25fc1454b9a6373d442cce795bb5eed0ad6be  gemma4_31b_pass1_oof.npz
- c6c52de090c3e7f5184852d5a1b5b09c86a3c1befea241a66c97c9d6561955b9  gemma4_31b_hard_test.npz
- 80daa1f6d9f93d6ba6e5e2d67a990eaeba32ff9f53dab1af012c5dc064e75f62  integrate_gemma31b_and_export.py
- 2896e6a8997009d2dda8674e3906c3b337d4415bf0318c3ff44d90f30634bac0  onneshon_gemma4_31b_hardrows.ipynb
- cbba1dd75da85cadd163b8c11cc9a8ec2a4f6072426378f87a6a972488b59670  oof_4m_g26ft.npz
- da95458d2874ac5a7bba99125b4dc3f3fed72b96af043603333cb21b9cfafe41  test_4m_g26ft.npz
- 77f1efa4867ff8e2793abc65a7f29dd5b1ea5b1c5d0d485d298bad3585a3de85  oof_catboost_4m.npz
- b7e13dd32b1de1c6d21e88175a8d09580b81c0836aabc038d0f777076038cd0a  test_catboost_4m.npz


## Organizing committee verification

The committee requires every team to provide its Kaggle submission code for review and reproduce its notebook results. The committee may invalidate submissions or disqualify teams based on inconsistencies, suspicious practices, or evidence of rule violations. This requirement was relayed by the team on December 13, 2026.

For submission 59766108, we retain the exact submitted CSV and the notebooks, adapters, and inputs that produced it. We provide the original training and inference provenance, including the Internet setting and the archived 31B row mask. The CPU integration script reconstructs a CSV from saved predictions. End-to-end verification also requires starting from the official inputs and exact checkpoints, recomputing upstream scores and the 31B routing decision, and comparing all 3,947 resulting answers against the submitted CSV by ID. We record the full offline wall-clock runtime, any changed answers, and any unresolved deviation. We keep original artifacts intact and we run verification on a separate copy.


### 31B routing source verified on December 13

The archived `test_4model.npz` in `fuadbinsattar/onneshon-catboost-stack-outputs` is the routing reference. Its local copy is `outputs/dataset_upload_stack_npz/test_4model.npz`. The 1,200 lowest top-1 minus top-2 probability margins match all 1,200 IDs in the archived 31B mask. All 1,200 are below 0.65. The upstream pool is Gemma 26B ZS, Qwen3-VL 8B FT, Gemma E4B FT, and Qwen3.8-27B ZS. The NPZ records the full weights and temperatures. A clean run must recompute that pool before selecting rows.

The Gemma 26B FT v1 Kaggle dataset contains run metadata and predictions. We locate the original training notebook or private artifact containing the adapter that matches SHA-256 500d1de5d9ed07e6045122f0d6547dd1fdc58aa37755f3a7cf8cd86cd8913c80. The saved 31B notebook lists several checkpoint candidates and its local metadata records Internet enabled. We identify and attach the exact checkpoint before a clean offline run.


### Original 31B interactive notebook recovered

The matching interactive export is `notebooks/integration (fuad)/gemma31b_interactive_provenance.ipynb`. It preserves both cells' outputs and is distinct from the earlier source-only notebook. The log shows `unsloth/gemma-4-31B-it-unsloth-bnb-4bit`, Hugging Face Hub access, and `test_4model.npz` as the selector. Its 491/596 Fold-0 result, temperature 5.4135, calibrated NLL 0.52619, and 1,200 selected rows match the ZIP. The log reports 145.8 minutes total for the 31B notebook, including 46.8 minutes for Fold 0. The hard-test pass ended at 12.53 rows/min, about 96 minutes. This runtime covers the 31B notebook and excludes generation of the upstream selector scores. An offline replay must attach the same prequantized checkpoint locally and recompute the selector.
Notebook SHA-256: 40bb39d71a7c3bfcde00f8d1954df6eaee5980d8b8b7215276f013e0319125c1


## Committee clarification on cumulative inference time

The committee requires a total of at most 12 hours on Kaggle T4 x2. A single notebook is preferred. If multiple notebooks are used, we add the runtimes of all notebooks that process test data, including preprocessing, feature extraction, routing, prediction, and ensembling. Parallel scheduling does not reduce the total. Training and offline artifacts built exclusively from permitted training or external data are outside this budget.

### Timing assessment for submission 59766108

| Stage | Recorded time or estimate | Scope |
|---|---:|---|
| Gemma 26B zero-shot | 5.56 h | Saved run metadata, 3,947 test rows, two passes. Required by the archived 31B selector. |
| Gemma 26B fine-tuned | 3.59 h | Saved v1 run metadata, 3,947 test rows, one pass. |
| Qwen3.8-27B zero-shot | 2.38 h | 3,947 test rows at the reported 2.1699 seconds per row. |
| Gemma 31B selective | 1.60 h | 1,200 test rows at the recorded 12.53 rows per minute. |
| Qwen3-VL 8B fine-tuned | 1.53 h | Saved inference block includes Fold 0 and Test. |
| Gemma E4B fine-tuned | 1.20 h | Saved inference block includes Fold 0 and Test. |

The first four stages alone add to about 13.13 hours at their recorded rates. All six add to about 15.85 hours using the recorded mixed-scope figures. This is an evidence-based assessment of the historical configuration, not a clean timed replay. A fresh run still needs exact inputs and per-stage wall-clock accounting. Saved test logits and a precomputed routing mask establish provenance, not a runtime exemption. An alternate pipeline should report changed answers honestly and follow organizer instructions about allowable submissions.
