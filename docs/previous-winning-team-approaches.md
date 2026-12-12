# Notes on previous winning team approaches


## Reported approaches

### Kaggle LLM Science Exam — H2O LLM Studio, reported first place

- Scored the five choices consistently to reduce sensitivity to A–E position.
- Fine-tuned 7B–13B models with LoRA for one epoch, used cosine learning-rate decay, and kept the final checkpoint. The writeup summary credits input improvements and distinct base models with more value than extensive LoRA rank and alpha tuning.
- Blended Llama‑2, Mistral, and XGen. The supplied text reports a winning score of 0.933 and inference parallelized across two GPUs within that event's 9-hour offline cap.

### Multiple-choice option shuffling — QMOS / Batch-Shuffle Trick

- Shuffle choices during training and remap the gold letter to its new position. This reduces the chance that the model learns answer-slot patterns.
- At inference, score multiple permutations, map each probability vector back to the original option order, and average. Measure the gain and extra runtime on the same held-out rows.

### Bengali.AI Grapheme Classification — KGMON and other top teams

- Public and private leaderboard results could diverge sharply. Use locked local validation for model selection.
- Prove the pipeline with a small, fast backbone, then test larger backbones. The supplied text reports about a 10% reduction in remaining errors from one late upgrade. This is a relative error reduction.
- Diversify architectures, aspect ratios, resolutions, loss weights, and checkpoint averaging. The supplied text describes ensembles of six or more architectures.
- Record settings and results in one structured log so parallel runs remain comparable.

### Two-stage university AI datathons — IUT ICT Fest “অলীকবচন” 2026

- A high leaderboard result can still lose eligibility if the team cannot reproduce predictions with a standalone offline notebook. The supplied text cites a 9-hour T4 x2 or P100 limit for the earlier event.
- Prepare for held-out evaluation, a technical report, a presentation, and judge Q&A. Record ablations and exact artifact versions during qualification so the team can explain its choices.

## What to apply to Onneshon

- **Lock the split and share versioned artifacts.** Use Shahriar's `folds.csv` across all tracks. Save its checksum, the Fold-0 probability arrays and ordered IDs, and the adapters in competition-permitted private artifacts. This lets teammates compare and blend runs without repeating upstream work.
- **Keep the 9B anchor and test cross-family diversity.** Compare the zero-shot Qwen3.5-9B baseline with fine-tuned Qwen3.5-4B and Gemma 4 E4B on the exact same Fold-0 IDs. Add a specialist to the blend when it improves accuracy over the baseline.
- **Start with short LoRA runs and test shuffled choices.** Use one epoch as the starting point and treat a second epoch as a measured extension. Shuffle `options_bn` during training and update the target letter. Evaluate option-shuffling TTA separately before paying for additional test passes.
- **Test visual resolution as a source of diversity.** Try a higher visual-token budget for Qwen3.5-4B while leaving 9B and Gemma 4 E4B at their baseline image settings. Check whether it recovers small-text and fine-detail errors. Measure the change in runtime and VRAM.
- **Conserve GPU time.** Run EDA, data preparation, and file checks on CPU. Use Quick Save for Kaggle code drafts and reserve Save & Run All for verified GPU pipelines.
- **Keep the submission notebook lean.** Run training separately. The offline notebook should load attached weights and adapters, compute predictions from the current inputs, and write `submission.csv` in sample order. Onneshon requires one 12-hour T4 x2 session for the complete pipeline. The onsite run may have up to 10,000 images.
- **Log every comparison before December 12.** Capture the checkpoint and adapter versions, split checksum, image budget, option order, ensemble weights, Fold-0 accuracy, and offline runtime. Use the log to support the methodology and judge presentation.

## Additional implementation notes

The second writeup gives candidate techniques and example speedups. Benchmark them on the exact Onneshon checkpoint and Kaggle runtime before relying on the estimates.

### Offline inference and GPU budget

- **Run ensemble members in separate processes.** Run each model sequentially in a standalone Python process, save its probabilities and IDs, and check the exit status before blending. Process exit releases that process's CUDA allocations and reduces the risk of carrying memory fragmentation into the next model.
- **Measure storage before staging files.** Check read performance under `/kaggle/input` and available space under `/tmp` and `/kaggle/working`. Stage intermediate files only when copying helps. Keep temporary caches out of saved submission outputs.
- **Use T4-compatible precision.** Keep FP16 as the baseline for floating-point inference. Treat W8A8 INT8 and alternative serving engines as separate throughput experiments. Check offline dependencies, multimodal support, and access to A–E logits before changing backends.
- **Bucket rows by image and prompt size.** Group similar image resolutions or visual-token counts and text lengths to reduce padding at batch sizes above one. Restore original sample-submission order by ID after scoring. Measure the speedup on Onneshon.
- **Budget optional passes by elapsed time.** Score all rows with the core model or blend first. Estimate the remaining time before launching extra TTA or another model, leaving room for final blending and CSV checks. Benchmark against Onneshon's 12-hour cap and up to 10,000 onsite examples. The writeup's 7.8-hour cutoff was an example.

### Modeling and validation

- **Compare five-way scoring with independent option scoring.** Keep the existing listwise scorer as the baseline. For a pointwise variant, score each image–question–option combination with a Yes/No prompt, rank the five options, and test whether its scores improve the blend. Measure the cost of up to five evaluations per row and check probability calibration before averaging with the five-way model.
- **Track log loss alongside accuracy.** Accuracy determines Onneshon ranking. Multiclass log loss on the same held-out rows adds information about confidence and can help diagnose blend behavior. Report overall accuracy and paired gains and losses for each candidate.
- **Try seed averaging after the setup is stable.** If quota allows, average predictions from two or three runs with different seeds or option-shuffle orders. Measure the gain over one seed before adding the extra offline passes.
- **Spend extra compute on difficult rows.** Start with complete predictions, then test a second pass on roughly 15–20% of rows with the smallest top-two probability margin or greatest model disagreement. Compare higher resolution, crops, or a short reasoning or verifier pass one at a time. Freeze the routing and override rules using validation, then apply them dynamically in the offline notebook.

### Bangla text and image inputs

- **Normalize text consistently.** Apply Unicode NFC to Bangla questions and choices in both training and inference. Audit zero-width joiners and non-joiners separately since NFC does not remove them. Preserve IDs and original choice ordering. Verify the five uppercase answer tokens at the actual rendered prompt boundary, including the effect of leading whitespace.
- **Check the actual image processor.** Inspect small matras, diacritics, and signs after preprocessing. Test a higher pixel or visual-token budget on text-heavy or uncertain images. Processor sizing and rounding depend on the checkpoint and configuration.
- **Compare train and test metadata on CPU.** Check image dimensions, aspect ratios and file sizes, plus question and option lengths. Use the results to detect truncation and memory risks before a full run.

### Calibration and final submissions

- **Measure option-letter bias on held-out data.** Compare gold and predicted letter frequencies and inspect changes under option permutations. A per-letter logit correction or a blank-image prior is an experiment. Check whether it helps accuracy on independent held-out rows before adopting it.
- **Treat class multipliers as metric-specific.** The source discusses tuning five multipliers for Macro F1. Onneshon uses accuracy, so pursue this only if a predefined calibration test improves accuracy consistently across held-out folds.
- **Keep a verified fallback.** Preserve the clean offline version with the strongest local evidence. Use another submission attempt for a distinct candidate only after it passes the full pipeline checks, and keep unverified late changes out of the fallback.
