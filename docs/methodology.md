# Methodology

Use Shahriar's locked Fold 0 for comparisons. Train on the remaining folds and export validation probabilities for the held-out IDs. Score the Qwen3.5-9B zero-shot baseline on the same rows.

Compare the three individual models and an equal-weight blend. Record each additional configuration in the experiment log. Before submitting, run the 20-row offline Kaggle smoke test and check the full submission against the sample IDs and labels.
