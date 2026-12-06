# Prediction format

For each run, export `fold0_probs.npy`, `fold0_ids.csv`, and `metadata.json`. For test predictions, use `test_probs.npy` and `test_ids.csv`.

- Each probability array has shape `(N, 5)`. Columns map to the original choices A, B, C, D, E. Undo option shuffles before averaging or exporting.
- Each IDs file has one `id` column, with unique IDs in the same order as the array rows. Preserve IDs as text.
- In metadata, record the model checkpoint, adapter version if used, and the SHA-256 checksum of `folds.csv` for Fold-0 predictions.

Align arrays by ID when blending. Write the final submission in sample-submission order.
