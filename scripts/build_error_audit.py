"""Build the Fold-0 error audit from local Kaggle inputs using CPU only."""

import ast
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from PIL import Image


WORK = Path(__file__).resolve().parents[1] / "error_audit_work"
LETTERS = list("ABCDE")
FOLDS_SHA = "9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c"


def find_file(name):
    matches = list(WORK.rglob(name))
    if len(matches) != 1:
        raise ValueError(f"Expected one {name} in {WORK}, found {len(matches)}")
    return matches[0]


def load_scores(stem, fold_ids):
    logits = np.load(find_file(f"oof_{stem}_logits.npy"), allow_pickle=False)
    archive = pd.read_csv(find_file(f"oof_{stem}_preds.csv"), dtype={"id": str})
    if logits.shape != (596, 5) or not np.isfinite(logits).all():
        raise ValueError(f"Invalid Fold-0 logits for {stem}: {logits.shape}")
    if not np.array_equal(archive["id"], fold_ids):
        raise ValueError(f"Fold-0 ID order differs for {stem}")
    if not np.array_equal(np.array(LETTERS)[logits.argmax(axis=1)], archive["pred_answer"]):
        raise ValueError(f"Logits disagree with archived predictions for {stem}")
    logits = logits.astype(np.float32)
    return logits - logits.mean(axis=1, keepdims=True), archive["true_answer"]


def read_options(row):
    for columns in (LETTERS, list("abcde"), [f"option_{letter}" for letter in "abcde"]):
        if all(column in row for column in columns):
            return [row[column] for column in columns]
    value = row.get("options_bn", row.get("options"))
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = ast.literal_eval(value)
    if isinstance(value, dict):
        return [value[letter] for letter in LETTERS]
    if isinstance(value, (list, tuple)) and len(value) == 5:
        return list(value)
    raise ValueError("Expected five options for " + row["id"])


def export_sample(audit, sample_indices, images):
    sample_dir = WORK / "sample_20_misses"
    sample_dir.mkdir(exist_ok=True)
    zip_path = WORK / "sample_20_misses.zip"
    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as archive:
        for rank, index in enumerate(sample_indices, 1):
            row = audit.loc[index]
            image = images[index]
            filename = (f"{rank:02d}_id-{row.id}_gt-{row.answer}_pred-{row.pred_blend}"
                        f"_m-{row.margin:.2f}{image.suffix}")
            target = sample_dir / filename
            shutil.copyfile(image, target)
            archive.write(target, target.relative_to(WORK))
    print(zip_path)


def main():
    folds_path = find_file("folds.csv")
    actual_sha = hashlib.sha256(folds_path.read_bytes()).hexdigest()
    if actual_sha != FOLDS_SHA:
        raise ValueError(f"folds.csv SHA-256 mismatch: {actual_sha}")
    folds = pd.read_csv(folds_path, dtype={"id": str})
    if folds["id"].duplicated().any():
        raise ValueError("Duplicate IDs in folds.csv")
    fold_ids = folds.loc[folds["fold"].eq(0), "id"]
    if len(fold_ids) != 596:
        raise ValueError(f"Expected 596 Fold-0 IDs, got {len(fold_ids)}")

    metadata = sorted(WORK.rglob("train.csv")) or sorted(WORK.rglob("train.jsonl"))
    train = None
    if metadata:
        path = find_file(metadata[0].name)
        source = (
            pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
            if path.suffix == ".csv" else pd.read_json(path, lines=True, dtype={"id": str})
        )
        train = source.merge(folds[["id", "fold"]], on="id", validate="one_to_one")
        train = train.loc[train["fold"].eq(0)].reset_index(drop=True)
        if set(train["id"]) != set(fold_ids):
            raise ValueError("Training metadata does not cover Fold-0")
        fold_ids = train["id"]

    z27, truth27 = load_scores("qwen38_27b_zs", fold_ids)
    z9, truth9 = load_scores("qwen9b_zs", fold_ids)
    answers = truth27 if train is None else train["answer"].str.strip().str.upper()
    if not answers.isin(LETTERS).all() or not (answers.equals(truth27) and answers.equals(truth9)):
        raise ValueError("Fold-0 ground truth differs between sources")
    labels = np.array(LETTERS)
    truth = pd.Categorical(answers, categories=LETTERS).codes
    blend = 0.5 * z27 + 0.5 * z9
    exp = np.exp(blend - blend.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)
    pred = blend.argmax(axis=1)
    hit = pred == truth
    if hit.sum() != 402:
        raise ValueError(f"Expected 402/596 correct; observed {hit.sum()}/596")
    confusion = np.zeros((5, 5), dtype=int)
    np.add.at(confusion, (truth, pred), 1)
    print(f"Fold-0 accuracy {hit.sum()}/{len(hit)} ({hit.mean():.5f})")
    print(pd.DataFrame(confusion, index=LETTERS, columns=LETTERS).to_string())

    row_index = np.arange(len(hit))
    ordered_probs = np.sort(probs, axis=1)
    audit = pd.DataFrame({
        "id": fold_ids.to_numpy(),
        "answer": answers,
        "pred_27b": labels[z27.argmax(axis=1)],
        "pred_9b": labels[z9.argmax(axis=1)],
        "pred_blend": labels[pred],
        "prob_gt": probs[row_index, truth],
        "prob_pred": probs[row_index, pred],
        "margin": ordered_probs[:, -1] - ordered_probs[:, -2],
    })
    ranked = audit.sample(frac=1, random_state=42).sort_values("margin", kind="stable")
    missed = ranked.loc[~hit[ranked.index]]
    high = missed.loc[missed["margin"].gt(0.60)].sort_values(
        "margin", ascending=False, kind="stable"
    ).head(10)
    low = missed.loc[missed["margin"].lt(0.25)].head(10)
    print(f"Misses {len(missed)} | margin > 0.60: {missed['margin'].gt(0.60).sum()} "
          f"| margin < 0.25: {missed['margin'].lt(0.25).sum()}")
    if train is None:
        print(high[["id", "answer", "pred_27b", "pred_9b", "pred_blend", "margin"]].to_string(index=False))
        raise SystemExit("Full export requires train.csv or train.jsonl and training images.")

    audit["question"] = train["question_bn"] if "question_bn" in train else train["question"]
    audit[LETTERS] = pd.DataFrame([read_options(row) for _, row in train.iterrows()])
    for rank, index in enumerate(high.index, 1):
        row = audit.loc[index]
        print(f"\n{rank:02d} {row.id} | GT {row.answer} | 27B {row.pred_27b} | "
              f"9B {row.pred_9b} | blend {row.pred_blend} | margin {row.margin:.6f}")
        print(row.question)
        for letter in LETTERS:
            print(f"  {letter}. {row[letter]}")

    image_col = next(col for col in ("raw_image", "image", "image_path", "file_name")
                     if col in train)
    raw_paths = [Path(str(raw).replace("\\", "/").lstrip("/")) for raw in train[image_col]]
    wanted = {path.name for path in raw_paths}
    by_name = {}
    for path in WORK.rglob("*"):
        if path.name in wanted and path.is_file():
            by_name.setdefault(path.name, []).append(path)
    images = []
    for raw in raw_paths:
        direct = metadata[0].parent / raw
        candidates = [direct] if direct.is_file() else by_name.get(raw.name, [])
        if len(candidates) > 1:
            raise ValueError(f"Ambiguous training image for {raw}")
        images.append(candidates[0] if candidates else None)
    if len(high) != 10 or len(low) != 10:
        raise ValueError("Fewer than ten misses in a requested margin band")
    sample_indices = [*high.index, *low.index]
    if all(images[index] is not None for index in sample_indices):
        export_sample(audit, sample_indices, images)
    missing_count = images.count(None)
    sizes = []
    for path in images:
        if path is None:
            sizes.append((None, None))
            continue
        with Image.open(path) as image:
            sizes.append(image.size)
    audit["image_filename"] = [path.name for path in raw_paths]
    audit[["orig_w", "orig_h"]] = pd.DataFrame(sizes, dtype="Int64")
    for label, mask in (("Hits", hit), ("Misses", ~hit)):
        dimensions = audit.loc[mask, ["orig_w", "orig_h"]].dropna()
        w, h = dimensions.mean()
        large = dimensions.max(axis=1).gt(800)
        print(f"{label} ({len(dimensions)}/{mask.sum()} images) | {w:.2f} x {h:.2f} px | "
              f"max side > 800: {large.mean():.2%} ({large.sum()}/{len(large)})")

    columns = [
        "id", "image_filename", "orig_w", "orig_h", "question", *LETTERS, "answer",
        "pred_27b", "pred_9b", "pred_blend", "prob_gt", "prob_pred", "margin",
    ]
    csv_path = WORK / "fold0_misses.csv"
    audit.loc[missed.index, columns].sort_values("margin", ascending=False, kind="stable").to_csv(
        csv_path, index=False, encoding="utf-8-sig"
    )
    print(csv_path)
    if missing_count:
        raise SystemExit(f"Resolution coverage is incomplete. {missing_count} images are missing.")


if __name__ == "__main__":
    main()
