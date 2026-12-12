#!/usr/bin/env python3
"""
Onneshon — EasyOCR (bn + en) Cache Generator for Fold-0 (596 rows) & Test (3,947 rows)
Run on Kaggle (GPU P100/T4 ~10-15 min) or CPU with competition + locked-folds datasets attached.
Outputs:
  - /kaggle/working/ocr_cache_fold0.csv & .jsonl
  - /kaggle/working/ocr_cache_test.csv & .jsonl
"""

import ast
import hashlib
import json
import os
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    import easyocr  # noqa: F401
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "easyocr"])
    import easyocr  # noqa: F401

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile, ImageOps
from tqdm.auto import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

EXPECTED_FOLDS_SHA = "9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c"
MAX_SIDE = 1024
CKPT_EVERY = 250

INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")


def read_table(candidates, base_dir: Path) -> pd.DataFrame:
    for name in candidates:
        p = base_dir / name
        if p.exists():
            if p.suffix == ".jsonl":
                with open(p, "r", encoding="utf-8") as f:
                    return pd.DataFrame([json.loads(line) for line in f if line.strip()])
            if p.suffix == ".csv":
                return pd.read_csv(p)
            if p.suffix == ".json":
                return pd.read_json(p)
            if p.suffix == ".parquet":
                return pd.read_parquet(p)
    raise FileNotFoundError(f"None of {candidates} found in {base_dir}")


def resolve_image_path(row, comp_path: Path, split_hint: str) -> Path:
    raw = next(
        str(row[c]).lstrip("/")
        for c in ["raw_image", "image", "image_path", "file_name"]
        if c in row and pd.notna(row[c])
    )
    for p in [
        comp_path / raw,
        comp_path / f"{split_hint}_images" / Path(raw).name,
        comp_path / "images" / Path(raw).name,
    ]:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing image: {raw}")


def load_rgb_np(path: Path, max_side: int = MAX_SIDE) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return np.asarray(im)


def run_ocr_split(reader, df: pd.DataFrame, comp_dir: Path, split_hint: str, out_stem: str):
    ckpt_p = WORK_ROOT / f"ckpt_{out_stem}.jsonl"
    done = {}
    if ckpt_p.exists():
        with open(ckpt_p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done[str(rec["id"])] = rec
        print(f"[RESUME {out_stem}] Loaded {len(done)}/{len(df)} rows.", flush=True)

    t0 = time.perf_counter()
    buf = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=out_stem, mininterval=15.0):
        rid = str(row["id"])
        if rid in done:
            continue
        img_p = resolve_image_path(row, comp_dir, split_hint)
        img_np = load_rgb_np(img_p, MAX_SIDE)
        res = reader.readtext(img_np, detail=1, paragraph=False)
        texts = [unicodedata.normalize("NFC", str(t)).strip() for _, t, _ in res if str(t).strip()]
        confs = [float(c) for _, t, c in res if str(t).strip()]
        rec = {
            "id": rid,
            "ocr_text": " | ".join(texts),
            "n_lines": len(texts),
            "mean_conf": round(float(np.mean(confs)) if confs else 0.0, 4),
        }
        done[rid] = rec
        buf.append(rec)

        if len(buf) >= CKPT_EVERY:
            with open(ckpt_p, "a", encoding="utf-8") as f:
                for r in buf:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            buf.clear()

    if buf:
        with open(ckpt_p, "a", encoding="utf-8") as f:
            for r in buf:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ordered = [done[str(rid)] for rid in df["id"].astype(str).tolist()]
    out_df = pd.DataFrame(ordered)
    out_df.to_csv(WORK_ROOT / f"{out_stem}.csv", index=False)
    with open(WORK_ROOT / f"{out_stem}.jsonl", "w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dt = time.perf_counter() - t0
    non_empty = int((out_df["n_lines"] > 0).sum())
    print(f"[DONE {out_stem}] {len(out_df)} rows in {dt/60:.1f} min | non-empty OCR: {non_empty}/{len(out_df)}", flush=True)


def main():
    folds_csv = (sorted(INPUT_ROOT.rglob("folds.csv")) + sorted(INPUT_ROOT.rglob("train_folds.csv")))[0]
    sha = hashlib.sha256(folds_csv.read_bytes()).hexdigest()
    assert sha == EXPECTED_FOLDS_SHA, f"folds.csv SHA-256 mismatch: {sha}"

    comp_dir = [
        p.parent
        for p in list(INPUT_ROOT.rglob("train.csv")) + list(INPUT_ROOT.rglob("train.jsonl"))
        if "folds" not in p.parent.name.lower()
    ][0]
    folds_df = pd.read_csv(folds_csv)
    train_df = read_table(["train.jsonl", "train.csv"], comp_dir)
    test_df = read_table(["test.jsonl", "test.csv"], comp_dir)
    if "fold" not in train_df.columns:
        train_df = train_df.merge(folds_df[["id", "fold"]], on="id", how="inner", validate="one_to_one")
    fold0_df = train_df[train_df["fold"] == 0].reset_index(drop=True)

    sub_hits = sorted(INPUT_ROOT.rglob("sample_submission*.csv"))
    if sub_hits:
        sub_df = pd.read_csv(sub_hits[0])
        sub_ids = sub_df[sub_df.columns[0]].astype(str).tolist()
        test_df["_id_str"] = test_df["id"].astype(str)
        test_df = test_df.set_index("_id_str").loc[sub_ids].reset_index(drop=True)

    use_gpu = torch.cuda.is_available()
    print(f"[INIT] EasyOCR(['bn', 'en'], gpu={use_gpu}) | Fold-0={len(fold0_df)} | Test={len(test_df)}", flush=True)
    reader = easyocr.Reader(["bn", "en"], gpu=use_gpu)

    run_ocr_split(reader, fold0_df, comp_dir, "train", "ocr_cache_fold0")
    run_ocr_split(reader, test_df, comp_dir, "test", "ocr_cache_test")


if __name__ == "__main__":
    main()
