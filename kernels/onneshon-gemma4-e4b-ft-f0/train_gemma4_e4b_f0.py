#!/usr/bin/env python3
"""
Onneshon — Gemma 4 E4B Unsloth QLoRA Fold-0 Fine-Tuning + Dual-GPU 2x Cyclic TTA + 3-Model Centered Logit Ensemble
Competition: RUET CSE Fest 2k27 AI Datathon (Bangla 5-option VQA)

Architecture:
  1. Orchestrator (`--mode orchestrate`, default):
     - Installs/upgrades Unsloth + Transformers (>=5.5.0) + PEFT + BitsAndBytes cleanly with pip constraints
       preserving Kaggle's preinstalled PyTorch CUDA build.
     - Verifies folds.csv SHA-256 == 9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c
       and archived 9B + 27B Fold-0 benchmark == 0.67450 (402/596) before GPU training starts.
     - Spawns single-GPU training worker pinned to GPU 0 (`CUDA_VISIBLE_DEVICES=0`, `--mode train`).
     - Spawns 2 parallel TTA inference workers across GPU 0 (`--pass-id 0`, canonical [0,1,2,3,4])
       and GPU 1 (`--pass-id 1`, cyclic shift [2,3,4,0,1]), cutting 2x TTA wall-clock in half.
     - Runs 3-model row-centered logit ensemble grid search + 5-fold inner CV verification,
       exports all artifacts to `/kaggle/working/gemma4_e4b_ft_f0/`, and writes `/kaggle/working/submission.csv`.
"""

import argparse
import ast
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Keep Hugging Face cache in /tmp (~2.7 TB free) and out of /kaggle/working (20 GB cap)
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

EXPECTED_FOLDS_SHA = "9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c"
BENCHMARK_CV = 0.674496644295302  # 402 / 596 = 0.67450
BENCHMARK_CORRECT = 402

PRIMARY_MODEL_ID = "unsloth/gemma-4-E4B-it-unsloth-bnb-4bit"
FALLBACK_MODEL_ID = "unsloth/gemma-4-E4B-it"

LETTERS = ["A", "B", "C", "D", "E"]
PASS_PERMS = {
    0: [0, 1, 2, 3, 4],  # Canonical
    1: [2, 3, 4, 0, 1],  # Cyclic shift (+2 mod 5)
}

MAX_SIDE = 576
EPOCHS = 2
MICRO_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 8  # Effective batch size = 8
LR = 1.5e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 1.0
LABEL_SMOOTHING = 0.05
SEED = 42

INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")
OUT_DIR = WORK_ROOT / "gemma4_e4b_ft_f0"
CKPT_DIR = OUT_DIR / "checkpoints"
BEST_LORA_DIR = OUT_DIR / "best_lora"

SYSTEM_PROMPT = (
    "আপনি একজন দক্ষ বাংলা ভিজ্যুয়াল প্রশ্নোত্তর (VQA) বিশেষজ্ঞ। "
    "ছবিটি মনোযোগ দিয়ে দেখুন এবং প্রদত্ত পাঁচটি বিকল্প (A, B, C, D, E) থেকে "
    "সঠিক উত্তরটি বেছে নিন। শুধুমাত্র সঠিক বিকল্পের ইংরেজি অক্ষরটি (A, B, C, D অথবা E) লিখুন।"
)


def log(msg: str) -> None:
    print(msg, flush=True)


# ==============================================================================
# DEPENDENCY INSTALLATION (PRESERVING KAGGLE PYTORCH CUDA)
# ==============================================================================
def install_dependencies() -> None:
    t0 = time.perf_counter()
    log("=" * 72)
    log("[STEP 0] Installing Unsloth + Gemma 4 dependencies (preserving PyTorch CUDA)")
    log("=" * 72)

    pinned_lines = []
    for pkg in ["torch", "torchvision", "torchaudio", "triton", "numpy", "pillow"]:
        try:
            ver = importlib.metadata.version(pkg)
            pinned_lines.append(f"{pkg}=={ver}")
        except importlib.metadata.PackageNotFoundError:
            pass

    constraints_path = Path("/tmp/pip_constraints.txt")
    constraints_path.write_text("\n".join(pinned_lines) + "\n", encoding="utf-8")
    log(f"[PIP] Pinned base packages: {', '.join(pinned_lines)}")

    core_pkgs = [
        "transformers>=5.5.0,<=5.17.0",
        "accelerate>=1.4.0",
        "peft>=0.18.0",
        "bitsandbytes>=0.49.0",
        "trl>=0.18.2,<=1.15.0",
        "huggingface_hub>=0.34.0,<2.0.0",
        "cut_cross_entropy",
        "hf_transfer",
        "msgspec",
        "tyro",
        "einops",
        "sentencepiece>=0.2.0",
    ]
    cmd_core = [
        sys.executable, "-m", "pip", "install", "-q", "--upgrade",
        "-c", str(constraints_path),
        *core_pkgs,
    ]
    subprocess.check_call(cmd_core)

    # Optional torchao if compatible with preinstalled torch
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints_path), "torchao>=0.13.0"],
        check=False,
    )

    # Install unsloth & unsloth_zoo with --no-deps so xformers cannot overwrite Kaggle's torch
    cmd_unsloth = [
        sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--no-deps",
        "unsloth_zoo>=2026.12.0",
        "unsloth>=2026.12.0",
    ]
    subprocess.check_call(cmd_unsloth)

    for pkg in ["torch", "transformers", "unsloth", "unsloth_zoo", "peft", "bitsandbytes", "accelerate"]:
        try:
            log(f"  {pkg:15s}: {importlib.metadata.version(pkg)}")
        except Exception as e:
            log(f"  {pkg:15s}: <not found: {e}>")
    log(f"[PIP] Dependencies ready in {time.perf_counter() - t0:.1f}s")


# ==============================================================================
# DATA & INTEGRITY HELPERS
# ==============================================================================
def find_single_file(filename: str) -> Path:
    hits = sorted(INPUT_ROOT.rglob(filename))
    if not hits:
        raise FileNotFoundError(f"Could not find {filename} anywhere under {INPUT_ROOT}")
    return hits[0]


def read_table(candidates, base_dir: Path):
    import pandas as pd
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


def load_and_verify_data(verify_archives: bool = True):
    import numpy as np
    import pandas as pd

    folds_hits = sorted(INPUT_ROOT.rglob("folds.csv")) + sorted(INPUT_ROOT.rglob("train_folds.csv"))
    assert folds_hits, "Could not find folds.csv under /kaggle/input!"
    folds_csv = folds_hits[0]

    actual_sha = hashlib.sha256(folds_csv.read_bytes()).hexdigest()
    if actual_sha != EXPECTED_FOLDS_SHA:
        raise RuntimeError(
            f"ABORT: folds.csv SHA-256 mismatch!\n"
            f"  Expected: {EXPECTED_FOLDS_SHA}\n"
            f"  Actual  : {actual_sha}"
        )
    log(f"[OK] Mandatory Fold Integrity Check PASSED: SHA-256 = {actual_sha}")

    comp_path = find_single_file("sample_submission.csv").parent
    folds_df = pd.read_csv(folds_csv)
    assert len(folds_df) == 2976, f"Expected 2976 rows in folds.csv, got {len(folds_df)}"

    if "question_bn" not in folds_df.columns:
        raw_train = read_table(["train.jsonl", "train.csv", "train.json", "train.parquet"], comp_path)
        train_df = raw_train.merge(folds_df[["id", "fold"]], on="id", how="inner")
    else:
        train_df = folds_df.copy()

    assert len(train_df) == 2976, f"Expected 2976 merged train rows, got {len(train_df)}"
    train_ft_df = train_df[train_df["fold"] != 0].reset_index(drop=True)
    fold0_df = train_df[train_df["fold"] == 0].reset_index(drop=True)
    assert len(train_ft_df) == 2380, f"Expected 2380 train (fold != 0) rows, got {len(train_ft_df)}"
    assert len(fold0_df) == 596, f"Expected 596 val (fold == 0) rows, got {len(fold0_df)}"

    sample_sub = pd.read_csv(comp_path / "sample_submission.csv")
    id_col, target_col = sample_sub.columns[0], sample_sub.columns[1]
    raw_test = read_table(["test.jsonl", "test.csv", "test.json", "test.parquet"], comp_path)
    test_df = sample_sub[[id_col]].merge(raw_test, left_on=id_col, right_on="id", how="left")
    assert len(test_df) == 3947 and len(sample_sub) == 3947, f"Expected 3947 test rows, got {len(test_df)}"
    assert test_df["question_bn"].notna().all(), "Missing test rows after merging with sample_submission.csv!"

    archives = {}
    if verify_archives:
        oof_9b_path = find_single_file("oof_qwen9b_zs_logits.npy")
        test_9b_path = find_single_file("test_qwen9b_zs_logits.npy")
        oof_27b_path = find_single_file("oof_qwen38_27b_zs_logits.npy")
        test_27b_path = find_single_file("test_qwen38_27b_zs_logits.npy")

        oof_9b = np.load(oof_9b_path).astype(np.float32)
        test_9b = np.load(test_9b_path).astype(np.float32)
        oof_27b = np.load(oof_27b_path).astype(np.float32)
        test_27b = np.load(test_27b_path).astype(np.float32)

        assert oof_9b.shape == (596, 5) and oof_27b.shape == (596, 5), "OOF logit shape mismatch!"
        assert test_9b.shape == (3947, 5) and test_27b.shape == (3947, 5), "Test logit shape mismatch!"
        assert np.isfinite(oof_9b).all() and np.isfinite(oof_27b).all(), "Non-finite archived OOF logits!"
        assert np.isfinite(test_9b).all() and np.isfinite(test_27b).all(), "Non-finite archived test logits!"

        # Cross-check Fold-0 ID alignment against archived OOF prediction CSVs
        for csv_name in ["oof_qwen9b_zs_preds.csv", "oof_qwen38_27b_zs_preds.csv"]:
            hits = sorted(INPUT_ROOT.rglob(csv_name))
            if hits:
                arch_df = pd.read_csv(hits[0])
                assert (arch_df["id"].astype(str).values == fold0_df["id"].astype(str).values).all(), (
                    f"Fold-0 ID order mismatch with {csv_name}!"
                )

        y_true = np.array([LETTERS.index(str(a).strip().upper()) for a in fold0_df["answer"]])
        oof_9b_c = oof_9b - oof_9b.mean(axis=1, keepdims=True)
        oof_27b_c = oof_27b - oof_27b.mean(axis=1, keepdims=True)
        acc_9b = float((oof_9b_c.argmax(1) == y_true).mean())
        acc_27b = float((oof_27b_c.argmax(1) == y_true).mean())
        blend_50_50 = 0.5 * oof_27b_c + 0.5 * oof_9b_c
        correct_base = int((blend_50_50.argmax(1) == y_true).sum())
        acc_base = correct_base / len(y_true)

        log(
            f"[OK] Archived Benchmarks Verified on Fold-0 (596 rows):\n"
            f"     Qwen3.5-9B ZS        : {acc_9b:.5f} ({int((oof_9b_c.argmax(1) == y_true).sum())}/596)\n"
            f"     Qwen3.8-27B 4-bit ZS : {acc_27b:.5f} ({int((oof_27b_c.argmax(1) == y_true).sum())}/596)\n"
            f"     50/50 Centered Blend : {acc_base:.5f} ({correct_base}/596)"
        )
        assert correct_base == BENCHMARK_CORRECT, (
            f"Expected baseline 402/596 (0.67450), got {correct_base}/596 ({acc_base:.5f})"
        )
        archives = {
            "oof_9b": oof_9b,
            "test_9b": test_9b,
            "oof_27b": oof_27b,
            "test_27b": test_27b,
        }

    return {
        "folds_csv": folds_csv,
        "folds_sha": actual_sha,
        "comp_path": comp_path,
        "train_ft_df": train_ft_df,
        "fold0_df": fold0_df,
        "test_df": test_df,
        "sample_sub": sample_sub,
        "id_col": id_col,
        "target_col": target_col,
        "archives": archives,
    }


def clean_text(s) -> str:
    s = unicodedata.normalize("NFC", str(s))
    return " ".join(s.replace("\u200b", "").replace("\ufeff", "").split()).strip()


def parse_options_list(row) -> list:
    import numpy as np
    for col in ["options_bn", "options"]:
        if col in row:
            val = row[col]
            if val is None or (isinstance(val, float) and math.isnan(val)):
                continue
            if isinstance(val, str):
                try:
                    val = json.loads(val)
                except Exception:
                    val = ast.literal_eval(val)
            if isinstance(val, dict):
                return [clean_text(val[k]) for k in LETTERS]
            if isinstance(val, (list, tuple, np.ndarray)) and len(val) == 5:
                return [clean_text(val[i]) for i in range(5)]
    for prefix in ["option_", "opt_", ""]:
        cols = [f"{prefix}{k.lower()}" for k in LETTERS]
        if all(c in row for c in cols):
            return [clean_text(row[cols[i]]) for i in range(5)]
    raise ValueError(f"Could not parse 5 options from columns: {list(row.index)}")


def resolve_image_path(row, comp_path: Path, split_hint: str) -> Path:
    import pandas as pd
    raw = None
    for col in ["raw_image", "image", "image_path", "file_name"]:
        if col in row and pd.notna(row[col]):
            raw = str(row[col]).lstrip("/")
            break
    assert raw is not None, f"No image column found in row: {list(row.index)}"
    for p in [
        comp_path / raw,
        comp_path / f"{split_hint}_images" / Path(raw).name,
        comp_path / "images" / Path(raw).name,
    ]:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing image: {raw}")


def load_rgb_image(path: Path, max_side: int = MAX_SIDE):
    from PIL import Image, ImageFile, ImageOps
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return im.copy()


def build_prompt_text(processor, question: str, ordered_options: list, tail_suffix: str = "") -> str:
    opt_block = "\n".join([f"{LETTERS[i]}. {ordered_options[i]}" for i in range(5)])
    user_text = (
        f"প্রশ্ন: {question}\n\n"
        f"বিকল্পসমূহ:\n{opt_block}\n\n"
        f"সঠিক উত্তর (শুধুমাত্র A, B, C, D অথবা E):"
    )
    # Modality order: ALWAYS image BEFORE text
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_text},
            ],
        },
    ]
    rendered = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return rendered + tail_suffix


def enforce_turing_fp16(model) -> tuple:
    """Ensure zero bfloat16 weights/buffers/4-bit compute_dtypes remain on Turing T4."""
    import torch
    n_4bit = 0
    n_bf16_cast = 0
    for _, m in model.named_modules():
        if hasattr(m, "compute_dtype"):
            m.compute_dtype = torch.float16
            n_4bit += 1
        qs = getattr(m, "quant_state", None)
        if qs is not None and getattr(qs, "dtype", None) == torch.bfloat16:
            qs.dtype = torch.float16

    for _, p in model.named_parameters():
        if p.is_floating_point() and p.dtype == torch.bfloat16:
            p.data = p.data.to(torch.float16)
            n_bf16_cast += 1

    for _, b in model.named_buffers():
        if b.is_floating_point() and b.dtype == torch.bfloat16:
            b.data = b.data.to(torch.float16)
            n_bf16_cast += 1

    rem_bf16 = sum(
        1 for p in model.parameters() if p.device.type == "cuda" and p.dtype == torch.bfloat16
    )
    assert rem_bf16 == 0, f"Found {rem_bf16} remaining bfloat16 parameters on CUDA!"
    return n_4bit, n_bf16_cast


def encode_inputs(processor, prompts: list, images: list, device, add_special_tokens: bool):
    import torch
    kwargs = {"text": prompts, "images": images, "return_tensors": "pt", "padding": True}
    try:
        batch = processor(**kwargs, add_special_tokens=add_special_tokens)
    except TypeError:
        batch = processor(**kwargs)
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            if v.is_floating_point() and v.dtype == torch.bfloat16:
                v = v.to(device=device, dtype=torch.float16)
            elif v.is_floating_point() and k == "pixel_values":
                v = v.to(device=device, dtype=torch.float16)
            else:
                v = v.to(device=device)
        out[k] = v
    return out


def prefetch_iter(fn, n_items: int, max_workers: int = 2, prefetch: int = 6):
    """GIL-releasing threaded prefetcher (avoids os.fork() & /dev/shm issues after CUDA init)."""
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        q = deque()
        nxt = min(n_items, prefetch)
        for i in range(nxt):
            q.append(pool.submit(fn, i))
        while q:
            fut = q.popleft()
            if nxt < n_items:
                q.append(pool.submit(fn, nxt))
                nxt += 1
            yield fut.result()


def extract_last_token_logits(model, inputs: dict, use_logits_to_keep: bool):
    """Extract last non-padding token full-vocab logits of shape (B, V) in FP32."""
    import torch
    attn = inputs.get("attention_mask", None)
    all_end_unpadded = attn is None or bool((attn[:, -1] == 1).all().item())

    if use_logits_to_keep and all_end_unpadded:
        outputs = model(**inputs, use_cache=False, logits_to_keep=1)
    else:
        outputs = model(**inputs, use_cache=False)

    logits = outputs.logits  # (B, L_out, V)
    if logits.shape[1] == 1 or all_end_unpadded:
        return logits[:, -1, :].float()

    # Right-padded batch: find last non-padding index per sequence
    rev_first = torch.argmax(attn.to(torch.int64).flip(dims=[1]), dim=1)
    last_idx = (attn.shape[1] - 1) - rev_first
    batch_idx = torch.arange(logits.shape[0], device=logits.device)
    return logits[batch_idx, last_idx, :].float()


# ==============================================================================
# WORKER 1: TRAINING ON GPU 0 (`--mode train`)
# ==============================================================================
def run_training_worker() -> None:
    # Unsloth must be imported before transformers/peft for full kernel patching
    import unsloth  # noqa: F401
    from unsloth import FastVisionModel

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoProcessor

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    assert torch.cuda.is_available(), "CUDA is not available in training worker!"
    n_vis_gpus = torch.cuda.device_count()
    props = torch.cuda.get_device_properties(0)
    log("=" * 72)
    log(f"[TRAIN WORKER] Visible GPUs: {n_vis_gpus} (pinned to GPU 0) | {props.name} | {props.total_memory / 1e9:.2f} GB")
    log(f"[DISK] /tmp free: {shutil.disk_usage('/tmp').free / 1e9:.1f} GB | /kaggle/working free: {shutil.disk_usage('/kaggle/working').free / 1e9:.1f} GB")
    log("=" * 72)

    data = load_and_verify_data(verify_archives=True)
    comp_path = data["comp_path"]
    train_ft_df = data["train_ft_df"]
    fold0_df = data["fold0_df"]

    # 1. Load Gemma 4 E4B in 4-bit QLoRA pinned to cuda:0 in FP16
    t_load = time.perf_counter()
    loaded_model_id = None
    model, processor = None, None
    for candidate_id in [PRIMARY_MODEL_ID, FALLBACK_MODEL_ID]:
        try:
            log(f"[MODEL] Loading {candidate_id} on cuda:0 (4-bit, FP16, Unsloth grad checkpointing)...")
            model, processor = FastVisionModel.from_pretrained(
                candidate_id,
                dtype=torch.float16,
                load_in_4bit=True,
                use_gradient_checkpointing="unsloth",
                device_map={"": 0},
            )
            loaded_model_id = candidate_id
            break
        except Exception as e:
            log(f"[WARN] Failed loading {candidate_id}: {e}")
            if candidate_id == FALLBACK_MODEL_ID:
                raise

    if not hasattr(processor, "image_processor"):
        log("[INFO] Loading AutoProcessor explicitly to ensure image_processor is attached...")
        processor = AutoProcessor.from_pretrained(loaded_model_id)

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        random_state=SEED,
    )

    n_4bit, n_bf16_cast = enforce_turing_fp16(model)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    lora_dtypes = sorted({str(p.dtype) for p in trainable_params})
    log(
        f"[OK] Loaded {loaded_model_id} in {time.perf_counter() - t_load:.1f}s | "
        f"4-bit linears={n_4bit} | bf16->fp16 casts={n_bf16_cast}\n"
        f"     Trainable LoRA params: {n_trainable:,} / {n_total:,} ({100.0 * n_trainable / n_total:.3f}%) | "
        f"LoRA dtypes={lora_dtypes} | GPU0 VRAM={torch.cuda.memory_allocated(0) / 1e9:.2f} GB"
    )

    device = torch.device("cuda:0")
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    # 2. Mandatory Pre-Training Sanity Gate
    log("\n" + "=" * 72)
    log("[SANITY GATE] Token IDs, Prompt Formatting, Thinking Tag Check & Gradient Flow")
    log("=" * 72)

    letter_ids = []
    letter_id_map = {}
    for letter in LETTERS:
        enc = tokenizer.encode(letter, add_special_tokens=False)
        assert len(enc) == 1, f"Token '{letter}' did not map to a single token ID! Got: {enc}"
        letter_ids.append(enc[0])
        letter_id_map[letter] = enc[0]
    letter_ids_t = torch.tensor(letter_ids, dtype=torch.long, device=device)
    log(f"[SANITY 1] Verified single-token letter IDs: {letter_id_map}")

    # Check duplicate BOS behavior
    row0 = fold0_df.iloc[0]
    img0 = load_rgb_image(resolve_image_path(row0, comp_path, "train"))
    opts0 = parse_options_list(row0)
    q0 = clean_text(row0["question_bn"])
    tail_suffix = ""

    raw_prompt0 = build_prompt_text(processor, q0, opts0, tail_suffix=tail_suffix)
    add_special_tokens = True
    test_inp0 = encode_inputs(processor, [raw_prompt0], [img0], device, add_special_tokens=True)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is not None and test_inp0["input_ids"].shape[1] >= 2:
        if int(test_inp0["input_ids"][0, 0]) == bos_id and int(test_inp0["input_ids"][0, 1]) == bos_id:
            add_special_tokens = False
            test_inp0 = encode_inputs(processor, [raw_prompt0], [img0], device, add_special_tokens=False)
            log("[SANITY 2] Detected duplicate <bos> with add_special_tokens=True -> switched to add_special_tokens=False")
    log(f"[SANITY 2] Fold-0 #0 first 6 input_ids: {test_inp0['input_ids'][0, :6].tolist()} (seq_len={test_inp0['input_ids'].shape[1]})")
    log(f"[SANITY 2] Final 160 chars of Fold-0 #0 prompt:\n  {repr(raw_prompt0[-160:])}")

    # Test whether logits_to_keep=1 is supported and matches full forward
    FastVisionModel.for_inference(model)
    model.eval()
    use_logits_to_keep = False
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        full_l0 = extract_last_token_logits(model, test_inp0, use_logits_to_keep=False)
        try:
            keep_l0 = extract_last_token_logits(model, test_inp0, use_logits_to_keep=True)
            diff_keep = float((full_l0[:, letter_ids_t] - keep_l0[:, letter_ids_t]).abs().max().item())
            if diff_keep < 5e-2:
                use_logits_to_keep = True
                log(f"[SANITY 2b] logits_to_keep=1 verified (max diff={diff_keep:.5f}) -> enabled for 262K lm_head VRAM savings!")
        except Exception as e:
            log(f"[SANITY 2b] logits_to_keep=1 unavailable ({e}); using standard forward.")

    def run_5sample_zs_check(cur_suffix: str) -> int:
        hits_in_top2 = 0
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            for idx in range(5):
                r = fold0_df.iloc[idx]
                im = load_rgb_image(resolve_image_path(r, comp_path, "train"))
                pr = build_prompt_text(processor, clean_text(r["question_bn"]), parse_options_list(r), tail_suffix=cur_suffix)
                inp = encode_inputs(processor, [pr], [im], device, add_special_tokens=add_special_tokens)
                last_l = extract_last_token_logits(model, inp, use_logits_to_keep=use_logits_to_keep)[0]
                top5_v, top5_i = torch.topk(last_l, 5)
                top5_strs = [tokenizer.decode([tid.item()]) for tid in top5_i]
                top5_disp = [(repr(s), round(v.item(), 2)) for s, v in zip(top5_strs, top5_v)]
                if any(s.strip() in LETTERS for s in top5_strs[:2]):
                    hits_in_top2 += 1
                opt_l = last_l[letter_ids_t]
                pred = LETTERS[int(opt_l.argmax().item())]
                gt = str(r["answer"]).strip().upper()
                log(f"  [ZS #{idx}] Pred={pred} (GT={gt}) | Top-5={top5_disp}")
        return hits_in_top2

    log("[SANITY 3] Running 5-sample zero-shot forward pass on Fold-0:")
    top2_hits = run_5sample_zs_check(tail_suffix)

    if top2_hits < 3:
        log(f"[SANITY 3] Only {top2_hits}/5 samples had A-E in Top-2! Checking for unexpected thinking/prefix tokens...")
        adopted = False
        for cand_suffix in ["<|channel>thought\n<channel|>", "<|channel>thought\n\n<channel|>", "<|channel>thought\n<channel|>\n"]:
            log(f"  Testing suffix: {repr(cand_suffix)}")
            cand_hits = run_5sample_zs_check(cand_suffix)
            if cand_hits >= 4:
                tail_suffix = cand_suffix
                adopted = True
                break
        if not adopted:
            try:
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                    gen_ids = model.generate(**test_inp0, max_new_tokens=16, do_sample=False)
                new_ids = gen_ids[0, test_inp0["input_ids"].shape[1]:]
                gen_str = tokenizer.decode(new_ids, skip_special_tokens=False)
                log(f"  [SANITY 3] Greedy generated continuation on sample #0: {repr(gen_str)}")
                for idx_ch, ch in enumerate(gen_str):
                    if ch in LETTERS and idx_ch > 0:
                        cand_gen_prefix = gen_str[:idx_ch]
                        log(f"  Testing auto-extracted prefix: {repr(cand_gen_prefix)}")
                        if run_5sample_zs_check(cand_gen_prefix) > top2_hits:
                            tail_suffix = cand_gen_prefix
                        break
            except Exception as e:
                log(f"  [SANITY 3] Greedy inspect skipped: {e}")
        if tail_suffix:
            raw_prompt0 = build_prompt_text(processor, q0, opts0, tail_suffix=tail_suffix)
            log(f"[SANITY 3] Adopted tail_suffix={repr(tail_suffix)}!")
            log(f"[SANITY 3] Adjusted final 160 chars:\n  {repr(raw_prompt0[-160:])}")

    # Verify gradient flow in training mode before Step 0
    FastVisionModel.for_training(model)
    model.train()

    # Check if trainable params need FP32 cast for GradScaler or if FP32 master / GradScaler works cleanly
    use_grad_scaler = all(p.dtype == torch.float32 for p in trainable_params)
    if not use_grad_scaler:
        # Test casting trainable LoRA params to FP32 under autocast(float16) so GradScaler prevents FP16 underflow
        orig_dtypes = [p.dtype for p in trainable_params]
        for p in trainable_params:
            p.data = p.data.float()
        try:
            test_inp_grad = encode_inputs(processor, [raw_prompt0], [img0], device, add_special_tokens=add_special_tokens)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                gl = extract_last_token_logits(model, test_inp_grad, use_logits_to_keep=use_logits_to_keep)
                g_loss = F.cross_entropy(gl[:, letter_ids_t], torch.tensor([0], device=device), label_smoothing=LABEL_SMOOTHING)
            g_loss.backward()
            grad_sum = sum(float(p.grad.abs().sum().item()) for p in trainable_params if p.grad is not None)
            assert grad_sum > 0 and math.isfinite(grad_sum), f"Invalid grad_sum={grad_sum}"
            use_grad_scaler = True
            model.zero_grad(set_to_none=True)
            log(f"[SANITY 4] FP32 LoRA master weights + autocast(FP16) + GradScaler verified! (test grad_sum={grad_sum:.4f})")
        except Exception as e:
            log(f"[SANITY 4] Reverting LoRA weights to native FP16 ({e}); verifying direct backward...")
            model.zero_grad(set_to_none=True)
            for p, od in zip(trainable_params, orig_dtypes):
                p.data = p.data.to(od)
            use_grad_scaler = False

    if not use_grad_scaler:
        test_inp_grad = encode_inputs(processor, [raw_prompt0], [img0], device, add_special_tokens=add_special_tokens)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            gl = extract_last_token_logits(model, test_inp_grad, use_logits_to_keep=use_logits_to_keep)
            if not gl.requires_grad and use_logits_to_keep:
                use_logits_to_keep = False
                gl = extract_last_token_logits(model, test_inp_grad, use_logits_to_keep=False)
            g_loss = F.cross_entropy(gl[:, letter_ids_t], torch.tensor([0], device=device), label_smoothing=LABEL_SMOOTHING)
        g_loss.backward()
        grad_sum = sum(float(p.grad.abs().sum().item()) for p in trainable_params if p.grad is not None)
        assert grad_sum > 0 and math.isfinite(grad_sum), f"Zero/NaN LoRA gradients in Sanity Gate! grad_sum={grad_sum}"
        model.zero_grad(set_to_none=True)
        log(f"[SANITY 4] Native FP16 LoRA backward verified! (test grad_sum={grad_sum:.4f})")

    del test_inp0
    gc.collect()
    torch.cuda.empty_cache()

    prompt_cfg = {
        "loaded_model_id": loaded_model_id,
        "tail_suffix": tail_suffix,
        "add_special_tokens": add_special_tokens,
        "use_logits_to_keep": use_logits_to_keep,
        "letter_id_map": letter_id_map,
        "max_side": MAX_SIDE,
    }
    (OUT_DIR / "prompt_config.json").write_text(json.dumps(prompt_cfg, indent=2), encoding="utf-8")

    # 3. Prepare Pre-parsed Metadata & Async CPU DataLoader
    def build_records(df, split_hint: str, has_answer: bool):
        recs = []
        for i in range(len(df)):
            r = df.iloc[i]
            recs.append({
                "id": str(r["id"]),
                "img_path": resolve_image_path(r, comp_path, split_hint),
                "question": clean_text(r["question_bn"]),
                "options": parse_options_list(r),
                "answer_idx": LETTERS.index(str(r["answer"]).strip().upper()) if has_answer else -1,
            })
        return recs

    train_records = build_records(train_ft_df, "train", has_answer=True)
    val_records = build_records(fold0_df, "train", has_answer=True)
    y_val_true = np.array([r["answer_idx"] for r in val_records], dtype=np.int64)

    def prep_train_item(records_list: list, epoch_seed: int, idx: int):
        rec = records_list[idx]
        rng = np.random.default_rng(epoch_seed * 100_003 + idx)
        perm = rng.permutation(5).tolist()
        perm_opts = [rec["options"][p] for p in perm]
        y_perm = perm.index(rec["answer_idx"])
        img = load_rgb_image(rec["img_path"], MAX_SIDE)
        prompt = build_prompt_text(processor, rec["question"], perm_opts, tail_suffix=tail_suffix)
        return prompt, img, y_perm

    def prep_val_item(idx: int):
        rec = val_records[idx]
        img = load_rgb_image(rec["img_path"], MAX_SIDE)
        prompt = build_prompt_text(processor, rec["question"], rec["options"], tail_suffix=tail_suffix)
        return idx, prompt, img

    @torch.inference_mode()
    def evaluate_fold0_canonical(tag: str):
        FastVisionModel.for_inference(model)
        model.eval()
        oof_logits = np.zeros((len(val_records), 5), dtype=np.float32)
        t_ev = time.perf_counter()
        for idx, prompt, img in prefetch_iter(prep_val_item, len(val_records), max_workers=2, prefetch=6):
            inp = encode_inputs(processor, [prompt], [img], device, add_special_tokens=add_special_tokens)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                last_l = extract_last_token_logits(model, inp, use_logits_to_keep=use_logits_to_keep)[0]
            opt_l = last_l[letter_ids_t]
            if not torch.isfinite(opt_l).all():
                opt_l = torch.nan_to_num(opt_l, nan=-1e4, posinf=1e4, neginf=-1e4)
            oof_logits[idx] = opt_l.detach().cpu().numpy()

        val_loss = float(
            F.cross_entropy(
                torch.from_numpy(oof_logits),
                torch.from_numpy(y_val_true),
            ).item()
        )
        preds_idx = oof_logits.argmax(axis=1)
        correct = int((preds_idx == y_val_true).sum())
        acc = correct / len(y_val_true)
        pred_letters = [LETTERS[i] for i in preds_idx]
        pred_dist = pd.Series(pred_letters).value_counts().reindex(LETTERS, fill_value=0).to_dict()
        ev_sec = time.perf_counter() - t_ev
        log(
            f"  [EVAL @ {tag}] Fold-0 Acc = {acc:.5f} ({correct}/596) | "
            f"Val CE = {val_loss:.4f} | Time = {ev_sec:.1f}s ({ev_sec / len(val_records):.3f}s/row) | "
            f"pred_dist = {pred_dist}"
        )
        FastVisionModel.for_training(model)
        model.train()
        return acc, correct, val_loss, pred_dist, oof_logits

    # 4. Optimizer (8-bit AdamW if available) + Cosine Schedule with 5% Warmup
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
        opt_name = "AdamW8bit"
    except Exception:
        optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
        opt_name = "torch.optim.AdamW"

    steps_per_epoch = math.ceil(len(train_records) / (MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS))
    total_opt_steps = steps_per_epoch * EPOCHS
    warmup_steps = max(1, int(round(WARMUP_RATIO * total_opt_steps)))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    log("\n" + "=" * 72)
    log(
        f"[TRAIN] Starting {EPOCHS}-Epoch Anti-Bias 5-Way Logit QLoRA Fine-Tuning\n"
        f"        Train rows={len(train_records)} | Val rows={len(val_records)} | "
        f"Eff BS={MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS} | Opt steps/epoch={steps_per_epoch} | Total steps={total_opt_steps}\n"
        f"        Optimizer={opt_name} (lr={LR}, wd={WEIGHT_DECAY}, warmup={warmup_steps} steps, cosine, smooth={LABEL_SMOOTHING})"
    )
    log("=" * 72)

    best_acc = -1.0
    best_val_loss = float("inf")
    best_tag = "none"
    history = []

    def maybe_save_best(tag: str, train_loss_avg: float, acc: float, correct: int, val_loss: float, pred_dist: dict, oof_logits):
        nonlocal best_acc, best_val_loss, best_tag
        improved = (acc > best_acc + 1e-9) or (abs(acc - best_acc) <= 1e-9 and val_loss < best_val_loss)
        history.append({
            "tag": tag,
            "train_loss": round(train_loss_avg, 5),
            "fold0_acc": round(acc, 5),
            "fold0_correct": correct,
            "fold0_val_ce": round(val_loss, 5),
            "pred_dist": pred_dist,
            "is_best": bool(improved),
        })
        if improved:
            best_acc = acc
            best_val_loss = val_loss
            best_tag = tag
            if BEST_LORA_DIR.exists():
                shutil.rmtree(BEST_LORA_DIR)
            BEST_LORA_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(BEST_LORA_DIR))
            processor.save_pretrained(str(BEST_LORA_DIR))
            np.save(OUT_DIR / "oof_train_best_canonical_check.npy", oof_logits)
            log(f"  [NEW BEST @ {tag}] Saved LoRA adapter -> {BEST_LORA_DIR} (Acc={acc:.5f}, {correct}/596, CE={val_loss:.4f})")

    global_opt_step = 0
    t_train_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        t_ep = time.perf_counter()
        rng_order = np.random.default_rng(SEED + epoch * 997)
        shuffled_indices = rng_order.permutation(len(train_records)).tolist()
        shuffled_records = [train_records[i] for i in shuffled_indices]

        ep_seed = SEED + epoch * 31
        train_stream = prefetch_iter(
            lambda idx: prep_train_item(shuffled_records, ep_seed, idx),
            len(shuffled_records),
            max_workers=2,
            prefetch=6,
        )

        FastVisionModel.for_training(model)
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        running_count = 0
        window_loss = 0.0
        window_count = 0
        mid_sample_trigger = len(train_records) // 2
        mid_evaluated = False

        for sample_idx, (prompt, img, y_perm) in enumerate(train_stream, start=1):
            inp = encode_inputs(processor, [prompt], [img], device, add_special_tokens=add_special_tokens)
            target_t = torch.tensor([y_perm], dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                last_l = extract_last_token_logits(model, inp, use_logits_to_keep=use_logits_to_keep)
                logits_5 = last_l[:, letter_ids_t]  # (1, 5) FP32
                raw_loss = F.cross_entropy(logits_5, target_t, label_smoothing=LABEL_SMOOTHING)
                scaled_loss = raw_loss / GRAD_ACCUM_STEPS

            if math.isfinite(raw_loss.item()):
                if use_grad_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                running_loss += raw_loss.item()
                running_count += 1
                window_loss += raw_loss.item()
                window_count += 1
            else:
                log(f"  [WARN] Non-finite loss at epoch={epoch} sample={sample_idx}; skipping micro-step.")

            is_step_boundary = (sample_idx % GRAD_ACCUM_STEPS == 0) or (sample_idx == len(train_records))
            if is_step_boundary:
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, MAX_GRAD_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, MAX_GRAD_NORM)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_opt_step += 1

                if global_opt_step % 25 == 0 or sample_idx == len(train_records):
                    cur_lr = scheduler.get_last_lr()[0]
                    avg_w = window_loss / max(1, window_count)
                    elapsed_m = (time.perf_counter() - t_train_start) / 60.0
                    vram_gb = torch.cuda.max_memory_allocated(0) / 1e9
                    log(
                        f"  [Ep {epoch}/{EPOCHS} | sample {sample_idx:4d}/{len(train_records)} | "
                        f"step {global_opt_step:3d}/{total_opt_steps}] "
                        f"loss={avg_w:.4f} | lr={cur_lr:.2e} | peak_VRAM={vram_gb:.2f}GB | elapsed={elapsed_m:.1f}m"
                    )
                    window_loss, window_count = 0.0, 0

            # Mid-epoch (0.5-epoch) evaluation checkpoint
            if (not mid_evaluated) and sample_idx >= mid_sample_trigger and is_step_boundary:
                mid_evaluated = True
                tag = f"epoch_{epoch - 0.5:.1f}"
                acc, correct, val_loss, pred_dist, oof_logits = evaluate_fold0_canonical(tag)
                maybe_save_best(tag, running_loss / max(1, running_count), acc, correct, val_loss, pred_dist, oof_logits)

            del inp

        ep_train_loss = running_loss / max(1, running_count)
        ep_min = (time.perf_counter() - t_ep) / 60.0
        log(f"[EPOCH {epoch} COMPLETE] Train Loss = {ep_train_loss:.4f} | Epoch Time = {ep_min:.1f} min")

        tag = f"epoch_{epoch:.1f}"
        acc, correct, val_loss, pred_dist, oof_logits = evaluate_fold0_canonical(tag)
        maybe_save_best(tag, ep_train_loss, acc, correct, val_loss, pred_dist, oof_logits)
        torch.cuda.empty_cache()

    train_summary = {
        "loaded_model_id": loaded_model_id,
        "epochs": EPOCHS,
        "effective_batch_size": MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "label_smoothing": LABEL_SMOOTHING,
        "best_tag": best_tag,
        "best_canonical_fold0_acc": round(best_acc, 5),
        "best_canonical_fold0_correct": int(round(best_acc * 596)),
        "best_canonical_fold0_val_ce": round(best_val_loss, 5),
        "total_train_minutes": round((time.perf_counter() - t_train_start) / 60.0, 2),
        "history": history,
    }
    (OUT_DIR / "train_history.json").write_text(json.dumps(train_summary, indent=2), encoding="utf-8")
    log(f"\n[TRAIN DONE] Best checkpoint: {best_tag} -> Fold-0 Canonical Acc = {best_acc:.5f} ({int(round(best_acc * 596))}/596)")


# ==============================================================================
# WORKER 2: SINGLE-PASS TTA INFERENCE WORKER (`--mode infer --pass-id {0,1}`)
# ==============================================================================
def run_inference_worker(pass_id: int) -> None:
    import unsloth  # noqa: F401
    from unsloth import FastVisionModel

    import numpy as np
    import torch
    from peft import PeftModel
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoProcessor

    assert pass_id in PASS_PERMS, f"Invalid pass_id={pass_id}"
    perm = PASS_PERMS[pass_id]
    inv_perm = np.argsort(perm).tolist()  # Un-permutes displayed [A..E] back to canonical [A..E]

    prompt_cfg = json.loads((OUT_DIR / "prompt_config.json").read_text(encoding="utf-8"))
    loaded_model_id = prompt_cfg["loaded_model_id"]
    tail_suffix = prompt_cfg["tail_suffix"]
    add_special_tokens = bool(prompt_cfg["add_special_tokens"])
    use_logits_to_keep = bool(prompt_cfg["use_logits_to_keep"])
    letter_ids = [int(prompt_cfg["letter_id_map"][k]) for k in LETTERS]

    device = torch.device("cuda:0")  # CUDA_VISIBLE_DEVICES isolates assigned physical GPU as cuda:0
    props = torch.cuda.get_device_properties(0)
    log(f"[INFER PASS {pass_id}] GPU={props.name} ({props.total_memory / 1e9:.1f} GB) | perm={perm} | inv_perm={inv_perm}")

    data = load_and_verify_data(verify_archives=False)
    comp_path = data["comp_path"]
    fold0_df = data["fold0_df"]
    test_df = data["test_df"]

    t0 = time.perf_counter()
    try:
        model, processor = FastVisionModel.from_pretrained(
            str(BEST_LORA_DIR),
            dtype=torch.float16,
            load_in_4bit=True,
            device_map={"": 0},
        )
    except Exception as e:
        log(f"[INFER PASS {pass_id}] Direct adapter load fallback ({e}) -> loading base + PeftModel...")
        base_model, processor = FastVisionModel.from_pretrained(
            loaded_model_id,
            dtype=torch.float16,
            load_in_4bit=True,
            device_map={"": 0},
        )
        model = PeftModel.from_pretrained(base_model, str(BEST_LORA_DIR))

    if not hasattr(processor, "image_processor"):
        processor = AutoProcessor.from_pretrained(loaded_model_id)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "right"

    enforce_turing_fp16(model)
    FastVisionModel.for_inference(model)
    model.eval()
    letter_ids_t = torch.tensor(letter_ids, dtype=torch.long, device=device)
    log(f"[INFER PASS {pass_id}] Loaded best_lora in {time.perf_counter() - t0:.1f}s | VRAM={torch.cuda.memory_allocated(0) / 1e9:.2f} GB")

    # Verify whether right-padded batch_size=4 matches batch_size=1 on 4 Fold-0 samples
    infer_bs = 1
    try:
        s_prompts, s_imgs = [], []
        single_logits = []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(4):
                r = fold0_df.iloc[i]
                im = load_rgb_image(resolve_image_path(r, comp_path, "train"), MAX_SIDE)
                opts = parse_options_list(r)
                p_opts = [opts[p] for p in perm]
                pr = build_prompt_text(processor, clean_text(r["question_bn"]), p_opts, tail_suffix=tail_suffix)
                s_prompts.append(pr)
                s_imgs.append(im)
                inp1 = encode_inputs(processor, [pr], [im], device, add_special_tokens=add_special_tokens)
                l1 = extract_last_token_logits(model, inp1, use_logits_to_keep=use_logits_to_keep)[0, letter_ids_t]
                single_logits.append(l1.cpu().numpy())
            single_arr = np.stack(single_logits, axis=0)

            inpb = encode_inputs(processor, s_prompts, s_imgs, device, add_special_tokens=add_special_tokens)
            lb = extract_last_token_logits(model, inpb, use_logits_to_keep=False)[:, letter_ids_t].cpu().numpy()
            max_diff = float(np.abs(single_arr - lb).max())
            same_top = bool((single_arr.argmax(1) == lb.argmax(1)).all())
            if max_diff <= 0.20 and same_top:
                infer_bs = 4
                log(f"[INFER PASS {pass_id}] Batched BS=4 equivalence PASSED (max_diff={max_diff:.4f}) -> using BS=4!")
            else:
                log(f"[INFER PASS {pass_id}] Batched BS=4 max_diff={max_diff:.4f} (same_top={same_top}) -> using exact BS=1")
    except Exception as e:
        log(f"[INFER PASS {pass_id}] Batched check exception ({e}) -> using exact BS=1")

    @torch.inference_mode()
    def score_split(df, split_name: str, split_hint: str, ckpt_every_rows: int = 100):
        n = len(df)
        ckpt_path = CKPT_DIR / f"{split_name}_pass{pass_id}_ckpt.npz"
        unperm_logits = np.full((n, 5), np.nan, dtype=np.float32)
        start_idx = 0

        if ckpt_path.exists():
            saved = np.load(ckpt_path)
            if saved["logits"].shape == (n, 5):
                unperm_logits = saved["logits"]
                done = ~np.isnan(unperm_logits[:, 0])
                start_idx = (int(np.argmin(done)) // infer_bs) * infer_bs if not done.all() else n
                log(f"[INFER PASS {pass_id}] Resuming {split_name} from {start_idx}/{n}")

        sub_df = df.iloc[start_idx:].reset_index(drop=True)
        preparsed = []
        for i in range(len(sub_df)):
            r = sub_df.iloc[i]
            opts = parse_options_list(r)
            preparsed.append((
                resolve_image_path(r, comp_path, split_hint),
                clean_text(r["question_bn"]),
                [opts[p] for p in perm],
            ))

        n_batches = math.ceil(len(preparsed) / infer_bs)

        def prep_batch(b_idx: int):
            lo = b_idx * infer_bs
            hi = min(lo + infer_bs, len(preparsed))
            batch_items = []
            for r_i in range(lo, hi):
                img_path, q, p_opts = preparsed[r_i]
                img = load_rgb_image(img_path, MAX_SIDE)
                pr = build_prompt_text(processor, q, p_opts, tail_suffix=tail_suffix)
                batch_items.append((r_i, pr, img))
            return batch_items

        t_s = time.perf_counter()
        processed = 0
        overflows = 0
        since_ckpt = 0

        for batch in prefetch_iter(prep_batch, n_batches, max_workers=2, prefetch=4):
            rel_idxs = [item[0] for item in batch]
            prompts = [item[1] for item in batch]
            imgs = [item[2] for item in batch]

            inp = encode_inputs(processor, prompts, imgs, device, add_special_tokens=add_special_tokens)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                last_l = extract_last_token_logits(
                    model, inp, use_logits_to_keep=(use_logits_to_keep and len(batch) == 1)
                )
            opt_l = last_l[:, letter_ids_t]
            if not torch.isfinite(opt_l).all():
                overflows += int((~torch.isfinite(opt_l).all(dim=1)).sum().item())
                opt_l = torch.nan_to_num(opt_l, nan=-1e4, posinf=1e4, neginf=-1e4)

            raw_np = opt_l.detach().cpu().numpy().astype(np.float32)  # (B, 5) in displayed order
            canon_np = raw_np[:, inv_perm]  # Un-permute back to canonical [A, B, C, D, E]

            for b_i, r_i in enumerate(rel_idxs):
                unperm_logits[start_idx + r_i] = canon_np[b_i]

            processed += len(batch)
            since_ckpt += len(batch)
            done_total = start_idx + processed

            if since_ckpt >= ckpt_every_rows or done_total == n:
                np.savez(ckpt_path, logits=unperm_logits)
                since_ckpt = 0

            if done_total % 400 < infer_bs or done_total == n:
                el = time.perf_counter() - t_s
                sps = el / max(1, processed)
                eta_m = ((n - done_total) * sps) / 60.0
                log(
                    f"  [PASS {pass_id} | {split_name}] {done_total:4d}/{n} | "
                    f"{sps:.3f}s/row | overflows={overflows} | ETA={eta_m:.1f}m"
                )

            del inp

        elapsed = time.perf_counter() - t_s
        sps = elapsed / max(1, processed)
        assert not np.isnan(unperm_logits).any(), f"NaNs remain in {split_name} pass {pass_id}!"
        return unperm_logits, sps, overflows, elapsed

    oof_unperm, oof_sps, oof_ovf, oof_el = score_split(fold0_df, "fold0", "train", ckpt_every_rows=200)
    y_true = np.array([LETTERS.index(str(a).strip().upper()) for a in fold0_df["answer"]])
    pass_acc = float((oof_unperm.argmax(1) == y_true).mean())
    pass_correct = int((oof_unperm.argmax(1) == y_true).sum())
    log(f"[INFER PASS {pass_id}] Fold-0 Acc = {pass_acc:.5f} ({pass_correct}/596) | {oof_sps:.3f}s/row")

    if pass_id == 0 and (OUT_DIR / "oof_train_best_canonical_check.npy").exists():
        ref_oof = np.load(OUT_DIR / "oof_train_best_canonical_check.npy")
        ref_acc = float((ref_oof.argmax(1) == y_true).mean())
        agree = float((ref_oof.argmax(1) == oof_unperm.argmax(1)).mean())
        log(f"[INFER PASS 0] Reload fidelity check vs in-training best: reload_acc={pass_acc:.5f}, train_best_acc={ref_acc:.5f}, pred_agreement={agree:.2%}")

    test_unperm, test_sps, test_ovf, test_el = score_split(test_df, "test", "test", ckpt_every_rows=100)

    if pass_id == 0:
        np.save(OUT_DIR / "oof_gemma4_e4b_ft_pass0_logits.npy", oof_unperm)
        np.save(OUT_DIR / "test_gemma4_e4b_ft_pass0_logits.npy", test_unperm)
    else:
        np.save(OUT_DIR / "oof_gemma4_e4b_ft_pass1_unperm_logits.npy", oof_unperm)
        np.save(OUT_DIR / "test_gemma4_e4b_ft_pass1_unperm_logits.npy", test_unperm)

    pass_meta = {
        "pass_id": pass_id,
        "perm": perm,
        "infer_batch_size": infer_bs,
        "fold0_acc": round(pass_acc, 5),
        "fold0_correct": pass_correct,
        "fold0_sec_per_sample": round(oof_sps, 4),
        "fold0_overflows": oof_ovf,
        "fold0_elapsed_sec": round(oof_el, 2),
        "test_sec_per_sample": round(test_sps, 4),
        "test_overflows": test_ovf,
        "test_elapsed_sec": round(test_el, 2),
    }
    (OUT_DIR / f"infer_pass{pass_id}_meta.json").write_text(json.dumps(pass_meta, indent=2), encoding="utf-8")
    log(f"[INFER PASS {pass_id} DONE] Saved Fold-0 and Test un-permuted logits cleanly.")


# ==============================================================================
# STEP 5: 3-MODEL CENTERED LOGIT ENSEMBLE, INNER CV & SUBMISSION VERIFICATION
# ==============================================================================
def softmax_rows(x):
    import numpy as np
    s = x - x.max(axis=1, keepdims=True)
    e = np.exp(s)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def row_center(x):
    import numpy as np
    return (x - x.mean(axis=1, keepdims=True)).astype(np.float32)


def nll_from_logits(logits, y_true) -> float:
    import numpy as np
    s = logits - logits.max(axis=1, keepdims=True)
    log_probs = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(y_true)), y_true].mean())


def simplex_grid_search(l27_c, l9_c, lg4_c, y_true, step: float = 0.05):
    import numpy as np
    n_steps = int(round(1.0 / step))
    results = []
    for i in range(n_steps + 1):
        for j in range(n_steps + 1 - i):
            k = n_steps - i - j
            w27 = i / n_steps
            w9 = j / n_steps
            wg4 = k / n_steps
            blend = w27 * l27_c + w9 * l9_c + wg4 * lg4_c
            correct = int((blend.argmax(1) == y_true).sum())
            acc = correct / len(y_true)
            nll = nll_from_logits(blend, y_true)
            results.append({
                "w_27b": round(w27, 4),
                "w_9b": round(w9, 4),
                "w_g4": round(wg4, 4),
                "correct": correct,
                "acc": acc,
                "nll": nll,
            })
    # Sort by highest accuracy first, breaking ties by lowest cross-entropy NLL
    results.sort(key=lambda r: (-r["correct"], r["nll"]))
    return results


def run_ensemble_and_package(parallel_tta_wall_sec: float) -> None:
    import numpy as np
    import pandas as pd

    log("\n" + "=" * 72)
    log("[ENSEMBLE] 2x Cyclic TTA Aggregation + 3-Model Centered Logit Blend")
    log("=" * 72)

    data = load_and_verify_data(verify_archives=True)
    fold0_df = data["fold0_df"]
    test_df = data["test_df"]
    sample_sub = data["sample_sub"]
    id_col = data["id_col"]
    target_col = data["target_col"]
    folds_sha = data["folds_sha"]

    oof_9b = data["archives"]["oof_9b"]
    test_9b = data["archives"]["test_9b"]
    oof_27b = data["archives"]["oof_27b"]
    test_27b = data["archives"]["test_27b"]

    oof_g4_p0 = np.load(OUT_DIR / "oof_gemma4_e4b_ft_pass0_logits.npy").astype(np.float32)
    oof_g4_p1 = np.load(OUT_DIR / "oof_gemma4_e4b_ft_pass1_unperm_logits.npy").astype(np.float32)
    test_g4_p0 = np.load(OUT_DIR / "test_gemma4_e4b_ft_pass0_logits.npy").astype(np.float32)
    test_g4_p1 = np.load(OUT_DIR / "test_gemma4_e4b_ft_pass1_unperm_logits.npy").astype(np.float32)

    oof_g4_tta = (0.5 * (oof_g4_p0 + oof_g4_p1)).astype(np.float32)
    test_g4_tta = (0.5 * (test_g4_p0 + test_g4_p1)).astype(np.float32)

    oof_g4_probs = softmax_rows(oof_g4_tta)
    test_g4_probs = softmax_rows(test_g4_tta)

    # Save required TTA arrays + repo-standard prediction_format.md files
    np.save(OUT_DIR / "oof_gemma4_e4b_ft_tta_logits.npy", oof_g4_tta)
    np.save(OUT_DIR / "oof_gemma4_e4b_ft_tta_probs.npy", oof_g4_probs)
    np.save(OUT_DIR / "test_gemma4_e4b_ft_tta_logits.npy", test_g4_tta)
    np.save(OUT_DIR / "test_gemma4_e4b_ft_tta_probs.npy", test_g4_probs)

    np.save(OUT_DIR / "fold0_probs.npy", oof_g4_probs)
    np.save(OUT_DIR / "test_probs.npy", test_g4_probs)
    pd.DataFrame({"id": fold0_df["id"].astype(str).values}).to_csv(OUT_DIR / "fold0_ids.csv", index=False)
    pd.DataFrame({"id": test_df[id_col].astype(str).values}).to_csv(OUT_DIR / "test_ids.csv", index=False)

    y_true = np.array([LETTERS.index(str(a).strip().upper()) for a in fold0_df["answer"]], dtype=np.int64)

    # Row-center all (N, 5) logit matrices
    oof_9b_c = row_center(oof_9b)
    oof_27b_c = row_center(oof_27b)
    oof_g4_p0_c = row_center(oof_g4_p0)
    oof_g4_p1_c = row_center(oof_g4_p1)
    oof_g4_tta_c = row_center(oof_g4_tta)

    test_9b_c = row_center(test_9b)
    test_27b_c = row_center(test_27b)
    test_g4_tta_c = row_center(test_g4_tta)

    def acc_and_cnt(logits_arr):
        c = int((logits_arr.argmax(1) == y_true).sum())
        return c / len(y_true), c

    acc_9b, cnt_9b = acc_and_cnt(oof_9b_c)
    acc_27b, cnt_27b = acc_and_cnt(oof_27b_c)
    acc_g4_p0, cnt_g4_p0 = acc_and_cnt(oof_g4_p0_c)
    acc_g4_p1, cnt_g4_p1 = acc_and_cnt(oof_g4_p1_c)
    acc_g4_tta, cnt_g4_tta = acc_and_cnt(oof_g4_tta_c)
    acc_base, cnt_base = acc_and_cnt(0.5 * oof_27b_c + 0.5 * oof_9b_c)

    log(
        f"Standalone & Baseline Fold-0 CV (596 rows):\n"
        f"  1. Qwen3.5-9B FP16 ZS              : {acc_9b:.5f} ({cnt_9b}/596)\n"
        f"  2. Qwen3.8-27B 4-bit ZS            : {acc_27b:.5f} ({cnt_27b}/596)\n"
        f"  3. Gemma 4 E4B FT (Pass 0 Canon)   : {acc_g4_p0:.5f} ({cnt_g4_p0}/596)\n"
        f"  4. Gemma 4 E4B FT (Pass 1 Shifted) : {acc_g4_p1:.5f} ({cnt_g4_p1}/596)\n"
        f"  5. Gemma 4 E4B FT (2x Cyclic TTA)  : {acc_g4_tta:.5f} ({cnt_g4_tta}/596)\n"
        f"  6. 27B + 9B 50/50 Centered Baseline: {acc_base:.5f} ({cnt_base}/596)"
    )

    # Save Fold-0 Gemma prediction audit CSV
    pd.DataFrame({
        "id": fold0_df["id"].astype(str).values,
        "true_answer": [LETTERS[i] for i in y_true],
        "pred_canonical": [LETTERS[i] for i in oof_g4_p0_c.argmax(1)],
        "pred_pass1": [LETTERS[i] for i in oof_g4_p1_c.argmax(1)],
        "pred_tta": [LETTERS[i] for i in oof_g4_tta_c.argmax(1)],
        "correct_tta": (oof_g4_tta_c.argmax(1) == y_true).astype(int),
        **{f"prob_{k}": oof_g4_probs[:, i] for i, k in enumerate(LETTERS)},
    }).to_csv(OUT_DIR / "oof_gemma4_e4b_ft_preds.csv", index=False)

    # Coarse 3-weight simplex grid search (step = 0.05)
    grid_results = simplex_grid_search(oof_27b_c, oof_9b_c, oof_g4_tta_c, y_true, step=0.05)
    best_grid = grid_results[0]
    log("\nTop-8 3-Model Simplex Grid Points (step=0.05, tie-broken by Fold-0 NLL):")
    for rank, r in enumerate(grid_results[:8], start=1):
        log(
            f"  #{rank}: w_27B={r['w_27b']:.2f}, w_9B={r['w_9b']:.2f}, w_G4={r['w_g4']:.2f} "
            f"-> Acc={r['acc']:.5f} ({r['correct']}/596) | NLL={r['nll']:.4f}"
        )

    # 5-fold stratified inner CV over the 596 Fold-0 rows to check overfitting
    rng_cv = np.random.default_rng(SEED)
    inner_fold_id = np.zeros(len(y_true), dtype=np.int64)
    for cls in range(5):
        cls_idxs = np.where(y_true == cls)[0].copy()
        rng_cv.shuffle(cls_idxs)
        for pos, idx in enumerate(cls_idxs):
            inner_fold_id[idx] = pos % 5

    inner_oof_preds = np.zeros(len(y_true), dtype=np.int64)
    inner_weights = []
    for f_id in range(5):
        tr_m = inner_fold_id != f_id
        va_m = inner_fold_id == f_id
        f_grid = simplex_grid_search(oof_27b_c[tr_m], oof_9b_c[tr_m], oof_g4_tta_c[tr_m], y_true[tr_m], step=0.05)
        fw = f_grid[0]
        inner_weights.append((fw["w_27b"], fw["w_9b"], fw["w_g4"]))
        va_blend = fw["w_27b"] * oof_27b_c[va_m] + fw["w_9b"] * oof_9b_c[va_m] + fw["w_g4"] * oof_g4_tta_c[va_m]
        inner_oof_preds[va_m] = va_blend.argmax(1)

    inner_cv_correct = int((inner_oof_preds == y_true).sum())
    inner_cv_acc = inner_cv_correct / len(y_true)
    mean_inner_w = np.mean(np.array(inner_weights), axis=0)
    # Snap mean inner-CV weights to nearest 0.05 on simplex and evaluate
    snapped_w = np.round(mean_inner_w / 0.05) * 0.05
    if abs(snapped_w.sum() - 1.0) > 1e-6:
        snapped_w[0] += 1.0 - snapped_w.sum()
    snapped_w = np.round(snapped_w, 4)
    snapped_blend = snapped_w[0] * oof_27b_c + snapped_w[1] * oof_9b_c + snapped_w[2] * oof_g4_tta_c
    snapped_acc, snapped_cnt = acc_and_cnt(snapped_blend)

    log(
        f"\n[INNER 5-FOLD CV CHECK over 596 Fold-0 rows]\n"
        f"  Out-of-fold Inner-CV Acc : {inner_cv_acc:.5f} ({inner_cv_correct}/596)\n"
        f"  Per-fold chosen weights  : {inner_weights}\n"
        f"  Mean inner-CV weights    : w_27B={mean_inner_w[0]:.3f}, w_9B={mean_inner_w[1]:.3f}, w_G4={mean_inner_w[2]:.3f}\n"
        f"  Snapped mean weights     : w_27B={snapped_w[0]:.2f}, w_9B={snapped_w[1]:.2f}, w_G4={snapped_w[2]:.2f} -> Full Fold-0 Acc={snapped_acc:.5f} ({snapped_cnt}/596)"
    )

    # Choose robust verified weights: if snapped inner-CV mean achieves within 1 row of grid best AND beats benchmark,
    # prefer snapped inner-CV mean if inner_cv_acc >= BENCHMARK_CV and grid best differs wildly; otherwise use NLL-tie-broken grid best.
    if snapped_cnt == best_grid["correct"] and nll_from_logits(snapped_blend, y_true) <= best_grid["nll"] + 1e-4:
        chosen_w = (float(snapped_w[0]), float(snapped_w[1]), float(snapped_w[2]))
    else:
        chosen_w = (float(best_grid["w_27b"]), float(best_grid["w_9b"]), float(best_grid["w_g4"]))

    w27, w9, wg4 = chosen_w
    final_oof_blend = w27 * oof_27b_c + w9 * oof_9b_c + wg4 * oof_g4_tta_c
    final_cv_acc, final_cv_correct = acc_and_cnt(final_oof_blend)
    final_cv_nll = nll_from_logits(final_oof_blend, y_true)
    delta_cv = final_cv_acc - (BENCHMARK_CORRECT / 596.0)
    beats_benchmark_strictly = bool(final_cv_correct > BENCHMARK_CORRECT)

    # Generate standalone Gemma 4 submission (backup) and verified 3-model ensemble submission
    g4_only_preds = [LETTERS[i] for i in test_g4_tta_c.argmax(1)]
    sub_g4 = pd.DataFrame({id_col: test_df[id_col].values, target_col: g4_only_preds})
    sub_g4.to_csv(OUT_DIR / "submission_gemma4_only.csv", index=False)

    final_test_blend = w27 * test_27b_c + w9 * test_9b_c + wg4 * test_g4_tta_c
    blend_test_preds = [LETTERS[i] for i in final_test_blend.argmax(1)]
    sub = pd.DataFrame({id_col: test_df[id_col].values, target_col: blend_test_preds})

    # Strict submission assertions
    assert len(sub) == 3947 and len(sub) == len(sample_sub), f"Row count mismatch: {len(sub)}"
    assert (sub[id_col].astype(str).values == sample_sub[id_col].astype(str).values).all(), "Test ID order mismatch!"
    assert int(sub[target_col].isna().sum()) == 0, "NaNs found in submission.csv!"
    assert set(sub[target_col].unique()).issubset(set(LETTERS)), f"Invalid labels: {set(sub[target_col].unique())}"

    sub.to_csv(WORK_ROOT / "submission.csv", index=False)
    sub.to_csv(OUT_DIR / "submission_3model_blend.csv", index=False)

    base_test_preds = [LETTERS[i] for i in (0.5 * test_27b_c + 0.5 * test_9b_c).argmax(1)]
    g4_canon_test_preds = [LETTERS[i] for i in row_center(test_g4_p0).argmax(1)]

    dist_g4_canon = pd.Series(g4_canon_test_preds).value_counts().reindex(LETTERS, fill_value=0).to_dict()
    dist_g4_tta = pd.Series(g4_only_preds).value_counts().reindex(LETTERS, fill_value=0).to_dict()
    dist_base_2m = pd.Series(base_test_preds).value_counts().reindex(LETTERS, fill_value=0).to_dict()
    dist_blend_3m = pd.Series(blend_test_preds).value_counts().reindex(LETTERS, fill_value=0).to_dict()

    def fmt_pct(d: dict) -> dict:
        tot = max(1, sum(d.values()))
        return {k: f"{v} ({100.0 * v / tot:.1f}%)" for k, v in d.items()}

    log("\nTest Set Prediction Distributions (3,947 rows):")
    log(f"  Gemma 4 FT (Pass 0 Canon)  : {fmt_pct(dist_g4_canon)}")
    log(f"  Gemma 4 FT (2x Cyclic TTA) : {fmt_pct(dist_g4_tta)}")
    log(f"  27B+9B 50/50 Baseline      : {fmt_pct(dist_base_2m)}")
    log(f"  3-Model Blend ({w27:.2f}/{w9:.2f}/{wg4:.2f}): {fmt_pct(dist_blend_3m)}")

    p0_meta = json.loads((OUT_DIR / "infer_pass0_meta.json").read_text(encoding="utf-8"))
    p1_meta = json.loads((OUT_DIR / "infer_pass1_meta.json").read_text(encoding="utf-8"))
    train_hist = json.loads((OUT_DIR / "train_history.json").read_text(encoding="utf-8"))

    total_scored_rows = 596 + 3947
    wall_tta_sec_per_sample = parallel_tta_wall_sec / total_scored_rows
    single_pass_test_sps = 0.5 * (p0_meta["test_sec_per_sample"] + p1_meta["test_sec_per_sample"])
    # Dual-GPU parallel 2x TTA effective speed per sample equals max(pass0, pass1) test_sec_per_sample
    dual_gpu_2x_tta_test_sps = max(p0_meta["test_sec_per_sample"], p1_meta["test_sec_per_sample"])
    projected_10k_hours_gemma4_2x_tta_dual_gpu = (dual_gpu_2x_tta_test_sps * 10000.0) / 3600.0

    metrics = {
        "model": train_hist["loaded_model_id"],
        "folds_sha256": folds_sha,
        "train_rows": 2380,
        "fold0_rows": 596,
        "test_rows": 3947,
        "max_side": MAX_SIDE,
        "training": train_hist,
        "standalone_fold0_cv": {
            "qwen35_9b_zs": {"acc": round(acc_9b, 5), "correct": cnt_9b},
            "qwen38_27b_zs": {"acc": round(acc_27b, 5), "correct": cnt_27b},
            "gemma4_e4b_ft_canonical": {"acc": round(acc_g4_p0, 5), "correct": cnt_g4_p0},
            "gemma4_e4b_ft_pass1_shifted": {"acc": round(acc_g4_p1, 5), "correct": cnt_g4_p1},
            "gemma4_e4b_ft_2x_tta": {"acc": round(acc_g4_tta, 5), "correct": cnt_g4_tta},
            "baseline_27b_9b_50_50": {"acc": round(acc_base, 5), "correct": cnt_base},
        },
        "ensemble_3model": {
            "weights": {"w_27b": w27, "w_9b": w9, "w_g4": wg4},
            "fold0_acc": round(final_cv_acc, 5),
            "fold0_correct": final_cv_correct,
            "fold0_nll": round(final_cv_nll, 5),
            "delta_vs_0_67450": round(delta_cv, 5),
            "delta_correct_vs_402": final_cv_correct - BENCHMARK_CORRECT,
            "inner_5fold_oof_acc": round(inner_cv_acc, 5),
            "inner_5fold_oof_correct": inner_cv_correct,
            "inner_5fold_mean_weights": {
                "w_27b": round(float(mean_inner_w[0]), 4),
                "w_9b": round(float(mean_inner_w[1]), 4),
                "w_g4": round(float(mean_inner_w[2]), 4),
            },
            "beats_benchmark_strictly": beats_benchmark_strictly,
        },
        "runtime": {
            "single_pass_test_sec_per_sample": round(single_pass_test_sps, 4),
            "dual_gpu_2x_tta_test_sec_per_sample": round(dual_gpu_2x_tta_test_sps, 4),
            "parallel_tta_wall_sec_per_sample_incl_load": round(wall_tta_sec_per_sample, 4),
            "projected_10k_hours_gemma4_2x_tta_dual_gpu": round(projected_10k_hours_gemma4_2x_tta_dual_gpu, 2),
            "pass0_meta": p0_meta,
            "pass1_meta": p1_meta,
        },
        "test_prediction_distributions": {
            "gemma4_canonical": dist_g4_canon,
            "gemma4_2x_tta": dist_g4_tta,
            "baseline_27b_9b_50_50": dist_base_2m,
            "blend_3model": dist_blend_3m,
        },
    }

    (OUT_DIR / "run_metrics_gemma4_e4b_ft.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (OUT_DIR / "metadata.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Remove intermediate .npz inference checkpoints to keep archival folder clean & compact
    if CKPT_DIR.exists():
        shutil.rmtree(CKPT_DIR, ignore_errors=True)
    for tmp_f in [OUT_DIR / "oof_train_best_canonical_check.npy"]:
        if tmp_f.exists():
            tmp_f.unlink()

    log("\n" + "=" * 72)
    log(
        f"[FINAL VERDICT] 3-Model Blend ({w27:.2f} * 27B + {w9:.2f} * 9B + {wg4:.2f} * Gemma4_TTA)\n"
        f"  Fold-0 CV          : {final_cv_acc:.5f} ({final_cv_correct}/596) | Delta vs 0.67450 (402/596): {delta_cv:+.5f} ({final_cv_correct - BENCHMARK_CORRECT:+d} rows)\n"
        f"  Inner 5-Fold CV    : {inner_cv_acc:.5f} ({inner_cv_correct}/596)\n"
        f"  Dual-GPU 2xTTA spd : {dual_gpu_2x_tta_test_sps:.3f} s/sample -> Projected 10k = {projected_10k_hours_gemma4_2x_tta_dual_gpu:.2f} hrs\n"
        f"  Beats 0.67450 Gate : {beats_benchmark_strictly}"
    )
    log("=" * 72)


# ==============================================================================
# ORCHESTRATOR (`--mode orchestrate`)
# ==============================================================================
def stream_subprocess(cmd: list, env: dict, prefix: str) -> int:
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(f"{prefix}{line}", end="", flush=True)
    return proc.wait()


def run_orchestrator() -> None:
    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Install packages before any child imports torch/unsloth
    install_dependencies()

    # 2. Pre-flight integrity gate (SHA-256 + row counts + 402/596 baseline check)
    load_and_verify_data(verify_archives=True)

    # Detect physical GPU count via nvidia-smi without initializing CUDA in parent
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    )
    gpu_lines = [ln.strip() for ln in smi.stdout.strip().splitlines() if ln.strip()]
    n_gpus = len(gpu_lines)
    log(f"[ORCHESTRATOR] Detected {n_gpus} physical GPU(s):\n  " + "\n  ".join(gpu_lines))
    assert n_gpus >= 1, "No NVIDIA GPU detected!"

    script_path = str(Path(__file__).resolve())

    # 3. Launch single-GPU training worker pinned strictly to GPU 0
    env_gpu0 = os.environ.copy()
    env_gpu0["CUDA_VISIBLE_DEVICES"] = "0"
    rc_train = stream_subprocess([sys.executable, "-u", script_path, "--mode", "train"], env_gpu0, prefix="")
    if rc_train != 0:
        raise RuntimeError(f"Training worker failed with exit code {rc_train}")

    # 4. Launch 2x Cyclic TTA inference in parallel across GPU 0 (Pass 0) and GPU 1 (Pass 1)
    t_tta = time.perf_counter()
    if n_gpus >= 2:
        log("\n" + "=" * 72)
        log("[ORCHESTRATOR] Launching Parallel Dual-GPU 2x TTA Inference (GPU 0 -> Pass 0, GPU 1 -> Pass 1)")
        log("=" * 72)
        env_p0 = os.environ.copy()
        env_p0["CUDA_VISIBLE_DEVICES"] = "0"
        env_p1 = os.environ.copy()
        env_p1["CUDA_VISIBLE_DEVICES"] = "1"

        rc_map = {}

        def _worker_thread(pass_id: int, env_w: dict):
            rc_map[pass_id] = stream_subprocess(
                [sys.executable, "-u", script_path, "--mode", "infer", "--pass-id", str(pass_id)],
                env_w,
                prefix=f"[GPU{pass_id}] ",
            )

        th0 = threading.Thread(target=_worker_thread, args=(0, env_p0), daemon=True)
        th1 = threading.Thread(target=_worker_thread, args=(1, env_p1), daemon=True)
        th0.start()
        time.sleep(3.0)  # Stagger HF local cache file open by 3s
        th1.start()
        th0.join()
        th1.join()

        if rc_map.get(0) != 0 or rc_map.get(1) != 0:
            raise RuntimeError(f"Parallel TTA worker failure! Exit codes: {rc_map}")
    else:
        log("[WARN] Only 1 GPU detected; running Pass 0 and Pass 1 sequentially on GPU 0...")
        for pid in [0, 1]:
            rc = stream_subprocess(
                [sys.executable, "-u", script_path, "--mode", "infer", "--pass-id", str(pid)],
                env_gpu0,
                prefix=f"[PASS{pid}] ",
            )
            if rc != 0:
                raise RuntimeError(f"Inference pass {pid} failed with exit code {rc}")

    parallel_tta_wall_sec = time.perf_counter() - t_tta
    log(f"[ORCHESTRATOR] 2x TTA Inference (Fold-0 + Test) finished in {parallel_tta_wall_sec / 60.0:.2f} min wall-clock!")

    # 5. Run 3-model ensemble, inner CV verification & export outputs
    run_ensemble_and_package(parallel_tta_wall_sec=parallel_tta_wall_sec)
    log(f"\n[ALL COMPLETE] Total kernel wall-clock time: {(time.perf_counter() - t_all) / 60.0:.2f} min")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["orchestrate", "train", "infer"], default="orchestrate")
    parser.add_argument("--pass-id", type=int, default=0)
    args, _ = parser.parse_known_args()

    if args.mode == "orchestrate":
        run_orchestrator()
    elif args.mode == "train":
        run_training_worker()
    elif args.mode == "infer":
        run_inference_worker(args.pass_id)


if __name__ == "__main__":
    main()
