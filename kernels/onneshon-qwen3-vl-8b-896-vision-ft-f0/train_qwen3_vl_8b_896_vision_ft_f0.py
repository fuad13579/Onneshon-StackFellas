#!/usr/bin/env python3
"""Onneshon Qwen3-VL-8B-Instruct vision+language QLoRA at 896px with dual-GPU 2x cyclic TTA."""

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
BENCHMARK_CORRECT = 402

PRIMARY_MODEL_ID = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"
FALLBACK_MODEL_ID = "unsloth/Qwen3-VL-8B-Instruct"

LETTERS = ["A", "B", "C", "D", "E"]
PASS_PERMS = {
    0: [0, 1, 2, 3, 4],  # Pass 1: Canonical
    1: [2, 3, 4, 0, 1],  # Pass 2: Display order [2,3,4,0,1], inverse unshift [3,4,0,1,2]
}

MAX_SIDE = 896
MAX_PIXELS = 896 * 896  # 802,816
MIN_PIXELS = 256 * 256  # 65,536

LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0
LORA_SEED = 3407

EPOCHS = 2
MICRO_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 8  # Effective batch size = 8
LR = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 1.0
LABEL_SMOOTHING = 0.05
SEED = 42

INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")
OUT_DIR = WORK_ROOT / "qwen3_vl_8b_896_vision_ft_f0"
CKPT_DIR = OUT_DIR / "checkpoints"
BEST_LORA_DIR = WORK_ROOT / "qwen3_vl_8b_896_adapter"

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
    log("[STEP 0] Installing Unsloth + Qwen3-VL dependencies (preserving PyTorch CUDA)")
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

    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints_path), "torchao>=0.13.0"],
        check=False,
    )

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
        oof_9b_hits = sorted(INPUT_ROOT.rglob("oof_qwen9b_zs_logits.npy"))
        oof_27b_hits = sorted(INPUT_ROOT.rglob("oof_qwen38_27b_zs_logits.npy"))
        if oof_9b_hits and oof_27b_hits:
            oof_9b = np.load(oof_9b_hits[0]).astype(np.float32)
            oof_27b = np.load(oof_27b_hits[0]).astype(np.float32)
            assert oof_9b.shape == (596, 5) and oof_27b.shape == (596, 5), "OOF logit shape mismatch!"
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
            blend_50_50 = 0.5 * oof_27b_c + 0.5 * oof_9b_c
            correct_base = int((blend_50_50.argmax(1) == y_true).sum())
            assert correct_base == BENCHMARK_CORRECT, f"Expected 402/596 ref blend, got {correct_base}/596"
            log(f"[OK] Canonical Fold-0 ID order cross-verified against archived 27B+9B OOF (402/596)")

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
    # Unicode NFC normalization preserving valid Bengali ZWJ (\u200d) & ZWNJ (\u200c) conjuncts
    s = unicodedata.normalize("NFC", str(s))
    return " ".join(s.replace("\ufeff", "").split()).strip()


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
        # Aspect-ratio preserving max side 896px (no upscaling if smaller)
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return im.copy()


def build_messages(question: str, ordered_options: list) -> list:
    opt_block = "\n".join([f"{LETTERS[i]}. {ordered_options[i]}" for i in range(5)])
    user_text = (
        f"প্রশ্ন: {question}\n\n"
        f"বিকল্পসমূহ:\n{opt_block}\n\n"
        f"সঠিক উত্তর (শুধুমাত্র A, B, C, D অথবা E):"
    )
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_text},
            ],
        },
    ]


def build_prompt_text(processor, question: str, ordered_options: list, tail_suffix: str = "") -> str:
    messages = build_messages(question, ordered_options)
    rendered = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return rendered + tail_suffix


def configure_image_processor(processor, stage: str) -> None:
    ip = processor.image_processor
    if isinstance(getattr(ip, "size", None), dict):
        ip.size["longest_edge"] = MAX_PIXELS
        ip.size["shortest_edge"] = MIN_PIXELS
    for attr, val in (("max_pixels", MAX_PIXELS), ("min_pixels", MIN_PIXELS)):
        try:
            setattr(ip, attr, val)
        except AttributeError:
            pass
    log(
        f"[{stage}] Configured image_processor: max_pixels={getattr(ip, 'max_pixels', None)} (896*896), "
        f"min_pixels={getattr(ip, 'min_pixels', None)} (256*256), size={getattr(ip, 'size', None)}"
    )


def enforce_turing_fp16(model) -> tuple:
    """Ensure zero bfloat16 weights/buffers/4-bit compute_dtypes remain on Turing T4."""
    import torch
    if hasattr(model, "config") and getattr(model.config, "torch_dtype", None) == torch.bfloat16:
        model.config.torch_dtype = torch.float16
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


def move_inputs(batch, device):
    import torch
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


def encode_inputs(processor, prompts: list, images: list, device, add_special_tokens: bool):
    kwargs = {"text": prompts, "images": images, "return_tensors": "pt", "padding": True}
    try:
        batch = processor(**kwargs, add_special_tokens=add_special_tokens)
    except TypeError:
        batch = processor(**kwargs)
    return move_inputs(batch, device)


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

    rev_first = torch.argmax(attn.to(torch.int64).flip(dims=[1]), dim=1)
    last_idx = (attn.shape[1] - 1) - rev_first
    batch_idx = torch.arange(logits.shape[0], device=logits.device)
    return logits[batch_idx, last_idx, :].float()


# ==============================================================================
# WORKER 1: TRAINING ON GPU 0 (`--mode train`)
# ==============================================================================
def run_training_worker() -> None:
    import unsloth  # noqa: F401
    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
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
    log(f"[TRAIN WORKER] Visible GPUs: {n_vis_gpus} (pinned to cuda:0) | {props.name} | {props.total_memory / 1e9:.2f} GB")
    log(f"[DISK] /tmp free: {shutil.disk_usage('/tmp').free / 1e9:.1f} GB | /kaggle/working free: {shutil.disk_usage('/kaggle/working').free / 1e9:.1f} GB")
    log("=" * 72)

    data = load_and_verify_data(verify_archives=True)
    comp_path = data["comp_path"]
    train_ft_df = data["train_ft_df"]
    fold0_df = data["fold0_df"]

    # 1. Load Qwen3-VL-8B-Instruct 4-bit QLoRA pinned to cuda:0 in FP16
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
        processor = AutoProcessor.from_pretrained(loaded_model_id)
    configure_image_processor(processor, "TRAIN")

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        random_state=LORA_SEED,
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

    # 2. Pre-Flight Sanity Guard (before step 1)
    log("\n" + "=" * 72)
    log("[SANITY GUARD] Token IDs, Qwen3-VL Answer Boundary, Collator Equivalence & 5-Row ZS Check")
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

    row0 = fold0_df.iloc[0]
    img0 = load_rgb_image(resolve_image_path(row0, comp_path, "train"), MAX_SIDE)
    opts0 = parse_options_list(row0)
    q0 = clean_text(row0["question_bn"])
    tail_suffix = ""

    raw_prompt0 = build_prompt_text(processor, q0, opts0, tail_suffix=tail_suffix)
    add_special_tokens = False
    test_inp0 = encode_inputs(processor, [raw_prompt0], [img0], device, add_special_tokens=add_special_tokens)
    log(
        f"[SANITY 2] Fold-0 #0 seq_len={test_inp0['input_ids'].shape[1]} | "
        f"pixel_values={tuple(test_inp0['pixel_values'].shape)} | "
        f"image_grid_thw={test_inp0.get('image_grid_thw', None).tolist() if 'image_grid_thw' in test_inp0 else None}"
    )
    log(f"[SANITY 2] Final 160 chars of Fold-0 #0 prompt:\n  {repr(raw_prompt0[-160:])}")

    # Verify token boundary stability when appending A-E directly to prompt prefix
    prefix_ids = tokenizer.encode(raw_prompt0, add_special_tokens=False)
    for letter, token_id in letter_id_map.items():
        appended = tokenizer.encode(raw_prompt0 + letter, add_special_tokens=False)
        assert appended == prefix_ids + [token_id], f"Unstable answer token at boundary for {letter}!"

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
                log(f"[SANITY 2b] logits_to_keep=1 verified (max diff={diff_keep:.5f}) -> enabled!")
        except Exception as e:
            log(f"[SANITY 2b] logits_to_keep=1 unavailable ({e}); using standard forward.")

    def run_5row_zs_sanity(cur_suffix: str) -> tuple:
        top2_hits = 0
        zs_correct = 0
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            for idx in range(5):
                r = fold0_df.iloc[idx]
                im = load_rgb_image(resolve_image_path(r, comp_path, "train"), MAX_SIDE)
                pr = build_prompt_text(processor, clean_text(r["question_bn"]), parse_options_list(r), tail_suffix=cur_suffix)
                inp = encode_inputs(processor, [pr], [im], device, add_special_tokens=add_special_tokens)
                last_l = extract_last_token_logits(model, inp, use_logits_to_keep=use_logits_to_keep)[0]
                top5_v, top5_i = torch.topk(last_l, 5)
                top5_strs = [tokenizer.decode([tid.item()]) for tid in top5_i]
                top5_disp = [(repr(s), round(v.item(), 2)) for s, v in zip(top5_strs, top5_v)]
                if any(s.strip() in LETTERS for s in top5_strs[:2]):
                    top2_hits += 1
                opt_l = last_l[letter_ids_t]
                pred = LETTERS[int(opt_l.argmax().item())]
                gt = str(r["answer"]).strip().upper()
                if pred == gt:
                    zs_correct += 1
                log(f"  [ZS #{idx}] Pred={pred} (GT={gt}) | Top-5={top5_disp}")
        log(f"[SANITY 3] Zero-shot Fold-0 sanity hits: {zs_correct}/5 ({top2_hits}/5 with A-E directly at Top-2 boundary)")
        return top2_hits, zs_correct

    top2_hits, zs_hits_5 = run_5row_zs_sanity(tail_suffix)
    if top2_hits < 3:
        log(f"[SANITY 3] Only {top2_hits}/5 had A-E in Top-2; inspecting greedy continuation...")
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            gen_ids = model.generate(**test_inp0, max_new_tokens=16, do_sample=False)
        new_ids = gen_ids[0, test_inp0["input_ids"].shape[1]:]
        gen_str = tokenizer.decode(new_ids, skip_special_tokens=False)
        log(f"  Greedy continuation: {repr(gen_str)}")
        for idx_ch, ch in enumerate(gen_str):
            if ch in LETTERS and idx_ch > 0:
                cand_prefix = gen_str[:idx_ch]
                c_top2, c_zs = run_5row_zs_sanity(cand_prefix)
                if c_top2 >= 4:
                    tail_suffix = cand_prefix
                    zs_hits_5 = c_zs
                    raw_prompt0 = build_prompt_text(processor, q0, opts0, tail_suffix=tail_suffix)
                    log(f"[SANITY 3] Adopted tail_suffix={repr(tail_suffix)}")
                break

    # Configure UnslothVisionDataCollator preserving our 896px image & exact answer token boundary
    class AnswerBoundaryCollator(UnslothVisionDataCollator):
        def _apply_chat_template(self, messages, example=None, **kwargs):
            if isinstance(example, dict) and "rendered_prefix" in example:
                return example["rendered_prefix"]
            return self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

    collator = AnswerBoundaryCollator(model, processor, resize="max")

    def collate_training_prefix(prompt: str, img):
        example = {
            "messages": [{"role": "user", "content": [{"type": "image"}]}],
            "images": [img],
            "rendered_prefix": prompt,
        }
        batch = collator([example])
        batch.pop("labels", None)
        return move_inputs(batch, device)

    direct = encode_inputs(processor, [raw_prompt0], [img0], device, add_special_tokens=add_special_tokens)
    collated = collate_training_prefix(raw_prompt0, img0)
    assert torch.equal(collated["input_ids"], direct["input_ids"]), "Collator changed answer boundary input_ids!"
    assert collated["pixel_values"].shape == direct["pixel_values"].shape, "Collator changed 896px pixel_values shape!"
    if "image_grid_thw" in direct:
        assert torch.equal(collated["image_grid_thw"], direct["image_grid_thw"]), "Collator changed image_grid_thw!"
    del direct, collated
    log("[SANITY 3b] UnslothVisionDataCollator verified: preserves exact answer boundary, pixel_values, and image_grid_thw!")

    # Verify gradient flow in training mode before Step 1
    FastVisionModel.for_training(model)
    model.train()

    use_grad_scaler = all(p.dtype == torch.float32 for p in trainable_params)
    if not use_grad_scaler:
        orig_dtypes = [p.dtype for p in trainable_params]
        for p in trainable_params:
            p.data = p.data.float()
        try:
            test_inp_grad = collate_training_prefix(raw_prompt0, img0)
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
        test_inp_grad = collate_training_prefix(raw_prompt0, img0)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            gl = extract_last_token_logits(model, test_inp_grad, use_logits_to_keep=use_logits_to_keep)
            if not gl.requires_grad and use_logits_to_keep:
                use_logits_to_keep = False
                gl = extract_last_token_logits(model, test_inp_grad, use_logits_to_keep=False)
            g_loss = F.cross_entropy(gl[:, letter_ids_t], torch.tensor([0], device=device), label_smoothing=LABEL_SMOOTHING)
        g_loss.backward()
        grad_sum = sum(float(p.grad.abs().sum().item()) for p in trainable_params if p.grad is not None)
        assert grad_sum > 0 and math.isfinite(grad_sum), f"Zero/NaN LoRA gradients in Sanity Guard! grad_sum={grad_sum}"
        model.zero_grad(set_to_none=True)
        log(f"[SANITY 4] Native FP16 LoRA backward verified! (test grad_sum={grad_sum:.4f})")

    del test_inp0
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    prompt_cfg = {
        "loaded_model_id": loaded_model_id,
        "tail_suffix": tail_suffix,
        "add_special_tokens": add_special_tokens,
        "use_logits_to_keep": use_logits_to_keep,
        "letter_id_map": letter_id_map,
        "max_side": MAX_SIDE,
        "max_pixels": MAX_PIXELS,
        "min_pixels": MIN_PIXELS,
        "zs_sanity_hits_of_5": zs_hits_5,
    }
    (OUT_DIR / "prompt_config.json").write_text(json.dumps(prompt_cfg, indent=2), encoding="utf-8")

    # 3. Build Pre-parsed Records & Prefetch Streams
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

    # 4. Optimizer (adamw_8bit) + Cosine Schedule with 5% Warmup
    import bitsandbytes as bnb
    optimizer = bnb.optim.AdamW8bit(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
    opt_name = "adamw_8bit"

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
        f"[TRAIN] Starting {EPOCHS}-Epoch Anti-Bias 5-Way Logit QLoRA Fine-Tuning (Qwen3-VL-8B @ 896px)\n"
        f"        Train rows={len(train_records)} | Val rows={len(val_records)} | "
        f"BS={MICRO_BATCH_SIZE} x GradAccum={GRAD_ACCUM_STEPS} (Eff BS=8) | Steps/ep={steps_per_epoch} | Total={total_opt_steps}\n"
        f"        Optimizer={opt_name} (lr={LR}, wd={WEIGHT_DECAY}, warmup={warmup_steps} steps, cosine, fp16=True)"
    )
    log("=" * 72)

    best_acc = -1.0
    best_val_loss = float("inf")
    best_tag = "none"
    peak_vram_step5_gb = 0.0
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
            log(f"  [NEW BEST @ {tag}] Saved LoRA adapter + processor -> {BEST_LORA_DIR} (Acc={acc:.5f}, {correct}/596, CE={val_loss:.4f})")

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
            inp = collate_training_prefix(prompt, img)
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
                    old_scale = scaler.get_scale()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, MAX_GRAD_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        scheduler.step()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, MAX_GRAD_NORM)
                    optimizer.step()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

                if global_opt_step == 5:
                    peak_vram_step5_gb = torch.cuda.max_memory_allocated(0) / 1e9
                    log(
                        f"  [VRAM CHECK AFTER STEP 5] cuda:0 Peak Allocated = {peak_vram_step5_gb:.2f} GB | "
                        f"Current Allocated = {torch.cuda.memory_allocated(0) / 1e9:.2f} GB"
                    )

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
        "max_side": MAX_SIDE,
        "max_pixels": MAX_PIXELS,
        "min_pixels": MIN_PIXELS,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "lora_seed": LORA_SEED,
        "epochs": EPOCHS,
        "effective_batch_size": MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "label_smoothing": LABEL_SMOOTHING,
        "zs_sanity_hits_of_5": zs_hits_5,
        "peak_vram_after_step5_gb": round(peak_vram_step5_gb, 3),
        "peak_vram_overall_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 3),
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
    from transformers import AutoProcessor

    assert pass_id in PASS_PERMS, f"Invalid pass_id={pass_id}"
    perm = PASS_PERMS[pass_id]
    inv_perm = np.argsort(perm).tolist()  # Pass 0 -> [0,1,2,3,4]; Pass 1 -> [3,4,0,1,2]

    prompt_cfg = json.loads((OUT_DIR / "prompt_config.json").read_text(encoding="utf-8"))
    loaded_model_id = prompt_cfg["loaded_model_id"]
    tail_suffix = prompt_cfg["tail_suffix"]
    add_special_tokens = bool(prompt_cfg["add_special_tokens"])
    use_logits_to_keep = bool(prompt_cfg["use_logits_to_keep"])
    letter_ids = [int(prompt_cfg["letter_id_map"][k]) for k in LETTERS]

    device = torch.device("cuda:0")  # Isolated physical GPU (0 or 1) mapped via CUDA_VISIBLE_DEVICES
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

    processor = AutoProcessor.from_pretrained(str(BEST_LORA_DIR))
    configure_image_processor(processor, f"INFER PASS {pass_id}")
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "right"

    enforce_turing_fp16(model)
    FastVisionModel.for_inference(model)
    model.eval()
    letter_ids_t = torch.tensor(letter_ids, dtype=torch.long, device=device)
    log(f"[INFER PASS {pass_id}] Loaded adapter in {time.perf_counter() - t0:.1f}s | VRAM={torch.cuda.memory_allocated(0) / 1e9:.2f} GB")

    # Test batched BS=2 equivalence vs BS=1 on 4 Fold-0 samples (dynamic 896px resolution)
    infer_bs = 1
    try:
        s_prompts, s_imgs, single_logits = [], [], []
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
            if max_diff <= 0.15 and same_top:
                infer_bs = 2
                log(f"[INFER PASS {pass_id}] Batched equivalence PASSED (max_diff={max_diff:.4f}) -> using BS=2!")
            else:
                log(f"[INFER PASS {pass_id}] Batched max_diff={max_diff:.4f} (same_top={same_top}) -> using exact BS=1")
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

            raw_np = opt_l.detach().cpu().numpy().astype(np.float32)  # (B, 5) displayed order
            canon_np = raw_np[:, inv_perm]  # Unshift back to canonical [A, B, C, D, E]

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
        np.save(OUT_DIR / "oof_qwen3_vl_8b_ft_pass0_logits.npy", oof_unperm)
        np.save(OUT_DIR / "test_qwen3_vl_8b_ft_pass0_logits.npy", test_unperm)
    else:
        np.save(OUT_DIR / "oof_qwen3_vl_8b_ft_pass1_unperm_logits.npy", oof_unperm)
        np.save(OUT_DIR / "test_qwen3_vl_8b_ft_pass1_unperm_logits.npy", test_unperm)

    pass_meta = {
        "pass_id": pass_id,
        "perm": perm,
        "inv_perm": inv_perm,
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
# STEP 4: QWEN3-VL-8B TTA CALIBRATION & NPZ ARCHIVE EXPORT
# ==============================================================================
def softmax_rows(x):
    import numpy as np
    s = x - x.max(axis=1, keepdims=True)
    e = np.exp(s)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def nll_from_logits(logits, y_true) -> float:
    import numpy as np
    s = logits - logits.max(axis=1, keepdims=True)
    log_probs = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(len(y_true)), y_true].mean())


def package_tta(inference_seconds: float, training_seconds: float) -> None:
    import numpy as np
    from scipy.optimize import minimize_scalar

    data = load_and_verify_data(verify_archives=False)
    fold0 = data["fold0_df"]
    test_df = data["test_df"]
    gold = np.array([LETTERS.index(str(answer).strip().upper()) for answer in fold0["answer"]])

    def load_passes(split: str, n: int):
        paths = [
            OUT_DIR / f"{split}_qwen3_vl_8b_ft_pass0_logits.npy",
            OUT_DIR / f"{split}_qwen3_vl_8b_ft_pass1_unperm_logits.npy",
        ]
        arrays = [np.load(path, allow_pickle=False).astype(np.float32) for path in paths]
        assert all(arr.shape == (n, 5) and np.isfinite(arr).all() for arr in arrays)
        return arrays[0], arrays[1], ((arrays[0] + arrays[1]) / 2.0).astype(np.float32)

    fold_scores = load_passes("oof", len(fold0))
    test_scores = load_passes("test", len(test_df))

    temperatures = {}
    metrics_by_pass = {}
    names = ("pass1", "pass2", "tta")
    for name, logits in zip(names, fold_scores):
        scores = logits.astype(np.float64)
        raw_loss = nll_from_logits(scores, gold)
        fit = minimize_scalar(
            lambda log_t: nll_from_logits(scores / np.exp(log_t), gold),
            bounds=(-5.0, 5.0),
            method="bounded",
        )
        assert fit.success, f"Temperature fit failed for {name}"
        t = float(np.exp(fit.x))
        cal_loss = float(fit.fun)
        hits = int((scores.argmax(1) == gold).sum())
        acc = hits / len(gold)
        temperatures[name] = t
        metrics_by_pass[name] = {
            "hits": hits,
            "acc": round(acc, 5),
            "raw_nll": round(raw_loss, 5),
            "calibrated_nll": round(cal_loss, 5),
            "temperature": round(t, 6),
        }
        log(
            f"[{name}] Fold-0 accuracy {hits}/{len(gold)} ({acc:.5f}) | "
            f"raw NLL {raw_loss:.5f} | calibrated NLL {cal_loss:.5f} (Fold-0 fitted) | T={t:.6f}"
        )

    tta_m = metrics_by_pass["tta"]
    for split, df, scores in (("oof", fold0, fold_scores), ("test", test_df, test_scores)):
        arrays = {
            "ids": df["id"].to_numpy(dtype=str),
            "letters": np.asarray(LETTERS),
            "pass1_option_order": np.asarray(PASS_PERMS[0]),
            "pass2_option_order": np.asarray(PASS_PERMS[1]),
            "fold0_accuracy": np.asarray(tta_m["acc"], dtype=np.float64),
            "fold0_hits": np.asarray(tta_m["hits"], dtype=np.int64),
            "fold0_raw_nll": np.asarray(tta_m["raw_nll"], dtype=np.float64),
            "fold0_calibrated_nll": np.asarray(tta_m["calibrated_nll"], dtype=np.float64),
            "training_seconds": np.asarray(training_seconds, dtype=np.float64),
            "inference_seconds": np.asarray(inference_seconds, dtype=np.float64),
        }
        for name, logits in zip(names, scores):
            temperature = temperatures[name]
            arrays[f"{name}_logits"] = logits.astype(np.float32)
            arrays[f"{name}_probs"] = softmax_rows(logits.astype(np.float64) / temperature)
            arrays[f"{name}_temperature"] = np.asarray(temperature, dtype=np.float64)
        path = WORK_ROOT / f"{split}_qwen3_vl_8b_896_f0.npz"
        np.savez_compressed(path, **arrays)
        log(f"[EXPORT] {path} | rows={len(df)} | canonical A-E")

    train_hist = json.loads((OUT_DIR / "train_history.json").read_text(encoding="utf-8"))
    p0_meta = json.loads((OUT_DIR / "infer_pass0_meta.json").read_text(encoding="utf-8"))
    p1_meta = json.loads((OUT_DIR / "infer_pass1_meta.json").read_text(encoding="utf-8"))
    run_metrics = {
        "model": train_hist["loaded_model_id"],
        "folds_sha256": data["folds_sha"],
        "adapter_dir": str(BEST_LORA_DIR),
        "oof_npz": str(WORK_ROOT / "oof_qwen3_vl_8b_896_f0.npz"),
        "test_npz": str(WORK_ROOT / "test_qwen3_vl_8b_896_f0.npz"),
        "training": train_hist,
        "fold0_metrics": metrics_by_pass,
        "inference": {
            "dual_gpu_wall_seconds": round(inference_seconds, 2),
            "training_wall_seconds": round(training_seconds, 2),
            "pass0_meta": p0_meta,
            "pass1_meta": p1_meta,
        },
    }
    (OUT_DIR / "run_metrics_qwen3_vl_8b_896.json").write_text(json.dumps(run_metrics, indent=2), encoding="utf-8")

    if CKPT_DIR.exists():
        shutil.rmtree(CKPT_DIR, ignore_errors=True)

    log(
        f"[RUNTIME] Training worker {training_seconds / 60:.2f} min | "
        f"dual-GPU 2x TTA inference {inference_seconds / 60:.2f} min"
    )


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

    install_dependencies()
    load_and_verify_data(verify_archives=True)

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    )
    gpu_lines = [ln.strip() for ln in smi.stdout.strip().splitlines() if ln.strip()]
    n_gpus = len(gpu_lines)
    log(f"[ORCHESTRATOR] Detected {n_gpus} physical GPU(s):\n  " + "\n  ".join(gpu_lines))
    assert n_gpus >= 2, f"Expected T4 x2 (2 GPUs) for parallel 2x TTA; detected {n_gpus} GPU(s)!"

    script_path = str(Path(__file__).resolve())

    # Launch single-GPU training worker pinned strictly to cuda:0
    env_gpu0 = os.environ.copy()
    env_gpu0["CUDA_VISIBLE_DEVICES"] = "0"
    t_train = time.perf_counter()
    rc_train = stream_subprocess([sys.executable, "-u", script_path, "--mode", "train"], env_gpu0, prefix="")
    if rc_train != 0:
        raise RuntimeError(f"Training worker failed with exit code {rc_train}")
    training_seconds = time.perf_counter() - t_train

    # Launch 2x Cyclic TTA inference in parallel across cuda:0 (Pass 1) and cuda:1 (Pass 2)
    t_tta = time.perf_counter()
    log("\n" + "=" * 72)
    log("[ORCHESTRATOR] Launching Parallel Dual-GPU 2x TTA Inference (cuda:0 -> Pass 1, cuda:1 -> Pass 2)")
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
    time.sleep(3.0)  # Stagger HF local cache open by 3s
    th1.start()
    th0.join()
    th1.join()

    if rc_map.get(0) != 0 or rc_map.get(1) != 0:
        raise RuntimeError(f"Parallel TTA worker failure! Exit codes: {rc_map}")

    parallel_tta_wall_sec = time.perf_counter() - t_tta
    log(f"[ORCHESTRATOR] 2x TTA Inference (Fold-0 + Test) finished in {parallel_tta_wall_sec / 60.0:.2f} min wall-clock!")

    package_tta(parallel_tta_wall_sec, training_seconds)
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
