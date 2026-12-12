"""
Onneshon — Account 4: Qwen3.8-27B 4-bit (896px, enable_thinking=False) Pass 1 Zero-Shot Inference
Target: Fold-0 (596 rows) + Full Test (3,947 rows) across Kaggle GPU T4 x2 (device_map="auto")
Cloned from verified Track-B Pass A (896px No-Think) pipeline with 500-row checkpointing & auto-resume.
"""

import os

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import ast
import gc
import hashlib
import json
import math
import shutil
import time
import unicodedata
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile, ImageOps
from scipy.optimize import minimize_scalar
from tqdm.auto import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ==============================================================================
# 1. CONFIGURATION & CONSTANTS
# ==============================================================================
EXPECTED_FOLDS_SHA = "9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c"
MODEL_ID = "unsloth/Qwen3.8-27B-unsloth-bnb-4bit"

MAX_SIDE = 896
MAX_PIXELS = 896 * 896  # 802,816
MIN_PIXELS = 256 * 256  # 65,536
CKPT_EVERY_ROWS = 500

LETTERS = ["A", "B", "C", "D", "E"]
CANONICAL_ORDER = [0, 1, 2, 3, 4]

INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")
CKPT_PATH = WORK_ROOT / "ckpt_27b_896_p1.npz"
OOF_OUT_PATH = WORK_ROOT / "oof_27b_896_p1.npz"
TEST_OUT_PATH = WORK_ROOT / "test_27b_896_p1.npz"
METRICS_OUT_PATH = WORK_ROOT / "run_metrics_27b_896_p1.json"
SUB_BACKUP_PATH = WORK_ROOT / "submission_27b_896_p1_only.csv"

SYSTEM_PROMPT = (
    "আপনি একজন দক্ষ বাংলা ভিজ্যুয়াল প্রশ্নোত্তর (VQA) বিশেষজ্ঞ। "
    "ছবিটি মনোযোগ দিয়ে দেখুন এবং প্রদত্ত পাঁচটি বিকল্প (A, B, C, D, E) থেকে "
    "সঠিক উত্তরটি বেছে নিন। শুধুমাত্র সঠিক বিকল্পের ইংরেজি অক্ষরটি (A, B, C, D অথবা E) লিখুন।"
)


def log(msg: str) -> None:
    print(msg, flush=True)


# ==============================================================================
# 2. PRE-MODEL DATA INTEGRITY, SHA-256 & ID ALIGNMENT ASSERTIONS
# ==============================================================================
n_gpus = torch.cuda.device_count()
assert n_gpus >= 2, f"Need GPU T4 x2 (32 GB total VRAM); detected {n_gpus} GPU(s)!"
for i in range(n_gpus):
    props = torch.cuda.get_device_properties(i)
    log(f"[GPU {i}] {props.name} | {props.total_memory / 1e9:.2f} GB")

tmp_free_gb = shutil.disk_usage("/tmp").free / 1e9
work_free_gb = shutil.disk_usage("/kaggle/working").free / 1e9
log(f"[DISK] /tmp: {tmp_free_gb:.1f} GB free | /kaggle/working: {work_free_gb:.1f} GB free")
assert tmp_free_gb >= 25.0, f"/tmp needs >= 25 GB for 27B 4-bit cache; found {tmp_free_gb:.1f} GB!"


def find_single_file(filename: str) -> Path:
    hits = sorted(INPUT_ROOT.rglob(filename))
    if not hits:
        raise FileNotFoundError(f"Could not find {filename} under {INPUT_ROOT}!")
    return hits[0]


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


def clean_text(s) -> str:
    # Unicode NFC normalization preserving valid Bengali ZWJ (\u200d) & ZWNJ (\u200c) conjuncts
    s = unicodedata.normalize("NFC", str(s))
    return " ".join(s.replace("\ufeff", "").split()).strip()


def parse_options(row) -> dict:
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
                return {LETTERS[idx]: clean_text(val[LETTERS[idx]]) for idx in CANONICAL_ORDER}
            if isinstance(val, (list, tuple, np.ndarray)) and len(val) == 5:
                return {LETTERS[idx]: clean_text(val[idx]) for idx in CANONICAL_ORDER}
    for prefix in ["option_", "opt_", ""]:
        cols = [f"{prefix}{LETTERS[idx].lower()}" for idx in CANONICAL_ORDER]
        if all(c in row for c in cols):
            return {LETTERS[idx]: clean_text(row[cols[idx]]) for idx in CANONICAL_ORDER}
    raise ValueError(f"Could not parse 5 options from columns: {list(row.index)}")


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


def load_rgb_image(path: Path, max_side: int = MAX_SIDE) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        # Aspect-ratio preserving 896px max side (no upscaling if smaller)
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return im.copy()


folds_csv = (sorted(INPUT_ROOT.rglob("folds.csv")) + sorted(INPUT_ROOT.rglob("train_folds.csv")))[0]
actual_sha = hashlib.sha256(folds_csv.read_bytes()).hexdigest()
assert actual_sha == EXPECTED_FOLDS_SHA, (
    f"ABORT: folds.csv SHA-256 mismatch!\nExpected: {EXPECTED_FOLDS_SHA}\nActual  : {actual_sha}"
)
log(f"[OK] folds.csv SHA-256 verified: {actual_sha}")

comp_path = find_single_file("sample_submission.csv").parent
folds_df = pd.read_csv(folds_csv)
assert len(folds_df) == 2976, f"Expected 2976 rows in folds.csv, got {len(folds_df)}"

if "question_bn" not in folds_df.columns:
    raw_train = read_table(["train.jsonl", "train.csv", "train.json", "train.parquet"], comp_path)
    train_df = raw_train.merge(folds_df[["id", "fold"]], on="id", how="inner")
else:
    train_df = folds_df.copy()

assert len(train_df) == 2976, f"Expected 2976 merged train rows, got {len(train_df)}"
fold0_df = train_df[train_df["fold"] == 0].reset_index(drop=True)
assert len(fold0_df) == 596, f"Expected 596 Fold-0 rows, got {len(fold0_df)}"

# Optional cross-check against archived 576px 27B OOF IDs if dataset is attached
arch_27b_csv_hits = sorted(INPUT_ROOT.rglob("oof_qwen38_27b_zs_preds.csv"))
if arch_27b_csv_hits:
    arch_27b_df = pd.read_csv(arch_27b_csv_hits[0])
    assert (arch_27b_df["id"].astype(str).values == fold0_df["id"].astype(str).values).all(), (
        "Fold-0 ID order mismatch against archived oof_qwen38_27b_zs_preds.csv!"
    )
    log("[OK] Fold-0 ID order cross-verified 100% against archived 576px 27B OOF.")

sample_sub = pd.read_csv(comp_path / "sample_submission.csv")
id_col, target_col = sample_sub.columns[0], sample_sub.columns[1]
assert len(sample_sub) == 3947 and sample_sub[id_col].is_unique and not sample_sub[id_col].isna().any(), (
    f"Invalid sample_submission.csv shape/IDs: {sample_sub.shape}"
)

raw_test = read_table(["test.jsonl", "test.csv", "test.json", "test.parquet"], comp_path)
test_df = sample_sub[[id_col]].merge(raw_test, left_on=id_col, right_on="id", how="left")
assert len(test_df) == 3947, f"Expected 3947 test rows, got {len(test_df)}"
assert (test_df[id_col].astype(str).values == sample_sub[id_col].astype(str).values).all(), (
    "Test ID alignment mismatch against sample_submission.csv!"
)
assert test_df["question_bn"].notna().all(), "Missing questions after merging test with sample_submission.csv!"

# Pre-validate all 596 Fold-0 and 3,947 Test image paths & option dicts before loading 27B weights
oof_preparsed = []
for i in range(len(fold0_df)):
    r = fold0_df.iloc[i]
    oof_preparsed.append((
        resolve_image_path(r, comp_path, "train"),
        clean_text(r["question_bn"]),
        parse_options(r),
    ))

test_preparsed = []
for i in range(len(test_df)):
    r = test_df.iloc[i]
    test_preparsed.append((
        resolve_image_path(r, comp_path, "test"),
        clean_text(r["question_bn"]),
        parse_options(r),
    ))

oof_ids = fold0_df["id"].astype(str).to_numpy()
test_ids = test_df[id_col].astype(str).to_numpy()
y_true = np.array([LETTERS.index(str(a).strip().upper()) for a in fold0_df["answer"]], dtype=np.int64)
log(f"[OK] Pre-validated all {len(oof_preparsed)} Fold-0 rows and {len(test_preparsed)} Test rows (images + NFC options).")


# ==============================================================================
# 3. LOAD QWEN3.8-27B 4-BIT ACROSS T4 x2 (896px, FP16 COMPUTE)
# ==============================================================================
t_load = time.perf_counter()
processor = AutoProcessor.from_pretrained(MODEL_ID)
processor.tokenizer.padding_side = "left"

# Configure 896 * 896 max_pixels safely (handling read-only property on Qwen2VLImageProcessor in transformers >= 5.17)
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
    f"[IMAGE PROCESSOR] max_side={MAX_SIDE}, max_pixels={getattr(ip, 'max_pixels', None)} ({MAX_PIXELS}), "
    f"min_pixels={getattr(ip, 'min_pixels', None)} ({MIN_PIXELS}), size={getattr(ip, 'size', None)}"
)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    dtype=torch.float16,
    device_map="auto",
    max_memory={0: "13.5GiB", 1: "13.5GiB"},
    attn_implementation="sdpa",
)
model.eval()

# Force Turing-friendly FP16 compute on all 4-bit linear layers without clobbering 16-bit visual/projector skip_modules
n_4bit, n_vis_fp16 = 0, 0
for name, m in model.named_modules():
    if hasattr(m, "compute_dtype"):
        m.compute_dtype = torch.float16
        n_4bit += 1
    if "visual" in name and isinstance(m, torch.nn.Linear) and not hasattr(m, "quant_state"):
        n_vis_fp16 += 1

FIRST_DEVICE = next(model.parameters()).device
tokenizer = processor.tokenizer
log(
    f"[OK] Loaded {MODEL_ID} in {time.perf_counter() - t_load:.1f}s | "
    f"4-bit linears={n_4bit} | FP16 visual linears={n_vis_fp16} | entry={FIRST_DEVICE}"
)
for i in range(n_gpus):
    log(f"  GPU {i} allocated: {torch.cuda.memory_allocated(i) / 1e9:.2f} GB")

OPTION_TOKEN_IDS = {}
for letter in LETTERS:
    ids = {
        tokenizer.encode(v, add_special_tokens=False)[0]
        for v in [letter, f" {letter}"]
        if len(tokenizer.encode(v, add_special_tokens=False)) == 1
    }
    assert ids, f"No single-token ID found for {letter}!"
    OPTION_TOKEN_IDS[letter] = sorted(ids)
log(f"[OK] Option single-token IDs: {OPTION_TOKEN_IDS}")


def build_prompt(question: str, options: dict) -> str:
    opt_block = "\n".join([f"{LETTERS[i]}. {options[LETTERS[i]]}" for i in CANONICAL_ORDER])
    user_text = f"প্রশ্ন: {question}\n\nবিকল্পসমূহ:\n{opt_block}\n\nসঠিক উত্তর (শুধুমাত্র A, B, C, D অথবা E):"
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
    ]
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


# ==============================================================================
# 4. 5-ROW FOLD-0 PRE-FLIGHT SANITY CHECK (ANSWER TOKEN BOUNDARY & LOGITS_TO_KEEP)
# ==============================================================================
log("\n" + "=" * 72)
log("[PRE-FLIGHT] Running 5-Row Fold-0 Answer-Boundary & logits_to_keep Check")
log("=" * 72)

use_logits_to_keep = False
with torch.inference_mode():
    img0_pf = load_rgb_image(oof_preparsed[0][0], MAX_SIDE)
    pr0_pf = build_prompt(oof_preparsed[0][1], oof_preparsed[0][2])
    log(f"[PRE-FLIGHT] Prompt tail (last 140 chars): {repr(pr0_pf[-140:])}")
    inp0_pf = processor(text=[pr0_pf], images=[img0_pf], return_tensors="pt")
    inp0_pf = {k: v.to(FIRST_DEVICE) if torch.is_tensor(v) else v for k, v in inp0_pf.items()}

    out_full = model(**inp0_pf, use_cache=False).logits[0, -1, :].float()
    try:
        out_keep = model(**inp0_pf, use_cache=False, logits_to_keep=1).logits[0, -1, :].float()
        s_full = np.array([torch.logsumexp(out_full[OPTION_TOKEN_IDS[lt]], dim=0).item() for lt in LETTERS])
        s_keep = np.array([torch.logsumexp(out_keep[OPTION_TOKEN_IDS[lt]], dim=0).item() for lt in LETTERS])
        max_diff = float(np.abs(s_full - s_keep).max())
        if max_diff < 5e-2:
            use_logits_to_keep = True
            log(f"[PRE-FLIGHT] logits_to_keep=1 verified (max diff={max_diff:.6f}) -> enabled!")
    except Exception as e:
        log(f"[PRE-FLIGHT] logits_to_keep=1 unavailable ({e}); using standard forward.")
    del inp0_pf, out_full

    pf_hits = 0
    pf_boundary_ok = 0
    for idx in range(5):
        im_p, q_p, opt_p = oof_preparsed[idx]
        im_obj = load_rgb_image(im_p, MAX_SIDE)
        pr_str = build_prompt(q_p, opt_p)
        inp = processor(text=[pr_str], images=[im_obj], return_tensors="pt")
        inp = {k: v.to(FIRST_DEVICE) if torch.is_tensor(v) else v for k, v in inp.items()}
        out = model(**inp, use_cache=False, **({"logits_to_keep": 1} if use_logits_to_keep else {}))
        last_l = out.logits[0, -1, :].float()
        top5_v, top5_i = torch.topk(last_l, 5)
        top5_strs = [tokenizer.decode([tid.item()]) for tid in top5_i]
        top5_disp = [(repr(s), round(val.item(), 2)) for s, val in zip(top5_strs, top5_v)]
        if any(s.strip() in LETTERS for s in top5_strs[:2]):
            pf_boundary_ok += 1
        scores = [torch.logsumexp(last_l[OPTION_TOKEN_IDS[lt]], dim=0).item() for lt in LETTERS]
        pred = LETTERS[int(np.argmax(scores))]
        gt = LETTERS[int(y_true[idx])]
        if pred == gt:
            pf_hits += 1
        log(f"  [Pre-Flight #{idx}] Pred={pred} (GT={gt}) | img_size={im_obj.size} | Top-5={top5_disp}")
        del inp, out, last_l

assert pf_boundary_ok >= 4, (
    f"ABORT: Answer-token boundary check failed! Only {pf_boundary_ok}/5 samples had A-E in Top-2 predictions."
)
log(f"[OK] Pre-flight check PASSED: {pf_hits}/5 correct | {pf_boundary_ok}/5 direct A-E boundary hits.")
torch.cuda.empty_cache()


# ==============================================================================
# 5. CHECKPOINTED INFERENCE ENGINE (500-ROW FLUSH + AUTO-RESUME + PREFETCH)
# ==============================================================================
def prefetch_iter(fn, n_items: int, max_workers: int = 2, prefetch: int = 6):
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


def softmax_rows(x: np.ndarray) -> np.ndarray:
    s = x - x.max(axis=1, keepdims=True)
    e = np.exp(s)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def nll_from_logits(logits: np.ndarray, gold: np.ndarray) -> float:
    s = logits.astype(np.float64)
    s = s - s.max(axis=1, keepdims=True)
    log_p = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
    return float(-log_p[np.arange(len(gold)), gold].mean())


oof_logits = np.full((len(oof_preparsed), 5), np.nan, dtype=np.float32)
test_logits = np.full((len(test_preparsed), 5), np.nan, dtype=np.float32)
oof_elapsed_prev = 0.0
test_elapsed_prev = 0.0

if CKPT_PATH.exists():
    saved = np.load(CKPT_PATH, allow_pickle=False)
    if (
        saved["oof_logits"].shape == oof_logits.shape
        and saved["test_logits"].shape == test_logits.shape
        and np.array_equal(saved["oof_ids"].astype(str), oof_ids)
        and np.array_equal(saved["test_ids"].astype(str), test_ids)
    ):
        oof_logits = saved["oof_logits"].astype(np.float32)
        test_logits = saved["test_logits"].astype(np.float32)
        oof_elapsed_prev = float(saved["oof_elapsed_sec"])
        test_elapsed_prev = float(saved["test_elapsed_sec"])
        log(
            f"[RESUME] Loaded checkpoint {CKPT_PATH}: "
            f"Fold-0 done={int((~np.isnan(oof_logits[:, 0])).sum())}/{len(oof_logits)}, "
            f"Test done={int((~np.isnan(test_logits[:, 0])).sum())}/{len(test_logits)}"
        )


def flush_checkpoint(oof_el: float, test_el: float) -> None:
    tmp_ckpt = WORK_ROOT / "ckpt_27b_896_p1.tmp.npz"
    np.savez_compressed(
        tmp_ckpt,
        oof_ids=oof_ids,
        oof_logits=oof_logits,
        test_ids=test_ids,
        test_logits=test_logits,
        oof_elapsed_sec=np.asarray(oof_el, dtype=np.float64),
        test_elapsed_sec=np.asarray(test_el, dtype=np.float64),
    )
    os.replace(tmp_ckpt, CKPT_PATH)


@torch.inference_mode()
def run_pass1_split(preparsed_rows: list, target_arr: np.ndarray, split_name: str, prev_elapsed: float):
    n = len(preparsed_rows)
    done_mask = ~np.isnan(target_arr[:, 0])
    start_idx = int(np.argmin(done_mask)) if not done_mask.all() else n
    if start_idx == n:
        log(f"[{split_name}] Already 100% complete ({n}/{n}) in checkpoint; skipping compute.")
        return prev_elapsed, 0

    rem = n - start_idx
    log(f"\n[{split_name}] Scoring rows {start_idx}..{n - 1} ({rem} rows remaining, ckpt every {CKPT_EVERY_ROWS} rows)...")

    def prep_one(rel_i: int):
        abs_i = start_idx + rel_i
        im_p, q_s, opt_d = preparsed_rows[abs_i]
        return abs_i, load_rgb_image(im_p, MAX_SIDE), build_prompt(q_s, opt_d)

    t0 = time.perf_counter()
    processed_now = 0
    overflows = 0
    fwd_kwargs = {"use_cache": False}
    if use_logits_to_keep:
        fwd_kwargs["logits_to_keep"] = 1

    for abs_i, img_obj, prompt_str in tqdm(
        prefetch_iter(prep_one, rem, max_workers=2, prefetch=6),
        total=rem,
        desc=f"27B-896px {split_name}",
    ):
        inp = processor(text=[prompt_str], images=[img_obj], return_tensors="pt")
        inp = {k: v.to(FIRST_DEVICE) if torch.is_tensor(v) else v for k, v in inp.items()}

        out = model(**inp, **fwd_kwargs)
        last_l = out.logits[0, -1, :].float()

        if not torch.isfinite(last_l).all():
            overflows += 1
            last_l = torch.nan_to_num(last_l, nan=-1e4, posinf=1e4, neginf=-1e4)

        target_arr[abs_i] = [
            torch.logsumexp(last_l[OPTION_TOKEN_IDS[lt]], dim=0).item() for lt in LETTERS
        ]
        processed_now += 1
        del inp, out, last_l

        if processed_now % 40 == 0:
            torch.cuda.empty_cache()

        if (abs_i + 1) % CKPT_EVERY_ROWS == 0 or (abs_i + 1) == n:
            cur_el = prev_elapsed + (time.perf_counter() - t0)
            if split_name == "Fold-0":
                flush_checkpoint(cur_el, test_elapsed_prev)
            else:
                flush_checkpoint(oof_total_sec, cur_el)
            sps_now = (time.perf_counter() - t0) / max(1, processed_now)
            eta_min = ((n - (abs_i + 1)) * sps_now) / 60.0
            log(
                f"  [CKPT {split_name}] Saved {abs_i + 1}/{n} -> {CKPT_PATH.name} | "
                f"speed={sps_now:.3f}s/row | overflows={overflows} | ETA={eta_min:.1f} min"
            )

    total_el = prev_elapsed + (time.perf_counter() - t0)
    assert not np.isnan(target_arr).any(), f"NaNs remain in {split_name} logits!"
    gc.collect()
    torch.cuda.empty_cache()
    return total_el, overflows


# ==============================================================================
# 6. RUN FOLD-0 (596 ROWS) FIRST -> CALIBRATE & EXPORT OOF -> RUN FULL TEST (3,947 ROWS)
# ==============================================================================
oof_total_sec, oof_ovf = run_pass1_split(oof_preparsed, oof_logits, "Fold-0", oof_elapsed_prev)
oof_sps = oof_total_sec / len(oof_logits)

oof_hits = int((oof_logits.argmax(axis=1) == y_true).sum())
oof_acc = oof_hits / len(y_true)
oof_raw_nll = nll_from_logits(oof_logits, y_true)

t_fit = minimize_scalar(
    lambda log_t: nll_from_logits(oof_logits.astype(np.float64) / np.exp(log_t), y_true),
    bounds=(-5.0, 5.0),
    method="bounded",
)
assert t_fit.success, "Temperature optimization failed on Fold-0!"
fitted_temp = float(np.exp(t_fit.x))
oof_cal_nll = float(t_fit.fun)
oof_raw_probs = softmax_rows(oof_logits.astype(np.float64))
oof_cal_probs = softmax_rows(oof_logits.astype(np.float64) / fitted_temp)
oof_pred_dist = pd.Series([LETTERS[i] for i in oof_logits.argmax(1)]).value_counts().reindex(LETTERS, fill_value=0).to_dict()

log("\n" + "=" * 72)
log(f"[FOLD-0 COMPLETE] Qwen3.8-27B 4-bit @ 896px (Pass 1 Canonical, No-Think)")
log(f"  Fold-0 Accuracy    : {oof_acc:.5f} ({oof_hits}/596)")
log(f"  Fold-0 Raw LogLoss : {oof_raw_nll:.5f}")
log(f"  Fold-0 Cal LogLoss : {oof_cal_nll:.5f} (T = {fitted_temp:.6f})")
log(f"  Fold-0 Speed       : {oof_sps:.3f} s/row ({oof_total_sec / 60.0:.2f} min, overflows={oof_ovf})")
log(f"  Est. Full Test ETA : {(len(test_preparsed) * oof_sps) / 3600.0:.2f} hrs (3,947 rows)")
log(f"  Fold-0 Pred Dist   : {oof_pred_dist}")
log("=" * 72)

# Save OOF .npz immediately before launching the 3,947-row Test pass
np.savez_compressed(
    OOF_OUT_PATH,
    ids=oof_ids,
    letters=np.asarray(LETTERS),
    option_order=np.asarray(CANONICAL_ORDER, dtype=np.int64),
    logits=oof_logits,
    pass1_logits=oof_logits,
    probs=oof_cal_probs,
    pass1_probs=oof_cal_probs,
    raw_probs=oof_raw_probs,
    temperature=np.asarray(fitted_temp, dtype=np.float64),
    pass1_temperature=np.asarray(fitted_temp, dtype=np.float64),
    fold0_accuracy=np.asarray(oof_acc, dtype=np.float64),
    fold0_hits=np.asarray(oof_hits, dtype=np.int64),
    fold0_raw_logloss=np.asarray(oof_raw_nll, dtype=np.float64),
    fold0_calibrated_logloss=np.asarray(oof_cal_nll, dtype=np.float64),
    oof_elapsed_sec=np.asarray(oof_total_sec, dtype=np.float64),
    oof_sec_per_row=np.asarray(oof_sps, dtype=np.float64),
    folds_sha256=np.asarray(actual_sha),
)
log(f"[EXPORT] Saved {OOF_OUT_PATH} ({OOF_OUT_PATH.stat().st_size:,} bytes) before starting Full Test.")

# Run Full Test (3,947 rows) with 500-row checkpointing
test_total_sec, test_ovf = run_pass1_split(test_preparsed, test_logits, "Test", test_elapsed_prev)
test_sps = test_total_sec / len(test_logits)

test_raw_probs = softmax_rows(test_logits.astype(np.float64))
test_cal_probs = softmax_rows(test_logits.astype(np.float64) / fitted_temp)
test_pred_letters = [LETTERS[i] for i in test_logits.argmax(axis=1)]
test_pred_dist = pd.Series(test_pred_letters).value_counts().reindex(LETTERS, fill_value=0).to_dict()

# Re-save OOF & Test .npz with complete timing stats across both splits
common_stats = {
    "letters": np.asarray(LETTERS),
    "option_order": np.asarray(CANONICAL_ORDER, dtype=np.int64),
    "temperature": np.asarray(fitted_temp, dtype=np.float64),
    "pass1_temperature": np.asarray(fitted_temp, dtype=np.float64),
    "fold0_accuracy": np.asarray(oof_acc, dtype=np.float64),
    "fold0_hits": np.asarray(oof_hits, dtype=np.int64),
    "fold0_raw_logloss": np.asarray(oof_raw_nll, dtype=np.float64),
    "fold0_calibrated_logloss": np.asarray(oof_cal_nll, dtype=np.float64),
    "oof_elapsed_sec": np.asarray(oof_total_sec, dtype=np.float64),
    "oof_sec_per_row": np.asarray(oof_sps, dtype=np.float64),
    "test_elapsed_sec": np.asarray(test_total_sec, dtype=np.float64),
    "test_sec_per_row": np.asarray(test_sps, dtype=np.float64),
    "folds_sha256": np.asarray(actual_sha),
}

np.savez_compressed(
    OOF_OUT_PATH,
    ids=oof_ids,
    logits=oof_logits,
    pass1_logits=oof_logits,
    probs=oof_cal_probs,
    pass1_probs=oof_cal_probs,
    raw_probs=oof_raw_probs,
    **common_stats,
)

np.savez_compressed(
    TEST_OUT_PATH,
    ids=test_ids,
    logits=test_logits,
    pass1_logits=test_logits,
    probs=test_cal_probs,
    pass1_probs=test_cal_probs,
    raw_probs=test_raw_probs,
    **common_stats,
)

# Standalone backup submission CSV
sub_df = pd.DataFrame({id_col: test_ids, target_col: test_pred_letters})
assert len(sub_df) == 3947 and (sub_df[id_col].values == sample_sub[id_col].astype(str).values).all()
assert not sub_df.isna().any().any() and set(sub_df[target_col].unique()).issubset(set(LETTERS))
sub_df.to_csv(SUB_BACKUP_PATH, index=False)

metrics_summary = {
    "model": MODEL_ID,
    "max_side": MAX_SIDE,
    "max_pixels": MAX_PIXELS,
    "min_pixels": MIN_PIXELS,
    "enable_thinking": False,
    "option_order": CANONICAL_ORDER,
    "folds_sha256": actual_sha,
    "fold0_rows": 596,
    "fold0_hits": oof_hits,
    "fold0_accuracy": round(oof_acc, 5),
    "fold0_raw_logloss": round(oof_raw_nll, 5),
    "fold0_calibrated_logloss": round(oof_cal_nll, 5),
    "temperature": round(fitted_temp, 6),
    "oof_elapsed_minutes": round(oof_total_sec / 60.0, 2),
    "oof_sec_per_row": round(oof_sps, 4),
    "oof_overflows": oof_ovf,
    "test_rows": 3947,
    "test_elapsed_minutes": round(test_total_sec / 60.0, 2),
    "test_sec_per_row": round(test_sps, 4),
    "test_overflows": test_ovf,
    "projected_10k_hours": round((test_sps * 10000.0) / 3600.0, 2),
    "fold0_pred_distribution": oof_pred_dist,
    "test_pred_distribution": test_pred_dist,
}
METRICS_OUT_PATH.write_text(json.dumps(metrics_summary, indent=2), encoding="utf-8")

log("\n" + "=" * 72)
log("[ALL COMPLETE] Exported final OOF + Test .npz archives:")
log(f"  1. {OOF_OUT_PATH} ({OOF_OUT_PATH.stat().st_size:,} bytes)")
log(f"  2. {TEST_OUT_PATH} ({TEST_OUT_PATH.stat().st_size:,} bytes)")
log(f"  3. {METRICS_OUT_PATH}")
log(f"  4. {SUB_BACKUP_PATH}")
log(json.dumps(metrics_summary, indent=2))
log("=" * 72)
