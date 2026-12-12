"""
Onneshon — Fold-0 (596 rows) Zero-Shot Smoke Benchmark:
  Qwen/Qwen3-VL-30B-A3B-Instruct (30B MoE, ~3B active) @ 896px on Kaggle T4 x2
"""

import os
import subprocess
import sys

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_deps() -> None:
    need_install = False
    try:
        import accelerate  # noqa: F401
        import bitsandbytes  # noqa: F401
        import qwen_vl_utils  # noqa: F401
        from transformers import Qwen3VLForConditionalGeneration  # noqa: F401
    except Exception as exc:
        log(f"[DEPS] Missing or outdated package ({exc}); installing/upgrading...")
        need_install = True

    if need_install:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-U",
                "transformers",
                "qwen-vl-utils",
                "bitsandbytes",
                "accelerate",
            ]
        )
        log("[DEPS] Package install/upgrade complete.")


ensure_deps()

import ast
import gc
import hashlib
import json
import math
import shutil
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile, ImageOps
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from tqdm.auto import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ==============================================================================
# 1. CONFIGURATION & CONSTANTS
# ==============================================================================
EXPECTED_FOLDS_SHA = "9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c"
MODEL_ID = "Qwen/Qwen3-VL-30B-A3B-Instruct"

MAX_SIDE = 896
MAX_PIXELS = 896 * 896        # 802,816
MIN_PIXELS = 256 * 28 * 28    # 200,704
CKPT_EVERY = 100

LETTERS = ["A", "B", "C", "D", "E"]
CANONICAL_ORDER = [0, 1, 2, 3, 4]

INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")
CKPT_PATH = WORK_ROOT / "ckpt_qwen30b_a3b_896_oof.npz"
OUT_PATH = WORK_ROOT / "qwen30b_a3b_896_oof.npz"
METRICS_PATH = WORK_ROOT / "run_metrics_qwen30b_a3b_896_smoke.json"

SYSTEM_PROMPT = (
    "আপনি একজন দক্ষ বাংলা ভিজ্যুয়াল প্রশ্নোত্তর (VQA) বিশেষজ্ঞ। "
    "ছবিটি মনোযোগ দিয়ে দেখুন এবং প্রদত্ত পাঁচটি বিকল্প (A, B, C, D, E) থেকে "
    "সঠিক উত্তরটি বেছে নিন। শুধুমাত্র সঠিক বিকল্পের ইংরেজি অক্ষরটি (A, B, C, D অথবা E) লিখুন।"
)


# ==============================================================================
# 2. HARDWARE, DISK & DATA INTEGRITY CHECKS
# ==============================================================================
n_gpus = torch.cuda.device_count()
assert n_gpus >= 2, f"Expected GPU T4 x2; detected {n_gpus} GPU(s)!"
for i in range(n_gpus):
    props = torch.cuda.get_device_properties(i)
    log(f"[GPU {i}] {props.name} | {props.total_memory / 1e9:.2f} GB")

tmp_free_gb = shutil.disk_usage("/tmp").free / 1e9
work_free_gb = shutil.disk_usage("/kaggle/working").free / 1e9
log(f"[DISK] /tmp: {tmp_free_gb:.1f} GB free | /kaggle/working: {work_free_gb:.1f} GB free")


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


def resolve_image_path(row, comp_path: Path) -> Path:
    raw = next(
        str(row[c]).lstrip("/")
        for c in ["raw_image", "image", "image_path", "file_name"]
        if c in row and pd.notna(row[c])
    )
    for p in [
        comp_path / raw,
        comp_path / "train_images" / Path(raw).name,
        comp_path / "images" / Path(raw).name,
    ]:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing image: {raw}")


def load_rgb_image(path: Path, max_side: int = MAX_SIDE) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return im.copy()


folds_hits = sorted(INPUT_ROOT.rglob("folds.csv")) + sorted(INPUT_ROOT.rglob("train_folds.csv"))
assert folds_hits, f"folds.csv not found under {INPUT_ROOT}!"
folds_csv = folds_hits[0]
actual_sha = hashlib.sha256(folds_csv.read_bytes()).hexdigest()
assert actual_sha == EXPECTED_FOLDS_SHA, f"folds.csv SHA-256 mismatch: {actual_sha} != {EXPECTED_FOLDS_SHA}"
log(f"[OK] folds.csv SHA-256 verified: {actual_sha}")

comp_dirs = [
    p.parent
    for p in list(INPUT_ROOT.rglob("train.csv")) + list(INPUT_ROOT.rglob("train.jsonl"))
    if "folds" not in p.parent.name.lower()
]
assert comp_dirs, f"Could not auto-discover competition directory under {INPUT_ROOT}!"
COMP_DIR = comp_dirs[0]
log(f"[OK] Competition dir: {COMP_DIR}")

folds_df = pd.read_csv(folds_csv)
train_df = read_table(["train.jsonl", "train.csv", "train.json", "train.parquet"], COMP_DIR)
if "fold" not in train_df.columns:
    train_df = train_df.merge(folds_df[["id", "fold"]], on="id", how="inner", validate="one_to_one")
assert len(train_df) == 2976, f"Expected 2,976 train rows; got {len(train_df)}"

fold0_df = train_df[train_df["fold"] == 0].reset_index(drop=True)
assert len(fold0_df) == 596, f"Expected 596 Fold-0 rows; got {len(fold0_df)}"
oof_ids = fold0_df["id"].astype(str).to_numpy()
y_true = np.array([LETTERS.index(clean_text(a).upper()) for a in fold0_df["answer"]], dtype=np.int64)

oof_records = []
for _, row in fold0_df.iterrows():
    img_p = resolve_image_path(row, COMP_DIR)
    q_txt = clean_text(row.get("question_bn", row.get("question", "")))
    opts = parse_options(row)
    oof_records.append((img_p, q_txt, opts))
log(f"[OK] Fold-0 verified: {len(oof_records)} rows ready.")


# ==============================================================================
# 3. LOAD Qwen3-VL-30B-A3B-Instruct (SHARDED 4-BIT NF4 ACROSS T4 x2)
# ==============================================================================
t_load = time.perf_counter()
log(f"\n[LOAD] Loading {MODEL_ID} in 4-bit NF4 across T4 x2 (max_memory 12.5GiB / 13.5GiB)...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
ip = processor.image_processor
if hasattr(ip, "size") and isinstance(ip.size, dict):
    ip.size["longest_edge"] = MAX_PIXELS
    ip.size["shortest_edge"] = MIN_PIXELS
for attr, val in (("max_pixels", MAX_PIXELS), ("min_pixels", MIN_PIXELS)):
    try:
        setattr(ip, attr, val)
    except AttributeError:
        pass
log(
    f"[IMAGE PROCESSOR] max_side={MAX_SIDE}, max_pixels={getattr(ip, 'max_pixels', None)}, "
    f"min_pixels={getattr(ip, 'min_pixels', None)}, size={getattr(ip, 'size', None)}"
)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    max_memory={0: "12.5GiB", 1: "13.5GiB"},
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    attn_implementation="sdpa",
)
model.eval()

FIRST_DEVICE = next(model.parameters()).device
tokenizer = processor.tokenizer
log(f"[OK] Loaded {MODEL_ID} in {time.perf_counter() - t_load:.1f}s | entry={FIRST_DEVICE}")
for i in range(n_gpus):
    alloc = torch.cuda.memory_allocated(i) / 1e9
    resv = torch.cuda.memory_reserved(i) / 1e9
    log(f"  GPU {i} VRAM: allocated={alloc:.2f} GB | reserved={resv:.2f} GB")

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
    try:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


# ==============================================================================
# 4. 5-ROW PRE-FLIGHT ANSWER BOUNDARY & logits_to_keep CHECK
# ==============================================================================
log("\n" + "=" * 72)
log("[PRE-FLIGHT] 5-Row Fold-0 Answer-Boundary & logits_to_keep Check")
log("=" * 72)

use_logits_to_keep = False
with torch.inference_mode():
    img0 = load_rgb_image(oof_records[0][0], MAX_SIDE)
    pr0 = build_prompt(oof_records[0][1], oof_records[0][2])
    log(f"[PRE-FLIGHT] Prompt tail: {repr(pr0[-140:])}")
    inp0 = processor(text=[pr0], images=[img0], return_tensors="pt")
    inp0 = {k: v.to(FIRST_DEVICE) if torch.is_tensor(v) else v for k, v in inp0.items()}

    out_full = model(**inp0, use_cache=False).logits[0, -1, :].float()
    try:
        out_keep = model(**inp0, use_cache=False, logits_to_keep=1).logits[0, -1, :].float()
        s_full = np.array([torch.logsumexp(out_full[OPTION_TOKEN_IDS[lt]], dim=0).item() for lt in LETTERS])
        s_keep = np.array([torch.logsumexp(out_keep[OPTION_TOKEN_IDS[lt]], dim=0).item() for lt in LETTERS])
        max_diff = float(np.abs(s_full - s_keep).max())
        if max_diff < 5e-2:
            use_logits_to_keep = True
            log(f"[PRE-FLIGHT] logits_to_keep=1 verified (max diff={max_diff:.6f}) -> enabled!")
    except Exception as e:
        log(f"[PRE-FLIGHT] logits_to_keep=1 unavailable ({e}); using standard forward.")
    del inp0, out_full

    pf_hits, pf_boundary_ok = 0, 0
    for idx in range(5):
        im_p, q_p, opt_p = oof_records[idx]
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

assert pf_boundary_ok >= 4, f"ABORT: Only {pf_boundary_ok}/5 pre-flight rows had A-E in Top-2!"
log(f"[OK] Pre-flight PASSED: {pf_hits}/5 hits | {pf_boundary_ok}/5 boundary OK.")
torch.cuda.empty_cache()


# ==============================================================================
# 5. FOLD-0 (n = 596) SINGLE-PASS INFERENCE + BENCHMARKING
# ==============================================================================
n_rows = len(oof_records)
logits = np.zeros((n_rows, 5), dtype=np.float32)
done_mask = np.zeros(n_rows, dtype=bool)

if CKPT_PATH.exists():
    ck = np.load(CKPT_PATH, allow_pickle=False)
    logits = ck["logits"].astype(np.float32)
    done_mask = ck["done_mask"].astype(bool)
    log(f"[RESUME] Loaded checkpoint: {int(done_mask.sum())}/{n_rows} rows already done.")

t_inf = time.perf_counter()
processed_now = 0
with ThreadPoolExecutor(max_workers=2) as pool, torch.inference_mode():
    fut = pool.submit(load_rgb_image, oof_records[0][0], MAX_SIDE)
    pbar = tqdm(range(n_rows), desc="Fold-0 Qwen3-VL-30B-A3B", mininterval=10.0)
    for idx in pbar:
        img = fut.result()
        if idx + 1 < n_rows:
            fut = pool.submit(load_rgb_image, oof_records[idx + 1][0], MAX_SIDE)

        if done_mask[idx]:
            continue

        _, q_txt, opts = oof_records[idx]
        prompt = build_prompt(q_txt, opts)
        inp = processor(text=[prompt], images=[img], return_tensors="pt")
        inp = {k: v.to(FIRST_DEVICE) if torch.is_tensor(v) else v for k, v in inp.items()}

        out = model(**inp, use_cache=False, **({"logits_to_keep": 1} if use_logits_to_keep else {}))
        last_l = out.logits[0, -1, :].float()
        row_scores = [torch.logsumexp(last_l[OPTION_TOKEN_IDS[lt]], dim=0).item() for lt in LETTERS]
        logits[idx] = np.array(row_scores, dtype=np.float32)
        done_mask[idx] = True
        processed_now += 1
        del inp, out, last_l

        if processed_now % 50 == 0:
            elapsed = time.perf_counter() - t_inf
            rpm = processed_now / max(elapsed / 60.0, 1e-6)
            acc_so_far = float((logits[done_mask].argmax(1) == y_true[done_mask]).mean())
            log(f"  [Progress] {int(done_mask.sum())}/{n_rows} | {rpm:.2f} rows/min | running acc={acc_so_far:.5f}")

        if processed_now % CKPT_EVERY == 0:
            np.savez_compressed(CKPT_PATH, logits=logits, done_mask=done_mask)

elapsed_inf = time.perf_counter() - t_inf
assert bool(done_mask.all()), f"Incomplete Fold-0 inference: {int(done_mask.sum())}/{n_rows}"

# ==============================================================================
# 6. METRICS, TEMPERATURE CALIBRATION & SAVE qwen30b_a3b_896_oof.npz
# ==============================================================================
logits_f64 = logits.astype(np.float64)
raw_probs = softmax(logits_f64, axis=1).astype(np.float32)
raw_hits = int((logits_f64.argmax(1) == y_true).sum())
raw_acc = raw_hits / n_rows
raw_nll = float(-log_softmax(logits_f64, axis=1)[np.arange(n_rows), y_true].mean())

res_t = minimize_scalar(
    lambda t: float(-log_softmax(logits_f64 / t, axis=1)[np.arange(n_rows), y_true].mean()),
    bounds=(0.25, 10.0),
    method="bounded",
)
fit_t = float(res_t.x)
cal_nll = float(res_t.fun)

sec_per_row = elapsed_inf / max(processed_now, 1)
rows_per_min = 60.0 / max(sec_per_row, 1e-6)
proj_test_hrs = (3947 * sec_per_row) / 3600.0

np.savez_compressed(
    OUT_PATH,
    ids=oof_ids.astype("U64"),
    letters=np.asarray(LETTERS, dtype="U1"),
    logits=logits,
    probs=raw_probs,
    temperature=np.float64(fit_t),
    fold0_acc=np.float64(raw_acc),
    fold0_raw_nll=np.float64(raw_nll),
    fold0_cal_nll=np.float64(cal_nll),
)

summary = {
    "model_id": MODEL_ID,
    "max_side": MAX_SIDE,
    "max_pixels": MAX_PIXELS,
    "min_pixels": MIN_PIXELS,
    "fold0_rows": n_rows,
    "fold0_hits": raw_hits,
    "fold0_acc": round(raw_acc, 5),
    "fold0_raw_nll": round(raw_nll, 5),
    "fold0_cal_nll": round(cal_nll, 5),
    "fit_temperature": round(fit_t, 5),
    "inference_seconds": round(elapsed_inf, 2),
    "sec_per_row": round(sec_per_row, 3),
    "rows_per_minute": round(rows_per_min, 2),
    "projected_test_3947_hours_1pass": round(proj_test_hrs, 2),
    "projected_test_3947_hours_2x_tta": round(2.0 * proj_test_hrs, 2),
}
METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

log("\n" + "=" * 72)
log("QWEN3-VL-30B-A3B-INSTRUCT (896px) FOLD-0 SMOKE SUMMARY")
log("=" * 72)
log(f"Fold-0 Accuracy     : {raw_acc:.5f} ({raw_hits}/{n_rows})")
log(f"Raw Multiclass NLL  : {raw_nll:.5f}")
log(f"Calibrated NLL      : {cal_nll:.5f} (T = {fit_t:.4f})")
log(f"Throughput          : {rows_per_min:.2f} rows/min ({sec_per_row:.2f} s/row)")
log(f"Projected Test (1x) : {proj_test_hrs:.2f} hrs (3,947 rows)")
log(f"Projected Test (2x) : {2.0 * proj_test_hrs:.2f} hrs (3,947 rows, 2x TTA)")
log(f"Saved               : {OUT_PATH}")
