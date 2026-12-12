"""
Onneshon — Mistral-Small-3.2-24B-Instruct (4-bit NF4, 1024px) Zero-Shot Pass 1 Inference
Target: Fold-0 (n = 596) + Full Test (n = 3,947) on Kaggle GPU T4 x2 (device_map="auto")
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
        import mistral_common  # noqa: F401
        from transformers import Mistral3ForConditionalGeneration  # noqa: F401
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
                "bitsandbytes",
                "accelerate",
                "mistral-common",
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

import bitsandbytes as bnb
import numpy as np
import pandas as pd
import torch
from accelerate.hooks import add_hook_to_module
from PIL import Image, ImageFile, ImageOps
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from tqdm.auto import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ==============================================================================
# 1. CONFIGURATION & CONSTANTS
# ==============================================================================
EXPECTED_FOLDS_SHA = "9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c"
MODEL_ID = "unsloth/Mistral-Small-3.2-24B-Instruct-2506-bnb-4bit"

MAX_SIDE = 1024
CKPT_EVERY = 250

LETTERS = ["A", "B", "C", "D", "E"]
CANONICAL_ORDER = [0, 1, 2, 3, 4]

INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")
CKPT_OOF_PATH = WORK_ROOT / "ckpt_mistral32_24b_oof.npz"
CKPT_TEST_PATH = WORK_ROOT / "ckpt_mistral32_24b_test.npz"
OOF_OUT_PATH = WORK_ROOT / "mistral32_24b_pass1_oof.npz"
TEST_OUT_PATH = WORK_ROOT / "mistral32_24b_pass1_test.npz"
METRICS_OUT_PATH = WORK_ROOT / "run_metrics_mistral32_24b_zs.json"

SYSTEM_INSTR = (
    "আপনি একজন দক্ষ বাংলা ভিজ্যুয়াল প্রশ্নোত্তর (VQA) বিশেষজ্ঞ। "
    "ছবিটি মনোযোগ দিয়ে দেখুন এবং প্রদত্ত পাঁচটি বিকল্প (A, B, C, D, E) থেকে "
    "সঠিক উত্তরটি বেছে নিন। শুধুমাত্র সঠিক বিকল্পের একটি ইংরেজি অক্ষর (A, B, C, D অথবা E) উত্তর হিসেবে দিন।"
)


# ==============================================================================
# 2. HARDWARE, DISK & DATA ALIGNMENT CHECKS
# ==============================================================================
t_wall_start = time.perf_counter()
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
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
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
test_df = read_table(["test.jsonl", "test.csv", "test.json", "test.parquet"], COMP_DIR)
if "fold" not in train_df.columns:
    train_df = train_df.merge(folds_df[["id", "fold"]], on="id", how="inner", validate="one_to_one")
assert len(train_df) == 2976, f"Expected 2,976 train rows; got {len(train_df)}"

fold0_df = train_df[train_df["fold"] == 0].reset_index(drop=True)
assert len(fold0_df) == 596, f"Expected 596 Fold-0 rows; got {len(fold0_df)}"
assert len(test_df) == 3947, f"Expected 3,947 test rows; got {len(test_df)}"

sub_hits = sorted(COMP_DIR.glob("sample_submission*.csv")) + sorted(INPUT_ROOT.rglob("sample_submission*.csv"))
if sub_hits:
    sub_df = pd.read_csv(sub_hits[0])
    sub_ids = sub_df[sub_df.columns[0]].astype(str).tolist()
    test_df["_id_str"] = test_df["id"].astype(str)
    test_df = test_df.set_index("_id_str").loc[sub_ids].reset_index(drop=True)
    log(f"[OK] Aligned test_df to {sub_hits[0].name} ({len(test_df)} rows).")

oof_ids = fold0_df["id"].astype(str).to_numpy()
test_ids = test_df["id"].astype(str).to_numpy()
y_true = np.array([LETTERS.index(clean_text(a).upper()) for a in fold0_df["answer"]], dtype=np.int64)

oof_records = [
    (
        resolve_image_path(row, COMP_DIR, "train"),
        clean_text(row.get("question_bn", row.get("question", ""))),
        parse_options(row),
    )
    for _, row in fold0_df.iterrows()
]
test_records = [
    (
        resolve_image_path(row, COMP_DIR, "test"),
        clean_text(row.get("question_bn", row.get("question", ""))),
        parse_options(row),
    )
    for _, row in test_df.iterrows()
]
log(f"[OK] Verified all image paths: Fold-0 n={len(oof_records)} | Test n={len(test_records)}")


# ==============================================================================
# 3. LOAD Mistral-Small-3.2-24B-Instruct-2506-bnb-4bit ACROSS T4 x2
# ==============================================================================
t_load = time.perf_counter()
log(f"\n[LOAD] Loading {MODEL_ID} across T4 x2 (max_memory 12.5GiB / 13.5GiB)...")

try:
    processor = AutoProcessor.from_pretrained(MODEL_ID, fix_mistral_regex=True)
    log("[OK] Loaded AutoProcessor with fix_mistral_regex=True.")
except TypeError:
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, fix_mistral_regex=True)
    log("[OK] Loaded AutoProcessor + AutoTokenizer(fix_mistral_regex=True) fallback.")

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    device_map="auto",
    max_memory={0: "12.5GiB", 1: "13.5GiB"},
    dtype=torch.float16,
    low_cpu_mem_usage=True,
    attn_implementation="sdpa",
)
model.eval()

# Repair any misclassified unquantized Linear4bit/LinearFP4/LinearNF4 layers (quant_state is None, 2D weight)
bnb_4bit_types = tuple(
    cls for cls in (
        getattr(bnb.nn, "Linear4bit", None),
        getattr(bnb.nn, "LinearFP4", None),
        getattr(bnb.nn, "LinearNF4", None),
    )
    if cls is not None
)
to_repair = [
    (mod_name, mod)
    for mod_name, mod in list(model.named_modules())
    if mod_name
    and isinstance(mod, bnb_4bit_types)
    and getattr(mod.weight, "quant_state", None) is None
    and mod.weight.ndim == 2
    and mod.weight.shape[1] > 1
]
repaired_names = []
for mod_name, mod in to_repair:
    in_features = mod.weight.shape[1]
    out_features = mod.weight.shape[0]
    w_dev = mod.weight.device
    has_bias = mod.bias is not None
    new_linear = torch.nn.Linear(
        in_features=in_features,
        out_features=out_features,
        bias=has_bias,
        device=w_dev,
        dtype=torch.float16,
    )
    with torch.no_grad():
        new_linear.weight.data.copy_(mod.weight.data.to(device=w_dev, dtype=torch.float16))
        if has_bias:
            new_linear.bias.data.copy_(mod.bias.data.to(device=w_dev, dtype=torch.float16))
    if hasattr(mod, "_hf_hook"):
        add_hook_to_module(new_linear, mod._hf_hook)
    if "." in mod_name:
        parent_name, attr_name = mod_name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
    else:
        parent, attr_name = model, mod_name
    setattr(parent, attr_name, new_linear)
    repaired_names.append(mod_name)

log(f"[REPAIR] Converted {len(repaired_names)} misclassified unquantized Linear4bit module(s) to fp16 nn.Linear:")
for rname in repaired_names:
    log(f"  - {rname}")

# Ensure Turing-friendly FP16 compute on 4-bit linear layers without clobbering 16-bit vision projector layers
n_4bit = 0
for _, m in model.named_modules():
    if hasattr(m, "compute_dtype"):
        m.compute_dtype = torch.float16
        n_4bit += 1

device_map = getattr(model, "hf_device_map", {})
offloaded = [k for k, v in device_map.items() if str(v) in ("cpu", "disk")]
log(f"[OK] Loaded in {time.perf_counter() - t_load:.1f}s | 4-bit linears={n_4bit} | offloaded_modules={len(offloaded)}")
assert not offloaded, f"ABORT: Found CPU/disk offloaded modules: {offloaded[:10]}"

FIRST_DEVICE = torch.device("cuda:0")
for i in range(n_gpus):
    alloc = torch.cuda.memory_allocated(i) / 1e9
    resv = torch.cuda.memory_reserved(i) / 1e9
    log(f"  GPU {i} VRAM: allocated={alloc:.2f} GB | reserved={resv:.2f} GB")

tokenizer = processor.tokenizer
OPTION_TOKEN_IDS = {}
for letter in LETTERS:
    ids = {
        tokenizer.encode(v, add_special_tokens=False)[0]
        for v in [letter, f" {letter}"]
        if len(tokenizer.encode(v, add_special_tokens=False)) == 1
    }
    assert ids, f"No single-token ID found for {letter}!"
    OPTION_TOKEN_IDS[letter] = sorted(ids)
log(f"[OK] Resolved Option Token IDs (A-E): {OPTION_TOKEN_IDS}")


def build_prompt(question: str, options: dict) -> str:
    opt_block = "\n".join([f"{LETTERS[i]}. {options[LETTERS[i]]}" for i in CANONICAL_ORDER])
    user_text = (
        f"{SYSTEM_INSTR}\n\n"
        f"প্রশ্ন: {question}\n\n"
        f"বিকল্পসমূহ:\n{opt_block}\n\n"
        f"সঠিক উত্তর (শুধুমাত্র A, B, C, D অথবা E):"
    )
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]}]
    return processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def prepare_inputs(prompt_text: str, img: Image.Image) -> dict:
    inputs = processor(images=img, text=prompt_text, add_special_tokens=False, return_tensors="pt")
    out = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            out[k] = v.to(FIRST_DEVICE, dtype=torch.float16) if k == "pixel_values" else v.to(FIRST_DEVICE)
        else:
            out[k] = v
    return out


# ==============================================================================
# 4. 5-ROW PRE-FLIGHT ANSWER BOUNDARY CHECK
# ==============================================================================
log("\n" + "=" * 72)
log("[PRE-FLIGHT] 5-Row Fold-0 Answer-Boundary Check")
log("=" * 72)

with torch.inference_mode():
    pr0 = build_prompt(oof_records[0][1], oof_records[0][2])
    log(f"[PRE-FLIGHT] Prompt tail: {repr(pr0[-140:])}")
    pf_hits, pf_boundary_ok = 0, 0
    for idx in range(5):
        im_p, q_p, opt_p = oof_records[idx]
        im_obj = load_rgb_image(im_p, MAX_SIDE)
        inp = prepare_inputs(build_prompt(q_p, opt_p), im_obj)
        out = model(**inp, use_cache=False)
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
# 5. SHARED CHECKPOINTED INFERENCE LOOP
# ==============================================================================
def run_split_inference(records, ckpt_path: Path, desc: str):
    n_rows = len(records)
    logits = np.zeros((n_rows, 5), dtype=np.float32)
    done_mask = np.zeros(n_rows, dtype=bool)

    if ckpt_path.exists():
        ck = np.load(ckpt_path, allow_pickle=False)
        logits = ck["logits"].astype(np.float32)
        done_mask = ck["done_mask"].astype(bool)
        log(f"[RESUME {desc}] Loaded {int(done_mask.sum())}/{n_rows} completed rows.")

    t0 = time.perf_counter()
    processed_now = 0
    with ThreadPoolExecutor(max_workers=2) as pool, torch.inference_mode():
        fut = pool.submit(load_rgb_image, records[0][0], MAX_SIDE)
        for idx in tqdm(range(n_rows), desc=desc, mininterval=15.0):
            img = fut.result()
            if idx + 1 < n_rows:
                fut = pool.submit(load_rgb_image, records[idx + 1][0], MAX_SIDE)

            if done_mask[idx]:
                continue

            _, q_txt, opts = records[idx]
            inp = prepare_inputs(build_prompt(q_txt, opts), img)
            out = model(**inp, use_cache=False)
            last_l = out.logits[0, -1, :].float()
            logits[idx] = np.array(
                [torch.logsumexp(last_l[OPTION_TOKEN_IDS[lt]], dim=0).item() for lt in LETTERS],
                dtype=np.float32,
            )
            done_mask[idx] = True
            processed_now += 1
            del inp, out, last_l

            if processed_now % CKPT_EVERY == 0:
                np.savez_compressed(ckpt_path, logits=logits, done_mask=done_mask)
                rpm = processed_now / max((time.perf_counter() - t0) / 60.0, 1e-6)
                log(f"  [{desc}] {int(done_mask.sum())}/{n_rows} | {rpm:.2f} rows/min")

    elapsed = time.perf_counter() - t0
    assert bool(done_mask.all()), f"Incomplete {desc}: {int(done_mask.sum())}/{n_rows}"
    np.savez_compressed(ckpt_path, logits=logits, done_mask=done_mask)
    rpm = processed_now / max(elapsed / 60.0, 1e-6)
    return logits, elapsed, rpm


# ==============================================================================
# 6. RUN FOLD-0 FIRST, LOG METRICS & CALIBRATION, THEN RUN FULL TEST
# ==============================================================================
oof_logits, oof_sec, oof_rpm = run_split_inference(oof_records, CKPT_OOF_PATH, "Fold-0 Mistral-3.2-24B")
oof_f64 = oof_logits.astype(np.float64)
oof_probs = softmax(oof_f64, axis=1).astype(np.float32)
oof_hits = int((oof_f64.argmax(1) == y_true).sum())
oof_acc = oof_hits / len(y_true)
oof_raw_nll = float(-log_softmax(oof_f64, axis=1)[np.arange(len(y_true)), y_true].mean())

res_t = minimize_scalar(
    lambda t: float(-log_softmax(oof_f64 / t, axis=1)[np.arange(len(y_true)), y_true].mean()),
    bounds=(0.25, 10.0),
    method="bounded",
)
fit_t = float(res_t.x)
oof_cal_nll = float(res_t.fun)

np.savez_compressed(
    OOF_OUT_PATH,
    ids=oof_ids.astype("U64"),
    letters=np.asarray(LETTERS, dtype="U1"),
    logits=oof_logits,
    probs=oof_probs,
    temperature=np.float64(fit_t),
    fold0_acc=np.float64(oof_acc),
    fold0_raw_nll=np.float64(oof_raw_nll),
    fold0_cal_nll=np.float64(oof_cal_nll),
)

log("\n" + "=" * 72)
log("FOLD-0 MISTRAL-SMALL-3.2-24B RESULTS")
log("=" * 72)
log(f"Fold-0 Accuracy     : {oof_acc:.5f} ({oof_hits}/596)")
log(f"Raw Multiclass NLL  : {oof_raw_nll:.5f}")
log(f"Calibrated NLL      : {oof_cal_nll:.5f} (T = {fit_t:.4f})")
log(f"Fold-0 Throughput   : {oof_rpm:.2f} rows/min ({oof_sec:.1f}s)")
log(f"Saved OOF           : {OOF_OUT_PATH}")

gc.collect()
torch.cuda.empty_cache()

test_logits, test_sec, test_rpm = run_split_inference(test_records, CKPT_TEST_PATH, "Test Mistral-3.2-24B")
test_probs = softmax(test_logits.astype(np.float64), axis=1).astype(np.float32)
np.savez_compressed(
    TEST_OUT_PATH,
    ids=test_ids.astype("U64"),
    letters=np.asarray(LETTERS, dtype="U1"),
    logits=test_logits,
    probs=test_probs,
)

total_wall_sec = time.perf_counter() - t_wall_start
summary = {
    "model_id": MODEL_ID,
    "max_side": MAX_SIDE,
    "fold0_hits": oof_hits,
    "fold0_acc": round(oof_acc, 5),
    "fold0_raw_nll": round(oof_raw_nll, 5),
    "fold0_cal_nll": round(oof_cal_nll, 5),
    "fit_temperature": round(fit_t, 5),
    "oof_rows_per_min": round(oof_rpm, 2),
    "test_rows_per_min": round(test_rpm, 2),
    "oof_seconds": round(oof_sec, 1),
    "test_seconds": round(test_sec, 1),
    "total_wall_seconds": round(total_wall_sec, 1),
}
METRICS_OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

log("\n" + "=" * 72)
log("FINAL MISTRAL-SMALL-3.2-24B PASS 1 SUMMARY")
log("=" * 72)
log(f"Fold-0 Accuracy     : {oof_acc:.5f} ({oof_hits}/596)")
log(f"Raw / Calibrated NLL: {oof_raw_nll:.5f} / {oof_cal_nll:.5f} (T = {fit_t:.4f})")
log(f"Test Throughput     : {test_rpm:.2f} rows/min ({test_sec / 60:.1f} min)")
log(f"Total Wall Runtime  : {total_wall_sec / 60:.1f} min ({total_wall_sec / 3600:.2f} hrs)")
log(f"Saved Test          : {TEST_OUT_PATH}")
