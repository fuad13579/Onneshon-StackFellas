"""
Onneshon — Mistral-Small-3.2-24B-Instruct (4-bit NF4, Language QLoRA) Fold-0 Training + Hard-Row Inference
Target: 1-Epoch 5-Way Option-Permutation QLoRA on train (fold != 0, n=2,380)
        -> Eval Fold-0 (n=596) + up to 1,200 Low-Margin Test Rows on Kaggle GPU T4 x2
"""

import importlib.metadata
import os
import subprocess
import sys

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def log(msg: str) -> None:
    print(msg, flush=True)


def _ver_tuple(v: str) -> tuple:
    parts = []
    for tok in v.split(".")[:3]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def ensure_deps() -> None:
    need_install = False
    try:
        import accelerate  # noqa: F401
        import bitsandbytes  # noqa: F401
        import mistral_common  # noqa: F401
        import peft  # noqa: F401
        from transformers import Mistral3ForConditionalGeneration  # noqa: F401

        if _ver_tuple(importlib.metadata.version("mistral-common")) < (1, 6, 2):
            need_install = True
    except Exception as exc:
        log(f"[DEPS] Missing/outdated package ({exc}); installing/upgrading...")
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
                "peft",
                "mistral-common>=1.6.2",
            ]
        )
        log("[DEPS] Package install/upgrade complete.")


ensure_deps()

import ast
import gc
import hashlib
import json
import math
import random
import shutil
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import bitsandbytes as bnb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from accelerate.hooks import add_hook_to_module
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image, ImageFile, ImageOps
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from tqdm.auto import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, get_cosine_schedule_with_warmup

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ==============================================================================
# 1. CONFIGURATION & CONSTANTS
# ==============================================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

EXPECTED_FOLDS_SHA = "9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c"
MODEL_ID = "unsloth/Mistral-Small-3.2-24B-Instruct-2506-bnb-4bit"

TRAIN_MAX_SIDE = 576
EVAL_MAX_SIDE = 896
EPOCHS = 1
GRAD_ACCUM = 8
LR = 1.0e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
LABEL_SMOOTHING = 0.05
MAX_HARD_TEST = 1200
MARGIN_THRESHOLD = 0.65
CKPT_EVERY = 150

LETTERS = ["A", "B", "C", "D", "E"]
CANONICAL_ORDER = [0, 1, 2, 3, 4]

INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")
OUT_DIR = WORK_ROOT / "mistral32_24b_ft_f0"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BEST_LORA_DIR = OUT_DIR / "best_lora"
OOF_OUT_PATH = WORK_ROOT / "mistral32_24b_ft_oof.npz"
TEST_OUT_PATH = WORK_ROOT / "mistral32_24b_ft_hard_test.npz"
CKPT_TEST_PATH = WORK_ROOT / "ckpt_mistral32_ft_hard_test.npz"
METRICS_OUT_PATH = WORK_ROOT / "run_metrics_mistral32_24b_ft.json"

SYSTEM_INSTR = (
    "আপনি একজন দক্ষ বাংলা ভিজ্যুয়াল প্রশ্নোত্তর (VQA) বিশেষজ্ঞ। "
    "ছবিটি মনোযোগ দিয়ে দেখুন এবং প্রদত্ত পাঁচটি বিকল্প (A, B, C, D, E) থেকে "
    "সঠিক উত্তরটি বেছে নিন। শুধুমাত্র সঠিক বিকল্পের একটি ইংরেজি অক্ষর (A, B, C, D অথবা E) উত্তর হিসেবে দিন।"
)


# ==============================================================================
# 2. HARDWARE & DATA INTEGRITY
# ==============================================================================
t_wall_start = time.perf_counter()
n_gpus = torch.cuda.device_count()
assert n_gpus >= 2, f"Expected GPU T4 x2; detected {n_gpus} GPU(s)!"
for i in range(n_gpus):
    props = torch.cuda.get_device_properties(i)
    log(f"[GPU {i}] {props.name} | {props.total_memory / 1e9:.2f} GB")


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


def parse_options(row) -> list:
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
                return [clean_text(val[LETTERS[idx]]) for idx in CANONICAL_ORDER]
            if isinstance(val, (list, tuple, np.ndarray)) and len(val) == 5:
                return [clean_text(val[idx]) for idx in CANONICAL_ORDER]
    for prefix in ["option_", "opt_", ""]:
        cols = [f"{prefix}{LETTERS[idx].lower()}" for idx in CANONICAL_ORDER]
        if all(c in row for c in cols):
            return [clean_text(row[cols[idx]]) for idx in CANONICAL_ORDER]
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


def load_rgb_image(path: Path, max_side: int) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.BICUBIC)
        return im.copy()


folds_csv = (sorted(INPUT_ROOT.rglob("folds.csv")) + sorted(INPUT_ROOT.rglob("train_folds.csv")))[0]
actual_sha = hashlib.sha256(folds_csv.read_bytes()).hexdigest()
assert actual_sha == EXPECTED_FOLDS_SHA, f"folds.csv SHA-256 mismatch: {actual_sha}"
log(f"[OK] folds.csv SHA-256 verified: {actual_sha}")

COMP_DIR = [
    p.parent
    for p in list(INPUT_ROOT.rglob("train.csv")) + list(INPUT_ROOT.rglob("train.jsonl"))
    if "folds" not in p.parent.name.lower()
][0]
folds_df = pd.read_csv(folds_csv)
train_df = read_table(["train.jsonl", "train.csv"], COMP_DIR)
test_df = read_table(["test.jsonl", "test.csv"], COMP_DIR)
if "fold" not in train_df.columns:
    train_df = train_df.merge(folds_df[["id", "fold"]], on="id", how="inner", validate="one_to_one")
assert len(train_df) == 2976

tr_df = train_df[train_df["fold"] != 0].reset_index(drop=True)
va_df = train_df[train_df["fold"] == 0].reset_index(drop=True)
assert len(tr_df) == 2380 and len(va_df) == 596 and len(test_df) == 3947

sub_hits = sorted(INPUT_ROOT.rglob("sample_submission*.csv"))
if sub_hits:
    sub_df = pd.read_csv(sub_hits[0])
    sub_ids = sub_df[sub_df.columns[0]].astype(str).tolist()
    test_df["_id_str"] = test_df["id"].astype(str)
    test_df = test_df.set_index("_id_str").loc[sub_ids].reset_index(drop=True)

oof_ids = va_df["id"].astype(str).to_numpy()
test_ids = test_df["id"].astype(str).to_numpy()
y_tr = np.array([LETTERS.index(clean_text(a).upper()) for a in tr_df["answer"]], dtype=np.int64)
y_va = np.array([LETTERS.index(clean_text(a).upper()) for a in va_df["answer"]], dtype=np.int64)


def select_hard_test_indices(test_ids_arr: np.ndarray) -> np.ndarray:
    n_test = len(test_ids_arr)
    npz_cands = [p for p in sorted(INPUT_ROOT.rglob("*.npz")) if "test" in p.name.lower() and "ckpt" not in p.name.lower()]
    npz_cands.sort(key=lambda p: (0 if any(k in str(p).lower() for k in ("stack", "4model", "blend", "26b")) else 1, len(p.parts)))
    for p in npz_cands:
        try:
            z = np.load(p, allow_pickle=True)
            pk = next((k for k in ("probs", "tta_probs", "raw_probs") if k in z.files), None)
            if pk is None or z[pk].shape != (n_test, 5):
                continue
            probs = z[pk].astype(np.float64)
            if "ids" in z.files:
                pos = {str(x): i for i, x in enumerate(z["ids"].tolist())}
                probs = probs[[pos[tid] for tid in test_ids_arr.tolist()]]
            s_p = np.sort(probs, axis=1)
            margins = s_p[:, -1] - s_p[:, -2]
            cand = np.flatnonzero(margins < MARGIN_THRESHOLD)
            sel = cand[np.argsort(margins[cand])][:MAX_HARD_TEST].astype(np.int64)
            log(f"[HARD ROWS] Source={p.name} | selected={len(sel)} | margin=[{margins[sel].min():.4f}, {margins[sel].max():.4f}]")
            return sel
        except Exception:
            continue
    log("[WARNING] No test .npz found; falling back to first 1200 test rows.")
    return np.arange(min(MAX_HARD_TEST, n_test), dtype=np.int64)


hard_test_indices = select_hard_test_indices(test_ids)
tr_records = [(resolve_image_path(r, COMP_DIR, "train"), clean_text(r.get("question_bn", r.get("question", ""))), parse_options(r), int(y_tr[i])) for i, (_, r) in enumerate(tr_df.iterrows())]
va_records = [(resolve_image_path(r, COMP_DIR, "train"), clean_text(r.get("question_bn", r.get("question", ""))), parse_options(r), int(y_va[i])) for i, (_, r) in enumerate(va_df.iterrows())]
hard_test_records = [(resolve_image_path(test_df.iloc[idx], COMP_DIR, "test"), clean_text(test_df.iloc[idx].get("question_bn", test_df.iloc[idx].get("question", ""))), parse_options(test_df.iloc[idx])) for idx in hard_test_indices]
log(f"[OK] Data ready: Train={len(tr_records)} | Fold-0={len(va_records)} | HardTest={len(hard_test_records)}")


# ==============================================================================
# 3. LOAD MODEL + REPAIR Linear4bit + ATTACH LANGUAGE LoRA
# ==============================================================================
t_load = time.perf_counter()
try:
    processor = AutoProcessor.from_pretrained(MODEL_ID, fix_mistral_regex=True)
except TypeError:
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, fix_mistral_regex=True)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    device_map="auto",
    max_memory={0: "8.5GiB", 1: "13.2GiB"},
    dtype=torch.float16,
    low_cpu_mem_usage=True,
    attn_implementation="sdpa",
)

bnb_4bit_types = tuple(cls for cls in (getattr(bnb.nn, "Linear4bit", None), getattr(bnb.nn, "LinearFP4", None), getattr(bnb.nn, "LinearNF4", None)) if cls is not None)
repaired_names = []
for mod_name, mod in list(model.named_modules()):
    if mod_name and isinstance(mod, bnb_4bit_types) and getattr(mod.weight, "quant_state", None) is None and mod.weight.ndim == 2 and mod.weight.shape[1] > 1:
        w_dev = mod.weight.device
        new_lin = torch.nn.Linear(mod.weight.shape[1], mod.weight.shape[0], bias=(mod.bias is not None), device=w_dev, dtype=torch.float16)
        with torch.no_grad():
            new_lin.weight.data.copy_(mod.weight.data.to(device=w_dev, dtype=torch.float16))
            if mod.bias is not None:
                new_lin.bias.data.copy_(mod.bias.data.to(device=w_dev, dtype=torch.float16))
        if hasattr(mod, "_hf_hook"):
            add_hook_to_module(new_lin, mod._hf_hook)
        parent, attr = (model.get_submodule(mod_name.rsplit(".", 1)[0]), mod_name.rsplit(".", 1)[1]) if "." in mod_name else (model, mod_name)
        setattr(parent, attr, new_lin)
        repaired_names.append(mod_name)
log(f"[REPAIR] Converted {len(repaired_names)} unquantized Linear4bit modules to fp16 nn.Linear: {repaired_names}")

for _, m in model.named_modules():
    if hasattr(m, "compute_dtype"):
        m.compute_dtype = torch.float16

model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()

lora_cfg = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora_cfg)

# Cast all non-4bit floating-point params/buffers (e.g. bfloat16 vision_tower/norms/lm_head/LoRA) to float16
n_cast = 0
for p in model.parameters():
    if p.is_floating_point() and not hasattr(p, "quant_state") and p.dtype != torch.float16:
        p.data = p.data.to(torch.float16)
        n_cast += 1
for buf in model.buffers():
    if buf is not None and buf.is_floating_point() and not hasattr(buf, "quant_state") and buf.dtype != torch.float16:
        buf.data = buf.data.to(torch.float16)
log(f"[DTYPE] Cast {n_cast} non-4bit parameter tensor(s) to torch.float16.")
model.print_trainable_parameters()

FIRST_DEVICE = torch.device("cuda:0")
for i in range(n_gpus):
    log(f"  GPU {i} VRAM: allocated={torch.cuda.memory_allocated(i)/1e9:.2f} GB | reserved={torch.cuda.memory_reserved(i)/1e9:.2f} GB")

tokenizer = processor.tokenizer
# Single-token IDs for A-E (bare letter primary for 5-way CE head)
LETTER_IDS = []
OPTION_TOKEN_IDS = {}
for lt in LETTERS:
    cands = [tokenizer.encode(v, add_special_tokens=False)[0] for v in (lt, f" {lt}") if len(tokenizer.encode(v, add_special_tokens=False)) == 1]
    assert cands, f"Missing single-token ID for {lt}"
    OPTION_TOKEN_IDS[lt] = sorted(set(cands))
    LETTER_IDS.append(tokenizer.encode(lt, add_special_tokens=False)[0])
log(f"[OK] Option Token IDs: {OPTION_TOKEN_IDS} | CE IDs: {LETTER_IDS}")


def build_prompt(question: str, opt_list: list) -> str:
    opt_block = "\n".join([f"{LETTERS[i]}. {opt_list[i]}" for i in CANONICAL_ORDER])
    user_text = f"{SYSTEM_INSTR}\n\nপ্রশ্ন: {question}\n\nবিকল্পসমূহ:\n{opt_block}\n\nসঠিক উত্তর (শুধুমাত্র A, B, C, D অথবা E):"
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]}]
    return processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def prepare_inputs(prompt_text: str, img: Image.Image) -> dict:
    inputs = processor(images=img, text=prompt_text, add_special_tokens=False, return_tensors="pt")
    return {k: (v.to(FIRST_DEVICE, dtype=torch.float16) if k == "pixel_values" else v.to(FIRST_DEVICE)) if torch.is_tensor(v) else v for k, v in inputs.items()}


def extract_5way_logits(last_logits: torch.Tensor) -> torch.Tensor:
    return torch.stack([torch.logsumexp(last_logits[OPTION_TOKEN_IDS[lt]], dim=0) for lt in LETTERS])


# ==============================================================================
# 4. PRE-FLIGHT + FOLD-0 EVALUATION HELPER
# ==============================================================================
def evaluate_fold0(tag: str):
    model.eval()
    logits = np.zeros((len(va_records), 5), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=2) as pool, torch.inference_mode():
        fut = pool.submit(load_rgb_image, va_records[0][0], EVAL_MAX_SIDE)
        for idx in tqdm(range(len(va_records)), desc=f"Eval {tag}", mininterval=20.0):
            img = fut.result()
            if idx + 1 < len(va_records):
                fut = pool.submit(load_rgb_image, va_records[idx + 1][0], EVAL_MAX_SIDE)
            _, q_txt, opts, _ = va_records[idx]
            inp = prepare_inputs(build_prompt(q_txt, opts), img)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                last_l = model(**inp, use_cache=False).logits[0, -1, :].float()
            logits[idx] = extract_5way_logits(last_l).cpu().numpy()
            del inp, last_l
    hits = int((logits.argmax(1) == y_va).sum())
    nll = float(-log_softmax(logits.astype(np.float64), axis=1)[np.arange(len(y_va)), y_va].mean())
    log(f"[EVAL {tag}] Fold-0 Acc = {hits/len(y_va):.5f} ({hits}/596) | Raw NLL = {nll:.5f}")
    return logits, hits, nll


# 5-row pre-flight check
with torch.inference_mode():
    pf_ok = 0
    for idx in range(5):
        im_p, q_p, opts_p, gt_p = va_records[idx]
        inp = prepare_inputs(build_prompt(q_p, opts_p), load_rgb_image(im_p, EVAL_MAX_SIDE))
        with torch.amp.autocast("cuda", dtype=torch.float16):
            last_l = model(**inp, use_cache=False).logits[0, -1, :].float()
        top2 = [tokenizer.decode([tid.item()]).strip() for tid in torch.topk(last_l, 2).indices]
        if any(t in LETTERS for t in top2):
            pf_ok += 1
        del inp, last_l
assert pf_ok >= 4, f"ABORT: Answer-token boundary check failed ({pf_ok}/5)!"
log(f"[OK] Pre-flight answer boundary PASSED ({pf_ok}/5).")


# ==============================================================================
# 5. 1-EPOCH ANTI-BIAS 5-WAY LOGIT TRAINING LOOP
# ==============================================================================
total_steps = math.ceil(len(tr_records) * EPOCHS / GRAD_ACCUM)
trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = bnb.optim.AdamW8bit(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, int(total_steps * WARMUP_RATIO)), num_training_steps=total_steps)

best_hits = -1
best_oof_logits = None
mid_eval_step = len(tr_records) // 2

model.train()
optimizer.zero_grad(set_to_none=True)
order = np.random.permutation(len(tr_records))
running_loss = 0.0
t_tr = time.perf_counter()

with ThreadPoolExecutor(max_workers=2) as pool:
    fut = pool.submit(load_rgb_image, tr_records[order[0]][0], TRAIN_MAX_SIDE)
    for step_idx, rec_idx in enumerate(tqdm(order, desc="Train Epoch 1", mininterval=20.0), start=1):
        img = fut.result()
        if step_idx < len(order):
            fut = pool.submit(load_rgb_image, tr_records[order[step_idx]][0], TRAIN_MAX_SIDE)

        _, q_txt, opts, gt_idx = tr_records[rec_idx]
        # On-the-fly option permutation to structurally eliminate positional bias
        perm = np.random.permutation(5)
        perm_opts = [opts[p] for p in perm]
        new_gt = int(np.where(perm == gt_idx)[0][0])

        inp = prepare_inputs(build_prompt(q_txt, perm_opts), img)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(**inp, use_cache=False)
            last_l = out.logits[0, -1, :].float()
        logits_5 = extract_5way_logits(last_l).unsqueeze(0)
        target = torch.tensor([new_gt], device=logits_5.device, dtype=torch.long)
        loss = F.cross_entropy(logits_5, target, label_smoothing=LABEL_SMOOTHING) / GRAD_ACCUM
        loss.backward()
        running_loss += float(loss.item()) * GRAD_ACCUM
        del inp, out, last_l, logits_5, loss

        if step_idx % GRAD_ACCUM == 0 or step_idx == len(order):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if step_idx % 200 == 0:
            log(f"  [Train {step_idx}/{len(order)}] avg_ce={running_loss/200:.4f} | elapsed={(time.perf_counter()-t_tr)/60:.1f}m")
            running_loss = 0.0

        if step_idx in (mid_eval_step, len(order)):
            tag = "ep0.5" if step_idx == mid_eval_step else "ep1.0"
            oof_l, hits, _ = evaluate_fold0(tag)
            if hits > best_hits:
                best_hits = hits
                best_oof_logits = oof_l
                model.save_pretrained(BEST_LORA_DIR)
                log(f"  [BEST] Saved LoRA @ {tag}: {best_hits}/596")
            model.train()

gc.collect()
torch.cuda.empty_cache()

# ==============================================================================
# 6. LOAD BEST LORA & SCORE HARD TEST ROWS (<= 1,200)
# ==============================================================================
log(f"\n[INFER] Reloading best LoRA from {BEST_LORA_DIR} (Fold-0 best={best_hits}/596)...")
base_model = model.get_base_model()
del model
gc.collect()
torch.cuda.empty_cache()
model = PeftModel.from_pretrained(base_model, BEST_LORA_DIR)
model.eval()

oof_f64 = best_oof_logits.astype(np.float64)
oof_probs = softmax(oof_f64, axis=1).astype(np.float32)
res_t = minimize_scalar(lambda t: float(-log_softmax(oof_f64 / t, axis=1)[np.arange(len(y_va)), y_va].mean()), bounds=(0.25, 10.0), method="bounded")
fit_t = float(res_t.x)
np.savez_compressed(OOF_OUT_PATH, ids=oof_ids.astype("U64"), letters=np.asarray(LETTERS, dtype="U1"), logits=best_oof_logits, probs=oof_probs, temperature=np.float64(fit_t))

n_hard = len(hard_test_records)
hard_logits = np.zeros((n_hard, 5), dtype=np.float32)
done_mask = np.zeros(n_hard, dtype=bool)
if CKPT_TEST_PATH.exists():
    ck = np.load(CKPT_TEST_PATH, allow_pickle=False)
    if len(ck["logits"]) == n_hard:
        hard_logits = ck["logits"].astype(np.float32)
        done_mask = ck["done_mask"].astype(bool)

with ThreadPoolExecutor(max_workers=2) as pool, torch.inference_mode():
    fut = pool.submit(load_rgb_image, hard_test_records[0][0], EVAL_MAX_SIDE)
    for idx in tqdm(range(n_hard), desc="Hard Test FT", mininterval=20.0):
        img = fut.result()
        if idx + 1 < n_hard:
            fut = pool.submit(load_rgb_image, hard_test_records[idx + 1][0], EVAL_MAX_SIDE)
        if done_mask[idx]:
            continue
        _, q_txt, opts = hard_test_records[idx]
        inp = prepare_inputs(build_prompt(q_txt, opts), img)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            last_l = model(**inp, use_cache=False).logits[0, -1, :].float()
        hard_logits[idx] = extract_5way_logits(last_l).cpu().numpy()
        done_mask[idx] = True
        del inp, last_l
        if int(done_mask.sum()) % CKPT_EVERY == 0:
            np.savez_compressed(CKPT_TEST_PATH, logits=hard_logits, done_mask=done_mask)

assert bool(done_mask.all())
full_logits = np.full((len(test_ids), 5), np.nan, dtype=np.float32)
full_probs = np.full((len(test_ids), 5), np.nan, dtype=np.float32)
evaluated_mask = np.zeros(len(test_ids), dtype=bool)
full_logits[hard_test_indices] = hard_logits
full_probs[hard_test_indices] = softmax(hard_logits.astype(np.float64), axis=1).astype(np.float32)
evaluated_mask[hard_test_indices] = True

np.savez_compressed(TEST_OUT_PATH, ids=test_ids.astype("U64"), letters=np.asarray(LETTERS, dtype="U1"), logits=full_logits, probs=full_probs, evaluated_mask=evaluated_mask)
METRICS_OUT_PATH.write_text(json.dumps({"fold0_hits": best_hits, "fold0_acc": round(best_hits / 596, 5), "fit_temperature": round(fit_t, 5), "hard_test_rows": int(evaluated_mask.sum()), "wall_minutes": round((time.perf_counter() - t_wall_start) / 60, 2)}, indent=2), encoding="utf-8")
log(f"[DONE] Mistral-3.2-24B FT: Fold-0 {best_hits}/596 ({best_hits/596:.5f}), HardTest={int(evaluated_mask.sum())}, wall={(time.perf_counter()-t_wall_start)/60:.1f}m")
