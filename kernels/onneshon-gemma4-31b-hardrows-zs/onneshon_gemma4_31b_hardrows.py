"""
Onneshon — Gemma 4 31B-it (Dense 31B, 4-bit NF4, 560 soft tokens) Interactive Hard-Row Zero-Shot Pass 1
Target: Fold-0 (n = 596) + up to 1,200 Low-Margin Test Rows on Interactive Kaggle GPU T4 x2 (Internet = On)
Prints live Fold-0 running accuracy every 50 rows and checkpoints every 150 rows.
"""

import gc
import importlib.metadata
import os
import subprocess
import sys

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def log(msg: str) -> None:
    print(msg, flush=True)


# Free any previous model left in memory if running inside a warm Interactive session
for _stale in ("model", "base_model", "processor", "optimizer", "scheduler"):
    if _stale in globals():
        try:
            del globals()[_stale]
        except Exception:
            pass
gc.collect()
try:
    import torch as _t
    if _t.cuda.is_available():
        _t.cuda.empty_cache()
except Exception:
    pass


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
        import transformers
        if _ver_tuple(transformers.__version__) < (5, 5, 0):
            need_install = True
    except Exception as exc:
        log(f"[DEPS] Missing/outdated package ({exc}); installing...")
        need_install = True

    if need_install:
        pinned = []
        for pkg in ("torch", "torchvision", "torchaudio", "triton"):
            try:
                pinned.append(f"{pkg}=={importlib.metadata.version(pkg)}")
            except Exception:
                pass
        c_path = "/tmp/pip_constraints_g31b.txt"
        with open(c_path, "w", encoding="utf-8") as f:
            f.write("\n".join(pinned) + "\n")
        subprocess.check_call(
            [
                sys.executable, "-m", "pip", "install", "-q", "-U",
                "-c", c_path,
                "transformers>=5.5.0",
                "bitsandbytes>=0.49.0",
                "accelerate>=1.4.0",
                "sentencepiece>=0.2.0",
            ]
        )
        log("[DEPS] Package install/upgrade complete.")


ensure_deps()

import ast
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
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ==============================================================================
# 1. CONFIGURATION & CONSTANTS
# ==============================================================================
EXPECTED_FOLDS_SHA = "9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c"
MODEL_CANDIDATES = [
    "/kaggle/input/models/google/gemma-4/transformers/gemma-4-31b-it/1",
    "unsloth/gemma-4-31B-it-unsloth-bnb-4bit",
    "unsloth/gemma-4-31B-it",
]

MAX_SOFT_TOKENS = 560
MAX_SIDE = 1024
MAX_HARD_TEST = 1200
MARGIN_THRESHOLD = 0.65
FALLBACK_START = 0
FALLBACK_END = 1200
CKPT_EVERY = 150
ADD_SPECIAL_TOKENS = True

LETTERS = ["A", "B", "C", "D", "E"]
CANONICAL_ORDER = [0, 1, 2, 3, 4]

INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")
CKPT_OOF_PATH = WORK_ROOT / "ckpt_gemma4_31b_oof.npz"
CKPT_TEST_PATH = WORK_ROOT / "ckpt_gemma4_31b_hard_test.npz"
OOF_OUT_PATH = WORK_ROOT / "gemma4_31b_pass1_oof.npz"
TEST_OUT_PATH = WORK_ROOT / "gemma4_31b_hard_test.npz"
METRICS_OUT_PATH = WORK_ROOT / "run_metrics_gemma4_31b_hardrows.json"

SYSTEM_PROMPT = (
    "আপনি একজন দক্ষ বাংলা ভিজ্যুয়াল প্রশ্নোত্তর (VQA) বিশেষজ্ঞ। "
    "ছবিটি মনোযোগ দিয়ে দেখুন এবং প্রদত্ত পাঁচটি বিকল্প (A, B, C, D, E) থেকে "
    "সঠিক উত্তরটি বেছে নিন। শুধুমাত্র সঠিক বিকল্পের ইংরেজি অক্ষরটি (A, B, C, D অথবা E) লিখুন।"
)


# ==============================================================================
# 2. HARDWARE, DATA ALIGNMENT & HARD-ROW SELECTION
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
    return " ".join(s.replace("\u200b", "").replace("\ufeff", "").split()).strip()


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


def load_rgb_image(path: Path, max_side: int = MAX_SIDE) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.BICUBIC)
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

folds_df = pd.read_csv(folds_csv)
train_df = read_table(["train.jsonl", "train.csv", "train.json", "train.parquet"], COMP_DIR)
test_df = read_table(["test.jsonl", "test.csv", "test.json", "test.parquet"], COMP_DIR)
if "fold" not in train_df.columns:
    train_df = train_df.merge(folds_df[["id", "fold"]], on="id", how="inner", validate="one_to_one")
assert len(train_df) == 2976

fold0_df = train_df[train_df["fold"] == 0].reset_index(drop=True)
assert len(fold0_df) == 596 and len(test_df) == 3947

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


def select_hard_test_indices(test_ids_arr: np.ndarray) -> np.ndarray:
    n_test = len(test_ids_arr)
    id_to_idx = {tid: idx for idx, tid in enumerate(test_ids_arr.tolist())}

    hard_csvs = sorted(INPUT_ROOT.rglob("hard_rows.csv"))
    if hard_csvs:
        hdf = pd.read_csv(hard_csvs[0])
        if "margin" in hdf.columns:
            hdf = hdf.sort_values("margin", ascending=True)
        id_col = "id" if "id" in hdf.columns else hdf.columns[0]
        sel_arr = np.array([id_to_idx[str(x)] for x in hdf[id_col].tolist() if str(x) in id_to_idx][:MAX_HARD_TEST], dtype=np.int64)
        log(f"[HARD ROWS] Source={hard_csvs[0]} | count={len(sel_arr)}")
        return sel_arr

    npz_cands = [p for p in sorted(INPUT_ROOT.rglob("*.npz")) if "test" in p.name.lower() and "ckpt" not in p.name.lower()]
    def _rank_npz(p: Path):
        s = str(p).lower()
        return (
            0 if any(k in s for k in ("stack", "4model", "blend", "ensemble")) else (1 if "26b" in s else 2),
            "checkpoints" in s,
            len(p.parts),
        )

    for p in sorted(npz_cands, key=_rank_npz):
        try:
            z = np.load(p, allow_pickle=True)
            files = set(z.files)
            pk = next((k for k in ("probs", "tta_probs", "raw_probs", "pass1_probs") if k in files), None)
            if pk is None or z[pk].shape != (n_test, 5):
                continue
            probs = z[pk].astype(np.float64)
            if "ids" in files:
                pos = {str(x): i for i, x in enumerate(z["ids"].tolist())}
                if not all(tid in pos for tid in test_ids_arr.tolist()):
                    continue
                probs = probs[[pos[tid] for tid in test_ids_arr.tolist()]]
            s_probs = np.sort(probs, axis=1)
            margins = s_probs[:, -1] - s_probs[:, -2]
            cand_idx = np.flatnonzero(margins < MARGIN_THRESHOLD)
            sel_arr = cand_idx[np.argsort(margins[cand_idx])][:MAX_HARD_TEST].astype(np.int64)
            sel_margins = margins[sel_arr]
            log(f"[HARD ROWS] Source={p.name} | selected={len(sel_arr)} | margin=[{sel_margins.min():.4f}, {sel_margins.max():.4f}]")
            return sel_arr
        except Exception:
            continue

    log(f"[WARNING] No hard_rows.csv or Test .npz found; falling back to [{FALLBACK_START}:{FALLBACK_END}].")
    return np.arange(FALLBACK_START, min(FALLBACK_END, n_test), dtype=np.int64)


hard_test_indices = select_hard_test_indices(test_ids)
oof_records = [(resolve_image_path(row, COMP_DIR, "train"), clean_text(row.get("question_bn", row.get("question", ""))), parse_options(row)) for _, row in fold0_df.iterrows()]
hard_test_records = [(resolve_image_path(test_df.iloc[idx], COMP_DIR, "test"), clean_text(test_df.iloc[idx].get("question_bn", test_df.iloc[idx].get("question", ""))), parse_options(test_df.iloc[idx])) for idx in hard_test_indices]
log(f"[OK] Verified image paths: Fold-0 n={len(oof_records)} | Hard Test n={len(hard_test_records)}")


# ==============================================================================
# 3. LOAD Gemma 4 31B-it (4-BIT NF4 ACROSS T4 x2) + TURING FP16 SAFEGUARDS
# ==============================================================================
t_load = time.perf_counter()
loaded_model_id = None
processor = None
model = None

for cand_id in MODEL_CANDIDATES:
    if cand_id.startswith("/kaggle/") and not Path(cand_id).exists():
        continue
    try:
        log(f"\n[LOAD] Trying {cand_id} across T4 x2 (max_memory 10.5GiB / 14.0GiB)...")
        processor = AutoProcessor.from_pretrained(cand_id)
        if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_soft_tokens"):
            processor.image_processor.max_soft_tokens = MAX_SOFT_TOKENS
            log(f"[IMAGE PROCESSOR] max_soft_tokens = {processor.image_processor.max_soft_tokens}")

        is_prequant = "bnb-4bit" in cand_id.lower()
        load_kwargs = dict(
            device_map="auto",
            max_memory={0: "10.5GiB", 1: "14.0GiB"},
            dtype=torch.float16,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        if not is_prequant:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        model = AutoModelForImageTextToText.from_pretrained(cand_id, **load_kwargs)
        loaded_model_id = cand_id
        break
    except Exception as exc:
        log(f"[WARN] Failed loading {cand_id}: {exc}")
        gc.collect()
        torch.cuda.empty_cache()

assert model is not None, f"Could not load any Gemma 4 31B candidate from {MODEL_CANDIDATES}!"
model.eval()

# Repair any misclassified unquantized Linear4bit modules + enforce pure FP16 on Turing T4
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
if repaired_names:
    log(f"[REPAIR] Converted {len(repaired_names)} unquantized Linear4bit module(s): {repaired_names}")

n_4bit, n_bf16 = 0, 0
for _, m in model.named_modules():
    if hasattr(m, "compute_dtype"):
        m.compute_dtype = torch.float16
        n_4bit += 1
    qs = getattr(m, "quant_state", None) or getattr(getattr(m, "weight", None), "quant_state", None)
    if qs is not None and getattr(qs, "dtype", None) == torch.bfloat16:
        qs.dtype = torch.float16
for p in model.parameters():
    if p.is_floating_point() and not hasattr(p, "quant_state") and p.dtype != torch.float16:
        p.data = p.data.to(torch.float16)
        n_bf16 += 1
for buf in model.buffers():
    if buf is not None and buf.is_floating_point() and not hasattr(buf, "quant_state") and buf.dtype != torch.float16:
        buf.data = buf.data.to(torch.float16)

device_map = getattr(model, "hf_device_map", {})
offloaded = [k for k, v in device_map.items() if str(v) in ("cpu", "disk")]
log(f"[OK] Loaded {loaded_model_id} in {time.perf_counter()-t_load:.1f}s | 4-bit={n_4bit} | bf16->fp16={n_bf16} | offloaded={len(offloaded)}")
assert not offloaded, f"ABORT: CPU/disk offload detected: {offloaded[:10]}"

FIRST_DEVICE = torch.device("cuda:0")
for i in range(n_gpus):
    log(f"  GPU {i} VRAM: allocated={torch.cuda.memory_allocated(i)/1e9:.2f} GB | reserved={torch.cuda.memory_reserved(i)/1e9:.2f} GB")

tokenizer = processor.tokenizer
OPTION_TOKEN_IDS = {}
for letter in LETTERS:
    ids = {
        tokenizer.encode(v, add_special_tokens=False)[0]
        for v in (letter, f" {letter}")
        if len(tokenizer.encode(v, add_special_tokens=False)) == 1
    }
    assert ids, f"No single-token ID found for {letter}!"
    OPTION_TOKEN_IDS[letter] = sorted(ids)
log(f"[OK] Option Token IDs (A-E): {OPTION_TOKEN_IDS}")


def build_prompt(question: str, opt_list: list) -> str:
    opt_block = "\n".join([f"{LETTERS[i]}. {opt_list[i]}" for i in CANONICAL_ORDER])
    user_text = f"প্রশ্ন: {question}\n\nবিকল্পসমূহ:\n{opt_block}\n\nসঠিক উত্তর (শুধুমাত্র A, B, C, D অথবা E):"
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
    ]
    try:
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prepare_inputs(prompt_text: str, img: Image.Image) -> dict:
    kwargs = {"text": [prompt_text], "images": [img], "return_tensors": "pt", "padding": True}
    try:
        batch = processor(**kwargs, add_special_tokens=ADD_SPECIAL_TOKENS)
    except TypeError:
        batch = processor(**kwargs)
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            if v.is_floating_point():
                out[k] = v.to(device=FIRST_DEVICE, dtype=torch.float16)
            else:
                out[k] = v.to(device=FIRST_DEVICE)
        else:
            out[k] = v
    return out


# ==============================================================================
# 4. 5-ROW PRE-FLIGHT + logits_to_keep CHECK
# ==============================================================================
log("\n" + "=" * 72)
log("[PRE-FLIGHT] 5-Row Fold-0 Answer-Boundary & logits_to_keep Check")
log("=" * 72)

use_logits_to_keep = False
with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
    pr0 = build_prompt(oof_records[0][1], oof_records[0][2])
    log(f"[PRE-FLIGHT] Prompt tail: {repr(pr0[-140:])}")
    inp0 = prepare_inputs(pr0, load_rgb_image(oof_records[0][0], MAX_SIDE))
    out_full = model(**inp0, use_cache=False).logits[0, -1, :].float()
    try:
        out_keep = model(**inp0, use_cache=False, logits_to_keep=1).logits[0, -1, :].float()
        s_f = np.array([torch.logsumexp(out_full[OPTION_TOKEN_IDS[lt]], dim=0).item() for lt in LETTERS])
        s_k = np.array([torch.logsumexp(out_keep[OPTION_TOKEN_IDS[lt]], dim=0).item() for lt in LETTERS])
        if float(np.abs(s_f - s_k).max()) < 5e-2:
            use_logits_to_keep = True
            log("[PRE-FLIGHT] logits_to_keep=1 verified -> enabled!")
    except Exception:
        pass
    del inp0, out_full

    pf_hits, pf_boundary_ok = 0, 0
    for idx in range(5):
        t_r = time.perf_counter()
        im_p, q_p, opt_p = oof_records[idx]
        im_obj = load_rgb_image(im_p, MAX_SIDE)
        inp = prepare_inputs(build_prompt(q_p, opt_p), im_obj)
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
        log(f"  [Pre-Flight #{idx}] Pred={pred} (GT={gt}) | {time.perf_counter()-t_r:.2f}s | Top-5={top5_disp}")
        del inp, out, last_l

assert pf_boundary_ok >= 4, f"ABORT: Only {pf_boundary_ok}/5 pre-flight rows had A-E in Top-2!"
log(f"[OK] Pre-flight PASSED: {pf_hits}/5 hits | {pf_boundary_ok}/5 boundary OK.")
torch.cuda.empty_cache()


# ==============================================================================
# 5. CHECKPOINTED INFERENCE WITH LIVE RUNNING ACCURACY
# ==============================================================================
def run_split_inference(records, ckpt_path: Path, desc: str, gold_y=None):
    n_rows = len(records)
    logits = np.zeros((n_rows, 5), dtype=np.float32)
    done_mask = np.zeros(n_rows, dtype=bool)

    if ckpt_path.exists():
        ck = np.load(ckpt_path, allow_pickle=False)
        if len(ck["logits"]) == n_rows:
            logits = ck["logits"].astype(np.float32)
            done_mask = ck["done_mask"].astype(bool)
            log(f"[RESUME {desc}] Loaded {int(done_mask.sum())}/{n_rows} completed rows.")

    t0 = time.perf_counter()
    processed_now = 0
    fwd_kwargs = {"use_cache": False, **({"logits_to_keep": 1} if use_logits_to_keep else {})}
    with ThreadPoolExecutor(max_workers=2) as pool, torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        fut = pool.submit(load_rgb_image, records[0][0], MAX_SIDE)
        for idx in tqdm(range(n_rows), desc=desc, mininterval=15.0):
            img = fut.result()
            if idx + 1 < n_rows:
                fut = pool.submit(load_rgb_image, records[idx + 1][0], MAX_SIDE)
            if done_mask[idx]:
                continue

            _, q_txt, opts = records[idx]
            inp = prepare_inputs(build_prompt(q_txt, opts), img)
            last_l = model(**inp, **fwd_kwargs).logits[0, -1, :].float()
            logits[idx] = np.array([torch.logsumexp(last_l[OPTION_TOKEN_IDS[lt]], dim=0).item() for lt in LETTERS], dtype=np.float32)
            done_mask[idx] = True
            processed_now += 1
            del inp, last_l

            if processed_now % 50 == 0:
                rpm = processed_now / max((time.perf_counter() - t0) / 60.0, 1e-6)
                extra = ""
                if gold_y is not None:
                    h_now = int((logits[done_mask].argmax(1) == gold_y[done_mask]).sum())
                    d_now = int(done_mask.sum())
                    extra = f" | running_acc={h_now}/{d_now} ({h_now/d_now:.5f})"
                log(f"  [{desc}] {int(done_mask.sum())}/{n_rows} | {rpm:.2f} rows/min{extra}")

            if processed_now % CKPT_EVERY == 0:
                np.savez_compressed(ckpt_path, logits=logits, done_mask=done_mask)

    elapsed = time.perf_counter() - t0
    assert bool(done_mask.all()), f"Incomplete {desc}: {int(done_mask.sum())}/{n_rows}"
    np.savez_compressed(ckpt_path, logits=logits, done_mask=done_mask)
    rpm = processed_now / max(elapsed / 60.0, 1e-6)
    return logits, elapsed, rpm


# ==============================================================================
# 6. RUN FOLD-0 FIRST, THEN HARD TEST ROWS (<=1,200), SAVE MASKED OUTPUTS
# ==============================================================================
oof_logits, oof_sec, oof_rpm = run_split_inference(oof_records, CKPT_OOF_PATH, "Fold-0 Gemma-4-31B", gold_y=y_true)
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

eta_hard_min = len(hard_test_records) / max(oof_rpm, 1e-6)
log("\n" + "=" * 72)
log("FOLD-0 GEMMA 4 31B-IT RESULTS")
log("=" * 72)
log(f"Fold-0 Accuracy     : {oof_acc:.5f} ({oof_hits}/596)")
log(f"Raw / Calibrated NLL: {oof_raw_nll:.5f} / {oof_cal_nll:.5f} (T = {fit_t:.4f})")
log(f"Fold-0 Throughput   : {oof_rpm:.2f} rows/min ({oof_sec / 60:.1f} min)")
log(f"Hard Test ETA       : ~{eta_hard_min:.1f} min for {len(hard_test_records)} rows")
log(f"Saved OOF           : {OOF_OUT_PATH}")

gc.collect()
torch.cuda.empty_cache()

hard_logits, test_sec, test_rpm = run_split_inference(hard_test_records, CKPT_TEST_PATH, "Hard Test Gemma-4-31B")
hard_probs = softmax(hard_logits.astype(np.float64), axis=1).astype(np.float32)

full_logits = np.full((len(test_ids), 5), np.nan, dtype=np.float32)
full_probs = np.full((len(test_ids), 5), np.nan, dtype=np.float32)
evaluated_mask = np.zeros(len(test_ids), dtype=bool)
full_logits[hard_test_indices] = hard_logits
full_probs[hard_test_indices] = hard_probs
evaluated_mask[hard_test_indices] = True

np.savez_compressed(
    TEST_OUT_PATH,
    ids=test_ids.astype("U64"),
    letters=np.asarray(LETTERS, dtype="U1"),
    logits=full_logits,
    probs=full_probs,
    evaluated_mask=evaluated_mask,
)

total_wall_sec = time.perf_counter() - t_wall_start
METRICS_OUT_PATH.write_text(
    json.dumps(
        {
            "loaded_model_id": loaded_model_id,
            "max_soft_tokens": MAX_SOFT_TOKENS,
            "fold0_hits": oof_hits,
            "fold0_acc": round(oof_acc, 5),
            "fold0_raw_nll": round(oof_raw_nll, 5),
            "fold0_cal_nll": round(oof_cal_nll, 5),
            "fit_temperature": round(fit_t, 5),
            "hard_test_rows": int(evaluated_mask.sum()),
            "oof_rows_per_min": round(oof_rpm, 2),
            "test_rows_per_min": round(test_rpm, 2),
            "total_wall_minutes": round(total_wall_sec / 60.0, 2),
        },
        indent=2,
    ),
    encoding="utf-8",
)
log(f"[DONE] Gemma-4-31B: Fold-0={oof_hits}/596 ({oof_acc:.5f}) | HardTest={int(evaluated_mask.sum())} | wall={total_wall_sec/60:.1f}m")
