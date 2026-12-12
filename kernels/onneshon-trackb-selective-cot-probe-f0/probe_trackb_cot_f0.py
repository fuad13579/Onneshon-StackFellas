#!/usr/bin/env python3
"""
Onneshon — Track-B Selective CoT & High-Res (896px) Fold-0 Validation Probe
Separates resolution gain (576px -> 896px, enable_thinking=False) vs.
Chain-of-Thought gain (896px, enable_thinking=True) on the 120 lowest-margin Fold-0 rows.
"""

import ast
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

EXPECTED_FOLDS_SHA = "9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c"
MODEL_ID = "unsloth/Qwen3.8-27B-unsloth-bnb-4bit"
MAX_SIDE = 896
N_PROBE = 120
LETTERS = ["A", "B", "C", "D", "E"]
BASE_10K_HOURS = 9.43
ONSITE_CAP_HOURS = 12.00

INPUT_ROOT = Path("/kaggle/input")
OUT_DIR = Path("/kaggle/working/trackb_probe_f0")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT_NOTHINK = (
    "আপনি একজন দক্ষ বাংলা ভিজ্যুয়াল প্রশ্নোত্তর (VQA) বিশেষজ্ঞ। "
    "ছবিটি মনোযোগ দিয়ে দেখুন এবং প্রদত্ত পাঁচটি বিকল্প (A, B, C, D, E) থেকে "
    "সঠিক উত্তরটি বেছে নিন। শুধুমাত্র সঠিক বিকল্পের ইংরেজি অক্ষরটি (A, B, C, D অথবা E) লিখুন।"
)

SYSTEM_PROMPT_COT = (
    "আপনি একজন দক্ষ বাংলা ভিজ্যুয়াল প্রশ্নোত্তর (VQA) বিশেষজ্ঞ। "
    "ছবিটি মনোযোগ দিয়ে দেখুন, ছবির যেকোনো লেখা বা সূক্ষ্ম বিবরণ পরীক্ষা করুন, "
    "ধাপে ধাপে চিন্তা করে সঠিক উত্তরটি নির্ণয় করুন এবং একদম শেষে ঠিক এই ফরম্যাটে উত্তর লিখুন: Answer: X "
    "(যেখানে X হলো A, B, C, D অথবা E)।"
)


def log(msg: str) -> None:
    print(msg, flush=True)


def install_deps() -> None:
    log("[STEP 0] Ensuring transformers>=5.27.0, accelerate>=1.4.0, bitsandbytes>=0.46.0...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", "-U",
        "transformers>=5.27.0", "accelerate>=1.4.0", "bitsandbytes>=0.46.0",
    ])


def find_single(filename: str) -> Path:
    hits = sorted(INPUT_ROOT.rglob(filename))
    if not hits:
        raise FileNotFoundError(f"Could not find {filename} under {INPUT_ROOT}")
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


def clean_text(s) -> str:
    # Unicode NFC normalization preserving valid Bengali ZWJ/ZWNJ conjuncts
    s = unicodedata.normalize("NFC", str(s))
    return " ".join(s.replace("\ufeff", "").split()).strip()


def parse_options(row) -> dict:
    import numpy as np
    import pandas as pd
    for col in ["options_bn", "options"]:
        if col in row:
            val = row[col]
            if val is None or (isinstance(val, float) and np.isnan(val)):
                continue
            if isinstance(val, str):
                try:
                    val = json.loads(val)
                except Exception:
                    val = ast.literal_eval(val)
            if isinstance(val, dict):
                return {k: clean_text(val[k]) for k in LETTERS}
            if isinstance(val, (list, tuple, np.ndarray)) and len(val) == 5:
                return {LETTERS[i]: clean_text(val[i]) for i in range(5)}
    for prefix in ["option_", "opt_", ""]:
        cols = [f"{prefix}{k.lower()}" for k in LETTERS]
        if all(c in row for c in cols):
            return {LETTERS[i]: clean_text(row[cols[i]]) for i in range(5)}
    raise ValueError(f"Could not parse options from: {list(row.index)}")


def resolve_image_path(row, comp_path: Path) -> Path:
    import pandas as pd
    raw = next(
        str(row[c]).lstrip("/")
        for c in ["raw_image", "image", "image_path", "file_name"]
        if c in row and pd.notna(row[c])
    )
    for p in [comp_path / raw, comp_path / "train_images" / Path(raw).name, comp_path / "images" / Path(raw).name]:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing image: {raw}")


def load_rgb_image(path: Path, max_side: int = MAX_SIDE):
    from PIL import Image, ImageFile, ImageOps
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        # Aspect-preserving resize, no upscaling if smaller
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return im.copy()


def row_center(x):
    import numpy as np
    return (x - x.mean(axis=1, keepdims=True)).astype(np.float32)


def softmax_rows(x):
    import numpy as np
    s = x - x.max(axis=1, keepdims=True)
    e = np.exp(s)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def multiclass_logloss(probs, y_true) -> float:
    import numpy as np
    p = np.clip(probs[np.arange(len(y_true)), y_true], 1e-7, 1.0)
    return float(-np.log(p).mean())


def parse_cot_answer(raw_text: str):
    """Strict parse after </think>: Answer: X, fallback to last standalone [A-E] after </think>."""
    if "</think>" not in raw_text:
        return False, None, raw_text.strip()
    think_part, after_part = raw_text.split("</think>", 1)
    think_clean = " ".join(think_part.replace("<think>", "").split()).strip()

    m = re.search(r"Answer\s*:\s*([A-E])\b", after_part, flags=re.IGNORECASE)
    if m:
        return True, m.group(1).upper(), think_clean

    matches = re.findall(r"\b([A-E])\b", after_part)
    if matches:
        return True, matches[-1].upper(), think_clean

    return False, None, think_clean


def main() -> None:
    install_deps()

    import numpy as np
    import pandas as pd
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoModelForImageTextToText, AutoProcessor

    # ==========================================================================
    # STEP 1: VERIFY DATASETS & BUILD EXACT 3-MODEL FOLD-0 BASELINE
    # ==========================================================================
    folds_csv = find_single("folds.csv")
    actual_sha = hashlib.sha256(folds_csv.read_bytes()).hexdigest()
    assert actual_sha == EXPECTED_FOLDS_SHA, f"ABORT: folds.csv SHA-256 mismatch! {actual_sha}"
    log(f"[OK] folds.csv SHA-256 verified: {actual_sha}")

    comp_path = find_single("sample_submission.csv").parent
    folds_df = pd.read_csv(folds_csv)
    if "question_bn" not in folds_df.columns:
        raw_train = read_table(["train.jsonl", "train.csv", "train.json", "train.parquet"], comp_path)
        train_df = raw_train.merge(folds_df[["id", "fold"]], on="id", how="inner")
    else:
        train_df = folds_df.copy()

    fold0_df = train_df[train_df["fold"] == 0].reset_index(drop=True)
    assert len(fold0_df) == 596, f"Expected 596 Fold-0 rows, got {len(fold0_df)}"

    p_27b = find_single("oof_qwen38_27b_zs_logits.npy")
    p_9b = find_single("oof_qwen9b_zs_logits.npy")
    p_g4 = find_single("oof_gemma4_e4b_ft_tta_logits.npy")
    log(f"[OK] Loaded OOF logit arrays:\n  27B: {p_27b}\n  9B : {p_9b}\n  G4 : {p_g4}")

    l27 = np.load(p_27b).astype(np.float32)
    l9 = np.load(p_9b).astype(np.float32)
    lg4 = np.load(p_g4).astype(np.float32)
    assert l27.shape == (596, 5) and l9.shape == (596, 5) and lg4.shape == (596, 5)

    z27 = row_center(l27)
    z9 = row_center(l9)
    zg4 = row_center(lg4)
    z_blend = (0.45 * z27 + 0.15 * z9 + 0.40 * zg4).astype(np.float32)
    p_blend = softmax_rows(z_blend)

    y_true = np.array([LETTERS.index(str(a).strip().upper()) for a in fold0_df["answer"]], dtype=np.int64)
    pred_blend_idx = p_blend.argmax(axis=1)
    base_hits = int((pred_blend_idx == y_true).sum())
    base_acc = base_hits / 596.0
    base_logloss = multiclass_logloss(p_blend, y_true)
    log(f"[OK] Verified 3-Model Fold-0 Baseline: {base_hits}/596 ({base_acc:.5f}) | LogLoss={base_logloss:.5f}")
    assert base_hits == 426, f"Expected 426/596 baseline, got {base_hits}/596!"

    sorted_p = np.sort(p_blend, axis=1)
    margins = sorted_p[:, -1] - sorted_p[:, -2]
    pred_27b = z27.argmax(axis=1)
    pred_9b = z9.argmax(axis=1)
    pred_g4 = zg4.argmax(axis=1)
    disagree_all = np.array([len({int(pred_27b[i]), int(pred_9b[i]), int(pred_g4[i])}) > 1 for i in range(596)])

    order_by_margin = np.argsort(margins, kind="mergesort")
    probe_indices = order_by_margin[:N_PROBE]
    log(
        f"[OK] Selected {N_PROBE} lowest-margin Fold-0 rows "
        f"(margin range: [{margins[probe_indices[0]]:.5f}, {margins[probe_indices[-1]]:.5f}], "
        f"disagreements={int(disagree_all[probe_indices].sum())}/{N_PROBE}, "
        f"baseline_acc_on_120={(pred_blend_idx[probe_indices] == y_true[probe_indices]).mean():.4f})"
    )

    # ==========================================================================
    # STEP 2: LOAD QWEN3.8-27B (4-BIT, FP16 COMPUTE) & RUN PASS A + PASS B
    # ==========================================================================
    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 2, f"Need T4 x2; detected {n_gpus} GPU(s)."
    t_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map="auto",
        max_memory={0: "13.5GiB", 1: "13.5GiB"},
        attn_implementation="sdpa",
    )
    model.eval()
    for _, m in model.named_modules():
        if hasattr(m, "compute_dtype"):
            m.compute_dtype = torch.float16
    first_device = next(model.parameters()).device
    tokenizer = processor.tokenizer
    log(f"[OK] Loaded {MODEL_ID} in {time.perf_counter() - t_load:.1f}s | Entry device={first_device}")

    OPTION_TOKEN_IDS = {}
    for letter in LETTERS:
        ids = {
            tokenizer.encode(v, add_special_tokens=False)[0]
            for v in [letter, f" {letter}"]
            if len(tokenizer.encode(v, add_special_tokens=False)) == 1
        }
        assert ids, f"No single-token ID for {letter}"
        OPTION_TOKEN_IDS[letter] = sorted(ids)

    def build_prompt(question: str, options: dict, enable_thinking: bool) -> str:
        opt_block = "\n".join([f"{k}. {options[k]}" for k in LETTERS])
        if enable_thinking:
            sys_p = SYSTEM_PROMPT_COT
            usr_p = (
                f"প্রশ্ন: {question}\n\n"
                f"বিকল্পসমূহ:\n{opt_block}\n\n"
                f"ছবিটি ভালোভাবে দেখে ধাপে ধাপে চিন্তা করুন এবং শেষে লিখুন: Answer: X"
            )
        else:
            sys_p = SYSTEM_PROMPT_NOTHINK
            usr_p = f"প্রশ্ন: {question}\n\nবিকল্পসমূহ:\n{opt_block}\n\nসঠিক উত্তর (শুধুমাত্র A, B, C, D অথবা E):"
        messages = [
            {"role": "system", "content": [{"type": "text", "text": sys_p}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": usr_p}]},
        ]
        return processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )

    # --- Pass A: High-Res Only (896px, enable_thinking=False) ---
    log("\n[PASS A] Running 896px No-Think 5-way logit pass on 120 rows...")
    pass_a_logits = np.zeros((N_PROBE, 5), dtype=np.float32)
    t_a0 = time.perf_counter()
    with torch.inference_mode():
        for k, f_idx in enumerate(tqdm(probe_indices, desc="Pass A (896px No-Think)")):
            row = fold0_df.iloc[int(f_idx)]
            img = load_rgb_image(resolve_image_path(row, comp_path), MAX_SIDE)
            prompt = build_prompt(clean_text(row["question_bn"]), parse_options(row), enable_thinking=False)
            inp = processor(text=[prompt], images=[img], return_tensors="pt")
            inp = {kk: vv.to(first_device) if torch.is_tensor(vv) else vv for kk, vv in inp.items()}
            out = model(**inp, use_cache=False)
            last_l = out.logits[0, -1, :].float()
            if not torch.isfinite(last_l).all():
                last_l = torch.nan_to_num(last_l, nan=-1e4, posinf=1e4, neginf=-1e4)
            pass_a_logits[k] = [torch.logsumexp(last_l[OPTION_TOKEN_IDS[lt]], dim=0).item() for lt in LETTERS]
            del inp, out, last_l
            if (k + 1) % 30 == 0:
                torch.cuda.empty_cache()

    pass_a_sec = time.perf_counter() - t_a0
    pass_a_sps = pass_a_sec / N_PROBE
    np.save(OUT_DIR / "probe_120_27b_896_nothink_logits.npy", pass_a_logits)
    log(f"[PASS A DONE] {pass_a_sec / 60:.2f} min ({pass_a_sps:.3f} s/row)")

    # --- Pass B: High-Res + Selective CoT (896px, enable_thinking=True) ---
    log("\n[PASS B] Running 896px + Selective CoT (enable_thinking=True, max_new_tokens=256) on 120 rows...")
    cot_records = []
    t_b0 = time.perf_counter()
    with torch.inference_mode():
        for k, f_idx in enumerate(tqdm(probe_indices, desc="Pass B (896px CoT)")):
            t_r = time.perf_counter()
            row = fold0_df.iloc[int(f_idx)]
            q_clean = clean_text(row["question_bn"])
            img = load_rgb_image(resolve_image_path(row, comp_path), MAX_SIDE)
            prompt = build_prompt(q_clean, parse_options(row), enable_thinking=True)
            inp = processor(text=[prompt], images=[img], return_tensors="pt")
            inp = {kk: vv.to(first_device) if torch.is_tensor(vv) else vv for kk, vv in inp.items()}
            in_len = inp["input_ids"].shape[1]

            gen_ids = model.generate(**inp, max_new_tokens=256, do_sample=False)
            new_ids = gen_ids[0, in_len:]
            raw_gen = tokenizer.decode(new_ids, skip_special_tokens=True)
            parsed_ok, cot_letter, think_trace = parse_cot_answer(raw_gen)

            old_letter = LETTERS[int(pred_blend_idx[f_idx])]
            gt_letter = LETTERS[int(y_true[f_idx])]
            final_letter = cot_letter if parsed_ok else old_letter
            row_sec = time.perf_counter() - t_r

            cot_records.append({
                "rank_margin": k,
                "fold0_idx": int(f_idx),
                "id": str(row["id"]),
                "question_bn": q_clean,
                "gt": gt_letter,
                "old_pred_blend": old_letter,
                "margin": float(margins[f_idx]),
                "disagree_3m": bool(disagree_all[f_idx]),
                "parsed": bool(parsed_ok),
                "cot_letter": cot_letter if cot_letter else "",
                "final_cot_pred": final_letter,
                "gen_tokens": int(len(new_ids)),
                "latency_sec": round(row_sec, 3),
                "think_snippet": think_trace[:220],
                "raw_generated": raw_gen,
            })
            del inp, gen_ids
            if (k + 1) % 30 == 0:
                torch.cuda.empty_cache()

    pass_b_sec = time.perf_counter() - t_b0
    pass_b_sps = pass_b_sec / N_PROBE
    cot_df = pd.DataFrame(cot_records)
    cot_df.to_csv(OUT_DIR / "probe_120_cot_results.csv", index=False)
    log(f"[PASS B DONE] {pass_b_sec / 60:.2f} min ({pass_b_sps:.3f} s/row)")

    # ==========================================================================
    # STEP 3: THRESHOLD SWEEP, FLIP AUDIT & ONSITE BUDGET REPORT
    # ==========================================================================
    # Ablation 1: 896px No-Think Re-Blend on 120 rows
    z27_896_probe = row_center(pass_a_logits)
    z_blend_a1 = z_blend.copy()
    z_blend_a1[probe_indices] = 0.45 * z27_896_probe + 0.15 * z9[probe_indices] + 0.40 * zg4[probe_indices]
    p_blend_a1 = softmax_rows(z_blend_a1)
    pred_a1 = p_blend_a1.argmax(axis=1)
    a1_hits = int((pred_a1 == y_true).sum())
    a1_acc = a1_hits / 596.0
    a1_logloss = multiclass_logloss(p_blend_a1, y_true)
    a1_w2r = int(((pred_blend_idx[probe_indices] != y_true[probe_indices]) & (pred_a1[probe_indices] == y_true[probe_indices])).sum())
    a1_r2w = int(((pred_blend_idx[probe_indices] == y_true[probe_indices]) & (pred_a1[probe_indices] != y_true[probe_indices])).sum())

    # Ablation 2: 896px + CoT Routing Cutoffs
    parsed_rate = float(cot_df["parsed"].mean())
    parsed_cnt = int(cot_df["parsed"].sum())
    mean_gen_toks = float(cot_df["gen_tokens"].mean())

    def eval_cutoff(name: str, mask_subset: np.ndarray):
        routed_idxs = probe_indices[mask_subset]
        new_preds = pred_blend_idx.copy()
        for r_pos in np.where(mask_subset)[0]:
            f_i = int(probe_indices[r_pos])
            new_preds[f_i] = LETTERS.index(cot_df.iloc[r_pos]["final_cot_pred"])
        w2r = int(((pred_blend_idx[routed_idxs] != y_true[routed_idxs]) & (new_preds[routed_idxs] == y_true[routed_idxs])).sum())
        r2w = int(((pred_blend_idx[routed_idxs] == y_true[routed_idxs]) & (new_preds[routed_idxs] != y_true[routed_idxs])).sum())
        hits = int((new_preds == y_true).sum())
        acc = hits / 596.0
        frac = len(routed_idxs) / 596.0
        extra_hrs = (frac * 10000.0 * pass_b_sps) / 3600.0
        proj_hrs = BASE_10K_HOURS + extra_hrs
        return {
            "cutoff": name,
            "rows_routed": int(len(routed_idxs)),
            "wrong_to_right": w2r,
            "right_to_wrong": r2w,
            "net_delta": w2r - r2w,
            "new_fold0_hits": hits,
            "new_fold0_acc": round(acc, 5),
            "projected_10k_onsite_hrs": round(proj_hrs, 2),
            "within_12hr_cap": bool(proj_hrs <= ONSITE_CAP_HOURS),
        }

    m_top5 = np.arange(N_PROBE) < 30
    m_top10 = np.arange(N_PROBE) < 60
    m_top15 = np.arange(N_PROBE) < 90
    m_top20 = np.arange(N_PROBE) < 120
    m_dis = cot_df["disagree_3m"].values

    sweep_rows = [
        eval_cutoff("Top 5% (30 rows)", m_top5),
        eval_cutoff("Top 10% (60 rows)", m_top10),
        eval_cutoff("Top 15% (90 rows)", m_top15),
        eval_cutoff("Top 20% (120 rows)", m_top20),
        eval_cutoff("3-Model Disagreement Only", m_dis),
    ]

    log("\n" + "=" * 76)
    log("TRACK-B SELECTIVE CoT & 896px FOLD-0 PROBE SUMMARY")
    log("=" * 76)
    log(f"Baseline 3-Model Blend (576px): {base_hits}/596 ({base_acc:.5f}) | LogLoss={base_logloss:.5f}")
    log(
        f"Ablation 1 — 896px No-Think Re-Blend (120 rows): {a1_hits}/596 ({a1_acc:.5f}) | "
        f"W->R={a1_w2r}, R->W={a1_r2w}, Net={a1_w2r - a1_r2w:+d} | LogLoss={a1_logloss:.5f} | "
        f"Speed={pass_a_sps:.3f}s/row"
    )
    log(
        f"Ablation 2 — 896px + CoT (enable_thinking=True): "
        f"Parsed={parsed_cnt}/{N_PROBE} ({parsed_rate:.1%}) | Mean gen tokens={mean_gen_toks:.1f} | Speed={pass_b_sps:.3f}s/row"
    )
    log("\nCutoff Sweep:")
    log(f"{'Cutoff':28s} | {'Routed':6s} | {'W->R':4s} | {'R->W':4s} | {'Net':4s} | {'Fold-0 CV':15s} | {'10k Hrs':7s}")
    log("-" * 82)
    for sr in sweep_rows:
        log(
            f"{sr['cutoff']:28s} | {sr['rows_routed']:6d} | {sr['wrong_to_right']:4d} | "
            f"{sr['right_to_wrong']:4d} | {sr['net_delta']:+4d} | "
            f"{sr['new_fold0_acc']:.5f} ({sr['new_fold0_hits']}/596) | {sr['projected_10k_onsite_hrs']:6.2f}h"
        )

    w2r_df = cot_df[(cot_df["old_pred_blend"] != cot_df["gt"]) & (cot_df["final_cot_pred"] == cot_df["gt"])]
    r2w_df = cot_df[(cot_df["old_pred_blend"] == cot_df["gt"]) & (cot_df["final_cot_pred"] != cot_df["gt"])]

    log(f"\n--- 5 Examples of Wrong -> Right Flips (Total={len(w2r_df)}) ---")
    for _, r in w2r_df.head(5).iterrows():
        log(f"  [id={r['id']}] GT={r['gt']} | old={r['old_pred_blend']} -> CoT={r['final_cot_pred']} | Q={r['question_bn'][:70]} | think={r['think_snippet'][:120]}")

    log(f"\n--- 5 Examples of Right -> Wrong Regressions (Total={len(r2w_df)}) ---")
    for _, r in r2w_df.head(5).iterrows():
        log(f"  [id={r['id']}] GT={r['gt']} | old={r['old_pred_blend']} -> CoT={r['final_cot_pred']} | Q={r['question_bn'][:70]} | think={r['think_snippet'][:120]}")

    summary = {
        "folds_sha256": actual_sha,
        "baseline": {"hits": base_hits, "acc": round(base_acc, 5), "logloss": round(base_logloss, 5)},
        "ablation1_896_nothink": {
            "rows_routed": N_PROBE,
            "wrong_to_right": a1_w2r,
            "right_to_wrong": a1_r2w,
            "net_delta": a1_w2r - a1_r2w,
            "hits": a1_hits,
            "acc": round(a1_acc, 5),
            "logloss": round(a1_logloss, 5),
            "sec_per_sample": round(pass_a_sps, 4),
        },
        "ablation2_896_cot": {
            "parsed_count": parsed_cnt,
            "parsed_rate": round(parsed_rate, 4),
            "mean_gen_tokens": round(mean_gen_toks, 2),
            "sec_per_sample": round(pass_b_sps, 4),
            "cutoff_sweep": sweep_rows,
        },
    }
    (OUT_DIR / "run_metrics_trackb_probe_f0.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("\n[DONE] Saved run_metrics_trackb_probe_f0.json, probe_120_27b_896_nothink_logits.npy, probe_120_cot_results.csv")


if __name__ == "__main__":
    main()
