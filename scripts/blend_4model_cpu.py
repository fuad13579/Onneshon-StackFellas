#!/usr/bin/env python3
"""
Pure-CPU 4-Model Ensemble Evaluation & Blending Script (`blend_4model_cpu.py`, 0 GPU required).

Models:
  1. Gemma 4 26B-A4B (560 soft tokens, 2x Cyclic TTA, Zero-Shot)
  2. Qwen3-VL-8B-Instruct (896px, 2x Cyclic TTA, Vision+Language QLoRA FT)
  3. Gemma 4 E4B (560 soft tokens, 2x Cyclic TTA, Vision+Language QLoRA FT)
  4. Qwen3.8-27B (576px, 4-bit Zero-Shot)

Features:
  - Auto-discovers `.npz` (and `.npy` fallback for 27B) across local workspace & `/kaggle/input/`.
  - Verifies SHA-256 of `folds.csv` (`9421cb7f...`), exact ID alignment on Fold-0 (`596` rows)
    and Test (`3,947` rows), and `(N, 5)` probability simplex invariants (sum=1.0, 0 NaNs).
  - Audits candidate performance specifically on the 3-model baseline's `111` misses vs `485` hits.
  - Evaluates Linear Probability Pooling and Log-Odds / Geometric Pooling with regularized
    Temperature-Scaled Nelder-Mead (`T_m in [0.5, 2.5]`, `w_m >= 0`, `sum(w_m) = 1`, mild L2 penalty
    toward uniform weights) using Stratified 5-Fold Nested Out-of-Fold CV inside the 596 Fold-0 rows.
  - Exports `submission_4model_cpu.csv`, `oof_4model.npz`, and `test_4model.npz` ONLY if nested
    Fold-0 CV strictly beats `0.81376` (`> 485/596`) and improves nested log-loss.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax, softmax

ROOT = Path(__file__).resolve().parents[1]
LETTERS = np.array(list("ABCDE"))
EXPECTED_FOLDS_SHA = "9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c"
BASELINE_3M_HITS = 485
BASELINE_3M_ACC = 485 / 596.0  # 0.813758 -> 0.81376


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"[VALIDATION ERROR] {msg}")


def multiclass_nll_from_probs(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.log(p).mean())


def multiclass_nll_from_logp(logp: np.ndarray, y: np.ndarray) -> float:
    return float(-logp[np.arange(len(y)), y].mean())


def row_center(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=-1, keepdims=True)).astype(np.float64)


def search_roots(extra_dirs=None) -> list:
    roots = []
    for cand in [
        *(extra_dirs or []),
        ROOT,
        ROOT / "error_audit_work",
        Path("/kaggle/input"),
        Path("/kaggle/working"),
    ]:
        p = Path(cand)
        if p.exists() and p not in roots:
            roots.append(p)
    return roots


def find_file_Matching(roots: list, predicates) -> Path | None:
    hits = []
    for r in roots:
        for f in r.rglob("*"):
            if not f.is_file():
                continue
            low = f.name.lower()
            full_low = str(f).lower()
            if all(pred(low, full_low) for pred in predicates):
                hits.append(f)
    if not hits:
        return None
    # Prefer top-level final exports over checkpoints/upload staging folders, most recently modified
    hits.sort(
        key=lambda p: (
            "checkpoints" in str(p).lower(),
            "dataset_upload" in str(p).lower() or "submission_dataset" in str(p).lower(),
            len(p.parts),
            -p.stat().st_mtime,
        )
    )
    return hits[0]


def load_ground_truth_and_test_ids(roots: list):
    folds_p = find_file_Matching(roots, [lambda fn, _: fn in ("folds.csv", "train_folds.csv")])
    require(folds_p is not None, "Could not locate folds.csv in workspace or /kaggle/input!")
    sha = hashlib.sha256(folds_p.read_bytes()).hexdigest()
    require(sha == EXPECTED_FOLDS_SHA, f"folds.csv SHA-256 mismatch: {sha} != {EXPECTED_FOLDS_SHA}")

    folds_df = pd.read_csv(folds_p)
    require(len(folds_df) == 2976, f"Expected 2976 rows in folds.csv, got {len(folds_df)}")

    if "answer" in folds_df.columns:
        fold0_df = folds_df[folds_df["fold"] == 0].reset_index(drop=True)
    else:
        train_p = find_file_Matching(roots, [lambda fn, _: fn in ("train.jsonl", "train.csv")])
        require(train_p is not None, "Could not locate train.jsonl or train.csv for Fold-0 ground truth!")
        if train_p.suffix == ".jsonl":
            raw_train = pd.read_json(train_p, lines=True)
        else:
            raw_train = pd.read_csv(train_p)
        fold0_df = raw_train.merge(folds_df[["id", "fold"]], on="id", validate="one_to_one").query("fold == 0").reset_index(drop=True)

    require(len(fold0_df) == 596, f"Expected 596 Fold-0 rows, got {len(fold0_df)}")
    oof_ids = fold0_df["id"].astype(str).to_numpy()
    gold_letters = fold0_df["answer"].astype(str).str.strip().str.upper().to_numpy()
    require(np.isin(gold_letters, LETTERS).all(), "Invalid Fold-0 gold labels")
    y = np.searchsorted(LETTERS, gold_letters)

    sub_p = find_file_Matching(roots, [lambda fn, _: fn in ("sample_submission.csv", "test.csv", "test_ids.csv")])
    require(sub_p is not None, "Could not locate sample_submission.csv / test.csv / test_ids.csv!")
    sub_df = pd.read_csv(sub_p)
    id_col = sub_df.columns[0]
    require(len(sub_df) == 3947 and sub_df[id_col].is_unique and not sub_df[id_col].isna().any(),
            f"Expected 3947 unique test IDs in {sub_p}, got {len(sub_df)}")
    test_ids = sub_df[id_col].astype(str).to_numpy()

    print(f"[OK] Ground-truth verified: folds.csv SHA-256={sha[:16]}... | Fold-0 n={len(oof_ids)} | Test n={len(test_ids)}")
    return oof_ids, y, test_ids


def ensure_qwen27b_npz(roots: list, oof_ids: np.ndarray, test_ids: np.ndarray):
    """Ensure Qwen3.8-27B (576px, ZS) is packaged as standard (ids, logits, probs) .npz if only .npy/ckpt.npz exists."""
    q27_dir = ROOT / "error_audit_work" / "qwen38_27b_zs"
    oof_out = q27_dir / "oof_qwen38_27b_576_zs_f0.npz"
    tst_out = q27_dir / "test_qwen38_27b_576_zs_f0.npz"
    if oof_out.exists() and tst_out.exists():
        try:
            with np.load(oof_out, allow_pickle=False) as zo, np.load(tst_out, allow_pickle=False) as zt:
                _ = zo["ids"], zt["ids"]
            return oof_out, tst_out
        except ValueError:
            pass  # Re-write below with non-object Unicode string dtype

    oof_npy = find_file_Matching(roots, [lambda fn, _: fn == "oof_qwen38_27b_zs_logits.npy"])
    tst_npy = find_file_Matching(roots, [lambda fn, _: fn == "test_qwen38_27b_zs_logits.npy"])
    oof_csv = find_file_Matching(roots, [lambda fn, _: fn == "oof_qwen38_27b_zs_preds.csv"])
    tst_csv = find_file_Matching(roots, [lambda fn, _: fn == "submission_27b_only.csv"])
    if oof_npy is None or tst_npy is None:
        return None, None

    l_oof = np.load(oof_npy, allow_pickle=False).astype(np.float32)
    l_tst = np.load(tst_npy, allow_pickle=False).astype(np.float32)
    ids_o = (pd.read_csv(oof_csv)["id"].astype(str).to_numpy() if oof_csv else oof_ids).astype("U64")
    ids_t = (pd.read_csv(tst_csv)["id"].astype(str).to_numpy() if tst_csv else test_ids).astype("U64")
    letters_u = LETTERS.astype("U1")

    p_oof = softmax(l_oof.astype(np.float64), axis=1).astype(np.float32)
    p_tst = softmax(l_tst.astype(np.float64), axis=1).astype(np.float32)

    if q27_dir.exists():
        np.savez_compressed(oof_out, ids=ids_o, letters=letters_u, tta_logits=l_oof, tta_probs=p_oof)
        np.savez_compressed(tst_out, ids=ids_t, letters=letters_u, tta_logits=l_tst, tta_probs=p_tst)
        return oof_out, tst_out
    return oof_npy, tst_npy


def load_and_align_npz(path: Path, expected_ids: np.ndarray, model_label: str):
    z = np.load(path, allow_pickle=True)
    files = set(z.files)

    # Prefer exported probability matrix (`tta_probs` / `probs`) so pre-calibrated models (e.g. Gemma4-26B T=3.98)
    # retain their probability simplex p_m while relative T_m in [0.5, 2.5] fine-tunes log(p_m) / T_m cleanly.
    prob_key = next((k for k in ("tta_probs", "probs", "raw_probs", "pass1_probs") if k in files), None)
    logit_key = next((k for k in ("tta_logits", "logits", "pass1_logits") if k in files), None)
    require(prob_key is not None or logit_key is not None, f"No probs/logits keys in {path}: {z.files}")

    if "letters" in files:
        require(np.array_equal(z["letters"].astype(str), LETTERS), f"{model_label}: letters != A-E in {path}")

    n = len(expected_ids)
    if "ids" in files:
        raw_ids = np.asarray([str(x) for x in z["ids"].tolist()], dtype="U64")
        require(len(raw_ids) == n and len(set(raw_ids.tolist())) == n, f"{model_label}: ID count/uniqueness mismatch in {path}")
        if np.array_equal(raw_ids, expected_ids):
            perm_idx = np.arange(n)
        else:
            id_to_pos = {rid: idx for idx, rid in enumerate(raw_ids.tolist())}
            require(all(eid in id_to_pos for eid in expected_ids.tolist()), f"{model_label}: missing IDs vs canonical split!")
            perm_idx = np.array([id_to_pos[eid] for eid in expected_ids.tolist()], dtype=np.int64)
    else:
        perm_idx = np.arange(n)

    logits = z[logit_key][perm_idx].astype(np.float64) if logit_key else None
    probs = z[prob_key][perm_idx].astype(np.float64) if prob_key else softmax(logits, axis=1)

    require(
        probs.shape == (n, 5)
        and np.isfinite(probs).all()
        and (probs >= -1e-6).all()
        and np.allclose(probs.sum(axis=1), 1.0, atol=1e-3),
        f"{model_label}: probability matrix failed (N, 5) simplex/NaN check in {path}",
    )
    probs = np.clip(probs, 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)

    log_p = np.log(probs)
    stored_temp = float(z["tta_temperature"]) if "tta_temperature" in files else (
        float(z["temperature"]) if "temperature" in files else None
    )
    return {
        "path": path,
        "probs": probs,
        "log_p": log_p,
        "stored_temp": stored_temp,
    }


def fit_single_temperature(log_odds: np.ndarray, y: np.ndarray, bounds=(0.5, 2.5)) -> float:
    res = minimize_scalar(
        lambda t: multiclass_nll_from_logp(log_softmax(log_odds / t, axis=1), y),
        bounds=bounds,
        method="bounded",
    )
    return float(np.clip(res.x, bounds[0], bounds[1]))


def pool_predictions(mode: str, log_odds_stack: np.ndarray, weights: np.ndarray, temps: np.ndarray) -> np.ndarray:
    """
    Returns calibrated probability matrix of shape (N, 5) summing to 1.0.
    mode:
      - 'linear_prob' : sum_m w_m * softmax(log(p_m) / T_m)
      - 'log_odds'    : softmax(sum_m w_m * (log(p_m) / T_m))
    """
    w = weights / weights.sum()
    t = np.clip(temps, 0.5, 2.5)
    scaled = log_odds_stack / t[:, None, None]  # (M, N, 5)

    if mode == "linear_prob":
        p_each = softmax(scaled, axis=-1)  # (M, N, 5)
        blended_p = np.tensordot(w, p_each, axes=(0, 0))
        blended_p = np.clip(blended_p, 1e-12, 1.0)
        return blended_p / blended_p.sum(axis=1, keepdims=True)

    if mode == "log_odds":
        # Note: softmax(log(p_m)/T_m) has log-probabilities log_softmax(scaled);
        # using log_softmax(scaled) makes log(p_m_calibrated) exact normalized log-probabilities,
        # while row-centered `scaled` itself is pure temperature-scaled log-odds!
        blended_logit = np.tensordot(w, scaled, axes=(0, 0))
        return softmax(blended_logit, axis=-1)

    if mode == "geometric_prob":
        cal_logp = log_softmax(scaled, axis=-1)
        blended_logp = np.tensordot(w, cal_logp, axes=(0, 0))
        return softmax(blended_logp, axis=-1)

    raise ValueError(f"Unknown pooling mode: {mode}")


def fit_regularized_nelder_mead(
    mode: str,
    log_odds_tr: np.ndarray,
    y_tr: np.ndarray,
    l2_reg: float = 0.02,
    joint_temperatures: bool = False,
):
    """
    Anti-overfit Nelder-Mead optimizer:
      - Stage 1: Fit per-model temperatures T_m in [0.5, 2.5] minimizing standalone NLL on train fold.
      - Stage 2: Multi-start Nelder-Mead over simplex weights w (w_m >= 0, sum w_m = 1)
                 [and optionally fine-tuning T_m in [0.5, 2.5]] with mild L2 penalty toward uniform 1/M.
    """
    m_cnt = log_odds_tr.shape[0]
    u_vec = np.full(m_cnt, 1.0 / m_cnt, dtype=np.float64)
    init_temps = np.array([fit_single_temperature(log_odds_tr[m], y_tr, (0.5, 2.5)) for m in range(m_cnt)])

    starts = [u_vec.copy()]
    if m_cnt == 3:
        starts.extend([
            np.array([0.56, 0.34, 0.10]),
            np.array([0.50, 0.35, 0.15]),
        ])
    elif m_cnt == 4:
        starts.extend([
            np.array([0.52, 0.32, 0.10, 0.06]),
            np.array([0.56, 0.34, 0.09, 0.01]),
            np.array([0.45, 0.30, 0.10, 0.15]),
        ])

    def t_to_raw(t_arr):
        frac = np.clip((t_arr - 0.5) / 2.0, 1e-4, 1.0 - 1e-4)
        return np.log(frac / (1.0 - frac))

    def raw_to_t(r_arr):
        sig = 1.0 / (1.0 + np.exp(-np.clip(r_arr, -15.0, 15.0)))
        return 0.5 + 2.0 * sig

    best_obj = float("inf")
    best_w = u_vec.copy()
    best_t = init_temps.copy()

    for w0 in starts:
        w0 = np.clip(w0, 1e-3, 1.0)
        w0 /= w0.sum()
        z_w0 = np.log(w0[:-1] / w0[-1])  # M-1 free simplex degrees of freedom
        p0 = np.concatenate([z_w0, t_to_raw(init_temps)]) if joint_temperatures else z_w0

        def objective(params):
            zw = np.append(params[: m_cnt - 1], 0.0)
            zw = np.clip(zw - zw.max(), -30.0, 0.0)
            w = np.exp(zw)
            w /= w.sum()
            t = raw_to_t(params[m_cnt - 1 :]) if joint_temperatures else init_temps
            probs = pool_predictions(mode, log_odds_tr, w, t)
            loss = multiclass_nll_from_probs(probs, y_tr)
            reg_w = l2_reg * float(np.sum((w - u_vec) ** 2))
            reg_t = (0.5 * l2_reg * float(np.sum(np.log(t / init_temps) ** 2))) if joint_temperatures else 0.0
            return loss + reg_w + reg_t

        res = minimize(
            objective,
            p0,
            method="Nelder-Mead",
            options={"maxiter": 3000, "xatol": 1e-6, "fatol": 1e-8},
        )
        if res.fun < best_obj:
            best_obj = float(res.fun)
            zw = np.append(res.x[: m_cnt - 1], 0.0)
            zw = np.clip(zw - zw.max(), -30.0, 0.0)
            w = np.exp(zw)
            best_w = w / w.sum()
            best_t = raw_to_t(res.x[m_cnt - 1 :]) if joint_temperatures else init_temps.copy()

    return best_w, best_t


def run_nested_5fold_cv(
    label: str,
    mode: str,
    log_odds_oof: np.ndarray,
    log_odds_tst: np.ndarray,
    y: np.ndarray,
    inner_folds: np.ndarray,
    l2_reg: float = 0.02,
    joint_temperatures: bool = False,
):
    n = len(y)
    nested_oof_probs = np.zeros((n, 5), dtype=np.float64)
    fold_ws, fold_ts = [], []

    for k in range(5):
        tr = inner_folds != k
        va = ~tr
        wk, tk = fit_regularized_nelder_mead(
            mode, log_odds_oof[:, tr], y[tr], l2_reg=l2_reg, joint_temperatures=joint_temperatures
        )
        nested_oof_probs[va] = pool_predictions(mode, log_odds_oof[:, va], wk, tk)
        fold_ws.append(wk)
        fold_ts.append(tk)

    full_w, full_t = fit_regularized_nelder_mead(
        mode, log_odds_oof, y, l2_reg=l2_reg, joint_temperatures=joint_temperatures
    )
    full_oof_probs = pool_predictions(mode, log_odds_oof, full_w, full_t)

    # Out-of-fold averaged parameters for test inference (extra shrinkage against variance)
    mean_w = np.mean(np.stack(fold_ws), axis=0)
    mean_w /= mean_w.sum()
    mean_t = np.mean(np.stack(fold_ts), axis=0)
    test_probs_full = pool_predictions(mode, log_odds_tst, full_w, full_t)
    test_probs_mean = pool_predictions(mode, log_odds_tst, mean_w, mean_t)

    nested_hits = int((nested_oof_probs.argmax(1) == y).sum())
    full_hits = int((full_oof_probs.argmax(1) == y).sum())

    return {
        "label": label,
        "mode": mode,
        "l2_reg": l2_reg,
        "joint_T": joint_temperatures,
        "nested_probs": nested_oof_probs,
        "nested_hits": nested_hits,
        "nested_acc": nested_hits / n,
        "nested_nll": multiclass_nll_from_probs(nested_oof_probs, y),
        "full_probs": full_oof_probs,
        "full_hits": full_hits,
        "full_acc": full_hits / n,
        "full_nll": multiclass_nll_from_probs(full_oof_probs, y),
        "full_w": full_w,
        "full_t": full_t,
        "mean_w": mean_w,
        "mean_t": mean_t,
        "std_w": np.std(np.stack(fold_ws), axis=0),
        "test_probs": test_probs_full,
        "test_probs_cvmean": test_probs_mean,
    }


def main():
    parser = argparse.ArgumentParser(description="Pure-CPU 4-Model Ensemble Blender")
    parser.add_argument("--extra-dir", action="append", default=[], help="Extra directory to scan for .npz files")
    parser.add_argument("--g26b-oof", type=str, default=None, help="Explicit path to Gemma4-26B-A4B OOF .npz")
    parser.add_argument("--g26b-test", type=str, default=None, help="Explicit path to Gemma4-26B-A4B Test .npz")
    parser.add_argument("--l2-reg", type=float, default=0.02, help="L2 regularization strength toward uniform weights")
    args = parser.parse_args()

    roots = search_roots(args.extra_dir)
    oof_ids, y, test_ids = load_ground_truth_and_test_ids(roots)
    ensure_qwen27b_npz(roots, oof_ids, test_ids)

    # Auto-discover all 4 models' OOF and Test .npz files
    g26_oof_p = Path(args.g26b_oof) if args.g26b_oof else find_file_Matching(
        roots, [lambda fn, fl: fn.endswith(".npz") and "oof" in fn and any(t in fl for t in ("26b", "g26", "a4b"))]
    )
    g26_tst_p = Path(args.g26b_test) if args.g26b_test else find_file_Matching(
        roots, [lambda fn, fl: fn.endswith(".npz") and "test" in fn and any(t in fl for t in ("26b", "g26", "a4b"))]
    )
    q8_oof_p = find_file_Matching(
        roots, [lambda fn, fl: fn.endswith(".npz") and "oof" in fn and ("qwen3_vl_8b" in fl or "q8vl" in fl)]
    )
    q8_tst_p = find_file_Matching(
        roots, [lambda fn, fl: fn.endswith(".npz") and "test" in fn and ("qwen3_vl_8b" in fl or "q8vl" in fl)]
    )
    ge4_oof_p = find_file_Matching(
        roots, [lambda fn, fl: fn.endswith(".npz") and "oof" in fn and "e4b" in fl and "560" in fl]
    )
    ge4_tst_p = find_file_Matching(
        roots, [lambda fn, fl: fn.endswith(".npz") and "test" in fn and "e4b" in fl and "560" in fl]
    )
    q27_oof_p = find_file_Matching(
        roots, [lambda fn, fl: fn.endswith(".npz") and ("oof" in fn or "fold0" in fn) and "27b" in fl and "896" not in fl]
    )
    q27_tst_p = find_file_Matching(
        roots, [lambda fn, fl: fn.endswith(".npz") and "test" in fn and "27b" in fl and "896" not in fl]
    )

    discovered = [
        ("Gemma4-26B-A4B-560-ZS", g26_oof_p, g26_tst_p),
        ("Qwen3-VL-8B-896-FT", q8_oof_p, q8_tst_p),
        ("Gemma4-E4B-560-FT", ge4_oof_p, ge4_tst_p),
        ("Qwen3.8-27B-576-ZS", q27_oof_p, q27_tst_p),
    ]

    missing = [name for name, op, tp in discovered if op is None or tp is None or not op.exists() or not tp.exists()]
    if missing:
        print("\n[BLOCKED — MISSING .NPZ FILE(S) IN LOCAL WORKSPACE]")
        for name, op, tp in discovered:
            print(f"  - {name:24s}: OOF={op} | Test={tp}")
        print(
            "\nAction needed: Place the missing .npz file(s) inside the repo (e.g. `error_audit_work/gemma26b/`) "
            "or pass `--extra-dir <folder>` / `--g26b-oof <path> --g26b-test <path>`, then re-run `blend_4model_cpu.py`."
        )
        sys.exit(2)

    models_oof, models_tst, model_names = [], [], []
    print("\n" + "=" * 108)
    print("1. STANDALONE FOLD-0 MODEL VERIFICATION (n=596 OOF, n=3,947 Test)")
    print("=" * 108)
    print(f"{'Model':25s} | {'Fold-0 Acc (Hits)':19s} | {'Raw NLL':9s} | {'Fit T':7s} | {'Calib NLL':9s} | {'OOF File'}")
    print("-" * 108)

    for name, op, tp in discovered:
        mo = load_and_align_npz(op, oof_ids, f"{name} OOF")
        mt = load_and_align_npz(tp, test_ids, f"{name} Test")
        t_fit = fit_single_temperature(mo["log_p"], y, (0.5, 2.5))
        cal_p = softmax(mo["log_p"] / t_fit, axis=1)
        hits = int((mo["probs"].argmax(1) == y).sum())
        stored_nll = multiclass_nll_from_probs(mo["probs"], y)
        cal_nll = multiclass_nll_from_probs(cal_p, y)
        print(f"{name:25s} | {hits/596:.5f} ({hits:3d}/596) | {stored_nll:9.5f} | {t_fit:7.4f} | {cal_nll:9.5f} | {op.name}")
        model_names.append(name)
        models_oof.append(mo["log_p"])
        models_tst.append(mt["log_p"])

    oof_stack = np.stack(models_oof, axis=0)  # (4, 596, 5)
    tst_stack = np.stack(models_tst, axis=0)  # (4, 3947, 5)

    # Reproduce exact 3-model baseline: 0.56 Gemma4-26B-A4B + 0.34 Qwen3-VL-8B + 0.10 Gemma4-E4B on stored p_m (T_m = 1.0)
    t_3m_unit = np.ones(3, dtype=np.float64)
    w_3m_sub = np.array([0.56, 0.34, 0.10], dtype=np.float64)
    base3_logodds_p = pool_predictions("log_odds", oof_stack[:3], w_3m_sub, t_3m_unit)
    base3_linprob_p = pool_predictions("linear_prob", oof_stack[:3], w_3m_sub, t_3m_unit)
    b3_lo_hits = int((base3_logodds_p.argmax(1) == y).sum())
    b3_lp_hits = int((base3_linprob_p.argmax(1) == y).sum())

    # Pick whichever exact pooling convention reproduced 485/596 (0.81376)
    if b3_lo_hits == BASELINE_3M_HITS or abs(b3_lo_hits - BASELINE_3M_HITS) <= abs(b3_lp_hits - BASELINE_3M_HITS):
        base3_ref_p = base3_logodds_p
        base3_ref_mode = "log_odds"
    else:
        base3_ref_p = base3_linprob_p
        base3_ref_mode = "linear_prob"

    base3_hits = int((base3_ref_p.argmax(1) == y).sum())
    base3_nll = multiclass_nll_from_probs(base3_ref_p, y)
    base3_preds = base3_ref_p.argmax(1)
    base3_correct_mask = base3_preds == y

    print("\n" + "=" * 108)
    print("2. 3-MODEL BASELINE REPRODUCTION & 111-MISS / 485-HIT COMPLEMENTARITY AUDIT")
    print("=" * 108)
    print(
        f"3-Model Fixed Reference (0.56/0.34/0.10, {base3_ref_mode}): "
        f"Acc = {base3_hits/596:.5f} ({base3_hits}/596) | NLL = {base3_nll:.5f} | "
        f"(log_odds={b3_lo_hits}/596, linear_prob={b3_lp_hits}/596)"
    )

    q27_preds = oof_stack[3].argmax(1)
    q27_rescues_on_misses = int(((~base3_correct_mask) & (q27_preds == y)).sum())
    q27_errors_on_hits = int((base3_correct_mask & (q27_preds != y)).sum())
    n_misses = int((~base3_correct_mask).sum())
    n_hits = int(base3_correct_mask.sum())
    print(
        f"Qwen3.8-27B (576, ZS) vs 3-Model Baseline:\n"
        f"  - Gets RIGHT out of baseline's {n_misses} misses : {q27_rescues_on_misses} / {n_misses} ({100.0 * q27_rescues_on_misses / max(1, n_misses):.1f}%)\n"
        f"  - Gets WRONG out of baseline's {n_hits} hits   : {q27_errors_on_hits} / {n_hits} ({100.0 * q27_errors_on_hits / max(1, n_hits):.1f}%)"
    )

    # Stratified 5-Fold Nested Inner CV (seed=42)
    rng = np.random.default_rng(42)
    inner_folds = np.empty(len(y), dtype=int)
    for cls in range(5):
        idxs = np.flatnonzero(y == cls)
        rng.shuffle(idxs)
        inner_folds[idxs] = np.arange(len(idxs)) % 5

    runs_3m = [
        run_nested_5fold_cv("3-Model Linear Prob (Per-Model T)", "linear_prob", oof_stack[:3], tst_stack[:3], y, inner_folds, args.l2_reg, False),
        run_nested_5fold_cv("3-Model Linear Prob (Joint w+T)", "linear_prob", oof_stack[:3], tst_stack[:3], y, inner_folds, args.l2_reg, True),
        run_nested_5fold_cv("3-Model Log-Odds Pool (Per-Model T)", "log_odds", oof_stack[:3], tst_stack[:3], y, inner_folds, args.l2_reg, False),
        run_nested_5fold_cv("3-Model Log-Odds Pool (Joint w+T)", "log_odds", oof_stack[:3], tst_stack[:3], y, inner_folds, args.l2_reg, True),
    ]
    runs_4m = [
        run_nested_5fold_cv("4-Model Linear Prob (Per-Model T)", "linear_prob", oof_stack, tst_stack, y, inner_folds, args.l2_reg, False),
        run_nested_5fold_cv("4-Model Linear Prob (Joint w+T)", "linear_prob", oof_stack, tst_stack, y, inner_folds, args.l2_reg, True),
        run_nested_5fold_cv("4-Model Log-Odds Pool (Per-Model T)", "log_odds", oof_stack, tst_stack, y, inner_folds, args.l2_reg, False),
        run_nested_5fold_cv("4-Model Log-Odds Pool (Joint w+T)", "log_odds", oof_stack, tst_stack, y, inner_folds, args.l2_reg, True),
    ]

    print("\n" + "=" * 124)
    print(f"3. NESTED 5-FOLD INNER-CV BENCHMARK (L2 Reg={args.l2_reg}, T in [0.5, 2.5])")
    print("=" * 124)
    print(f"{'Method':38s} | {'Nested OOF Acc':18s} | {'Nested NLL':10s} | {'Full Fold-0':18s} | {'Full NLL':9s} | {'Weights'}")
    print("-" * 124)
    for r in [*runs_3m, *runs_4m]:
        w_txt = "/".join(f"{v:.3f}" for v in r["full_w"])
        print(
            f"{r['label']:38s} | {r['nested_acc']:.5f} ({r['nested_hits']:3d}/596) | {r['nested_nll']:10.5f} | "
            f"{r['full_acc']:.5f} ({r['full_hits']:3d}/596) | {r['full_nll']:9.5f} | {w_txt}"
        )

    best_3m = min(runs_3m, key=lambda r: (r["nested_nll"], -r["nested_hits"]))
    # Select best 4-model run by nested NLL (tie-break on nested accuracy), preferring runs that pass >485 hits
    passing_vs_fixed = [r for r in runs_4m if r["nested_hits"] > BASELINE_3M_HITS and r["nested_nll"] < base3_nll]
    best_4m = (
        min(passing_vs_fixed, key=lambda r: (-r["nested_hits"], r["nested_nll"]))
        if passing_vs_fixed
        else min(runs_4m, key=lambda r: (-r["nested_hits"], r["nested_nll"]))
    )

    nested_4m_preds = best_4m["nested_probs"].argmax(1)
    full_4m_preds = best_4m["full_probs"].argmax(1)
    w2r = int(((~base3_correct_mask) & (nested_4m_preds == y)).sum())
    r2w = int((base3_correct_mask & (nested_4m_preds != y)).sum())
    changed_oof = int((nested_4m_preds != base3_preds).sum())

    w2r_full = int(((~base3_correct_mask) & (full_4m_preds == y)).sum())
    r2w_full = int((base3_correct_mask & (full_4m_preds != y)).sum())
    changed_oof_full = int((full_4m_preds != base3_preds).sum())

    base3_test_preds = pool_predictions(base3_ref_mode, tst_stack[:3], w_3m_sub, t_3m_unit).argmax(1)
    test_4m_preds = best_4m["test_probs"].argmax(1)
    changed_test = int((test_4m_preds != base3_test_preds).sum())

    eff_alpha = best_4m["full_w"] / best_4m["full_t"]
    eff_share = eff_alpha / eff_alpha.sum()

    print("\n" + "=" * 108)
    print(f"4. BEST 4-MODEL SUMMARY & ROW-FLIP DIFF vs 3-MODEL BASELINE ({base3_hits}/596)")
    print("=" * 108)
    print(f"Best 4-Model Method   : {best_4m['label']}")
    print(f"Learned Full Weights  : " + ", ".join(f"{n}={w:.4f}" for n, w in zip(model_names, best_4m["full_w"])))
    print(f"Nested Mean Weights   : " + ", ".join(f"{n}={w:.4f} (±{s:.4f})" for n, w, s in zip(model_names, best_4m["mean_w"], best_4m["std_w"])))
    print(f"Learned Temperatures  : " + ", ".join(f"{n}={t:.4f}" for n, t in zip(model_names, best_4m["full_t"])))
    print(f"Effective Logit Share : " + ", ".join(f"{n}={s:.4f}" for n, s in zip(model_names, eff_share)))
    print(f"3-Model Full Baseline : Acc = {base3_hits/596:.5f} ({base3_hits}/596) | Full NLL   = {base3_nll:.5f} [0.56/0.34/0.10, T=1.0]")
    print(f"3-Model Nested Ref    : Acc = {best_3m['nested_acc']:.5f} ({best_3m['nested_hits']}/596) | Nested NLL = {best_3m['nested_nll']:.5f} [{best_3m['label']}]")
    print(f"4-Model Nested OOF    : Acc = {best_4m['nested_acc']:.5f} ({best_4m['nested_hits']}/596) | Nested NLL = {best_4m['nested_nll']:.5f}")
    print(f"4-Model Full Fold-0   : Acc = {best_4m['full_acc']:.5f} ({best_4m['full_hits']}/596) | Full NLL   = {best_4m['full_nll']:.5f}")
    print(f"Nested Fold-0 Diff    : {changed_oof} / 596 answers changed vs 3M baseline (W->R = +{w2r}, R->W = -{r2w}, Net = {w2r - r2w:+d})")
    print(f"Full-Fit Fold-0 Diff  : {changed_oof_full} / 596 answers changed vs 3M baseline (W->R = +{w2r_full}, R->W = -{r2w_full}, Net = {w2r_full - r2w_full:+d})")
    print(f"Test Prediction Diff  : {changed_test} / 3947 test answers changed vs 3M baseline ({100.0 * changed_test / 3947:.2f}%)")

    # Export Gate: Nested Fold-0 CV strictly beats 0.81376 (> 485/596) AND improves log-loss vs 3M baseline (0.54478)
    passes_gate = (
        best_4m["nested_hits"] > BASELINE_3M_HITS
        and best_4m["nested_nll"] < base3_nll
        and best_4m["full_w"][3] > 1e-3
    )

    if passes_gate:
        test_preds_idx = best_4m["test_probs"].argmax(1)
        sub_df = pd.DataFrame({"id": test_ids, "answer": LETTERS[test_preds_idx]})
        require(len(sub_df) == 3947 and not sub_df.isna().any().any() and sub_df["answer"].isin(LETTERS).all(),
                "Generated submission failed validation assertions!")

        sub_out = ROOT / "submissions" / "submission_4model_cpu.csv"
        sub_df.to_csv(sub_out, index=False)
        require(pd.read_csv(sub_out).equals(sub_df), "Read-back check failed on submission_4model_cpu.csv!")

        (ROOT / "outputs" / "predictions").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            ROOT / "outputs" / "predictions" / "oof_4model.npz",
            ids=oof_ids.astype("U64"),
            letters=LETTERS.astype("U1"),
            probs=best_4m["nested_probs"].astype(np.float32),
            full_probs=best_4m["full_probs"].astype(np.float32),
            weights=best_4m["full_w"],
            temperatures=best_4m["full_t"],
            model_names=np.asarray(model_names, dtype="U32"),
        )
        np.savez_compressed(
            ROOT / "outputs" / "predictions" / "test_4model.npz",
            ids=test_ids.astype("U64"),
            letters=LETTERS.astype("U1"),
            probs=best_4m["test_probs"].astype(np.float32),
            cvmean_probs=best_4m["test_probs_cvmean"].astype(np.float32),
            weights=best_4m["full_w"],
            temperatures=best_4m["full_t"],
            model_names=np.asarray(model_names, dtype="U32"),
        )
        dist = {LETTERS[i]: int((test_preds_idx == i).sum()) for i in range(5)}
        print(f"\n[GATE PASSED -> EXPORTED]")
        print(f"  - {sub_out} (3,947 rows, 0 nulls, test class dist: {dist})")
        print(f"  - {ROOT / 'outputs' / 'predictions' / 'oof_4model.npz'}")
        print(f"  - {ROOT / 'outputs' / 'predictions' / 'test_4model.npz'}")
    else:
        print(
            f"\n[GATE NOT PASSED — NO SUBMISSION EXPORTED]\n"
            f"  Fixed 3-Model Baseline : Hits = {BASELINE_3M_HITS}/596 ({BASELINE_3M_ACC:.5f}), Full NLL = {base3_nll:.5f}\n"
            f"  Matched 3-Model Nested : Hits = {best_3m['nested_hits']}/596 ({best_3m['nested_acc']:.5f}), Nested NLL = {best_3m['nested_nll']:.5f}\n"
            f"  Best 4-Model Nested    : Hits = {best_4m['nested_hits']}/596 ({best_4m['nested_acc']:.5f}), Nested NLL = {best_4m['nested_nll']:.5f}, w_27B = {best_4m['full_w'][3]:.4f}"
        )


if __name__ == "__main__":
    main()
