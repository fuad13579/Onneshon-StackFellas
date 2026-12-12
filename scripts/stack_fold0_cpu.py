#!/usr/bin/env python3
"""
Lightweight 5-Option Candidate Stacking on Fold-0 (n=596 questions -> 2,980 candidate rows).
Strict leak-free grouped 5-fold CV:
  - Per-model temperatures T_m fitted on training questions ONLY inside each fold.
  - All 5 candidate option rows of each question kept together in the same fold.
  - Compares Regularized Logistic Regression, CatBoost (depth 3-4 / QuerySoftMax), and shallow LightGBM
    against the fixed-weight 3-model blend (0.56/0.34/0.10) on identical validation splits.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from lightgbm import LGBMClassifier
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
LETTERS = np.array(list("ABCDE"))
EXPECTED_FOLDS_SHA = "9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c"


def multiclass_nll(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.log(p).mean())


def row_center(x: np.ndarray) -> np.ndarray:
    return x - x.mean(axis=-1, keepdims=True)


def fit_temperature(centered_logits: np.ndarray, y: np.ndarray) -> float:
    res = minimize_scalar(
        lambda t: float(-log_softmax(centered_logits / t, axis=1)[np.arange(len(y)), y].mean()),
        bounds=(0.25, 8.0),
        method="bounded",
    )
    return float(res.x)


def load_ground_truth():
    folds_p = ROOT / "error_audit_work" / "folds.csv"
    sha = hashlib.sha256(folds_p.read_bytes()).hexdigest()
    assert sha == EXPECTED_FOLDS_SHA, f"folds.csv SHA-256 mismatch: {sha}"
    folds = pd.read_csv(folds_p)
    train = pd.read_json(ROOT / "error_audit_work" / "train.jsonl", lines=True)
    f0 = train.merge(folds[["id", "fold"]], on="id", validate="one_to_one").query("fold == 0").reset_index(drop=True)
    assert len(f0) == 596
    oof_ids = f0["id"].astype(str).to_numpy()
    y = np.searchsorted(LETTERS, f0["answer"].astype(str).str.strip().str.upper().to_numpy())

    sub = pd.read_csv(ROOT / "data" / "sample_submission.csv")
    test_ids = sub[sub.columns[0]].astype(str).to_numpy()
    assert len(test_ids) == 3947
    return oof_ids, y, test_ids


def load_model_npz(path: Path, expected_ids: np.ndarray):
    z = np.load(path, allow_pickle=True)
    files = set(z.files)
    raw_ids = np.asarray([str(x) for x in z["ids"].tolist()])
    pos = {rid: i for i, rid in enumerate(raw_ids.tolist())}
    idx = np.array([pos[eid] for eid in expected_ids.tolist()], dtype=np.int64)

    tta_l = z["tta_logits"][idx].astype(np.float64)
    stored_p = z["tta_probs"][idx].astype(np.float64) if "tta_probs" in files else softmax(tta_l, axis=1)
    p1_l = z["pass1_logits"][idx].astype(np.float64) if "pass1_logits" in files else None
    p2_l = z["pass2_logits"][idx].astype(np.float64) if "pass2_logits" in files else None
    return {
        "tta_logits": row_center(tta_l),
        "stored_probs": stored_p,
        "pass1_logits": row_center(p1_l) if p1_l is not None else None,
        "pass2_logits": row_center(p2_l) if p2_l is not None else None,
    }


def extract_candidate_features(models_cal_p, models_cal_z, models_raw):
    """
    Build feature matrix X of shape (N * 5, F) where each question q has 5 consecutive rows (q, c=0..4).
    """
    m_cnt = len(models_cal_p)
    n_q = models_cal_p[0].shape[0]
    p_stack = np.stack(models_cal_p, axis=0)  # (M, N, 5)
    z_stack = np.stack(models_cal_z, axis=0)  # (M, N, 5)

    feats = []
    feat_names = []

    # 1. Per-model calibrated probabilities, centered logits, and gap to question's best option
    for m in range(m_cnt):
        pm = p_stack[m]
        zm = z_stack[m]
        pm_max = pm.max(axis=1, keepdims=True)
        zm_max = zm.max(axis=1, keepdims=True)
        pm_sorted = np.sort(pm, axis=1)
        zm_sorted = np.sort(zm, axis=1)
        margin_p = np.repeat((pm_sorted[:, -1] - pm_sorted[:, -2])[:, None], 5, axis=1)
        margin_z = np.repeat((zm_sorted[:, -1] - zm_sorted[:, -2])[:, None], 5, axis=1)
        entropy_m = np.repeat((-np.sum(pm * np.log(np.clip(pm, 1e-12, 1.0)), axis=1))[:, None], 5, axis=1)
        is_top1 = (pm == pm_max).astype(np.float64)
        is_top2 = (pm == pm_sorted[:, -2:-1]).astype(np.float64)

        for arr, nm in [
            (pm, f"m{m}_prob"),
            (zm, f"m{m}_logit"),
            (pm - pm_max, f"m{m}_prob_gap_best"),
            (zm - zm_max, f"m{m}_logit_gap_best"),
            (margin_p, f"m{m}_top12_prob_margin"),
            (margin_z, f"m{m}_top12_logit_margin"),
            (entropy_m, f"m{m}_entropy"),
            (is_top1, f"m{m}_is_top1"),
            (is_top2, f"m{m}_is_top2"),
        ]:
            feats.append(arr.reshape(-1))
            feat_names.append(nm)

    # 2. Support count & weighted support across models for each option
    top1_each = np.stack([p_stack[m].argmax(axis=1) for m in range(m_cnt)], axis=0)  # (M, N)
    opt_idx = np.arange(5)[None, :]
    support_cnt = np.sum(top1_each[:, :, None] == opt_idx[None, :, :], axis=0).astype(np.float64)  # (N, 5)
    feats.append(support_cnt.reshape(-1))
    feat_names.append("support_count")

    # 3. Inter-model disagreement (option-level & question-level)
    p_std_opt = p_stack.std(axis=0)
    p_range_opt = p_stack.max(axis=0) - p_stack.min(axis=0)
    z_std_opt = z_stack.std(axis=0)
    n_unique_top1 = np.array([len(set(top1_each[:, q].tolist())) for q in range(n_q)], dtype=np.float64)
    n_unique_top1_mat = np.repeat(n_unique_top1[:, None], 5, axis=1)
    # Pairwise L1 disagreement between Gemma26B (m0) and Qwen8B (m1) / Gemma4B (m2) / Qwen27B (m3)
    l1_01 = np.repeat(np.abs(p_stack[0] - p_stack[1]).sum(axis=1, keepdims=True), 5, axis=1)
    l1_02 = np.repeat(np.abs(p_stack[0] - p_stack[2]).sum(axis=1, keepdims=True), 5, axis=1)
    l1_03 = np.repeat(np.abs(p_stack[0] - p_stack[3]).sum(axis=1, keepdims=True), 5, axis=1)
    for arr, nm in [
        (p_std_opt, "inter_p_std"),
        (p_range_opt, "inter_p_range"),
        (z_std_opt, "inter_z_std"),
        (n_unique_top1_mat, "n_unique_top1"),
        (l1_01, "l1_g26_q8vl"),
        (l1_02, "l1_g26_ge4b"),
        (l1_03, "l1_g26_q27b"),
    ]:
        feats.append(arr.reshape(-1))
        feat_names.append(nm)

    # 4. Fixed-blend summary features (0.56 m0 + 0.34 m1 + 0.10 m2 log-odds)
    z_base = 0.56 * z_stack[0] + 0.34 * z_stack[1] + 0.10 * z_stack[2]
    p_base = softmax(z_base, axis=1)
    pb_sorted = np.sort(p_base, axis=1)
    pb_margin = np.repeat((pb_sorted[:, -1] - pb_sorted[:, -2])[:, None], 5, axis=1)
    pb_ent = np.repeat((-np.sum(p_base * np.log(np.clip(p_base, 1e-12, 1.0)), axis=1))[:, None], 5, axis=1)
    for arr, nm in [
        (p_base, "base3_prob"),
        (z_base, "base3_logit"),
        (pb_margin, "base3_margin"),
        (pb_ent, "base3_entropy"),
    ]:
        feats.append(arr.reshape(-1))
        feat_names.append(nm)

    # 5. TTA consistency where available (m=0, 1, 2 have pass1_logits & pass2_logits)
    tta_agree_sum = np.zeros((n_q, 5), dtype=np.float64)
    for m, raw in enumerate(models_raw):
        if raw["pass1_logits"] is not None and raw["pass2_logits"] is not None:
            p1 = softmax(raw["pass1_logits"], axis=1)
            p2 = softmax(raw["pass2_logits"], axis=1)
            diff_opt = np.abs(p1 - p2)
            agree_q = np.repeat((p1.argmax(1) == p2.argmax(1)).astype(np.float64)[:, None], 5, axis=1)
            tta_agree_sum += agree_q
            feats.append(diff_opt.reshape(-1))
            feat_names.append(f"m{m}_tta_prob_diff")
            feats.append(agree_q.reshape(-1))
            feat_names.append(f"m{m}_tta_top1_agree")
    feats.append((tta_agree_sum / 3.0).reshape(-1))
    feat_names.append("tta_agree_rate_3m")

    X = np.column_stack(feats).astype(np.float64)
    return X, feat_names


def main():
    oof_ids, y, test_ids = load_ground_truth()
    model_paths = [
        ("Gemma4-26B-A4B-560-ZS", ROOT / "error_audit_work" / "gemma26b" / "oof_gemma4_26b_a4b_560_f0.npz"),
        ("Qwen3-VL-8B-896-FT", ROOT / "error_audit_work" / "qwen3_vl_8b_896" / "oof_qwen3_vl_8b_896_f0.npz"),
        ("Gemma4-E4B-560-FT", ROOT / "error_audit_work" / "gemma560" / "oof_gemma4_e4b_560_f0.npz"),
        ("Qwen3.8-27B-576-ZS", ROOT / "error_audit_work" / "qwen38_27b_zs" / "oof_qwen38_27b_576_zs_f0.npz"),
    ]
    models_raw = [load_model_npz(p, oof_ids) for _, p in model_paths]
    n_q = len(y)

    # Canonical fixed-weight 3-model blend (0.56/0.34/0.10 on stored tta_probs)
    logp_stored_3 = np.stack([np.log(np.clip(m["stored_probs"], 1e-12, 1.0)) for m in models_raw[:3]], axis=0)
    base_fixed_p = softmax(0.56 * logp_stored_3[0] + 0.34 * logp_stored_3[1] + 0.10 * logp_stored_3[2], axis=1)
    base_hits = int((base_fixed_p.argmax(1) == y).sum())
    base_nll = multiclass_nll(base_fixed_p, y)
    base_correct = base_fixed_p.argmax(1) == y
    print(f"[BASELINE] Fixed 3-Model Blend (0.56/0.34/0.10): {base_hits}/596 ({base_hits/n_q:.5f}) | NLL={base_nll:.5f}")

    # Candidate labels: 5 rows per question
    y_cand = np.zeros((n_q, 5), dtype=np.int64)
    y_cand[np.arange(n_q), y] = 1
    y_cand_flat = y_cand.reshape(-1)
    q_groups = np.repeat(np.arange(n_q), 5)

    # Identical grouped 5-fold splits (stratified by question's gold answer)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds_q = list(skf.split(np.zeros(n_q), y))

    # Store OOF 5-way probabilities for each stacker
    stackers = {
        "Fixed-3M (tr-Calib T)": np.zeros((n_q, 5)),
        "LogReg (C=0.05)": np.zeros((n_q, 5)),
        "LogReg (C=0.20)": np.zeros((n_q, 5)),
        "CatBoost (depth=3, Logloss)": np.zeros((n_q, 5)),
        "CatBoost (depth=4, Logloss)": np.zeros((n_q, 5)),
        "CatBoost (depth=3, QuerySoftMax)": np.zeros((n_q, 5)),
        "LightGBM (depth=2, leaves=4)": np.zeros((n_q, 5)),
        "LightGBM (depth=3, leaves=7)": np.zeros((n_q, 5)),
    }

    feat_names_ref = None
    for fold_idx, (tr_q, va_q) in enumerate(folds_q):
        # 1. Fit per-model temperatures strictly on training questions
        temps = [fit_temperature(m["tta_logits"][tr_q], y[tr_q]) for m in models_raw]
        cal_z = [m["tta_logits"] / t for m, t in zip(models_raw, temps)]
        cal_p = [softmax(z, axis=1) for z in cal_z]

        X_all, feat_names = extract_candidate_features(cal_p, cal_z, models_raw)
        if feat_names_ref is None:
            feat_names_ref = feat_names

        tr_mask = np.isin(q_groups, tr_q)
        va_mask = np.isin(q_groups, va_q)
        X_tr, y_tr = X_all[tr_mask], y_cand_flat[tr_mask]
        X_va = X_all[va_mask]
        q_tr = q_groups[tr_mask]
        q_va = q_groups[va_mask]

        # Fixed-3M with tr-calibrated temperatures
        z_f3 = 0.56 * cal_z[0][va_q] + 0.34 * cal_z[1][va_q] + 0.10 * cal_z[2][va_q]
        stackers["Fixed-3M (tr-Calib T)"][va_q] = softmax(z_f3, axis=1)

        # Logistic Regression (standardized on tr_mask)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)
        for c_val, key in [(0.05, "LogReg (C=0.05)"), (0.20, "LogReg (C=0.20)")]:
            lr = LogisticRegression(C=c_val, max_iter=2000, random_state=42)
            lr.fit(X_tr_s, y_tr)
            scores_va = lr.decision_function(X_va_s).reshape(len(va_q), 5)
            stackers[key][va_q] = softmax(scores_va, axis=1)

        # CatBoost depth 3 & 4 (Logloss)
        for depth, key in [(3, "CatBoost (depth=3, Logloss)"), (4, "CatBoost (depth=4, Logloss)")]:
            cb = CatBoostClassifier(
                train_dir=str(ROOT / "outputs" / "catboost_info"),
                iterations=250,
                depth=depth,
                learning_rate=0.03,
                l2_leaf_reg=12.0,
                loss_function="Logloss",
                random_seed=42 + fold_idx,
                verbose=0,
            )
            cb.fit(X_tr, y_tr)
            p_pos = cb.predict_proba(X_va)[:, 1]
            # Convert binary prob to log-odds before 5-way group softmax
            eps = np.clip(p_pos, 1e-6, 1.0 - 1e-6)
            logits_va = np.log(eps / (1.0 - eps)).reshape(len(va_q), 5)
            stackers[key][va_q] = softmax(logits_va, axis=1)

        # CatBoost QuerySoftMax (natively optimizes 5-way cross-entropy per question group!)
        tr_pool = Pool(X_tr, label=y_tr, group_id=q_tr)
        va_pool = Pool(X_va, group_id=q_va)
        ranker = CatBoostRanker(
            train_dir=str(ROOT / "outputs" / "catboost_info"),
            iterations=250,
            depth=3,
            learning_rate=0.03,
            l2_leaf_reg=12.0,
            loss_function="QuerySoftMax",
            random_seed=42 + fold_idx,
            verbose=0,
        )
        ranker.fit(tr_pool)
        r_scores = ranker.predict(va_pool).reshape(len(va_q), 5)
        stackers["CatBoost (depth=3, QuerySoftMax)"][va_q] = softmax(r_scores, axis=1)

        # LightGBM shallow trees
        for depth, leaves, key in [
            (2, 4, "LightGBM (depth=2, leaves=4)"),
            (3, 7, "LightGBM (depth=3, leaves=7)"),
        ]:
            lgb = LGBMClassifier(
                n_estimators=180,
                max_depth=depth,
                num_leaves=leaves,
                learning_rate=0.03,
                min_child_samples=50,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=8.0,
                random_state=42 + fold_idx,
                verbose=-1,
            )
            lgb.fit(X_tr, y_tr)
            raw_va = lgb.predict(X_va, raw_score=True).reshape(len(va_q), 5)
            stackers[key][va_q] = softmax(raw_va, axis=1)

    print(f"\nExtracted {len(feat_names_ref)} candidate features per (question, option) row (2,980 rows total).")
    print("\n" + "=" * 116)
    print("GROUPED 5-FOLD CV STACKING COMPARISON vs FIXED 3-MODEL BLEND (485/596 = 0.81376)")
    print("=" * 116)
    print(f"{'Model':34s} | {'Acc (Hits/596)':18s} | {'NLL':8s} | {'Fixed (W->R)':12s} | {'Lost (R->W)':11s} | {'Net'}")
    print("-" * 116)

    for name, probs in stackers.items():
        preds = probs.argmax(1)
        hits = int((preds == y).sum())
        nll = multiclass_nll(probs, y)
        w2r = int(((~base_correct) & (preds == y)).sum())
        r2w = int((base_correct & (preds != y)).sum())
        print(f"{name:34s} | {hits/n_q:.5f} ({hits:3d}/596) | {nll:8.5f} | {w2r:12d} | {r2w:11d} | {w2r - r2w:+d}")


if __name__ == "__main__":
    main()
