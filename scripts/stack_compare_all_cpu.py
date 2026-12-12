#!/usr/bin/env python3
"""
Step 5 Complete CPU Stacking Pipeline & Meta-Blend Comparison:
  - Inputs (4 aligned models): Gemma 26B FT, Qwen3-VL 8B FT, Gemma E4B FT, Qwen 27B ZS
  - Identical 596 x 5 = 2,980 candidate-option feature table & in-fold temperature calibration
  - Models:
      1. Regularized Logistic Regression (StandardScaler in-fold, C in [0.01, 0.05, 0.1, 0.5, 1.0])
      2. Shallow LightGBM LGBMRanker (lambdarank, depth=2, leaves=4, 5-seed x 5-fold = 25 models)
      3. CatBoostRanker (QuerySoftMax, depth=3, 5-seed x 5-fold = 25 models)
      4. Meta-Blends (50/50 CatBoost+RegLogReg, 1/3 3-Way Stacker, NLL-Optimal Simplex)
  - Strict Export Gate: Overwrites `submission_stack_cpu.csv` ONLY if top stacker/meta-blend
    beats the 493/596 (0.82718, NLL 0.49624) Log-Odds Blend on BOTH accuracy and OOF NLL.
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from lightgbm import LGBMRanker
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import stack_fold0_cpu as s

ROOT = Path(__file__).resolve().parents[1]
LETTERS = np.array(list("ABCDE"))
SEEDS = [42, 101, 202, 303, 404]


def load_flex(p: Path, ids: np.ndarray):
    z = np.load(p, allow_pickle=True)
    files = set(z.files)
    raw_ids = np.asarray([str(x) for x in z["ids"].tolist()])
    pos = {rid: i for i, rid in enumerate(raw_ids.tolist())}
    idx = np.array([pos[eid] for eid in ids.tolist()], dtype=np.int64)
    lk = next(k for k in ("tta_logits", "logits", "pass1_logits") if k in files)
    pk = next((k for k in ("tta_probs", "probs", "pass1_probs") if k in files), None)
    l = z[lk][idx].astype(np.float64)
    sp = z[pk][idx].astype(np.float64) if pk else softmax(l, axis=1)
    p1 = z["pass1_logits"][idx].astype(np.float64) if "pass1_logits" in files else None
    p2 = z["pass2_logits"][idx].astype(np.float64) if "pass2_logits" in files else None
    return {
        "tta_logits": s.row_center(l),
        "stored_probs": sp,
        "pass1_logits": s.row_center(p1) if p1 is not None else None,
        "pass2_logits": s.row_center(p2) if p2 is not None else None,
    }


def fit_group_temp(group_logits: np.ndarray, y: np.ndarray) -> float:
    centered = group_logits - group_logits.mean(axis=1, keepdims=True)
    res = minimize_scalar(
        lambda t: float(-log_softmax(centered / t, axis=1)[np.arange(len(y)), y].mean()),
        bounds=(0.25, 8.0),
        method="bounded",
    )
    return float(res.x)


def optimize_simplex_weights_oof(oof_list: list, tst_list: list, y: np.ndarray, skf_seed: int = 42):
    """Fit NLL-optimal simplex weights over stackers using nested 5-fold CV to prevent overfitting."""
    m = len(oof_list)
    n_q = len(y)
    n_tst = len(tst_list[0])
    logp_oof = np.stack([np.log(np.clip(p, 1e-12, 1.0)) for p in oof_list], axis=0)
    logp_tst = np.stack([np.log(np.clip(p, 1e-12, 1.0)) for p in tst_list], axis=0)

    def _fit_w(lp_sub, y_sub):
        w0 = np.full(m, 1.0 / m)
        z0 = np.zeros(m - 1)
        def obj(z):
            zw = np.append(z, 0.0)
            zw = np.clip(zw - zw.max(), -20.0, 0.0)
            w = np.exp(zw); w /= w.sum()
            p = softmax(np.tensordot(w, lp_sub, axes=(0, 0)), axis=1)
            return s.multiclass_nll(p, y_sub) + 0.01 * float(np.sum((w - w0) ** 2))
        res = minimize(obj, z0, method="Nelder-Mead", options={"maxiter": 1500})
        zw = np.append(res.x, 0.0)
        zw = np.clip(zw - zw.max(), -20.0, 0.0)
        w = np.exp(zw)
        return w / w.sum()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=skf_seed)
    nested_oof = np.zeros((n_q, 5), dtype=np.float64)
    for tr_q, va_q in skf.split(np.zeros(n_q), y):
        wk = _fit_w(logp_oof[:, tr_q], y[tr_q])
        nested_oof[va_q] = softmax(np.tensordot(wk, logp_oof[:, va_q], axes=(0, 0)), axis=1)

    full_w = _fit_w(logp_oof, y)
    tst_p = softmax(np.tensordot(full_w, logp_tst, axes=(0, 0)), axis=1)
    return nested_oof, tst_p, full_w


def main():
    oof_ids, y, test_ids = s.load_ground_truth()
    n_q, n_tst = len(y), len(test_ids)

    oof_paths = [
        ROOT / "error_audit_work" / "gemma26b_ft" / "oof_gemma4_26b_a4b_560_ft_f0.npz",  # 0: Gemma 26B FT
        ROOT / "error_audit_work" / "qwen3_vl_8b_896" / "oof_qwen3_vl_8b_896_f0.npz",    # 1: Qwen3-VL 8B FT
        ROOT / "error_audit_work" / "gemma560" / "oof_gemma4_e4b_560_f0.npz",            # 2: Gemma E4B FT
        ROOT / "error_audit_work" / "qwen38_27b_zs" / "oof_qwen38_27b_576_zs_f0.npz",    # 3: Qwen 27B ZS
    ]
    tst_paths = [
        ROOT / "error_audit_work" / "gemma26b_ft" / "test_0_3947_gemma4_26b_a4b_560_ft_f0.npz",
        ROOT / "error_audit_work" / "qwen3_vl_8b_896" / "test_qwen3_vl_8b_896_f0.npz",
        ROOT / "error_audit_work" / "gemma560" / "test_gemma4_e4b_560_f0.npz",
        ROOT / "error_audit_work" / "qwen38_27b_zs" / "test_qwen38_27b_576_zs_f0.npz",
    ]
    oof_raw = [load_flex(p, oof_ids) for p in oof_paths]
    tst_raw = [load_flex(p, test_ids) for p in tst_paths]

    # Reference 1: Gemma 26B FT standalone
    g26ft_oof_p = oof_raw[0]["stored_probs"]
    g26ft_correct = g26ft_oof_p.argmax(1) == y

    # Reference 2: Joint (w, T) Log-Odds Blend (493/596 = 0.82718, NLL 0.49624)
    z_ref_oof = np.load(ROOT / "outputs" / "predictions" / "oof_4m_g26ft.npz", allow_pickle=True)
    z_ref_tst = np.load(ROOT / "outputs" / "predictions" / "test_4m_g26ft.npz", allow_pickle=True)
    pos_o = {str(x): i for i, x in enumerate(z_ref_oof["ids"].tolist())}
    pos_t = {str(x): i for i, x in enumerate(z_ref_tst["ids"].tolist())}
    logodds_oof_p = z_ref_oof["probs"][[pos_o[eid] for eid in oof_ids.tolist()]].astype(np.float64)
    logodds_tst_p = z_ref_tst["probs"][[pos_t[eid] for eid in test_ids.tolist()]].astype(np.float64)
    logodds_hits = int((logodds_oof_p.argmax(1) == y).sum())
    logodds_nll = s.multiclass_nll(logodds_oof_p, y)
    logodds_correct = logodds_oof_p.argmax(1) == y
    logodds_tst_preds = logodds_tst_p.argmax(1)

    y_cand = np.zeros((n_q, 5), dtype=np.int64)
    y_cand[np.arange(n_q), y] = 1
    y_cand_flat = y_cand.reshape(-1)
    q_groups = np.repeat(np.arange(n_q), 5)

    # ==========================================================================
    # 1. REGULARIZED LOGISTIC REGRESSION (Grouped 5-Fold, C sweep)
    # ==========================================================================
    c_grid = [0.01, 0.05, 0.1, 0.5, 1.0]
    skf_lr = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_oof_by_c = {c: np.zeros((n_q, 5), dtype=np.float64) for c in c_grid}
    lr_tst_by_c = {c: np.zeros((n_tst, 5), dtype=np.float64) for c in c_grid}

    for tr_q, va_q in skf_lr.split(np.zeros(n_q), y):
        temps = [s.fit_temperature(m["tta_logits"][tr_q], y[tr_q]) for m in oof_raw]
        cz_o = [m["tta_logits"] / t for m, t in zip(oof_raw, temps)]
        cp_o = [softmax(z, axis=1) for z in cz_o]
        X_o, _ = s.extract_candidate_features(cp_o, cz_o, oof_raw)

        cz_t = [m["tta_logits"] / t for m, t in zip(tst_raw, temps)]
        cp_t = [softmax(z, axis=1) for z in cz_t]
        X_t, _ = s.extract_candidate_features(cp_t, cz_t, tst_raw)

        tr_m = np.isin(q_groups, tr_q)
        va_m = np.isin(q_groups, va_q)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_o[tr_m])
        X_va_s = scaler.transform(X_o[va_m])
        X_ts_s = scaler.transform(X_t)

        for c_val in c_grid:
            clf = LogisticRegression(C=c_val, max_iter=1000, random_state=42)
            clf.fit(X_tr_s, y_cand_flat[tr_m])
            lr_oof_by_c[c_val][va_q] = softmax(clf.decision_function(X_va_s).reshape(len(va_q), 5), axis=1)
            lr_tst_by_c[c_val] += softmax(clf.decision_function(X_ts_s).reshape(n_tst, 5), axis=1) / 5.0

    print("[RegLogReg C Sweep]")
    best_c = min(c_grid, key=lambda c: s.multiclass_nll(lr_oof_by_c[c], y))
    for c_val in c_grid:
        p = lr_oof_by_c[c_val]
        print(f"  C={c_val:4.2f} | Acc={(p.argmax(1)==y).mean():.5f} ({int((p.argmax(1)==y).sum())}/596) | NLL={s.multiclass_nll(p, y):.5f}")
    print(f"  -> Selected C={best_c}")
    logreg_oof_p = lr_oof_by_c[best_c]
    logreg_tst_p = lr_tst_by_c[best_c]

    # ==========================================================================
    # 2 & 3. SHALLOW LIGHTGBM (LGBMRanker) + CATBOOST (QuerySoftMax), 5-SEED BAG
    # ==========================================================================
    cb_seed_oofs, cb_seed_tsts = [], []
    lgb_seed_oofs, lgb_seed_tsts = [], []

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        cb_oof_s = np.zeros((n_q, 5), dtype=np.float64)
        cb_tst_s = np.zeros((n_tst, 5), dtype=np.float64)
        lgb_oof_s = np.zeros((n_q, 5), dtype=np.float64)
        lgb_tst_s = np.zeros((n_tst, 5), dtype=np.float64)

        for fi, (tr_q, va_q) in enumerate(skf.split(np.zeros(n_q), y)):
            temps = [s.fit_temperature(m["tta_logits"][tr_q], y[tr_q]) for m in oof_raw]
            cz_o = [m["tta_logits"] / t for m, t in zip(oof_raw, temps)]
            cp_o = [softmax(z, axis=1) for z in cz_o]
            X_o, _ = s.extract_candidate_features(cp_o, cz_o, oof_raw)

            cz_t = [m["tta_logits"] / t for m, t in zip(tst_raw, temps)]
            cp_t = [softmax(z, axis=1) for z in cz_t]
            X_t, _ = s.extract_candidate_features(cp_t, cz_t, tst_raw)

            tr_m = np.isin(q_groups, tr_q)
            va_m = np.isin(q_groups, va_q)

            # CatBoost (depth=3, QuerySoftMax)
            rk_cb = CatBoostRanker(
                train_dir=str(ROOT / "outputs" / "catboost_info"),
                iterations=250, depth=3, learning_rate=0.03, l2_leaf_reg=12.0,
                loss_function="QuerySoftMax", random_seed=seed + fi, verbose=0,
            )
            rk_cb.fit(Pool(X_o[tr_m], label=y_cand_flat[tr_m], group_id=q_groups[tr_m]))
            cb_oof_s[va_q] = softmax(rk_cb.predict(Pool(X_o[va_m], group_id=q_groups[va_m])).reshape(len(va_q), 5), axis=1)
            cb_tst_s += softmax(rk_cb.predict(Pool(X_t, group_id=np.repeat(np.arange(n_tst), 5))).reshape(n_tst, 5), axis=1) / 5.0

            # Shallow LightGBM (lambdarank, depth=2, leaves=4)
            rk_lgb = LGBMRanker(
                objective="lambdarank",
                num_leaves=4,
                max_depth=2,
                min_child_samples=30,
                learning_rate=0.02,
                n_estimators=600,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=seed + fi,
                verbose=-1,
            )
            rk_lgb.fit(
                X_o[tr_m],
                y_cand_flat[tr_m],
                group=[5] * len(tr_q),
                eval_set=[(X_o[va_m], y_cand_flat[va_m])],
                eval_group=[[5] * len(va_q)],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            tr_scores_lgb = rk_lgb.predict(X_o[tr_m]).reshape(len(tr_q), 5)
            t_lgb = fit_group_temp(tr_scores_lgb, y[tr_q])
            va_scores_lgb = rk_lgb.predict(X_o[va_m]).reshape(len(va_q), 5)
            ts_scores_lgb = rk_lgb.predict(X_t).reshape(n_tst, 5)
            lgb_oof_s[va_q] = softmax(va_scores_lgb / t_lgb, axis=1)
            lgb_tst_s += softmax(ts_scores_lgb / t_lgb, axis=1) / 5.0

        cb_seed_oofs.append(cb_oof_s); cb_seed_tsts.append(cb_tst_s)
        lgb_seed_oofs.append(lgb_oof_s); lgb_seed_tsts.append(lgb_tst_s)

    catboost_oof_p = np.mean(np.stack(cb_seed_oofs), axis=0)
    catboost_tst_p = np.mean(np.stack(cb_seed_tsts), axis=0)
    lgbm_oof_p = np.mean(np.stack(lgb_seed_oofs), axis=0)
    lgbm_tst_p = np.mean(np.stack(lgb_seed_tsts), axis=0)

    # ==========================================================================
    # 4. META-BLENDS
    # ==========================================================================
    meta_a_oof_p = 0.5 * catboost_oof_p + 0.5 * logreg_oof_p
    meta_a_tst_p = 0.5 * catboost_tst_p + 0.5 * logreg_tst_p

    meta_b_eq_oof_p = (catboost_oof_p + logreg_oof_p + lgbm_oof_p) / 3.0
    meta_b_eq_tst_p = (catboost_tst_p + logreg_tst_p + lgbm_tst_p) / 3.0

    meta_b_opt_oof_p, meta_b_opt_tst_p, opt_w = optimize_simplex_weights_oof(
        [catboost_oof_p, logreg_oof_p, lgbm_oof_p],
        [catboost_tst_p, logreg_tst_p, lgbm_tst_p],
        y,
    )

    candidates = [
        ("Gemma 26B FT (Standalone)", g26ft_oof_p, None),
        ("Joint (w,T) Log-Odds Blend", logodds_oof_p, logodds_tst_p),
        ("CatBoost (depth=3, QuerySoftMax)", catboost_oof_p, catboost_tst_p),
        (f"RegLogReg (C={best_c})", logreg_oof_p, logreg_tst_p),
        ("Shallow LightGBM (lambdarank)", lgbm_oof_p, lgbm_tst_p),
        ("Meta-Blend A (50% CB + 50% LR)", meta_a_oof_p, meta_a_tst_p),
        ("Meta-Blend B (1/3 CB+LR+LGB)", meta_b_eq_oof_p, meta_b_eq_tst_p),
        (f"Meta-Blend B (Opt {opt_w[0]:.2f}/{opt_w[1]:.2f}/{opt_w[2]:.2f})", meta_b_opt_oof_p, meta_b_opt_tst_p),
    ]

    print("\n| Model | Fold-0 Acc (`Hits/596`) | OOF NLL | vs Blend W->R | vs Blend R->W | Blend Net | vs G26FT Net |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, op, _ in candidates:
        pr = op.argmax(1)
        hits = int((pr == y).sum())
        nll = s.multiclass_nll(op, y)
        w2r_b = int(((~logodds_correct) & (pr == y)).sum())
        r2w_b = int((logodds_correct & (pr != y)).sum())
        w2r_g = int(((~g26ft_correct) & (pr == y)).sum())
        r2w_g = int((g26ft_correct & (pr != y)).sum())
        print(
            f"| {name} | `{hits/n_q:.5f}` (`{hits}/596`) | `{nll:.5f}` | "
            f"`+{w2r_b}` | `-{r2w_b}` | `{w2r_b - r2w_b:+d}` | `{w2r_g - r2w_g:+d}` |"
        )

    # Save OOF/Test .npz arrays for RegLogReg, Shallow LightGBM, CatBoost, and best Meta-Blend
    (ROOT / "outputs" / "predictions").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROOT / "outputs" / "predictions" / "oof_logreg.npz", ids=oof_ids.astype("U64"), letters=LETTERS.astype("U1"), probs=logreg_oof_p.astype(np.float32))
    np.savez_compressed(ROOT / "outputs" / "predictions" / "test_logreg.npz", ids=test_ids.astype("U64"), letters=LETTERS.astype("U1"), probs=logreg_tst_p.astype(np.float32))
    np.savez_compressed(ROOT / "outputs" / "predictions" / "oof_lgbm_ranker.npz", ids=oof_ids.astype("U64"), letters=LETTERS.astype("U1"), probs=lgbm_oof_p.astype(np.float32))
    np.savez_compressed(ROOT / "outputs" / "predictions" / "test_lgbm_ranker.npz", ids=test_ids.astype("U64"), letters=LETTERS.astype("U1"), probs=lgbm_tst_p.astype(np.float32))
    np.savez_compressed(ROOT / "outputs" / "predictions" / "oof_catboost_4m.npz", ids=oof_ids.astype("U64"), letters=LETTERS.astype("U1"), probs=catboost_oof_p.astype(np.float32))
    np.savez_compressed(ROOT / "outputs" / "predictions" / "test_catboost_4m.npz", ids=test_ids.astype("U64"), letters=LETTERS.astype("U1"), probs=catboost_tst_p.astype(np.float32))

    # Pick top stacker / meta-blend
    stacker_only = candidates[2:]
    best_name, best_oof_p, best_tst_p = min(
        stacker_only, key=lambda item: (-int((item[1].argmax(1) == y).sum()), s.multiclass_nll(item[1], y))
    )
    np.savez_compressed(ROOT / "outputs" / "predictions" / "oof_meta_blend.npz", ids=oof_ids.astype("U64"), letters=LETTERS.astype("U1"), probs=best_oof_p.astype(np.float32))
    np.savez_compressed(ROOT / "outputs" / "predictions" / "test_meta_blend.npz", ids=test_ids.astype("U64"), letters=LETTERS.astype("U1"), probs=best_tst_p.astype(np.float32))

    best_hits = int((best_oof_p.argmax(1) == y).sum())
    best_nll = s.multiclass_nll(best_oof_p, y)
    print(f"\nTop Stacker / Meta-Blend: {best_name} -> {best_hits}/596 ({best_hits/n_q:.5f}), NLL={best_nll:.5f}")

    if best_hits > logodds_hits and best_nll < logodds_nll:
        tst_preds = best_tst_p.argmax(1)
        sub_df = pd.DataFrame({"id": test_ids, "answer": LETTERS[tst_preds]})
        assert len(sub_df) == 3947 and not sub_df.isna().any().any() and sub_df["answer"].isin(LETTERS).all()
        sub_out = ROOT / "submissions" / "submission_stack_cpu.csv"
        sub_df.to_csv(sub_out, index=False)
        assert pd.read_csv(sub_out).equals(sub_df)
        dist = {str(LETTERS[i]): int((tst_preds == i).sum()) for i in range(5)}
        diff = int((tst_preds != logodds_tst_preds).sum())
        print(f"[GATE PASSED -> EXPORTED] {sub_out}")
        print(f"  Class counts: {dist}")
        print(f"  Test predictions changed vs Joint (w,T) Log-Odds Blend: {diff} / 3947 ({100.0 * diff / 3947:.2f}%)")
    else:
        print(
            f"[GATE NOT PASSED — submission_stack_cpu.csv NOT OVERWRITTEN]\n"
            f"  Required: Hits > {logodds_hits}/596 AND NLL < {logodds_nll:.5f}\n"
            f"  Observed: Hits = {best_hits}/596, NLL = {best_nll:.5f}"
        )


if __name__ == "__main__":
    main()
