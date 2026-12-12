#!/usr/bin/env python3
"""
Export verified local submissions (NO Kaggle submit) incorporating Gemma4-26B-A4B-560-FT:
  1. submission_4m_g26ft_logodds.csv : 4M Joint (w, T) Log-Odds Pool (G26B_FT + G26B_ZS + Q8VL_FT + GE4B_FT)
  2. submission_5m_catboost.csv      : 5-Seed (25-fold) CatBoost (depth=3, QuerySoftMax) Stacker
  3. submission_4m_cb_blend.csv      : 50/50 Log-Odds Blend of #1 and #2 (if OOF NLL/Acc improves)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold

import blend_4model_cpu as b
import stack_fold0_cpu as s

ROOT = Path(__file__).resolve().parents[1]
LETTERS = np.array(list("ABCDE"))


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
        "log_p": np.log(np.clip(sp, 1e-12, 1.0)),
        "pass1_logits": s.row_center(p1) if p1 is not None else None,
        "pass2_logits": s.row_center(p2) if p2 is not None else None,
    }


def save_and_verify_csv(path: Path, test_ids: np.ndarray, probs: np.ndarray, base_preds: np.ndarray):
    preds = probs.argmax(1)
    df = pd.DataFrame({"id": test_ids, "answer": LETTERS[preds]})
    assert len(df) == 3947 and not df.isna().any().any() and df["answer"].isin(LETTERS).all()
    df.to_csv(path, index=False)
    assert pd.read_csv(path).equals(df)
    dist = {str(LETTERS[i]): int((preds == i).sum()) for i in range(5)}
    diff = int((preds != base_preds).sum())
    print(f"  [SAVED] {path.name:30s} | dist={dist} | changed_vs_3M={diff}/3947 ({100.0*diff/3947:.2f}%)")


def main():
    oof_ids, y, test_ids = s.load_ground_truth()
    n_q, n_tst = len(y), len(test_ids)

    oof_paths = [
        ROOT / "error_audit_work" / "gemma26b" / "oof_gemma4_26b_a4b_560_f0.npz",       # 0: G26B_ZS
        ROOT / "error_audit_work" / "qwen3_vl_8b_896" / "oof_qwen3_vl_8b_896_f0.npz",  # 1: Q8VL_FT
        ROOT / "error_audit_work" / "gemma560" / "oof_gemma4_e4b_560_f0.npz",          # 2: GE4B_FT
        ROOT / "error_audit_work" / "gemma26b_ft" / "oof_gemma4_26b_a4b_560_ft_f0.npz",# 3: G26B_FT
        ROOT / "error_audit_work" / "qwen38_27b_zs" / "oof_qwen38_27b_576_zs_f0.npz",  # 4: Q27B_ZS
    ]
    tst_paths = [
        ROOT / "error_audit_work" / "gemma26b" / "test_0_3947_gemma4_26b_a4b_560_f0.npz",
        ROOT / "error_audit_work" / "qwen3_vl_8b_896" / "test_qwen3_vl_8b_896_f0.npz",
        ROOT / "error_audit_work" / "gemma560" / "test_gemma4_e4b_560_f0.npz",
        ROOT / "error_audit_work" / "gemma26b_ft" / "test_0_3947_gemma4_26b_a4b_560_ft_f0.npz",
        ROOT / "error_audit_work" / "qwen38_27b_zs" / "test_qwen38_27b_576_zs_f0.npz",
    ]
    oof_raw = [load_flex(p, oof_ids) for p in oof_paths]
    tst_raw = [load_flex(p, test_ids) for p in tst_paths]

    # 3M baseline (485/596)
    lp3_oof = np.stack([oof_raw[0]["log_p"], oof_raw[1]["log_p"], oof_raw[2]["log_p"]], axis=0)
    base_oof_p = softmax(0.56 * lp3_oof[0] + 0.34 * lp3_oof[1] + 0.10 * lp3_oof[2], axis=1)
    base_correct = base_oof_p.argmax(1) == y
    lp3_tst = np.stack([tst_raw[0]["log_p"], tst_raw[1]["log_p"], tst_raw[2]["log_p"]], axis=0)
    base_tst_preds = (0.56 * lp3_tst[0] + 0.34 * lp3_tst[1] + 0.10 * lp3_tst[2]).argmax(1)

    # 1. 4M Joint (w, T) Log-Odds Pool (G26B_ZS, Q8VL_FT, GE4B_FT, G26B_FT)
    rng = np.random.default_rng(42)
    inner_folds = np.empty(n_q, dtype=int)
    for cls in range(5):
        idxs = np.flatnonzero(y == cls)
        rng.shuffle(idxs)
        inner_folds[idxs] = np.arange(len(idxs)) % 5

    oof_4m_stack = np.stack([oof_raw[i]["log_p"] for i in (0, 1, 2, 3)], axis=0)
    tst_4m_stack = np.stack([tst_raw[i]["log_p"] for i in (0, 1, 2, 3)], axis=0)
    r4 = b.run_nested_5fold_cv("4M-G26FT LogOdds Joint", "log_odds", oof_4m_stack, tst_4m_stack, y, inner_folds, 0.02, True)
    oof_4m_p = r4["nested_probs"]
    tst_4m_p = r4["test_probs"]
    w2r_4 = int(((~base_correct) & (oof_4m_p.argmax(1) == y)).sum())
    r2w_4 = int((base_correct & (oof_4m_p.argmax(1) != y)).sum())
    print(f"[1] 4M-G26FT Log-Odds Joint : {r4['nested_hits']}/596 ({r4['nested_acc']:.5f}) | NLL={r4['nested_nll']:.5f} | W->R=+{w2r_4}, R->W=-{r2w_4}, Net={w2r_4-r2w_4:+d}")
    print(f"    Full weights (G26ZS/Q8VL/GE4B/G26FT): {np.round(r4['full_w'], 4)} | T={np.round(r4['full_t'], 4)}")

    # 2. 5-Seed CatBoost (depth=3, QuerySoftMax) across all 5 models
    y_cand = np.zeros((n_q, 5), dtype=np.int64)
    y_cand[np.arange(n_q), y] = 1
    y_cand_flat = y_cand.reshape(-1)
    q_groups = np.repeat(np.arange(n_q), 5)

    seed_oofs, seed_tsts = [], []
    for seed in [42, 101, 202, 303, 404]:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof_p_s = np.zeros((n_q, 5))
        tst_p_s = np.zeros((n_tst, 5))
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
            rk = CatBoostRanker(train_dir=str(ROOT / "outputs" / "catboost_info"), iterations=250, depth=3, learning_rate=0.03, l2_leaf_reg=12.0, loss_function="QuerySoftMax", random_seed=seed+fi, verbose=0)
            rk.fit(Pool(X_o[tr_m], label=y_cand_flat[tr_m], group_id=q_groups[tr_m]))
            oof_p_s[va_q] = softmax(rk.predict(Pool(X_o[va_m], group_id=q_groups[va_m])).reshape(len(va_q), 5), axis=1)
            tst_p_s += softmax(rk.predict(Pool(X_t, group_id=np.repeat(np.arange(n_tst), 5))).reshape(n_tst, 5), axis=1) / 5.0
        seed_oofs.append(oof_p_s)
        seed_tsts.append(tst_p_s)

    oof_cb_p = np.mean(np.stack(seed_oofs), axis=0)
    tst_cb_p = np.mean(np.stack(seed_tsts), axis=0)
    cb_hits = int((oof_cb_p.argmax(1) == y).sum())
    cb_nll = s.multiclass_nll(oof_cb_p, y)
    w2r_cb = int(((~base_correct) & (oof_cb_p.argmax(1) == y)).sum())
    r2w_cb = int((base_correct & (oof_cb_p.argmax(1) != y)).sum())
    print(f"[2] 5M CatBoost 5-Seed Bag  : {cb_hits}/596 ({cb_hits/n_q:.5f}) | NLL={cb_nll:.5f} | W->R=+{w2r_cb}, R->W=-{r2w_cb}, Net={w2r_cb-r2w_cb:+d}")

    # 3. 50/50 Log-Odds Blend of #1 (4M Log-Odds) and #2 (5M CatBoost)
    oof_hyb_p = softmax(0.5 * np.log(np.clip(oof_4m_p, 1e-12, 1.0)) + 0.5 * np.log(np.clip(oof_cb_p, 1e-12, 1.0)), axis=1)
    tst_hyb_p = softmax(0.5 * np.log(np.clip(tst_4m_p, 1e-12, 1.0)) + 0.5 * np.log(np.clip(tst_cb_p, 1e-12, 1.0)), axis=1)
    hyb_hits = int((oof_hyb_p.argmax(1) == y).sum())
    hyb_nll = s.multiclass_nll(oof_hyb_p, y)
    w2r_h = int(((~base_correct) & (oof_hyb_p.argmax(1) == y)).sum())
    r2w_h = int((base_correct & (oof_hyb_p.argmax(1) != y)).sum())
    print(f"[3] 50/50 Blend (#1 + #2)   : {hyb_hits}/596 ({hyb_hits/n_q:.5f}) | NLL={hyb_nll:.5f} | W->R=+{w2r_h}, R->W=-{r2w_h}, Net={w2r_h-r2w_h:+d}")

    print("\n--- Exporting Verified Local Submissions ---")
    save_and_verify_csv(ROOT / "submissions" / "submission_4m_g26ft_logodds.csv", test_ids, tst_4m_p, base_tst_preds)
    save_and_verify_csv(ROOT / "submissions" / "submission_5m_catboost.csv", test_ids, tst_cb_p, base_tst_preds)
    save_and_verify_csv(ROOT / "submissions" / "submission_4m_cb_blend.csv", test_ids, tst_hyb_p, base_tst_preds)

    (ROOT / "outputs" / "predictions").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROOT / "outputs" / "predictions" / "oof_4m_g26ft.npz", ids=oof_ids.astype("U64"), letters=LETTERS.astype("U1"), probs=oof_4m_p.astype(np.float32))
    np.savez_compressed(ROOT / "outputs" / "predictions" / "test_4m_g26ft.npz", ids=test_ids.astype("U64"), letters=LETTERS.astype("U1"), probs=tst_4m_p.astype(np.float32))
    np.savez_compressed(ROOT / "outputs" / "predictions" / "oof_5m_catboost.npz", ids=oof_ids.astype("U64"), letters=LETTERS.astype("U1"), probs=oof_cb_p.astype(np.float32))
    np.savez_compressed(ROOT / "outputs" / "predictions" / "test_5m_catboost.npz", ids=test_ids.astype("U64"), letters=LETTERS.astype("U1"), probs=tst_cb_p.astype(np.float32))


if __name__ == "__main__":
    main()
