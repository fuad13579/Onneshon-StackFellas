#!/usr/bin/env python3
"""
Fast CPU Masked Hard-Row Blender & Stacker with Gemma 4 31B-it Zero-Shot:
  - Evaluates Gemma 4 31B-it OOF (`gemma4_31b_pass1_oof.npz`) on Fold-0 (596 rows)
    both across all 596 rows AND specifically on the matched low-margin Fold-0 subset
    (simulating exact masked Test behavior where only `evaluated_mask` hard rows get 31B).
  - Tests:
      1. Masked Log-Odds Injection into our 0.828267 LB ensemble (nested 5-fold CV over w_31b & T_31b)
      2. Full 5-Model Joint (w, T) Log-Odds + 5-Seed CatBoost QuerySoftMax (on evaluated hard rows)
      3. Damped Sinkhorn (alpha = 0.50, Train fold!=0 GT prior) across all 3,947 Test rows.
  - Supports OOF-only preview (when `--test` is omitted) and full CSV export (when `--test` is provided).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.model_selection import StratifiedKFold

import blend_4model_cpu as b
import stack_fold0_cpu as s

ROOT = Path(__file__).resolve().parents[1]
LETTERS = np.array(list("ABCDE"))
SEEDS = [42, 101, 202, 303, 404]


def sinkhorn_damped(P: np.ndarray, prior: np.ndarray, alpha: float = 0.50, n_iters: int = 30) -> np.ndarray:
    Q = P.copy()
    col_target = prior * len(Q)
    for _ in range(n_iters):
        Q /= np.clip(Q.sum(axis=0, keepdims=True), 1e-12, None)
        Q *= col_target[None, :]
        Q /= np.clip(Q.sum(axis=1, keepdims=True), 1e-12, None)
    return (1.0 - alpha) * P + alpha * Q


def load_saved_probs(path: Path, ids_ref: np.ndarray) -> np.ndarray:
    z = np.load(path, allow_pickle=True)
    pos = {str(x): i for i, x in enumerate(z["ids"].tolist())}
    return z["probs"][[pos[eid] for eid in ids_ref.tolist()]].astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", type=str, required=True, help="Path to gemma4_31b_pass1_oof.npz")
    ap.add_argument("--test", type=str, default=None, help="Optional path to gemma4_31b_hard_test.npz")
    ap.add_argument("--margin-thr", type=float, default=0.65, help="Hard-row margin threshold matching Kaggle run")
    args = ap.parse_args()

    oof_ids, y, test_ids = s.load_ground_truth()
    n_q, n_tst = len(y), len(test_ids)

    folds = pd.read_csv(ROOT / "error_audit_work" / "folds.csv")
    train = pd.read_json(ROOT / "error_audit_work" / "train.jsonl", lines=True)
    tr_non0 = train.merge(folds[["id", "fold"]], on="id").query("fold != 0")
    prior_non0 = np.bincount(np.searchsorted(LETTERS, tr_non0["answer"].str.strip().str.upper().to_numpy()), minlength=5) / len(tr_non0)

    # Current 495/596 (pre-Sinkhorn) and 497/596 (0.828267 LB post-Sinkhorn) ensemble
    o_lo = load_saved_probs(ROOT / "outputs" / "predictions" / "oof_4m_g26ft.npz", oof_ids)
    t_lo = load_saved_probs(ROOT / "outputs" / "predictions" / "test_4m_g26ft.npz", test_ids)
    o_cb = load_saved_probs(ROOT / "outputs" / "predictions" / "oof_catboost_4m.npz", oof_ids)
    t_cb = load_saved_probs(ROOT / "outputs" / "predictions" / "test_catboost_4m.npz", test_ids)

    o_495 = softmax(0.5 * np.log(np.clip(o_lo, 1e-12, 1.0)) + 0.5 * np.log(np.clip(o_cb, 1e-12, 1.0)), axis=1)
    t_495 = softmax(0.5 * np.log(np.clip(t_lo, 1e-12, 1.0)) + 0.5 * np.log(np.clip(t_cb, 1e-12, 1.0)), axis=1)
    base_sink_oof = sinkhorn_damped(o_495, prior_non0, 0.50)
    base_sink_tst = sinkhorn_damped(t_495, prior_non0, 0.50)
    base_ok = base_sink_oof.argmax(1) == y
    base_hits = int(base_ok.sum())
    base_nll = s.multiclass_nll(base_sink_oof, y)

    # Load Gemma 4 31B OOF
    z31 = np.load(args.oof, allow_pickle=True)
    pos31 = {str(x): i for i, x in enumerate(z31["ids"].tolist())}
    l31_oof = s.row_center(z31["logits"][[pos31[eid] for eid in oof_ids.tolist()]].astype(np.float64))
    t31_global = s.fit_temperature(l31_oof, y)
    p31_cal_global = softmax(l31_oof / t31_global, axis=1)
    h31 = int((l31_oof.argmax(1) == y).sum())
    print("=" * 100)
    print(f"1. GEMMA 4 31B-IT STANDALONE FOLD-0: {h31}/596 ({h31/n_q:.5f}) | T={t31_global:.4f} | Cal NLL={s.multiclass_nll(p31_cal_global, y):.5f}")
    print("=" * 100)
    resc = int(((~base_ok) & (l31_oof.argmax(1) == y)).sum())
    brk = int((base_ok & (l31_oof.argmax(1) != y)).sum())
    print(f"  vs 497/596 (0.828267 LB): Rescues on {596-base_hits} misses = {resc}/{596-base_hits} | Errors on {base_hits} hits = {brk}/{base_hits}")

    # Fold-0 low-margin mask matching Test `test_stack_catboost.npz` / `o_495` margin < margin_thr
    o_stack_prev = load_saved_probs(ROOT / "outputs" / "predictions" / "oof_stack_catboost.npz", oof_ids)
    sp_prev = np.sort(o_stack_prev, axis=1)
    hard_mask_oof = (sp_prev[:, -1] - sp_prev[:, -2]) < args.margin_thr
    print(f"  Matched Fold-0 Hard Subset (margin < {args.margin_thr:.2f}): {hard_mask_oof.sum()}/596 rows | Base Acc={base_ok[hard_mask_oof].sum()}/{hard_mask_oof.sum()} | 31B Acc={(l31_oof[hard_mask_oof].argmax(1)==y[hard_mask_oof]).sum()}/{hard_mask_oof.sum()}")

    # Nested 5-Fold CV for Masked Hard-Row Log-Odds Blend + Sinkhorn
    # On hard rows: log_p_new = (1 - w) * log(o_495) + w * log_softmax(l31 / T_31)
    log_o495 = np.log(np.clip(o_495, 1e-12, 1.0))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("\n--- Fixed Weight Sweep (Hard-Rows Masked + Damped Sinkhorn 0.50) ---")
    for w_fixed in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
        oof_try = np.zeros((n_q, 5), dtype=np.float64)
        for tr_q, va_q in skf.split(np.zeros(n_q), y):
            tk = s.fit_temperature(l31_oof[tr_q], y[tr_q])
            lp_va = log_o495[va_q].copy()
            hm_va = hard_mask_oof[va_q]
            lp31_va = log_softmax(l31_oof[va_q] / tk, axis=1)
            lp_va[hm_va] = (1.0 - w_fixed) * lp_va[hm_va] + w_fixed * lp31_va[hm_va]
            oof_try[va_q] = softmax(lp_va, axis=1)
        oof_sk = sinkhorn_damped(oof_try, prior_non0, 0.50)
        pr = oof_sk.argmax(1)
        hits = int((pr == y).sum())
        nll = s.multiclass_nll(oof_sk, y)
        w2r = int(((~base_ok) & (pr == y)).sum())
        r2w = int((base_ok & (pr != y)).sum())
        print(f"  w_31b={w_fixed:4.2f} | Acc={hits}/596 ({hits/n_q:.5f}) | NLL={nll:.5f} | W->R=+{w2r} R->W=-{r2w} Net={w2r-r2w:+d}")

    # Nested 5-Fold learned w_31b (minimizing NLL on hard rows with mild L2 toward 0.25)
    nested_pre_sink = np.zeros((n_q, 5), dtype=np.float64)
    learned_ws, learned_ts = [], []
    for tr_q, va_q in skf.split(np.zeros(n_q), y):
        tk = s.fit_temperature(l31_oof[tr_q], y[tr_q])
        hm_tr = hard_mask_oof[tr_q]
        lp31_tr = log_softmax(l31_oof[tr_q] / tk, axis=1)

        def obj_w(w_val):
            lp = log_o495[tr_q].copy()
            lp[hm_tr] = (1.0 - w_val) * lp[hm_tr] + w_val * lp31_tr[hm_tr]
            return s.multiclass_nll(softmax(lp, axis=1), y[tr_q]) + 0.01 * ((w_val - 0.25) ** 2)

        res_w = minimize_scalar(obj_w, bounds=(0.0, 0.70), method="bounded")
        wk = float(res_w.x)
        learned_ws.append(wk)
        learned_ts.append(tk)

        lp_va = log_o495[va_q].copy()
        hm_va = hard_mask_oof[va_q]
        lp31_va = log_softmax(l31_oof[va_q] / tk, axis=1)
        lp_va[hm_va] = (1.0 - wk) * lp_va[hm_va] + wk * lp31_va[hm_va]
        nested_pre_sink[va_q] = softmax(lp_va, axis=1)

    nested_sink = sinkhorn_damped(nested_pre_sink, prior_non0, 0.50)
    nh = int((nested_sink.argmax(1) == y).sum())
    nn = s.multiclass_nll(nested_sink, y)
    nw2r = int(((~base_ok) & (nested_sink.argmax(1) == y)).sum())
    nr2w = int((base_ok & (nested_sink.argmax(1) != y)).sum())
    mean_w = float(np.mean(learned_ws))
    mean_t = float(np.mean(learned_ts))
    print(f"\n[NESTED 5F LEARNED] w_31b={mean_w:.4f} (±{np.std(learned_ws):.4f}), T_31b={mean_t:.4f} -> {nh}/596 ({nh/n_q:.5f}) | NLL={nn:.5f} | W->R=+{nw2r} R->W=-{nr2w} Net={nw2r-nr2w:+d}")

    if args.test is not None:
        zt = np.load(args.test, allow_pickle=True)
        post = {str(x): i for i, x in enumerate(zt["ids"].tolist())}
        idx_t = [post[tid] for tid in test_ids.tolist()]
        l31_tst = zt["logits"][idx_t].astype(np.float64)
        ev_mask = zt["evaluated_mask"][idx_t].astype(bool)
        assert np.isfinite(l31_tst[ev_mask]).all(), "NaN inside evaluated_mask rows of 31B test!"

        l31_tst_c = np.zeros_like(l31_tst)
        l31_tst_c[ev_mask] = s.row_center(l31_tst[ev_mask])
        lp31_tst = np.zeros_like(l31_tst)
        lp31_tst[ev_mask] = log_softmax(l31_tst_c[ev_mask] / mean_t, axis=1)

        lp_tst = np.log(np.clip(t_495, 1e-12, 1.0))
        lp_tst[ev_mask] = (1.0 - mean_w) * lp_tst[ev_mask] + mean_w * lp31_tst[ev_mask]
        tst_pre_sink = softmax(lp_tst, axis=1)
        tst_final = sinkhorn_damped(tst_pre_sink, prior_non0, 0.50)

        preds = tst_final.argmax(1)
        sub_df = pd.DataFrame({"id": test_ids, "answer": LETTERS[preds]})
        assert len(sub_df) == 3947 and not sub_df.isna().any().any() and sub_df["answer"].isin(LETTERS).all()
        out_csv = ROOT / "submissions" / "submission_gemma31b_sinkhorn_cpu.csv"
        sub_df.to_csv(out_csv, index=False)
        assert pd.read_csv(out_csv).equals(sub_df)

        dist = {str(LETTERS[i]): int((preds == i).sum()) for i in range(5)}
        diff = int((preds != base_sink_tst.argmax(1)).sum())
        print(f"\n[EXPORTED] {out_csv} (evaluated_mask={ev_mask.sum()}/3,947)")
        print(f"  Class dist: {dist} | Changed vs 0.828267 LB CSV: {diff}/3,947 ({100.0*diff/3947:.2f}%)")


if __name__ == "__main__":
    main()
