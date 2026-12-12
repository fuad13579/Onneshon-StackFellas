#!/usr/bin/env python3
"""
5-Seed Grouped 5-Fold Stability Check & Bagged Test Export for CatBoost (depth=3, QuerySoftMax).
Only exports `submission_stack_cpu.csv` if the 5-seed mean Fold-0 CV strictly beats 485/596 (0.81376)
and improves NLL (< 0.54478).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold

import stack_fold0_cpu as s

ROOT = Path(__file__).resolve().parents[1]
LETTERS = np.array(list("ABCDE"))
SEEDS = [42, 101, 202, 303, 404]


def main():
    oof_ids, y, test_ids = s.load_ground_truth()
    oof_paths = [
        ROOT / "error_audit_work" / "gemma26b" / "oof_gemma4_26b_a4b_560_f0.npz",
        ROOT / "error_audit_work" / "qwen3_vl_8b_896" / "oof_qwen3_vl_8b_896_f0.npz",
        ROOT / "error_audit_work" / "gemma560" / "oof_gemma4_e4b_560_f0.npz",
        ROOT / "error_audit_work" / "qwen38_27b_zs" / "oof_qwen38_27b_576_zs_f0.npz",
    ]
    tst_paths = [
        ROOT / "error_audit_work" / "gemma26b" / "test_0_3947_gemma4_26b_a4b_560_f0.npz",
        ROOT / "error_audit_work" / "qwen3_vl_8b_896" / "test_qwen3_vl_8b_896_f0.npz",
        ROOT / "error_audit_work" / "gemma560" / "test_gemma4_e4b_560_f0.npz",
        ROOT / "error_audit_work" / "qwen38_27b_zs" / "test_qwen38_27b_576_zs_f0.npz",
    ]

    oof_raw = [s.load_model_npz(p, oof_ids) for p in oof_paths]
    tst_raw = [s.load_model_npz(p, test_ids) for p in tst_paths]
    n_q = len(y)
    n_tst = len(test_ids)

    # Fixed 3M reference on Fold-0 and Test
    logp3_oof = np.stack([np.log(np.clip(m["stored_probs"], 1e-12, 1.0)) for m in oof_raw[:3]], axis=0)
    base_oof_p = softmax(0.56 * logp3_oof[0] + 0.34 * logp3_oof[1] + 0.10 * logp3_oof[2], axis=1)
    base_hits = int((base_oof_p.argmax(1) == y).sum())
    base_nll = s.multiclass_nll(base_oof_p, y)
    base_correct = base_oof_p.argmax(1) == y

    logp3_tst = np.stack([np.log(np.clip(m["stored_probs"], 1e-12, 1.0)) for m in tst_raw[:3]], axis=0)
    base_tst_preds = (0.56 * logp3_tst[0] + 0.34 * logp3_tst[1] + 0.10 * logp3_tst[2]).argmax(1)

    y_cand = np.zeros((n_q, 5), dtype=np.int64)
    y_cand[np.arange(n_q), y] = 1
    y_cand_flat = y_cand.reshape(-1)
    q_groups = np.repeat(np.arange(n_q), 5)

    seed_oof_probs = []
    seed_tst_probs = []
    seed_hits, seed_nlls = [], []

    print("=" * 100)
    print(f"5-SEED STABILITY CHECK: CatBoost (depth=3, QuerySoftMax) vs Baseline ({base_hits}/596 = {base_hits/n_q:.5f}, NLL={base_nll:.5f})")
    print("=" * 100)
    print(f"{'Seed':6s} | {'Acc (Hits/596)':18s} | {'NLL':8s} | {'W->R':6s} | {'R->W':6s} | {'Net'}")
    print("-" * 100)

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof_p_s = np.zeros((n_q, 5), dtype=np.float64)
        tst_p_s = np.zeros((n_tst, 5), dtype=np.float64)

        for fold_idx, (tr_q, va_q) in enumerate(skf.split(np.zeros(n_q), y)):
            temps = [s.fit_temperature(m["tta_logits"][tr_q], y[tr_q]) for m in oof_raw]
            cal_z_oof = [m["tta_logits"] / t for m, t in zip(oof_raw, temps)]
            cal_p_oof = [softmax(z, axis=1) for z in cal_z_oof]
            X_oof_all, _ = s.extract_candidate_features(cal_p_oof, cal_z_oof, oof_raw)

            cal_z_tst = [m["tta_logits"] / t for m, t in zip(tst_raw, temps)]
            cal_p_tst = [softmax(z, axis=1) for z in cal_z_tst]
            X_tst_all, _ = s.extract_candidate_features(cal_p_tst, cal_z_tst, tst_raw)

            tr_mask = np.isin(q_groups, tr_q)
            va_mask = np.isin(q_groups, va_q)

            tr_pool = Pool(X_oof_all[tr_mask], label=y_cand_flat[tr_mask], group_id=q_groups[tr_mask])
            va_pool = Pool(X_oof_all[va_mask], group_id=q_groups[va_mask])
            tst_pool = Pool(X_tst_all, group_id=np.repeat(np.arange(n_tst), 5))

            ranker = CatBoostRanker(
                train_dir=str(ROOT / "outputs" / "catboost_info"),
                iterations=250,
                depth=3,
                learning_rate=0.03,
                l2_leaf_reg=12.0,
                loss_function="QuerySoftMax",
                random_seed=seed + fold_idx,
                verbose=0,
            )
            ranker.fit(tr_pool)
            oof_p_s[va_q] = softmax(ranker.predict(va_pool).reshape(len(va_q), 5), axis=1)
            tst_p_s += softmax(ranker.predict(tst_pool).reshape(n_tst, 5), axis=1) / 5.0

        preds = oof_p_s.argmax(1)
        hits = int((preds == y).sum())
        nll = s.multiclass_nll(oof_p_s, y)
        w2r = int(((~base_correct) & (preds == y)).sum())
        r2w = int((base_correct & (preds != y)).sum())
        print(f"{seed:<6d} | {hits/n_q:.5f} ({hits:3d}/596) | {nll:8.5f} | {w2r:6d} | {r2w:6d} | {w2r - r2w:+d}")

        seed_oof_probs.append(oof_p_s)
        seed_tst_probs.append(tst_p_s)
        seed_hits.append(hits)
        seed_nlls.append(nll)

    bag_oof_p = np.mean(np.stack(seed_oof_probs, axis=0), axis=0)
    bag_tst_p = np.mean(np.stack(seed_tst_probs, axis=0), axis=0)
    bag_preds = bag_oof_p.argmax(1)
    bag_hits = int((bag_preds == y).sum())
    bag_nll = s.multiclass_nll(bag_oof_p, y)
    bag_w2r = int(((~base_correct) & (bag_preds == y)).sum())
    bag_r2w = int((base_correct & (bag_preds != y)).sum())

    mean_hits = float(np.mean(seed_hits))
    std_hits = float(np.std(seed_hits))
    mean_nll = float(np.mean(seed_nlls))
    print("-" * 100)
    print(f"5-Seed Mean : {mean_hits/n_q:.5f} ({mean_hits:.1f}±{std_hits:.1f}/596) | NLL={mean_nll:.5f}")
    print(f"5-Seed Bag  : {bag_hits/n_q:.5f} ({bag_hits}/596) | NLL={bag_nll:.5f} | W->R={bag_w2r}, R->W={bag_r2w}, Net={bag_w2r - bag_r2w:+d}")

    if mean_hits > base_hits and mean_nll < base_nll and bag_hits > base_hits and bag_nll < base_nll:
        tst_preds = bag_tst_p.argmax(1)
        sub_df = pd.DataFrame({"id": test_ids, "answer": LETTERS[tst_preds]})
        assert len(sub_df) == 3947 and not sub_df.isna().any().any() and sub_df["answer"].isin(LETTERS).all()
        sub_out = ROOT / "submissions" / "submission_stack_cpu.csv"
        sub_df.to_csv(sub_out, index=False)
        assert pd.read_csv(sub_out).equals(sub_df)

        (ROOT / "outputs" / "predictions").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ROOT / "outputs" / "predictions" / "oof_stack_catboost.npz", ids=oof_ids.astype("U64"), letters=LETTERS.astype("U1"), probs=bag_oof_p.astype(np.float32))
        np.savez_compressed(ROOT / "outputs" / "predictions" / "test_stack_catboost.npz", ids=test_ids.astype("U64"), letters=LETTERS.astype("U1"), probs=bag_tst_p.astype(np.float32))

        dist = {str(LETTERS[i]): int((tst_preds == i).sum()) for i in range(5)}
        diff_tst = int((tst_preds != base_tst_preds).sum())
        print(f"\n[STABILITY GATE PASSED -> EXPORTED]")
        print(f"  - {sub_out} (3,947 rows, 0 nulls, class dist={dist})")
        print(f"  - Test predictions changed vs 3M baseline: {diff_tst} / 3,947 ({100.0 * diff_tst / 3947:.2f}%)")
    else:
        print("\n[STABILITY GATE NOT PASSED — NO SUBMISSION EXPORTED]")


if __name__ == "__main__":
    main()
