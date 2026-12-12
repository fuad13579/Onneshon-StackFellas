#!/usr/bin/env python3
"""
CPU Experiment: Bangla Option-Text Features + Bucket Hierarchical Temperature Calibration
                + Enriched CatBoost QuerySoftMax + Top-1 vs Top-2 Binary Tie-Breaker
Baseline: 497/596 (0.83389, OOF NLL 0.49006) = 50/50 LogOdds(Joint (w,T) + CatBoost 4M) -> Damped Sinkhorn(0.50).
"""

import hashlib
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import blend_4model_cpu as b
import stack_fold0_cpu as s

ROOT = Path(__file__).resolve().parents[1]
LETTERS = np.array(list("ABCDE"))
EXPECTED_FOLDS_SHA = "9421cb7fea83a3f99057dc61206fe6dae34e926a45ddde0380996950ee89286c"
SEEDS = [42, 101, 202, 303, 404]

RE_ALL_ABOVE = re.compile(r"(উপরের\s*সব|সবগুলো|সবকটি|সবগুলোই|সবকয়টি|all\s*of\s*the\s*above)", re.IGNORECASE)
RE_NONE_ABOVE = re.compile(r"(কোনোটিই\s*নয়|কোনটিই\s*নয়|কোনোটি\s*নয়|কোনটি\s*নয়|none\s*of\s*the\s*above)", re.IGNORECASE)
RE_BOTH = re.compile(r"(উভয়ই|ক\s*ও\s*খ|a\s*(?:and|&)\s*b|both)", re.IGNORECASE)

RE_BUCKET_MATH = re.compile(r"(কত|সংখ্যা|শতাংশ|%|মোট|গড়|অনুপাত|যোগফল|পার্থক্য|calculate|how many|total|percent)", re.IGNORECASE)
RE_BUCKET_OCR = re.compile(r"(লেখা|নাম|সাল|তারিখ|শিরোনাম|বই|পোস্টার|সাইনবোর্ড|text|written|date|year|title)", re.IGNORECASE)

BN_TRANS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def clean_nfc(x) -> str:
    return " ".join(unicodedata.normalize("NFC", str(x)).replace("\ufeff", "").split()).strip()


def norm_digits(x: str) -> str:
    return clean_nfc(x).translate(BN_TRANS)


def sinkhorn_damped(P: np.ndarray, prior: np.ndarray, alpha: float = 0.50, n_iters: int = 30) -> np.ndarray:
    Q = P.copy()
    col_target = prior * len(Q)
    for _ in range(n_iters):
        Q /= np.clip(Q.sum(axis=0, keepdims=True), 1e-12, None)
        Q *= col_target[None, :]
        Q /= np.clip(Q.sum(axis=1, keepdims=True), 1e-12, None)
    return (1.0 - alpha) * P + alpha * Q


def load_text_tables(oof_ids: np.ndarray, test_ids: np.ndarray):
    train_df = pd.read_json(ROOT / "error_audit_work" / "train.jsonl", lines=True)
    test_df = pd.read_json(ROOT / "error_audit_work" / "test.jsonl", lines=True)
    folds_df = pd.read_csv(ROOT / "error_audit_work" / "folds.csv")
    sha = hashlib.sha256((ROOT / "error_audit_work" / "folds.csv").read_bytes()).hexdigest()
    assert sha == EXPECTED_FOLDS_SHA

    tr_non0 = train_df.merge(folds_df[["id", "fold"]], on="id").query("fold != 0")
    y_non0 = np.searchsorted(LETTERS, tr_non0["answer"].str.strip().str.upper().to_numpy())
    prior_non0 = np.bincount(y_non0, minlength=5) / len(y_non0)

    tr_map = train_df.set_index(train_df["id"].astype(str))
    te_map = test_df.set_index(test_df["id"].astype(str))
    f0_rows = tr_map.loc[oof_ids.tolist()].reset_index(drop=True)
    te_rows = te_map.loc[test_ids.tolist()].reset_index(drop=True)

    # Optional OCR cache
    ocr_f0_p = ROOT / "ocr_cache_fold0.csv"
    ocr_te_p = ROOT / "ocr_cache_test.csv"
    if ocr_f0_p.exists() and ocr_te_p.exists():
        o0 = pd.read_csv(ocr_f0_p).set_index("id")
        ot = pd.read_csv(ocr_te_p).set_index("id")
        f0_ocr = [clean_nfc(o0.loc[i, "ocr_text"]) if i in o0.index else "" for i in oof_ids]
        te_ocr = [clean_nfc(ot.loc[i, "ocr_text"]) if i in ot.index else "" for i in test_ids]
        has_ocr = True
    else:
        f0_ocr = [""] * len(oof_ids)
        te_ocr = [""] * len(test_ids)
        has_ocr = False

    return f0_rows, te_rows, f0_ocr, te_ocr, has_ocr, prior_non0


def compute_buckets(df: pd.DataFrame, ocr_texts: list) -> np.ndarray:
    buckets = np.full(len(df), 2, dtype=np.int64)  # 2 = General Visual
    for i, (_, row) in enumerate(df.iterrows()):
        q = clean_nfc(row.get("question_bn", row.get("question", "")))
        if RE_BUCKET_MATH.search(q):
            buckets[i] = 0
        elif RE_BUCKET_OCR.search(q) or len(ocr_texts[i]) > 25:
            buckets[i] = 1
    return buckets


def extract_static_text_features(df: pd.DataFrame, ocr_texts: list, has_ocr: bool):
    """Extract deterministic per-(question, option) features that do not depend on fold TF-IDF."""
    n_q = len(df)
    opts_raw = [[clean_nfc(opts[k]) for k in range(5)] for opts in df["options_bn"].tolist()]

    static = np.zeros((n_q, 5, 11), dtype=np.float64)
    # cols: 0=char_len, 1=word_len, 2=char_len_z, 3=word_len_z, 4=is_longest, 5=is_shortest,
    #       6=is_all_above, 7=is_none_above, 8=has_both_opt, 9=digit_cnt, 10=has_digit
    ocr_feats = np.zeros((n_q, 5, 2), dtype=np.float64)  # 0=ocr_char3_jaccard, 1=ocr_digit_match

    for i in range(n_q):
        clens = np.array([len(opts_raw[i][k]) for k in range(5)], dtype=np.float64)
        wlens = np.array([len(opts_raw[i][k].split()) for k in range(5)], dtype=np.float64)
        cstd = clens.std()
        wstd = wlens.std()
        cz = (clens - clens.mean()) / cstd if cstd > 1e-6 else np.zeros(5)
        wz = (wlens - wlens.mean()) / wstd if wstd > 1e-6 else np.zeros(5)
        cmax, cmin = clens.max(), clens.min()

        ocr_s = norm_digits(ocr_texts[i]) if has_ocr else ""
        ocr_3g = {ocr_s[j : j + 3] for j in range(max(0, len(ocr_s) - 2))} if len(ocr_s) >= 3 else set()
        ocr_nums = set(re.findall(r"\d+", ocr_s)) if has_ocr else set()

        for k in range(5):
            txt = opts_raw[i][k]
            txt_d = norm_digits(txt)
            nums = re.findall(r"\d+", txt_d)
            static[i, k, 0] = clens[k]
            static[i, k, 1] = wlens[k]
            static[i, k, 2] = cz[k]
            static[i, k, 3] = wz[k]
            static[i, k, 4] = float(clens[k] == cmax)
            static[i, k, 5] = float(clens[k] == cmin)
            static[i, k, 6] = float(bool(RE_ALL_ABOVE.search(txt)))
            static[i, k, 7] = float(bool(RE_NONE_ABOVE.search(txt)))
            static[i, k, 8] = float(bool(RE_BOTH.search(txt)))
            static[i, k, 9] = float(sum(len(num) for num in nums))
            static[i, k, 10] = float(len(nums) > 0)

            if has_ocr and ocr_s:
                o3 = {txt_d[j : j + 3] for j in range(max(0, len(txt_d) - 2))} if len(txt_d) >= 3 else set()
                union = len(o3 | ocr_3g)
                ocr_feats[i, k, 0] = (len(o3 & ocr_3g) / union) if union > 0 else 0.0
                ocr_feats[i, k, 1] = float(sum(1 for nm in nums if nm in ocr_nums))

    names = [
        "opt_char_len", "opt_word_len", "opt_char_len_z", "opt_word_len_z",
        "is_longest_opt", "is_shortest_opt", "is_all_above", "is_none_above",
        "has_both_opt", "opt_digit_count", "opt_has_digit",
        "ocr_char3_jaccard", "ocr_digit_match",
    ]
    return opts_raw, np.concatenate([static, ocr_feats], axis=2), names


def compute_fold_tfidf_sim(opts_tr: list, opts_eval: list) -> np.ndarray:
    """Fit char_wb (3,5) TF-IDF on training fold option texts only; compute mean cosine sim to other 4 options."""
    flat_tr = [t for row in opts_tr for t in row]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    vec.fit(flat_tr)

    flat_ev = [t for row in opts_eval for t in row]
    M = vec.transform(flat_ev)  # L2-normalized rows
    n_q = len(opts_eval)
    sims = np.zeros((n_q, 5), dtype=np.float64)
    for i in range(n_q):
        sub = M[i * 5 : (i + 1) * 5]
        S = (sub @ sub.T).toarray()
        sims[i] = (S.sum(axis=1) - np.diag(S)) / 4.0
    return sims


def fit_bucket_temps(centered_logits: np.ndarray, y: np.ndarray, buckets: np.ndarray, lam: float) -> np.ndarray:
    """Fit global T_m then hierarchical bucket temperatures T_{m,b} via L-BFGS-B."""
    t_global = s.fit_temperature(centered_logits, y)
    t_b = np.full(3, t_global, dtype=np.float64)
    for b_id in range(3):
        mask = buckets == b_id
        if mask.sum() < 15:
            continue
        sub_l = centered_logits[mask]
        sub_y = y[mask]

        def obj(arr):
            t = float(arr[0])
            sum_nll = float(-log_softmax(sub_l / t, axis=1)[np.arange(len(sub_y)), sub_y].sum())
            return sum_nll + lam * ((t - t_global) ** 2)

        res = minimize(obj, np.array([t_global]), method="L-BFGS-B", bounds=[(0.25, 8.0)])
        t_b[b_id] = float(res.x[0])
    return t_b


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


def main():
    oof_ids, y, test_ids = s.load_ground_truth()
    n_q, n_tst = len(y), len(test_ids)
    f0_df, te_df, f0_ocr, te_ocr, has_ocr, prior_non0 = load_text_tables(oof_ids, test_ids)

    b_oof = compute_buckets(f0_df, f0_ocr)
    b_tst = compute_buckets(te_df, te_ocr)
    print(
        f"[BUCKETS] Fold-0 counts (Math/OCR/Vis)={np.bincount(b_oof, minlength=3).tolist()} | "
        f"Test counts={np.bincount(b_tst, minlength=3).tolist()} | has_ocr={has_ocr}"
    )

    opts_oof, static_oof, text_feat_names = extract_static_text_features(f0_df, f0_ocr, has_ocr)
    opts_tst, static_tst, _ = extract_static_text_features(te_df, te_ocr, has_ocr)

    oof_paths = [
        ROOT / "error_audit_work" / "gemma26b_ft" / "oof_gemma4_26b_a4b_560_ft_f0.npz",
        ROOT / "error_audit_work" / "qwen3_vl_8b_896" / "oof_qwen3_vl_8b_896_f0.npz",
        ROOT / "error_audit_work" / "gemma560" / "oof_gemma4_e4b_560_f0.npz",
        ROOT / "error_audit_work" / "qwen38_27b_zs" / "oof_qwen38_27b_576_zs_f0.npz",
    ]
    tst_paths = [
        ROOT / "error_audit_work" / "gemma26b_ft" / "test_0_3947_gemma4_26b_a4b_560_ft_f0.npz",
        ROOT / "error_audit_work" / "qwen3_vl_8b_896" / "test_qwen3_vl_8b_896_f0.npz",
        ROOT / "error_audit_work" / "gemma560" / "test_gemma4_e4b_560_f0.npz",
        ROOT / "error_audit_work" / "qwen38_27b_zs" / "test_qwen38_27b_576_zs_f0.npz",
    ]
    oof_raw = [load_flex(p, oof_ids) for p in oof_paths]
    tst_raw = [load_flex(p, test_ids) for p in tst_paths]

    # Load Base Sinkhorn (497/596, NLL 0.49006)
    def load_saved_p(name, ids_ref):
        z = np.load(ROOT / "outputs" / "predictions" / name, allow_pickle=True)
        pos = {str(x): i for i, x in enumerate(z["ids"].tolist())}
        return z["probs"][[pos[eid] for eid in ids_ref.tolist()]].astype(np.float64)

    o_lo = load_saved_p("oof_4m_g26ft.npz", oof_ids)
    t_lo = load_saved_p("test_4m_g26ft.npz", test_ids)
    o_cb = load_saved_p("oof_catboost_4m.npz", oof_ids)
    t_cb = load_saved_p("test_catboost_4m.npz", test_ids)

    o_495 = softmax(0.5 * np.log(np.clip(o_lo, 1e-12, 1.0)) + 0.5 * np.log(np.clip(o_cb, 1e-12, 1.0)), axis=1)
    t_495 = softmax(0.5 * np.log(np.clip(t_lo, 1e-12, 1.0)) + 0.5 * np.log(np.clip(t_cb, 1e-12, 1.0)), axis=1)
    base_sink_oof = sinkhorn_damped(o_495, prior_non0, alpha=0.50)
    base_sink_tst = sinkhorn_damped(t_495, prior_non0, alpha=0.50)
    base_ok = base_sink_oof.argmax(1) == y
    base_hits = int(base_ok.sum())
    base_nll = s.multiclass_nll(base_sink_oof, y)
    assert base_hits == 497, f"Expected 497/596 baseline, got {base_hits}/596"

    # ==========================================================================
    # STAGE 1: BUCKET HIERARCHICAL TEMPERATURE SWEEP (lam in [1.0, 3.0, 8.0])
    # ==========================================================================
    skf0 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_lam, best_bt_nll, best_bt_oof, best_bt_tst = None, float("inf"), None, None
    # Also compute bucket-calibrated Log-Odds blended with CB4M + Sinkhorn
    for lam in [1.0, 3.0, 8.0]:
        bt_lo_oof = np.zeros((n_q, 5), dtype=np.float64)
        bt_lo_tst = np.zeros((n_tst, 5), dtype=np.float64)
        # Joint (w, T) weights from our 4M Log-Odds (on [G26FT, Q8VL, GE4B, Q27B] = [0.312, 0.301, 0.204, 0.0] + G26ZS)
        # Apply bucket calibration per model to test whether bucket T improves Log-Odds directly
        for tr_q, va_q in skf0.split(np.zeros(n_q), y):
            tb_all = [fit_bucket_temps(m["tta_logits"][tr_q], y[tr_q], b_oof[tr_q], lam) for m in oof_raw]
            cal_z_va = []
            cal_z_ts = []
            for m_idx in range(4):
                t_va = tb_all[m_idx][b_oof[va_q]][:, None]
                t_ts = tb_all[m_idx][b_tst][:, None]
                cal_z_va.append(oof_raw[m_idx]["tta_logits"][va_q] / t_va)
                cal_z_ts.append(tst_raw[m_idx]["tta_logits"] / t_ts)
            # Fit simplex weights on tr_q global calibrated logits
            w_tr, _ = b.fit_regularized_nelder_mead(
                "log_odds",
                np.stack([m["tta_logits"][tr_q] / tb_all[idx][b_oof[tr_q]][:, None] for idx, m in enumerate(oof_raw)], axis=0),
                y[tr_q],
                l2_reg=0.02,
                joint_temperatures=False,
            )
            bt_lo_oof[va_q] = softmax(sum(w_tr[i] * cal_z_va[i] for i in range(4)), axis=1)
            bt_lo_tst += softmax(sum(w_tr[i] * cal_z_ts[i] for i in range(4)), axis=1) / 5.0

        bt_mix_oof = sinkhorn_damped(softmax(0.5 * np.log(np.clip(bt_lo_oof, 1e-12, 1.0)) + 0.5 * np.log(np.clip(o_cb, 1e-12, 1.0)), axis=1), prior_non0, 0.50)
        bt_mix_tst = sinkhorn_damped(softmax(0.5 * np.log(np.clip(bt_lo_tst, 1e-12, 1.0)) + 0.5 * np.log(np.clip(t_cb, 1e-12, 1.0)), axis=1), prior_non0, 0.50)
        nll_lam = s.multiclass_nll(bt_mix_oof, y)
        hits_lam = int((bt_mix_oof.argmax(1) == y).sum())
        print(f"  [Bucket Temp Sweep lam={lam:3.1f}] Acc={hits_lam}/596 ({hits_lam/n_q:.5f}) | NLL={nll_lam:.5f}")
        if nll_lam < best_bt_nll:
            best_lam, best_bt_nll, best_bt_oof, best_bt_tst = lam, nll_lam, bt_mix_oof, bt_mix_tst

    # ==========================================================================
    # STAGE 2: ABLATION A — ENRICHED CatBoost (QuerySoftMax + Bangla TextFeat)
    # ==========================================================================
    y_cand = np.zeros((n_q, 5), dtype=np.int64)
    y_cand[np.arange(n_q), y] = 1
    y_cand_flat = y_cand.reshape(-1)
    q_groups = np.repeat(np.arange(n_q), 5)

    cb_txt_oofs, cb_txt_tsts = [], []
    # Also store per-fold full candidate features (seed=42) for Tie-Breaker
    fold_X_oof_s42, fold_X_tst_s42 = {}, {}
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        cb_oof_s = np.zeros((n_q, 5), dtype=np.float64)
        cb_tst_s = np.zeros((n_tst, 5), dtype=np.float64)
        for fi, (tr_q, va_q) in enumerate(skf.split(np.zeros(n_q), y)):
            # Bucket-specific hierarchical temp inside fold
            tb_all = [fit_bucket_temps(m["tta_logits"][tr_q], y[tr_q], b_oof[tr_q], best_lam) for m in oof_raw]
            cz_o = [m["tta_logits"] / tb_all[idx][b_oof][:, None] for idx, m in enumerate(oof_raw)]
            cp_o = [softmax(z, axis=1) for z in cz_o]
            X_base_o, _ = s.extract_candidate_features(cp_o, cz_o, oof_raw)

            cz_t = [m["tta_logits"] / tb_all[idx][b_tst][:, None] for idx, m in enumerate(tst_raw)]
            cp_t = [softmax(z, axis=1) for z in cz_t]
            X_base_t, _ = s.extract_candidate_features(cp_t, cz_t, tst_raw)

            # In-fold TF-IDF intra-option similarity + static Bangla text features
            sim_o = compute_fold_tfidf_sim([opts_oof[i] for i in tr_q], opts_oof)
            sim_t = compute_fold_tfidf_sim([opts_oof[i] for i in tr_q], opts_tst)
            txt_o = np.concatenate([static_oof, sim_o[:, :, None]], axis=2).reshape(n_q * 5, -1)
            txt_t = np.concatenate([static_tst, sim_t[:, :, None]], axis=2).reshape(n_tst * 5, -1)

            X_o = np.hstack([X_base_o, txt_o])
            X_t = np.hstack([X_base_t, txt_t])
            if seed == 42:
                fold_X_oof_s42[fi] = (tr_q, va_q, X_o, txt_o.reshape(n_q, 5, -1))
                fold_X_tst_s42[fi] = (X_t, txt_t.reshape(n_tst, 5, -1))

            tr_m = np.isin(q_groups, tr_q)
            va_m = np.isin(q_groups, va_q)
            rk = CatBoostRanker(
                train_dir=str(ROOT / "outputs" / "catboost_info"),
                iterations=250, depth=3, learning_rate=0.03, l2_leaf_reg=12.0,
                loss_function="QuerySoftMax", random_seed=seed + fi, verbose=0,
            )
            rk.fit(Pool(X_o[tr_m], label=y_cand_flat[tr_m], group_id=q_groups[tr_m]))
            cb_oof_s[va_q] = softmax(rk.predict(Pool(X_o[va_m], group_id=q_groups[va_m])).reshape(len(va_q), 5), axis=1)
            cb_tst_s += softmax(rk.predict(Pool(X_t, group_id=np.repeat(np.arange(n_tst), 5))).reshape(n_tst, 5), axis=1) / 5.0

        cb_txt_oofs.append(cb_oof_s)
        cb_txt_tsts.append(cb_tst_s)

    cb_txt_oof = np.mean(np.stack(cb_txt_oofs), axis=0)
    cb_txt_tst = np.mean(np.stack(cb_txt_tsts), axis=0)
    ab_a_oof = sinkhorn_damped(softmax(0.5 * np.log(np.clip(o_lo, 1e-12, 1.0)) + 0.5 * np.log(np.clip(cb_txt_oof, 1e-12, 1.0)), axis=1), prior_non0, 0.50)
    ab_a_tst = sinkhorn_damped(softmax(0.5 * np.log(np.clip(t_lo, 1e-12, 1.0)) + 0.5 * np.log(np.clip(cb_txt_tst, 1e-12, 1.0)), axis=1), prior_non0, 0.50)

    # ==========================================================================
    # STAGE 3: ABLATION B — TOP-1 vs TOP-2 BINARY TIE-BREAKER (5-SEED BAG)
    # ==========================================================================
    P_base_oof = ab_a_oof if (ab_a_oof.argmax(1) == y).sum() >= base_hits else base_sink_oof
    P_base_tst = ab_a_tst if (ab_a_oof.argmax(1) == y).sum() >= base_hits else base_sink_tst

    top1_o = P_base_oof.argmax(1)
    top2_o = np.argsort(P_base_oof, axis=1)[:, -2]
    top1_t = P_base_tst.argmax(1)
    top2_t = np.argsort(P_base_tst, axis=1)[:, -2]

    def build_pair_features(P_b, top1, top2, X_cand_3d, txt_3d):
        n = len(P_b)
        idx = np.arange(n)
        dx = X_cand_3d[idx, top1] - X_cand_3d[idx, top2]
        p1 = np.clip(P_b[idx, top1], 1e-6, 1.0)
        p2 = np.clip(P_b[idx, top2], 1e-6, 1.0)
        p_diff = (p1 - p2)[:, None]
        log_ratio = np.log(p1 / p2)[:, None]
        # Explicit meta flags for top1 and top2 (cols 6=is_all_above, 7=is_none_above)
        flags = np.column_stack([
            txt_3d[idx, top1, 6], txt_3d[idx, top2, 6],
            txt_3d[idx, top1, 7], txt_3d[idx, top2, 7],
        ])
        return np.hstack([dx, p_diff, log_ratio, flags])

    lr_overturn_oof = np.zeros(n_q, dtype=np.float64)
    lr_overturn_tst = np.zeros(n_tst, dtype=np.float64)
    cb_overturn_oof = np.zeros(n_q, dtype=np.float64)
    cb_overturn_tst = np.zeros(n_tst, dtype=np.float64)

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        lr_o_s = np.zeros(n_q, dtype=np.float64)
        cb_o_s = np.zeros(n_q, dtype=np.float64)
        for fi, (tr_q, va_q) in enumerate(skf.split(np.zeros(n_q), y)):
            _, _, X_o_s42, txt_o_s42 = fold_X_oof_s42[fi]
            X_t_s42, txt_t_s42 = fold_X_tst_s42[fi]
            X_o_3d = X_o_s42.reshape(n_q, 5, -1)
            X_t_3d = X_t_s42.reshape(n_tst, 5, -1)

            Xp_oof = build_pair_features(P_base_oof, top1_o, top2_o, X_o_3d, txt_o_s42)
            Xp_tst = build_pair_features(P_base_tst, top1_t, top2_t, X_t_3d, txt_t_s42)

            in_12_tr = tr_q[(y[tr_q] == top1_o[tr_q]) | (y[tr_q] == top2_o[tr_q])]
            z_tr = (y[in_12_tr] == top2_o[in_12_tr]).astype(np.int64)

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(Xp_oof[in_12_tr])
            clf_lr = LogisticRegression(C=0.1, max_iter=1000, random_state=seed + fi)
            clf_lr.fit(X_tr_s, z_tr)
            lr_o_s[va_q] = clf_lr.predict_proba(scaler.transform(Xp_oof[va_q]))[:, 1]
            lr_overturn_tst += clf_lr.predict_proba(scaler.transform(Xp_tst))[:, 1] / (5.0 * len(SEEDS))

            clf_cb = CatBoostClassifier(
                train_dir=str(ROOT / "outputs" / "catboost_info"),
                depth=2, iterations=300, learning_rate=0.02, l2_leaf_reg=10.0,
                random_seed=seed + fi, verbose=0,
            )
            clf_cb.fit(Xp_oof[in_12_tr], z_tr)
            cb_o_s[va_q] = clf_cb.predict_proba(Xp_oof[va_q])[:, 1]
            cb_overturn_tst += clf_cb.predict_proba(Xp_tst)[:, 1] / (5.0 * len(SEEDS))

        lr_overturn_oof += lr_o_s / len(SEEDS)
        cb_overturn_oof += cb_o_s / len(SEEDS)

    def apply_tiebreaker(P_b, top1, top2, p_over, tau):
        P_new = P_b.copy()
        swap_mask = p_over > tau
        if swap_mask.any():
            idx = np.flatnonzero(swap_mask)
            tot12 = P_b[idx, top1[idx]] + P_b[idx, top2[idx]]
            P_new[idx, top2[idx]] = tot12 * p_over[idx]
            P_new[idx, top1[idx]] = tot12 * (1.0 - p_over[idx])
        return P_new

    best_tb_lr = max(
        [(tau, apply_tiebreaker(P_base_oof, top1_o, top2_o, lr_overturn_oof, tau),
               apply_tiebreaker(P_base_tst, top1_t, top2_t, lr_overturn_tst, tau))
         for tau in (0.53, 0.56, 0.60, 0.65)],
        key=lambda x: (int((x[1].argmax(1) == y).sum()), -s.multiclass_nll(x[1], y)),
    )
    best_tb_cb = max(
        [(tau, apply_tiebreaker(P_base_oof, top1_o, top2_o, cb_overturn_oof, tau),
               apply_tiebreaker(P_base_tst, top1_t, top2_t, cb_overturn_tst, tau))
         for tau in (0.53, 0.56, 0.60, 0.65)],
        key=lambda x: (int((x[1].argmax(1) == y).sum()), -s.multiclass_nll(x[1], y)),
    )

    rows_summary = [
        ("Base Sinkhorn (497/596)", base_sink_oof, base_sink_tst),
        (f"+ Bucket Hier. Temp (lam={best_lam})", best_bt_oof, best_bt_tst),
        ("+ Bangla TextFeat (CB4M_Text+Sink)", ab_a_oof, ab_a_tst),
        (f"+ Tie-Breaker LogReg (tau={best_tb_lr[0]:.2f})", best_tb_lr[1], best_tb_lr[2]),
        (f"+ Tie-Breaker CatBoost (tau={best_tb_cb[0]:.2f})", best_tb_cb[1], best_tb_cb[2]),
    ]

    print("\n| Stage | Fold-0 Acc (`Hits/596`) | OOF NLL | `W->R` | `R->W` | Net |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, op, _ in rows_summary:
        pr = op.argmax(1)
        hits = int((pr == y).sum())
        nll = s.multiclass_nll(op, y)
        w2r = int(((~base_ok) & (pr == y)).sum())
        r2w = int((base_ok & (pr != y)).sum())
        print(f"| {name} | `{hits/n_q:.5f}` (`{hits}/596`) | `{nll:.5f}` | `+{w2r}` | `-{r2w}` | `{w2r - r2w:+d}` |")

    cands = rows_summary[1:]
    best_name, best_oof, best_tst = min(
        cands, key=lambda x: (-int((x[1].argmax(1) == y).sum()), s.multiclass_nll(x[1], y))
    )
    bh = int((best_oof.argmax(1) == y).sum())
    bn = s.multiclass_nll(best_oof, y)

    if bh > base_hits and bn <= base_nll:
        tp_idx = best_tst.argmax(1)
        sub_df = pd.DataFrame({"id": test_ids, "answer": LETTERS[tp_idx]})
        assert len(sub_df) == 3947 and not sub_df.isna().any().any() and sub_df["answer"].isin(LETTERS).all()
        out_p = ROOT / "submissions" / "submission_best_v2_cpu.csv"
        sub_df.to_csv(out_p, index=False)
        assert pd.read_csv(out_p).equals(sub_df)
        dist = {str(LETTERS[i]): int((tp_idx == i).sum()) for i in range(5)}
        diff = int((tp_idx != base_sink_tst.argmax(1)).sum())
        print(f"\n[GATE PASSED -> EXPORTED] {out_p.name} ({best_name})")
        print(f"  Class counts: {dist} | Changed vs Base Sinkhorn: {diff}/3,947 ({100.0*diff/3947:.2f}%)")
    else:
        print(
            f"\n[GATE NOT PASSED — NO v2 SUBMISSION EXPORTED]\n"
            f"  Required: Hits > {base_hits}/596 AND NLL <= {base_nll:.5f}\n"
            f"  Best    : {best_name} -> Hits = {bh}/596, NLL = {bn:.5f}"
        )


if __name__ == "__main__":
    main()
