"""Evaluate selective Gemma 31B integration on locked Fold 0."""
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold
import blend_with_gemma31b_cpu as existing
import export_g26ft_ensemble as exports

ROOT = Path(__file__).resolve().parents[1]
LETTERS = np.array(list("ABCDE"))
SEEDS = (42, 101, 202, 303, 404)
s = existing.s


def log_p(p):
    return np.log(np.clip(p, 1e-12, 1))


def archive(name, expected):
    with np.load(ROOT / "outputs" / "predictions" / name, allow_pickle=True) as data:
        print(name, [(key, data[key].shape) for key in data.files])
        ids = list(data["ids"])
        assert len(ids) == len(set(ids)) and set(ids) <= set(expected)
        if "letters" in data:
            assert np.array_equal(data["letters"], LETTERS)
        logits = data["logits"].astype(float)
        assert logits.shape == (len(ids), 5)
        finite = np.isfinite(logits).all(1)
        informative = finite & (np.ptp(logits, axis=1) > 1e-10)
        selected = data["evaluated_mask"].astype(bool) if "evaluated_mask" in data else informative
        assert selected.shape == finite.shape and np.all(~selected | finite)
        selected &= informative
        print(f"Finite: {finite.sum()}, non-uniform: {informative.sum()}, scored: {selected.sum()}")
        index = {key: i for i, key in enumerate(expected)}
        aligned = np.zeros((len(expected), 5))
        mask = np.zeros(len(expected), dtype=bool)
        for i in np.flatnonzero(selected):
            mask[index[ids[i]]] = True
            aligned[index[ids[i]]] = logits[i]
        return s.row_center(aligned), mask


def load_core(oof_ids, test_ids):
    cases = (
        ("gemma26b_ft", "oof_gemma4_26b_a4b_560_ft_f0", "test_0_3947_gemma4_26b_a4b_560_ft_f0"),
        ("qwen3_vl_8b_896", "oof_qwen3_vl_8b_896_f0", "test_qwen3_vl_8b_896_f0"),
        ("gemma560", "oof_gemma4_e4b_560_f0", "test_gemma4_e4b_560_f0"),
        ("qwen38_27b_zs", "oof_qwen38_27b_576_zs_f0", "test_qwen38_27b_576_zs_f0"),
    )
    result = [[], []]
    for folder, *stems in cases:
        for dest, stem, ids in zip(result, stems, (oof_ids, test_ids)):
            dest.append(exports.load_flex(ROOT / "error_audit_work" / folder / f"{stem}.npz", ids))
    return result


def ranker_cv(core, new, masks, base, y):
    groups = np.repeat(np.arange(len(y)), 5)
    test_groups = np.repeat(np.arange(len(base[1])), 5)
    targets = (np.arange(5) == y[:, None]).ravel().astype(int)
    out = np.zeros_like(base[0])
    test = np.zeros_like(base[1])
    for seed in SEEDS:
        for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y)):
            temps = [s.fit_temperature(m["tta_logits"][tr], y[tr]) for m in core[0]]
            temp31 = s.fit_temperature(new[0][tr], y[tr])
            features = []
            for models, logits, mask, fallback in zip(core, new, masks, base):
                calibrated = [m["tta_logits"] / temp for m, temp in zip(models, temps)]
                z = np.where(mask[:, None], logits / temp31, s.row_center(log_p(fallback)))
                calibrated.append(z)
                raw = models + [{"pass1_logits": None, "pass2_logits": None}]
                x, _ = s.extract_candidate_features([softmax(p, axis=1) for p in calibrated], calibrated, raw)
                features.append(x)
            train_rows = np.isin(groups, tr)
            val_rows = np.isin(groups, va)
            model = CatBoostRanker(iterations=250, depth=3, learning_rate=.03, l2_leaf_reg=12,
                                 loss_function="QuerySoftMax", random_seed=seed + fold, verbose=False,
                                 thread_count=4, allow_writing_files=False)
            model.fit(Pool(features[0][train_rows], label=targets[train_rows], group_id=groups[train_rows]))
            out[va] += softmax(model.predict(Pool(features[0][val_rows], group_id=groups[val_rows])).reshape(-1, 5), axis=1) / len(SEEDS)
            test += softmax(model.predict(Pool(features[1], group_id=test_groups)).reshape(-1, 5), axis=1) / (5 * len(SEEDS))
    return out, test


def main():
    o, y, t = s.load_ground_truth()
    sample = pd.read_csv(ROOT / "data/sample_submission.csv", dtype={"id": str})
    ref = pd.read_csv(ROOT / "submissions" / "submission_best_sinkhorn_cpu.csv", dtype={"id": str})
    assert len(o) == len(set(o)) == 596 and len(t) == len(set(t)) == 3947
    assert list(t) == sample.id.tolist() == ref.id.tolist()
    folds = pd.read_csv(ROOT / "error_audit_work/folds.csv")
    train = pd.read_json(ROOT / "error_audit_work/train.jsonl", lines=True)
    labels = train.merge(folds, on="id", validate="one_to_one").query("fold != 0").answer.str.strip().str.upper()
    prior = np.array([(labels == c).mean() for c in LETTERS])
    assert np.allclose(prior, [.21849, .20798, .2, .20504, .16849], atol=5.1e-6)
    base = []
    for prefix, ids in (("oof", o), ("test", t)):
        a = existing.load_saved_probs(ROOT / "outputs" / "predictions" / f"{prefix}_4m_g26ft.npz", ids)
        b = existing.load_saved_probs(ROOT / "outputs" / "predictions" / f"{prefix}_catboost_4m.npz", ids)
        base.append(softmax(.5 * (log_p(a) + log_p(b)), axis=1))
    locked = [existing.sinkhorn_damped(p, prior, .5) for p in base]
    base_good = locked[0].argmax(1) == y
    assert base_good.sum() == 497 and round(s.multiclass_nll(locked[0], y), 5) == .49006
    assert np.array_equal(LETTERS[locked[1].argmax(1)], ref.answer)
    g_o, available = archive("gemma4_31b_pass1_oof.npz", o)
    g_t, hard_t = archive("gemma4_31b_hard_test.npz", t)
    assert available.all() and hard_t.any()
    margin = np.diff(np.sort(locked[0], axis=1)[:, -2:], axis=1).ravel()
    hard_o = np.zeros(len(o), bool)
    hard_o[np.argsort(margin, kind="stable")[:round(len(o) * hard_t.mean())]] = True
    masks = hard_o, hard_t
    print(f"Coverage: OOF {hard_o.sum()}/{len(o)}, test {hard_t.sum()}/{len(t)}")
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y))
    cross_logits = np.empty_like(g_o)
    temps = []
    for tr, va in splits:
        temp = s.fit_temperature(g_o[tr], y[tr]); temps.append(temp)
        cross_logits[va] = g_o[va] / temp
    print(f"31B standalone: {(g_o.argmax(1)==y).sum()}/596, raw NLL {s.multiclass_nll(softmax(g_o,axis=1),y):.5f}, cross-fit NLL {s.multiclass_nll(softmax(cross_logits,axis=1),y):.5f}")
    candidates = []
    for w in (.08, .12, .16, .22, .30):
        pair = []
        for p, mask, z in zip(base, masks, (cross_logits, g_t / np.mean(temps))):
            lp = log_p(p)
            lp[mask] = (1-w)*lp[mask] + w*z[mask]
            pair.append(softmax(lp, axis=1))
        candidates.append((f"A {w:.2f}", pair))

    def report(candidates):
        print("Method                 Hits/596     NLL    W->R R->W Net", flush=True)
        print("Base Sinkhorn          497/596  0.49006    0    0  +0", flush=True)
        eligible = []
        for name, pair in candidates:
            adjusted = []
            for p, mask, reference in zip(pair, masks, locked):
                q = existing.sinkhorn_damped(np.where(mask[:, None], p, base[len(adjusted)]), prior, .5)
                q[~mask] = reference[~mask]
                adjusted.append(q)
            ok = adjusted[0].argmax(1) == y
            hits, nll = int(ok.sum()), s.multiclass_nll(adjusted[0], y)
            fixed, broken = int((ok & ~base_good).sum()), int((~ok & base_good).sum())
            print(f"{name:21s} {hits}/596  {nll:.5f}  {fixed:3d}  {broken:3d}  {hits-497:+3d}", flush=True)
            if hits > 497 and nll <= .49006:
                eligible.append((hits, -nll, name, adjusted[1]))
        return eligible

    eligible = report(candidates)
    core = load_core(o, t)
    combined = [np.stack([m["log_p"] for m in models] + [np.where(mask[:, None], log_p(softmax(z, axis=1)), log_p(p))])
                for models, mask, z, p in zip(core, masks, (g_o, g_t), base)]
    inner = np.empty(len(o), dtype=int)
    for i, (_, va) in enumerate(splits):
        inner[va] = i
    joint = exports.b.run_nested_5fold_cv("5M joint", "log_odds", *combined, y, inner, .02, True)
    rank_o, rank_t = ranker_cv(core, (g_o, g_t), masks, base, y)
    eligible += report([("B Joint + CatBoost", [softmax(.5*(log_p(a)+log_p(b)),axis=1)
                       for a,b in zip((joint["nested_probs"], joint["test_probs"]), (rank_o, rank_t))])])
    if not eligible:
        print("No eligible candidate. Retaining submission_best_sinkhorn_cpu.csv.")
        return
    hits, neg_nll, name, p = max(eligible, key=lambda row: row[:2])
    output = ROOT / "submissions" / "submission_final_gemma31b.csv"
    result = pd.DataFrame({"id": t, "answer": LETTERS[p.argmax(1)]})
    counts = result.answer.value_counts().reindex(LETTERS, fill_value=0)
    assert not result.isna().any().any() and counts.between(.10*len(t), .30*len(t)).all()
    result.to_csv(output, index=False)
    assert pd.read_csv(output, dtype={"id": str}).equals(result)
    print(f"EXPORTED {output} | {name} {hits}/596 NLL {-neg_nll:.5f} | distribution {counts.to_dict()} | changes {(ref.answer!=result.answer).sum()}")


if __name__ == "__main__":
    main()
