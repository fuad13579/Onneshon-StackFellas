"""Evaluate a compact, multi-objective CatBoost stack on locked Fold 0."""
import time
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from scipy.special import log_softmax, softmax
from sklearn.model_selection import StratifiedKFold
import integrate_gemma31b_and_export as g

OBJECTIVES = ("QuerySoftMax", "YetiRank", "PairLogitPairwise")
WEIGHTS = (.50, .25, .25)


def features(calibrated, mask):
    # Shape is (question, option, model), with five contiguous options per question.
    scores = np.stack([log_softmax(z, axis=1) for z in calibrated], axis=2)
    mean = scores.mean(2)
    picks = scores.argmax(1)
    votes = (picks[:, None, :] == np.arange(5)[None, :, None]).sum(2)
    rank = np.argsort(np.argsort(-mean, axis=1, kind="stable"), axis=1, kind="stable")
    hard = np.broadcast_to(mask[:, None], mean.shape)
    matrix = np.dstack((scores, mean, scores.std(2), np.ptp(scores, axis=2), votes,
                        rank, mean - mean.max(1, keepdims=True), hard, hard * scores[:, :, -1]))
    assert matrix.shape == (len(mask), 5, 13) and np.isfinite(matrix).all()
    return matrix.reshape(-1, 13).astype(np.float32)


def cross_fit(core, new, masks, base, y):
    groups = np.repeat(np.arange(len(y)), 5)
    test_groups = np.repeat(np.arange(len(base[1])), 5)
    labels = (y[:, None] == np.arange(5)).ravel().astype(int)
    oof, test = (np.zeros_like(p) for p in base)
    for seed in g.SEEDS:
        splits = StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y)
        for fold, (tr, va) in enumerate(splits):
            temperatures = [g.s.fit_temperature(m["tta_logits"][tr], y[tr]) for m in core[0]]
            temp31 = g.s.fit_temperature(new[0][tr], y[tr])
            matrices = []
            for models, logits, mask, fallback in zip(core, new, masks, base, strict=True):
                calibrated = [m["tta_logits"] / t for m, t in zip(models, temperatures, strict=True)]
                calibrated.append(np.where(mask[:, None], logits / temp31, g.log_p(fallback)))
                matrices.append(features(calibrated, mask))
            x, xt = matrices
            ti, vi = np.isin(groups, tr), np.isin(groups, va)
            tr_pool = Pool(x[ti], label=labels[ti], group_id=groups[ti])
            va_pool = Pool(x[vi], group_id=groups[vi])
            test_pool = Pool(xt, group_id=test_groups)
            val_lo, test_lo = np.zeros((len(va), 5)), np.zeros_like(test)
            for objective, weight in zip(OBJECTIVES, WEIGHTS, strict=True):
                model = CatBoostRanker(loss_function=objective, depth=2, iterations=350,
                    learning_rate=.025, l2_leaf_reg=15, verbose=False, random_seed=seed+fold,
                    thread_count=4, allow_writing_files=False)
                model.fit(tr_pool)
                val_lo += weight * log_softmax(model.predict(va_pool).reshape(-1, 5), axis=1)
                test_lo += weight * log_softmax(model.predict(test_pool).reshape(-1, 5), axis=1)
            oof[va] += softmax(val_lo, axis=1) / len(g.SEEDS)
            test += softmax(test_lo, axis=1) / (5 * len(g.SEEDS))
        print(f"Completed seed {seed}", flush=True)
    return oof, test


def main():
    started = time.perf_counter()
    root = g.ROOT
    o, y, t = g.s.load_ground_truth()
    ref = pd.read_csv(root / "submissions" / "submission_final_gemma31b.csv", dtype={"id": str})
    sample = pd.read_csv(root / "data/sample_submission.csv", dtype={"id": str})
    assert len(o) == len(set(o)) == 596 and len(t) == len(set(t)) == 3947
    assert ref.id.tolist() == sample.id.tolist() == list(t) and ref.answer.isin(g.LETTERS).all()
    folds = pd.read_csv(root / "error_audit_work/folds.csv")
    train = pd.read_json(root / "error_audit_work/train.jsonl", lines=True)
    gold = train.merge(folds, on="id", validate="one_to_one").query("fold != 0").answer.str.strip().str.upper()
    prior = np.array([(gold == c).mean() for c in g.LETTERS])
    base = []
    for prefix, ids in (("oof", o), ("test", t)):
        p = g.existing.load_saved_probs(root / "outputs" / "predictions" / f"{prefix}_4m_g26ft.npz", ids)
        q = g.existing.load_saved_probs(root / "outputs" / "predictions" / f"{prefix}_catboost_4m.npz", ids)
        base.append(softmax(.5*(g.log_p(p)+g.log_p(q)), axis=1))
    locked = [g.existing.sinkhorn_damped(p, prior, .50) for p in base]
    a, avail = g.archive("gemma4_31b_pass1_oof.npz", o)
    b, hard_t = g.archive("gemma4_31b_hard_test.npz", t)
    assert avail.all() and hard_t.any()
    margin = np.diff(np.sort(locked[0], axis=1)[:, -2:], axis=1).ravel()
    hard_o = np.zeros(len(o), bool)
    hard_o[np.argsort(margin, kind="stable")[:round(len(o)*hard_t.mean())]] = True
    masks, new = (hard_o, hard_t), (a, b)
    assert (hard_o.sum(), hard_t.sum()) == (181, 1200)
    core = g.load_core(o, t)
    cb = cross_fit(core, new, masks, base, y)
    stacks = [np.stack([m["log_p"] for m in models] +
              [np.where(mask[:, None], g.log_p(softmax(z, axis=1)), g.log_p(p))])
              for models, mask, z, p in zip(core, masks, new, base, strict=True)]
    inner = np.empty(len(o), dtype=int)
    splits = StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)
    for fold, (_, va) in enumerate(splits):
        inner[va] = fold
    joint = g.exports.b.run_nested_5fold_cv("5M joint", "log_odds", *stacks, y, inner, .02, True)
    final = []
    for j, rank, p, mask, reference in zip((joint["nested_probs"], joint["test_probs"]),
                                            cb, base, masks, locked, strict=True):
        mix = softmax(.5*(g.log_p(j)+g.log_p(rank)), axis=1)
        q = g.existing.sinkhorn_damped(np.where(mask[:, None], mix, p), prior, .50)
        q[~mask] = reference[~mask]
        final.append(q)
    hits = int((final[0].argmax(1) == y).sum())
    nll = g.s.multiclass_nll(final[0], y)
    result = pd.DataFrame({"id": t, "answer": g.LETTERS[final[1].argmax(1)]})
    counts = result.answer.value_counts().reindex(g.LETTERS, fill_value=0)
    print(f"Reference: 509/596, NLL 0.45000 | Multi-loss: {hits}/596, NLL {nll:.8f}")
    print(f"Test changes: {(result.answer != ref.answer).sum()}, counts: {counts.to_dict()}")
    if hits > 509 and nll <= .45000:
        assert not result.isna().any().any() and counts.between(.10*len(t), .30*len(t)).all()
        path = root / "submissions" / "submission_final_cb_multiloss.csv"
        result.to_csv(path, index=False)
        assert pd.read_csv(path, dtype={"id": str}).equals(result)
        print(f"EXPORTED {path}")
    else:
        print("No export. Current Gemma 31B submission remains the reference.")
    print(f"Total CPU wall-clock: {time.perf_counter()-started:.1f}s")


if __name__ == "__main__":
    main()
