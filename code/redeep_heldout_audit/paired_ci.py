"""Gate P: paired bootstrap CIs, held-out ReDeEP vs the metadata model (task + log words + chunks).

Same folds and seeds as shortcut_perfold.py. Statistic = mean over the 5 test folds of the AUROC
difference; responses are resampled within each test fold (paired). CIs averaged over 20 seeds.
Usage: python -I paired_ci.py <llama2_7B_response_chunk.json> <source_info.jsonl>
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
import audit as A  # noqa: E402

N_BOOT = 2000


def fold_preds(X, y, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    out = []
    for f in range(5):
        te = perm[f::5]
        tr = np.setdiff1d(perm, te)
        out.append((te, LogisticRegression(max_iter=5000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]))
    return out


def paired(y, folds_a, folds_b, seed):
    """folds_*: list of (test_idx, scores). Same test_idx in both. Returns point, CI of mean-fold diff."""
    rng = np.random.default_rng(1000 + seed)
    point = np.mean([A.auc(y[te], a) - A.auc(y[te], b) for (te, a), (_, b) in zip(folds_a, folds_b)])
    boots = []
    while len(boots) < N_BOOT:
        d = []
        for (te, a), (_, b) in zip(folds_a, folds_b):
            idx = rng.integers(0, len(te), len(te))
            yy = y[te][idx]
            if not 0 < yy.sum() < len(yy):
                break
            d.append(A.auc(yy, a[idx]) - A.auc(yy, b[idx]))
        if len(d) == 5:
            boots.append(np.mean(d))
    return float(point), np.percentile(boots, [2.5, 97.5]), float(np.mean(np.array(boots) > 0))


def main():
    ext, par, lab, resp, meta = A.load(sys.argv[1])
    src = {json.loads(l)["source_id"]: json.loads(l)["task_type"] for l in open(sys.argv[2])}
    mrow = {m["i"]: m for m in meta}
    res = {"redeep_minus_meta": [], "meta_plus_redeep_minus_meta": []}
    for seed in A.SEEDS:
        rid, s, y, _ = A.heldout(ext, par, lab, resp, seed)
        task = np.array([src[mrow[r]["source_id"]] for r in rid])
        tt = np.array([[t == u for u in sorted(set(task))] for t in task], float)
        lw = np.array([[np.log1p(mrow[r]["words"]), mrow[r]["n_chunks"]] for r in rid], float)
        meta_f = fold_preds(np.hstack([tt, lw]), y, seed)
        both_f = fold_preds(np.hstack([tt, lw, s[:, None]]), y, seed)
        red_f = [(te, s[te]) for te, _ in meta_f]  # same test folds; ReDeEP's held-out score
        res["redeep_minus_meta"].append(paired(y, red_f, meta_f, seed))
        res["meta_plus_redeep_minus_meta"].append(paired(y, both_f, meta_f, seed))
    out = {}
    for k, v in res.items():
        out[k] = {"point_mean": float(np.mean([p for p, _, _ in v])),
                  "ci_mean": np.mean([c for _, c, _ in v], axis=0).tolist(),
                  "share_boot_gt0_mean": float(np.mean([g for _, _, g in v])),
                  "n_seeds_ci_excludes_0": int(sum((c[0] > 0) or (c[1] < 0) for _, c, _ in v))}
    out["note"] = ("ReDeEP folds (response-grouped, audit.folds) and metadata folds (perm over rows) differ; "
                   "the comparison uses the metadata model's test folds for both, scoring ReDeEP's out-of-fold "
                   "held-out score on them.")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
