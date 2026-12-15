"""Metadata shortcuts and ReDeEP increment: pooled vs per-fold AUROC, and closed-form task-only AUROCs.

Pooled out-of-fold AUROC is biased low for coarse predictors: each fold's fitted
rate excludes its own test items, so fold-to-fold prediction shifts run against
the test labels. Per-fold AUROC (computed within each test fold, then averaged)
avoids that. Usage: python -I shortcut_perfold.py <llama2_7B_response_chunk.json> <source_info.jsonl>
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
import audit as A  # noqa: E402


def cv(X, y, seed, groups_order=None):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    p = np.zeros(len(y)); per = []
    for f in range(5):
        te = perm[f::5]; tr = np.setdiff1d(perm, te)
        p[te] = LogisticRegression(max_iter=5000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        per.append(A.auc(y[te], p[te]))
    return A.auc(y, p), float(np.mean(per))


def main():
    ext, par, lab, resp, meta = A.load(sys.argv[1])
    src = {json.loads(l)["source_id"]: json.loads(l)["task_type"] for l in open(sys.argv[2])}
    mrow = {m["i"]: m for m in meta}
    by_seed = [A.heldout(ext, par, lab, resp, s) for s in A.SEEDS]
    rid, _, y, _ = by_seed[0]
    task = np.array([src[mrow[r]["source_id"]] for r in rid])
    types = sorted(set(task))
    tt = np.array([[t == u for u in types] for t in task], float)
    lw = np.array([[np.log1p(mrow[r]["words"]), mrow[r]["n_chunks"]] for r in rid], float)
    rate = {t: y[task == t].mean() for t in types}
    out = {"closed_form": {
        "data2txt_vs_rest": A.auc(y, (task == "Data2txt").astype(float)),
        "task_rate_score": A.auc(y, np.array([rate[t] for t in task]))}}
    models = {"task_type": tt, "task_type+log_words+n_chunks": np.hstack([tt, lw])}
    for name, X in models.items():
        r = np.array([cv(X, y, s) for s in A.SEEDS])
        out[name] = {"pooled": float(r[:, 0].mean()), "per_fold": float(r[:, 1].mean())}
    r = np.array([cv(np.hstack([tt, lw, s[:, None]]), y, sd) for sd, (_, s, _, _) in zip(A.SEEDS, by_seed)])
    out["task_type+log_words+n_chunks+redeep_heldout"] = {"pooled": float(r[:, 0].mean()), "per_fold": float(r[:, 1].mean())}
    out["redeep_heldout_alone"] = {"pooled": float(np.mean([A.auc(yy, ss) for _, ss, yy, _ in by_seed])),
                                   "per_fold": float(np.mean([np.mean(fa) for _, _, _, fa in by_seed]))}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
