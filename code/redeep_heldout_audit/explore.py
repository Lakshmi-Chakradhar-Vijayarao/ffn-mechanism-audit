"""ReDeEP within each RAGTruth task (held-out, 20 seeds), and its increment over metadata shortcuts. Exploratory: not pre-registered.

Usage: python -I explore.py <llama2_7B_response_chunk.json> <source_info.jsonl>
Uses audit.py (same folder). Released data only; no model inference.
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
import audit as A  # noqa: E402


def main():
    ext, par, lab, resp, meta = A.load(sys.argv[1])
    src = {json.loads(l)["source_id"]: json.loads(l)["task_type"] for l in open(sys.argv[2])}
    mrow = {m["i"]: m for m in meta}
    out = {}
    by_seed = []
    for seed in A.SEEDS:
        rid, s, y, _ = A.heldout(ext, par, lab, resp, seed)
        by_seed.append((rid, s, y))
    rid, _, y = by_seed[0]
    task = np.array([src[mrow[r]["source_id"]] for r in rid])
    s_mean = np.mean([s for _, s, _ in by_seed], axis=0)   # same rid order every seed
    for t in sorted(set(task)):
        m = task == t
        out[f"{t}: halluc_rate"] = float(y[m].mean())
        out[f"{t}: redeep_heldout_auc_within"] = float(np.mean([A.auc(yy[m], ss[m]) for _, ss, yy in by_seed]))
    tt = np.array([[x == t for t in sorted(set(task))] for x in task], float)
    lw = np.array([[np.log1p(mrow[r]["words"]), mrow[r]["n_chunks"]] for r in rid], float)
    base = np.hstack([tt, lw])
    inc = []
    for seed, (_, s, _) in zip(A.SEEDS, by_seed):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(y))
        pb = np.zeros(len(y)); pf = np.zeros(len(y))
        for f in range(5):
            te = perm[f::5]; tr = np.setdiff1d(perm, te)
            Xb = base; Xf = np.hstack([base, s[:, None]])
            pb[te] = LogisticRegression(max_iter=5000).fit(Xb[tr], y[tr]).predict_proba(Xb[te])[:, 1]
            pf[te] = LogisticRegression(max_iter=5000).fit(Xf[tr], y[tr]).predict_proba(Xf[te])[:, 1]
        inc.append((A.auc(y, pb), A.auc(y, pf)))
    inc = np.array(inc)
    out["shortcuts_auc"] = float(inc[:, 0].mean())
    out["shortcuts_plus_redeep_auc"] = float(inc[:, 1].mean())
    out["redeep_increment_over_shortcuts"] = float((inc[:, 1] - inc[:, 0]).mean())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
