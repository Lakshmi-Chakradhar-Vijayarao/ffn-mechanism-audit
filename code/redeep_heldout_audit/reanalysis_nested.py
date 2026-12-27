"""Gate N (paper_D/GATE_nested_24Dec.md): reanalysis.py with a fully nested stacked model.
Identical to reanalysis.py except that the stacked model's training rows use detector scores from an inner
cross-validation inside the outer-training responses (rows "both_nested"); "both" (non-nested) is kept for the reproduction check.
Original: Gate R (GATE_redeep_reanalysis_16Dec.md): shared-fold paired intervals, optimism interval, pair decomposition.

Usage: python -I reanalysis.py <scores.json (list, ReDeEP format)> <source_info.jsonl> <7b|13b> > out.json
"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit as A  # noqa: E402

SETTING = {"7b": (3, 4, 0.6, 1), "13b": (9, 3, 1.8, 1)}
SEEDS = range(20)
N_BOOT = 2000
N_RAND = 200


def pair_auc(C, wp, wn, M=None):
    """C[i,j]: 1/0.5/0 for positive i vs negative j; w*: resample counts; M: pair mask."""
    W = np.outer(wp, wn)
    if M is not None:
        W = W * M
    return float((W * C).sum() / W.sum())


def cmat(sp, sn):
    return (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])


def main():
    I, J, K, M = SETTING[sys.argv[3]]
    ext, par, lab, resp, meta = A.load(sys.argv[1])
    src = {json.loads(l)["source_id"]: json.loads(l)["task_type"] for l in open(sys.argv[2])}
    rid = np.unique(resp)
    mrow = {m["i"]: m for m in meta}
    y = np.array([lab[resp == r].max() for r in rid])
    task = np.array([src[mrow[r]["source_id"]] for r in rid])
    tt = np.array([[t == u for u in sorted(set(task))] for t in task], float)
    X = np.hstack([tt, np.array([[np.log1p(mrow[r]["words"]), mrow[r]["n_chunks"]] for r in rid], float)])
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    same = (task[pos][:, None] == task[neg][None, :]).astype(float)
    diff = 1 - same

    # per-seed out-of-fold predictions on shared stratified folds
    seeds = []
    for seed in SEEDS:
        fold_id = np.zeros(len(rid), int)
        oof = {k: np.zeros(len(rid)) for k in ("redeep", "meta", "both", "both_nested")}
        for f, (tr_i, te_i) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)):
            fold_id[te_i] = f
            tr_rows = np.isin(resp, rid[tr_i])
            oe, op = A.rank_features(ext[tr_rows], par[tr_rows], lab[tr_rows])
            sc = A.chunk_score(ext, par, oe, op, I, J, K, M, scale_from=tr_rows)
            s_all = np.array([sc[resp == r].mean() for r in rid])
            oof["redeep"][te_i] = s_all[te_i]
            oof["meta"][te_i] = LogisticRegression(max_iter=5000).fit(X[tr_i], y[tr_i]).predict_proba(X[te_i])[:, 1]
            Xb = np.hstack([X, s_all[:, None]])
            oof["both"][te_i] = LogisticRegression(max_iter=5000).fit(Xb[tr_i], y[tr_i]).predict_proba(Xb[te_i])[:, 1]
            s_in = np.zeros(len(rid))
            for itr, ite in StratifiedKFold(5, shuffle=True, random_state=seed).split(X[tr_i], y[tr_i]):
                a, b = tr_i[itr], tr_i[ite]
                rows = np.isin(resp, rid[a])
                ie, ip = A.rank_features(ext[rows], par[rows], lab[rows])
                isc = A.chunk_score(ext, par, ie, ip, I, J, K, M, scale_from=rows)
                for r_ in b:
                    s_in[r_] = isc[resp == rid[r_]].mean()
            Xn_tr = np.hstack([X[tr_i], s_in[tr_i, None]])
            Xn_te = np.hstack([X[te_i], s_all[te_i, None]])
            oof["both_nested"][te_i] = LogisticRegression(max_iter=5000).fit(Xn_tr, y[tr_i]).predict_proba(Xn_te)[:, 1]
        C = {k: cmat(v[pos], v[neg]) for k, v in oof.items()}
        F = (fold_id[pos][:, None] == fold_id[neg][None, :]).astype(float)
        Ff = [((fold_id[pos] == f)[:, None] & (fold_id[neg] == f)[None, :]).astype(float) for f in range(5)]
        seeds.append({"C": C, "Ff": Ff})

    # in-sample (released procedure on all responses)
    oe, op = A.rank_features(ext, par, lab)
    sc = A.chunk_score(ext, par, oe, op, I, J, K, M)
    s_in = np.array([sc[resp == r].mean() for r in rid])
    C_in = cmat(s_in[pos], s_in[neg])

    # random candidates (scaled on all), mean C over draws for decomposition
    rng = np.random.default_rng(0)
    rand_stats = []
    for _ in range(N_RAND):
        sc = A.chunk_score(ext, par, list(rng.permutation(A.N_FEAT)), list(rng.permutation(A.N_FEAT)), I, J, K, M)
        s = np.array([sc[resp == r].mean() for r in rid])
        Cr = cmat(s[pos], s[neg])
        one = np.ones(len(pos)), np.ones(len(neg))
        rand_stats.append([pair_auc(Cr, *one), pair_auc(Cr, *one, diff), pair_auc(Cr, *one, same)])
    rand_stats = np.array(rand_stats)

    Cbar = {k: np.mean([s["C"][k] for s in seeds], 0) for k in ("redeep", "meta", "both", "both_nested")}

    def stats(wp, wn):
        d1, d2, d3, a = [], [], [], {"redeep": [], "meta": [], "both": [], "both_nested": []}
        for s in seeds:
            per = {k: [pair_auc(s["C"][k], wp, wn, Ff) for Ff in s["Ff"]] for k in a}
            for k in a:
                a[k].append(np.mean(per[k]))
            d1.append(np.mean(np.array(per["redeep"]) - np.array(per["meta"])))
            d2.append(np.mean(np.array(per["both"]) - np.array(per["meta"])))
            d3.append(np.mean(np.array(per["both_nested"]) - np.array(per["meta"])))
        out = {"d1": np.mean(d1), "d2": np.mean(d2), "d2_nested": np.mean(d3), **{f"perfold_{k}": np.mean(v) for k, v in a.items()}}
        out["d2_pooled"] = pair_auc(Cbar["both"], wp, wn) - pair_auc(Cbar["meta"], wp, wn)
        out["d2_nested_pooled"] = pair_auc(Cbar["both_nested"], wp, wn) - pair_auc(Cbar["meta"], wp, wn)
        out["optimism"] = pair_auc(C_in, wp, wn) - pair_auc(Cbar["redeep"], wp, wn)
        out["insample"] = pair_auc(C_in, wp, wn)
        out["heldout_pooled"] = pair_auc(Cbar["redeep"], wp, wn)
        for k in ("redeep", "meta"):
            out[f"{k}_between"] = pair_auc(Cbar[k], wp, wn, diff)
            out[f"{k}_within"] = pair_auc(Cbar[k], wp, wn, same)
        return out

    point = stats(np.ones(len(pos)), np.ones(len(neg)))
    brng = np.random.default_rng(12345)
    boots = []
    n = len(rid)
    for _ in range(N_BOOT):
        w = np.bincount(brng.integers(0, n, n), minlength=n).astype(float)
        wp, wn = w[pos], w[neg]
        if wp.sum() == 0 or wn.sum() == 0:
            continue
        boots.append(stats(wp, wn))
    res = {"model": sys.argv[3], "setting": [I, J, K, M], "n_responses": int(n), "n_pos": int(len(pos)),
           "between_pair_weight": float(diff.sum() / diff.size), "within_pair_weight": float(same.sum() / same.size),
           "n_boot": len(boots)}
    for k, v in point.items():
        res[k] = {"point": float(v), "ci": np.percentile([b[k] for b in boots], [2.5, 97.5]).tolist()}
    res["random_candidates"] = {"all_mean": float(rand_stats[:, 0].mean()),
                                "between_mean": float(rand_stats[:, 1].mean()),
                                "within_mean": float(rand_stats[:, 2].mean()),
                                "within_range": np.percentile(rand_stats[:, 2], [2.5, 97.5]).tolist()}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
