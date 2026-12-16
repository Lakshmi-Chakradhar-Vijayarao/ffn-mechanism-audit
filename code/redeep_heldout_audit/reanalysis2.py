"""Gate R2 (GATE_redeep_reanalysis2_16Dec.md): tool input CSV, pooled paired comparison, random percentiles.

Usage: python -I reanalysis2.py <scores.json> <source_info.jsonl> <7b|13b> <out.csv> > out.json
"""
import csv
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


def cmat(sp, sn):
    return (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])


def wauc(C, wp, wn, M=None):
    W = np.outer(wp, wn)
    if M is not None:
        W = W * M
    return float((W * C).sum() / W.sum())


def main():
    I, J, K, M = SETTING[sys.argv[3]]
    A.I, A.J, A.K, A.M = I, J, K, M
    ext, par, lab, resp, meta = A.load(sys.argv[1])
    src = {json.loads(l)["source_id"]: json.loads(l)["task_type"] for l in open(sys.argv[2])}
    rid = np.unique(resp)
    mrow = {m["i"]: m for m in meta}
    y = np.array([lab[resp == r].max() for r in rid])
    task = np.array([src[mrow[r]["source_id"]] for r in rid])
    tt = np.array([[t == u for u in sorted(set(task))] for t in task], float)
    lw = np.array([np.log1p(mrow[r]["words"]) for r in rid])
    nc = np.array([mrow[r]["n_chunks"] for r in rid], float)
    X = np.hstack([tt, lw[:, None], nc[:, None]])
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    same = (task[pos][:, None] == task[neg][None, :]).astype(float)

    red_all, Cs = [], []
    for seed in SEEDS:
        oof = {k: np.zeros(len(rid)) for k in ("redeep", "meta", "both")}
        for tr_i, te_i in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            tr_rows = np.isin(resp, rid[tr_i])
            oe, op = A.rank_features(ext[tr_rows], par[tr_rows], lab[tr_rows])
            sc = A.chunk_score(ext, par, oe, op, I, J, K, M, scale_from=tr_rows)
            s_all = np.array([sc[resp == r].mean() for r in rid])
            oof["redeep"][te_i] = s_all[te_i]
            oof["meta"][te_i] = LogisticRegression(max_iter=5000).fit(X[tr_i], y[tr_i]).predict_proba(X[te_i])[:, 1]
            Xb = np.hstack([X, s_all[:, None]])
            oof["both"][te_i] = LogisticRegression(max_iter=5000).fit(Xb[tr_i], y[tr_i]).predict_proba(Xb[te_i])[:, 1]
        red_all.append(oof["redeep"])
        Cs.append({k: cmat(v[pos], v[neg]) for k, v in oof.items()})
    red_mean = np.mean(red_all, 0)

    # T1 input CSV
    with open(sys.argv[4], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["response", "redeep_heldout_score", "hallucinated", "task_type", "log_words", "n_chunks"])
        for i in range(len(rid)):
            w.writerow([int(rid[i]), repr(float(red_mean[i])), int(y[i]), task[i], repr(float(lw[i])), int(nc[i])])

    # T2 pooled paired comparison (pooled OOF AUROC per seed; linear in C, so average C over seeds)
    Cbar = {k: np.mean([c[k] for c in Cs], 0) for k in ("redeep", "meta", "both")}

    def st(wp, wn):
        r, m, b = (wauc(Cbar[k], wp, wn) for k in ("redeep", "meta", "both"))
        return {"pooled_redeep": r, "pooled_meta": m, "pooled_both": b, "pooled_d1": r - m, "pooled_d2": b - m}

    point = st(np.ones(len(pos)), np.ones(len(neg)))
    brng = np.random.default_rng(12345)
    boots, n = [], len(rid)
    for _ in range(2000):
        wgt = np.bincount(brng.integers(0, n, n), minlength=n).astype(float)
        boots.append(st(wgt[pos], wgt[neg]))
    out = {"model": sys.argv[3], "T2": {k: {"point": v, "ci": np.percentile([b[k] for b in boots], [2.5, 97.5]).tolist()}
                                        for k, v in point.items()}}

    # T3 percentiles
    one_p, one_n = np.ones(len(pos)), np.ones(len(neg))
    det_within_pair = wauc(Cbar["redeep"], one_p, one_n, same)
    rng = np.random.default_rng(0)  # Gate R's random draws (scaled on all responses)
    rw = []
    for _ in range(200):
        sc = A.chunk_score(ext, par, list(rng.permutation(A.N_FEAT)), list(rng.permutation(A.N_FEAT)), I, J, K, M)
        s = np.array([sc[resp == r].mean() for r in rid])
        rw.append(wauc(cmat(s[pos], s[neg]), one_p, one_n, same))
    rw = np.array(rw)
    out["T3_within_pairs"] = {"detector": det_within_pair, "percentile": float((rw < det_within_pair).mean() * 100),
                              "share_draws_at_or_above": float((rw >= det_within_pair).mean())}
    if sys.argv[3] == "7b":
        # per task, within_task_random.py's exact draws; detector value = 20-seed mean held-out (redeep_within_task.json)
        ctask = np.array([src[mrow[r]["source_id"]] for r in resp])
        det = {}
        for seed in SEEDS:
            hrid, s_ho, y_ho, _ = A.heldout(ext, par, lab, resp, seed)
            tk = np.array([src[mrow[r]["source_id"]] for r in hrid])
            for t in sorted(set(tk)):
                det.setdefault(t, []).append(A.auc(y_ho[tk == t], s_ho[tk == t]))
        rng = np.random.default_rng(0)
        per = {}
        for t in sorted(set(ctask)):
            rows = ctask == t
            a = []
            for _ in range(200):
                oe, op = list(rng.permutation(A.N_FEAT)), list(rng.permutation(A.N_FEAT))
                sc = A.chunk_score(ext, par, oe, op, I, J, K, M, scale_from=rows)
                _, s, yy = A.response_level(sc, lab, resp, rows)
                a.append(A.auc(yy, s))
            a = np.array(a)
            d = float(np.mean(det[t]))
            per[t] = {"detector_20seed_mean": d, "random_mean": float(a.mean()),
                      "percentile": float((a < d).mean() * 100), "share_draws_at_or_above": float((a >= d).mean()),
                      "random_p97_5": float(np.percentile(a, 97.5))}
        out["T3_per_task"] = per
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
