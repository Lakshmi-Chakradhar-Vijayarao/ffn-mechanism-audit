"""W1: held-out audit of ReDeEP's chunk-level detector (prereg/redeep_audit.md).

Reimplements ReDeEP/chunk_level_reg.py (commit 4d08191) on the released data only;
the downloaded code is never executed.

Usage: python -I audit.py <llama2_7B_response_chunk.json> [source_info.jsonl] > results.json
"""
import json
import sys

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

N_FEAT = 32
I, J, K, M = 3, 4, 0.6, 1          # published Llama-2-7B / RAGTruth setting
PUBLISHED = 0.7472542667509481
SEEDS = range(20)
N_BOOT = 2000


def load(path):
    data = json.load(open(path))
    ext, par, lab, resp = [], [], [], []
    meta = []
    for i, r in enumerate(data):
        if r["split"] != "test":
            continue
        for s in r["scores"]:
            ext.append(list(s["prompt_attention_score"].values())[:N_FEAT])
            par.append(list(s["parameter_knowledge_scores"].values())[:N_FEAT])
            lab.append(s["hallucination_label"])
            resp.append(i)
        meta.append({"i": i, "source_id": r["source_id"], "n_chunks": len(r["scores"]),
                     "words": len(r["response"].split()), "chars": len(r["response"])})
    return (np.array(ext, float), np.array(par, float), np.array(lab, int),
            np.array(resp), meta)


def auc(y, s):
    """Rank-based AUROC (ties averaged), same value as sklearn."""
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def rank_features(ext, par, lab):
    """chunk_level_reg.calculate_auc_pcc + the sorted(..., reverse=True) in calculate_auc_pcc_32_32."""
    a_ext = [(roc_auc_score(1 - lab, ext[:, k]), f"external_similarity_{k}", k) for k in range(N_FEAT)]
    a_par = [(roc_auc_score(lab, par[:, k]), f"parameter_knowledge_difference_{k}", k) for k in range(N_FEAT)]
    # The original sorts (auc, column-name) tuples; ties break on the name string.
    o_ext = [k for _, _, k in sorted(a_ext, reverse=True)]
    o_par = [k for _, _, k in sorted(a_par, reverse=True)]
    return o_ext, o_par


def chunk_score(ext, par, o_ext, o_par, i, j, k, m, scale_from=None):
    """Sum top-i/top-j, min-max scale (fit on scale_from rows), m*par - k*ext."""
    es = ext[:, o_ext[:i]].sum(1)
    ps = par[:, o_par[:j]].sum(1)
    if scale_from is None:
        scale_from = np.ones(len(es), bool)
    emin, emax = es[scale_from].min(), es[scale_from].max()
    pmin, pmax = ps[scale_from].min(), ps[scale_from].max()
    return m * (ps - pmin) / (pmax - pmin) - k * (es - emin) / (emax - emin)


def response_level(score, lab, resp, rows=None):
    """Mean chunk score and max label per response (the grouped AUC the paper reports)."""
    if rows is None:
        rows = np.ones(len(score), bool)
    ids = np.unique(resp[rows])
    s = np.array([score[rows & (resp == r)].mean() for r in ids])
    y = np.array([lab[rows & (resp == r)].max() for r in ids])
    return ids, s, y


def folds(ids, seed, n=5):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ids)
    return [set(perm[f::n]) for f in range(n)]


def heldout(ext, par, lab, resp, seed, reselect=False):
    """Outer 5-fold grouped by response: ranking + scalers (+ optionally i,j,k) fit on train folds."""
    ids = np.unique(resp)
    oof = {}
    fold_aucs = []
    for test in folds(ids, seed):
        te = np.isin(resp, list(test))
        tr = ~te
        o_ext, o_par = rank_features(ext[tr], par[tr], lab[tr])
        i, j, k = I, J, K
        if reselect:
            i, j, k = inner_select(ext, par, lab, resp, tr, o_ext, o_par)
        sc = chunk_score(ext, par, o_ext, o_par, i, j, k, M, scale_from=tr)
        rid, s, y = response_level(sc, lab, resp, te)
        fold_aucs.append(auc(y, s))
        oof.update(zip(rid, s))
    rid = np.array(sorted(oof))
    s = np.array([oof[r] for r in rid])
    y = np.array([lab[resp == r].max() for r in rid])
    return rid, s, y, float(np.mean(fold_aucs))


def inner_select(ext, par, lab, resp, tr, o_ext, o_par):
    """Grid i,j in 1..32, k in 0.1..2.0 maximising training-fold response AUC."""
    ids = np.unique(resp[tr])
    A = np.zeros((len(ids), len(resp)))
    for n, r in enumerate(ids):
        A[n, resp == r] = 1
    A /= A.sum(1, keepdims=True)
    y = np.array([lab[resp == r].max() for r in ids])
    def norm_cum(x, order):
        c = np.cumsum(x[:, order], axis=1)
        lo, hi = c[tr].min(0), c[tr].max(0)
        return A @ ((c - lo) / (hi - lo))
    E = norm_cum(ext, o_ext)
    P = norm_cum(par, o_par)
    best = (-1, None)
    for i in range(1, N_FEAT + 1):
        for j in range(1, N_FEAT + 1):
            for k in np.round(np.arange(0.1, 2.01, 0.1), 1):
                a = auc(y, P[:, j - 1] - k * E[:, i - 1])
                if a > best[0]:
                    best = (a, (i, j, k))
    return best[1]


def boot_ci(y, s, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    n = len(y)
    while len(out) < N_BOOT:
        b = rng.integers(0, n, n)
        if 0 < y[b].sum() < n:
            out.append(auc(y[b], s[b]))
    return np.percentile(out, [2.5, 97.5])


def shortcut(X, y, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    p = np.zeros(len(y))
    for f in range(5):
        te = perm[f::5]
        tr = np.setdiff1d(perm, te)
        mdl = LogisticRegression(max_iter=5000).fit(X[tr], y[tr])
        p[te] = mdl.predict_proba(X[te])[:, 1]
    return auc(y, p)


def main():
    ext, par, lab, resp, meta = load(sys.argv[1])
    out = {"n_chunks": len(lab), "n_responses": len(np.unique(resp)),
           "chunk_halluc_rate": float(lab.mean())}

    # 1. Reimplementation gate.
    o_ext, o_par = rank_features(ext, par, lab)
    sc = chunk_score(ext, par, o_ext, o_par, I, J, K, M)
    rid, s, y = response_level(sc, lab, resp)
    insample = auc(y, s)
    out["response_halluc_rate"] = float(y.mean())
    out["insample_auc"] = insample
    out["reproduces_published"] = bool(abs(insample - PUBLISHED) < 1e-9)
    out["insample_chunk_auc"] = auc(lab, sc)
    out["insample_ranking"] = {"heads": [int(x) for x in o_ext[:I]], "layers": [int(x) for x in o_par[:J]]}
    if not out["reproduces_published"]:
        print(json.dumps(out, indent=1))
        sys.exit("reimplementation does not reproduce the published AUC; stopping (prereg step 1)")

    # 2-3. Held-out, published i,j,k,m.
    pooled, perfold, cis, chunk_ho = [], [], [], []
    for seed in SEEDS:
        rid, s, y, fa = heldout(ext, par, lab, resp, seed)
        pooled.append(auc(y, s))
        perfold.append(fa)
        cis.append(boot_ci(y, s, seed))
    out["heldout_auc_mean"] = float(np.mean(pooled))
    out["heldout_auc_seed_range"] = [float(min(pooled)), float(max(pooled))]
    out["heldout_auc_ci_mean"] = np.mean(cis, axis=0).tolist()
    out["heldout_perfold_auc_mean"] = float(np.mean(perfold))
    out["optimism"] = PUBLISHED - out["heldout_auc_mean"]

    # 4a. i,j,k re-selected inside training folds (5 seeds; descriptive).
    re = []
    for seed in range(5):
        _, s, y, _ = heldout(ext, par, lab, resp, seed, reselect=True)
        re.append(auc(y, s))
    out["heldout_auc_reselect_ijk_mean"] = float(np.mean(re))

    # 4c. Random heads/layers (no selection), full-set scaling.
    rng = np.random.default_rng(0)
    rnd = []
    for _ in range(200):
        oe = list(rng.permutation(N_FEAT))
        op = list(rng.permutation(N_FEAT))
        sc = chunk_score(ext, par, oe, op, I, J, K, M)
        _, s_, y_ = response_level(sc, lab, resp)
        rnd.append(auc(y_, s_))
    out["random_selection_auc_mean"] = float(np.mean(rnd))
    out["random_selection_auc_p2_5_97_5"] = np.percentile(rnd, [2.5, 97.5]).tolist()

    # 4d. Shortcut baselines (response level, 5-fold CV over responses, 20 seeds).
    ids = np.unique(resp)
    y_r = np.array([lab[resp == r].max() for r in ids])
    mrow = {m["i"]: m for m in meta}
    feats = {
        "n_chunks": [[mrow[r]["n_chunks"]] for r in ids],
        "log_words": [[np.log1p(mrow[r]["words"])] for r in ids],
    }
    if len(sys.argv) > 2:
        src = {}
        for line in open(sys.argv[2]):
            d = json.loads(line)
            src[d["source_id"]] = d["task_type"]
        types = sorted({src[mrow[r]["source_id"]] for r in ids})
        tt = [[src[mrow[r]["source_id"]] == t for t in types] for r in ids]
        feats["task_type"] = tt
        feats["task_type+log_words+n_chunks"] = [a + b + c for a, b, c in
                                                 zip(tt, feats["log_words"], feats["n_chunks"])]
        out["task_type_counts"] = {t: int(sum(src[mrow[r]["source_id"]] == t for r in ids)) for t in types}
    out["shortcut_auc"] = {name: float(np.mean([shortcut(np.array(X, float), y_r, sd) for sd in SEEDS]))
                           for name, X in feats.items()}
    out["shortcut_raw_auc"] = {name: float(auc(y_r, np.array(X, float)[:, 0]))
                               for name, X in feats.items() if name in ("n_chunks", "log_words")}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
