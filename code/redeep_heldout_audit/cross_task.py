"""Gates B and C: cross-task transfer and within-task (nested) ranking of ReDeEP's heads and layers.

B: rank on all chunks of source task s (published counts 3/4, k=0.6, scaler fit on s), score
   target task t, response-level AUROC within t with bootstrap CI. Top-set Jaccard between tasks,
   against split-half Jaccard within a task (200 random disjoint halves of responses).
C: within each task, 5-fold CV grouped by response and stratified by label (20 seeds); ranking and
   scaler fit on training folds only. C2 re-chooses i,j,k inside training folds (5 seeds).
Usage: python -I cross_task.py <llama2_7B_response_chunk.json> <source_info.jsonl>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
import audit as A  # noqa: E402

N_HALF = 200


def top_sets(ext, par, lab, rows):
    oe, op = A.rank_features(ext[rows], par[rows], lab[rows])
    return set(oe[:A.I]), set(op[:A.J])


def jac(a, b):
    return len(a & b) / len(a | b)


def score_on(ext, par, lab, resp, train, test, i=A.I, j=A.J, k=A.K, order=None):
    oe, op = order if order else A.rank_features(ext[train], par[train], lab[train])
    sc = A.chunk_score(ext, par, oe, op, i, j, k, A.M, scale_from=train)
    _, s, y = A.response_level(sc, lab, resp, test)
    return s, y


def strat_folds(ids, yr, seed):
    rng = np.random.default_rng(seed)
    pos = rng.permutation(ids[yr == 1])
    neg = rng.permutation(ids[yr == 0])
    return [set(pos[f::5]) | set(neg[f::5]) for f in range(5)]


def main():
    ext, par, lab, resp, meta = A.load(sys.argv[1])
    src = {json.loads(l)["source_id"]: json.loads(l)["task_type"] for l in open(sys.argv[2])}
    task_of = {m["i"]: src[m["source_id"]] for m in meta}
    ctask = np.array([task_of[r] for r in resp])
    tasks = sorted(set(ctask))
    out = {"B_transfer": {}, "B_jaccard": {}, "C_within": {}}

    # B: transfer AUROCs
    for s in tasks:
        for t in tasks:
            tr, te = ctask == s, ctask == t
            sc, y = score_on(ext, par, lab, resp, tr, te)
            out["B_transfer"][f"{s}->{t}"] = {"auc": float(A.auc(y, sc)), "ci": A.boot_ci(y, sc).tolist(),
                                             "in_sample": s == t}
    # B: Jaccard, full-task and matched-n split halves
    full = {t: top_sets(ext, par, lab, ctask == t) for t in tasks}
    rng = np.random.default_rng(0)
    halves = {}
    for t in tasks:
        ids = np.unique(resp[ctask == t])
        hs = []
        for _ in range(N_HALF):
            p = rng.permutation(ids)
            a, b = p[: len(p) // 2], p[len(p) // 2:]
            hs.append((top_sets(ext, par, lab, np.isin(resp, a)), top_sets(ext, par, lab, np.isin(resp, b))))
        halves[t] = hs
    for t in tasks:
        wh = [jac(a[0], b[0]) for a, b in halves[t]]
        wl = [jac(a[1], b[1]) for a, b in halves[t]]
        out["B_jaccard"][f"within_{t}_splithalf"] = {
            "heads_mean": float(np.mean(wh)), "heads_p2_5": float(np.percentile(wh, 2.5)),
            "layers_mean": float(np.mean(wl)), "layers_p2_5": float(np.percentile(wl, 2.5))}
    for n, s in enumerate(tasks):
        for t in tasks[n + 1:]:
            xh = [jac(halves[s][q][0][0], halves[t][q][0][0]) for q in range(N_HALF)]
            xl = [jac(halves[s][q][0][1], halves[t][q][0][1]) for q in range(N_HALF)]
            out["B_jaccard"][f"{s}|{t}"] = {
                "heads_full": jac(full[s][0], full[t][0]), "layers_full": jac(full[s][1], full[t][1]),
                "heads_halfhalf_mean": float(np.mean(xh)), "layers_halfhalf_mean": float(np.mean(xl))}
    out["B_top_sets_full"] = {t: {"heads": sorted(int(x) for x in full[t][0]),
                                  "layers": sorted(int(x) for x in full[t][1])} for t in tasks}

    # C: within-task nested
    for t in tasks:
        rows = ctask == t
        ids = np.unique(resp[rows])
        yr = np.array([lab[resp == r].max() for r in ids])
        ins_s, ins_y = score_on(ext, par, lab, resp, rows, rows)
        c1, c1ci, c2 = [], [], []
        for seed in A.SEEDS:
            oof = {}
            for test in strat_folds(ids, yr, seed):
                te = np.isin(resp, list(test))
                tr = rows & ~te
                s_, _ = score_on(ext, par, lab, resp, tr, te)
                oof.update(zip(np.unique(resp[te]), s_))
            rid = np.array(sorted(oof))
            s_ = np.array([oof[r] for r in rid])
            y_ = np.array([lab[resp == r].max() for r in rid])
            c1.append(A.auc(y_, s_))
            c1ci.append(A.boot_ci(y_, s_, seed))
        for seed in range(5):
            oof = {}
            for test in strat_folds(ids, yr, seed):
                te = np.isin(resp, list(test))
                tr = rows & ~te
                oe, op = A.rank_features(ext[tr], par[tr], lab[tr])
                i, j, k = A.inner_select(ext, par, lab, resp, tr, oe, op)
                s_, _ = score_on(ext, par, lab, resp, tr, te, i, j, k, order=(oe, op))
                oof.update(zip(np.unique(resp[te]), s_))
            rid = np.array(sorted(oof))
            c2.append(A.auc(np.array([lab[resp == r].max() for r in rid]), np.array([oof[r] for r in rid])))
        out["C_within"][t] = {"n": int(len(ids)), "n_halluc": int(yr.sum()),
                              "insample_auc": float(A.auc(ins_y, ins_s)),
                              "C1_heldout_mean": float(np.mean(c1)),
                              "C1_seed_range": [float(min(c1)), float(max(c1))],
                              "C1_ci_mean": np.mean(c1ci, axis=0).tolist(),
                              "C2_reselect_mean": float(np.mean(c2)),
                              "C2_seed_range": [float(min(c2)), float(max(c2))]}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
