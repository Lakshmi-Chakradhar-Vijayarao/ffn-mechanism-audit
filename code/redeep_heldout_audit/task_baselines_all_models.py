"""Gate A: task-only baselines on all six RAGTruth test sets (labels only; no detector scores).

A response is hallucinated if its RAGTruth `labels` list is non-empty.
Usage: python -I task_baselines_all_models.py <response.jsonl> <source_info.jsonl>
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
import audit as A  # noqa: E402


def cv(X, y, seed):
    """Returns (per-fold mean AUROC, pooled out-of-fold predictions)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    per, oof = [], np.zeros(len(y))
    for f in range(5):
        te = perm[f::5]
        tr = np.setdiff1d(perm, te)
        oof[te] = LogisticRegression(max_iter=5000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        per.append(A.auc(y[te], oof[te]))
    return float(np.mean(per)), oof


def main():
    src = {}
    for l in open(sys.argv[2]):
        d = json.loads(l)
        src[d["source_id"]] = d["task_type"]
    rows = defaultdict(list)
    for l in open(sys.argv[1]):
        d = json.loads(l)
        if d["split"] == "test":
            rows[d["model"]].append((src[d["source_id"]], int(len(d["labels"]) > 0), len(d["response"].split())))
    out = {}
    for model, r in sorted(rows.items()):
        task = np.array([t for t, _, _ in r])
        y = np.array([h for _, h, _ in r])
        w = np.array([n for _, _, n in r], float)
        types = sorted(set(task))
        rate = {t: float(y[task == t].mean()) for t in types}
        d2t = (task == "Data2txt").astype(float)
        tt = np.array([[t == u for u in types] for t in task], float)
        out[model] = {
            "n": len(y), "halluc_rate": float(y.mean()),
            "rate_by_task": rate, "n_by_task": {t: int((task == t).sum()) for t in types},
            "data2txt_flag_auc": float(A.auc(y, d2t)),
            "data2txt_flag_ci": A.boot_ci(y, d2t).tolist(),
            "task_rate_auc": float(A.auc(y, np.array([rate[t] for t in task]))),
            "log_words_auc": float(A.auc(y, np.log1p(w))),
        }
        X = np.hstack([tt, np.log1p(w)[:, None]])
        runs = [cv(X, y, s) for s in A.SEEDS]
        out[model]["task_logwords_cv_perfold"] = float(np.mean([r[0] for r in runs]))
        out[model]["task_logwords_cv_pooled"] = float(np.mean([A.auc(y, r[1]) for r in runs]))
        out[model]["task_logwords_cv_pooled_ci_mean"] = np.mean([A.boot_ci(y, r[1], s) for s, r in zip(A.SEEDS, runs)],
                                                                axis=0).tolist()
    m = [v for v in out.values()]
    out["_gate"] = {"llama2_7b_sanity_ok": abs(out["llama-2-7b-chat"]["data2txt_flag_auc"] - 0.712) < 0.005,
                    "n_models_lower_ci_gt_0.60": int(sum(v["data2txt_flag_ci"][0] > 0.60 for v in m))}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
