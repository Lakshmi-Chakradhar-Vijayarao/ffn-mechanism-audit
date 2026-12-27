"""Gate G (paper_D/GATE_generators_25Dec.md): pooled / within / between pair AUROC for the two text-only
detectors and a task+length metadata model on each RAGTruth generator.
Usage: python -I generators.py <response.jsonl> <source_info.jsonl> <ragtruth_finetuned_scores.json> > out.json
"""
import json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

R = {str(r["id"]): r for r in map(json.loads, open(sys.argv[1]))}
task_of = {str(json.loads(l)["source_id"]): json.loads(l)["task_type"] for l in open(sys.argv[2])}
F = json.load(open(sys.argv[3]))
GENS = ["llama-2-7b-chat", "gpt-3.5-turbo-0613", "gpt-4-0613", "llama-2-13b-chat", "llama-2-70b-chat", "mistral-7B-instruct"]

def cmat(sp, sn):
    return (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])
def pauc(C, wp, wn, masks=None):
    if masks is None:
        return float(wp @ C @ wn) / float(wp.sum() * wn.sum())
    a = b = 0.0
    for mp, mn in masks:
        u, v = wp * mp, wn * mn; a += float(u @ C @ v); b += float(u.sum() * v.sum())
    return a / b

out = {}
for g in GENS:
    idx = [i for i, r in enumerate(F["responses"]) if r["model"] == g]
    rr = [R[str(F["responses"][i]["id"])] for i in idx]
    y = np.array([int(len(r["labels"]) > 0) for r in rr])
    task = np.array([task_of[str(r["source_id"])] for r in rr]); T = sorted(set(task))
    lw = np.log1p([len(r["response"].split()) for r in rr])
    X = np.c_[np.array([[t == u for u in T] for t in task], float), lw]
    meta = np.zeros(len(y))
    for seed in range(20):
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            meta[b] += LogisticRegression(max_iter=5000).fit(X[a], y[a]).predict_proba(X[b])[:, 1] / 20
    S = {"lettucedetect": np.array(F["lettucedetect"]["scores"], float)[idx], "hhem": np.array(F["hhem"]["scores"], float)[idx], "meta": meta}
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    SAME = [((task[pos] == t).astype(float), (task[neg] == t).astype(float)) for t in T]
    C = {k: cmat(v[pos], v[neg]) for k, v in S.items()}
    def stat(wp, wn):
        o = {}
        for k in S:
            po = pauc(C[k], wp, wn); wi = pauc(C[k], wp, wn, SAME)
            num = float(wp @ C[k] @ wn) - sum(float((wp * a) @ C[k] @ (wn * b)) for a, b in SAME)
            den = float(wp.sum() * wn.sum()) - sum(float((wp * a).sum() * (wn * b).sum()) for a, b in SAME)
            o[f"{k}_pooled"], o[f"{k}_within"], o[f"{k}_between"], o[f"{k}_gap"] = po, wi, num / den, po - wi
        return o
    pt = stat(np.ones(len(pos)), np.ones(len(neg)))
    rng = np.random.default_rng(12345); n = len(y); boots = []
    for _ in range(2000):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        boots.append(stat(w[pos], w[neg]))
    res = {k: {"point": v, "ci": np.percentile([b[k] for b in boots], [2.5, 97.5]).tolist()} for k, v in pt.items()}
    res["n"] = int(n); res["n_pos"] = int(len(pos))
    res["per_task"] = {t: {"n": int((task == t).sum()), "pos": int(y[task == t].sum()), "neg": int((1 - y[task == t]).sum())} for t in T}
    res["between_share"] = 1 - sum(float(a.sum() * b.sum()) for a, b in SAME) / (len(pos) * len(neg))
    out[g] = res
print(json.dumps(out, indent=1))
