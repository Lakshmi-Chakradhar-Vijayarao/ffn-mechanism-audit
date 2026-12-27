"""Gate P (paper_D/GATE_paired_24Dec.md): reanalysis_x.py plus paired readouts over the same bootstrap draws.

Gate X (paper_D/GATE_extension_detectors_DRAFT_20Dec.md): reanalysis3.py generalised to any number of detectors.

Identical to reanalysis3.py except that the detectors are read from the score file:
every top-level key other than "responses" is a detector with a "scores" list aligned to "responses".
On the Gate R3 score file it reproduces r3_P2_L.json exactly (checked 20 Dec 2026).

Original docstring: positive control (P2), length control (L), tool CSV (P1), power (W).

Usage:
  python -I reanalysis3.py P <redeep_7B.json> <source_info.jsonl> <finetuned_scores.json> <ragtruth_response.jsonl> <out.csv> > p.json
  python -I reanalysis3.py W <in7.csv> <out_dir> <target> <n_sims>      # writes datasets + runs the tool, prints JSON
"""
import csv
import json
import os
import subprocess
import sys

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.environ.get("AUDIT_DIR", os.path.dirname(os.path.abspath(__file__))))
import audit as A  # noqa: E402

I, J, K, M = 3, 4, 0.6, 1  # 7B setting, as in Gates R and R2
SEEDS = range(20)
N_BOOT = int(os.environ.get("NBOOT", 2000))  # smoke test only; readouts use 2000
TOOL = ["baseline-increment", "--label", "hallucinated", "--group", "response",
        "--baselines", "task_type,log_words,n_chunks", "--strata", "task_type", "--perm-strata", "task_type"]


def cmat(sp, sn):
    return (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])


def nd(C, wp, wn, masks=None):
    """Numerator/denominator of the weighted pair AUROC over pairs in the union of outer-product masks [(mp, mn)]."""
    if masks is None:
        return float(wp @ C @ wn), float(wp.sum() * wn.sum())
    a = b = 0.0
    for mp, mn in masks:
        u, v = wp * mp, wn * mn
        a += float(u @ C @ v)
        b += float(u.sum() * v.sum())
    return a, b


def pair_auc(C, wp, wn, masks=None, minus=None):
    a, b = nd(C, wp, wn, masks)
    if minus is not None:
        a2, b2 = nd(C, wp, wn, minus)
        a, b = a - a2, b - b2
    return a / b


def resid(s, lw, task, tr, te):
    """Residualise s on log words within each task; regression fitted on training rows only."""
    out = np.zeros(len(te))
    for t in np.unique(task):
        a, b = tr[task[tr] == t], te[task[te] == t]
        lr = LinearRegression().fit(lw[a, None], s[a])
        out[np.isin(te, b)] = s[b] - lr.predict(lw[b, None])
    return out


def mode_p():
    ext, par, lab, resp, meta = A.load(sys.argv[2])
    src = {json.loads(l)["source_id"]: json.loads(l)["task_type"] for l in open(sys.argv[3])}
    rid = np.unique(resp)
    mrow = {m["i"]: m for m in meta}
    y = np.array([lab[resp == r].max() for r in rid])
    task = np.array([src[mrow[r]["source_id"]] for r in rid])
    tt = np.array([[t == u for u in sorted(set(task))] for t in task], float)
    lw = np.array([np.log1p(mrow[r]["words"]) for r in rid])
    nc = np.array([mrow[r]["n_chunks"] for r in rid], float)
    X = np.hstack([tt, lw[:, None], nc[:, None]])

    # join fine-tuned scores by source_id (llama-2-7b-chat response for that source)
    fs = json.load(open(sys.argv[4]))
    key = {(str(r["source_id"]), r["model"]): i for i, r in enumerate(fs["responses"])}
    idx = np.array([key[(str(mrow[r]["source_id"]), "llama-2-7b-chat")] for r in rid])
    rt = {}
    for l in open(sys.argv[5]):
        r = json.loads(l)
        rt[str(r["id"])] = int(len(r["labels"]) > 0)
    y_rt = np.array([rt[str(fs["responses"][i]["id"])] for i in idx])
    assert (y_rt == y).all(), "label mismatch"
    names = [k for k in fs if k != "responses"]
    fixed = {n: np.array(fs[n]["scores"], float)[idx] for n in names}

    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    tasks = sorted(set(task))
    SAME = [((task[pos] == t).astype(float), (task[neg] == t).astype(float)) for t in tasks]
    dets = ["redeep"] + names

    seeds = []
    for seed in SEEDS:
        fold_id = np.zeros(len(rid), int)
        oof = {k: np.zeros(len(rid)) for k in ["meta"] + dets + [f"both_{d}" for d in dets] + [f"res_{d}" for d in dets]}
        for f, (tr_i, te_i) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)):
            fold_id[te_i] = f
            tr_rows = np.isin(resp, rid[tr_i])
            oe, op = A.rank_features(ext[tr_rows], par[tr_rows], lab[tr_rows])
            sc = A.chunk_score(ext, par, oe, op, I, J, K, M, scale_from=tr_rows)
            s_all = {"redeep": np.array([sc[resp == r].mean() for r in rid]), **fixed}
            oof["meta"][te_i] = LogisticRegression(max_iter=5000).fit(X[tr_i], y[tr_i]).predict_proba(X[te_i])[:, 1]
            for d in dets:
                s = s_all[d]
                oof[d][te_i] = s[te_i]
                Xb = np.hstack([X, s[:, None]])
                oof[f"both_{d}"][te_i] = LogisticRegression(max_iter=5000).fit(Xb[tr_i], y[tr_i]).predict_proba(Xb[te_i])[:, 1]
                oof[f"res_{d}"][te_i] = resid(s, lw, task, tr_i, te_i)
        C = {k: cmat(v[pos], v[neg]) for k, v in oof.items()}
        Ff = [[((fold_id[pos] == f).astype(float), (fold_id[neg] == f).astype(float))] for f in range(5)]
        seeds.append({"C": C, "Ff": Ff})
        if seed == 0:
            red_mean_acc = []
        red_mean_acc.append(oof["redeep"])
    Cbar = {k: np.mean([s["C"][k] for s in seeds], 0) for k in seeds[0]["C"]}

    # P1 input CSV: in7 columns + fixed scores
    with open(sys.argv[6], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["response", "redeep_heldout_score"] + names + ["hallucinated", "task_type", "log_words", "n_chunks"])
        rm = np.mean(red_mean_acc, 0)
        for i in range(len(rid)):
            w.writerow([int(rid[i]), repr(float(rm[i]))] + [repr(float(fixed[n][i])) for n in names] +
                       [int(y[i]), task[i], repr(float(lw[i])), int(nc[i])])


    def stats(wp, wn):
        out = {}
        for d in dets:
            d1, d2 = [], []
            for s in seeds:
                pm = np.array([pair_auc(s["C"]["meta"], wp, wn, F) for F in s["Ff"]])
                pd_ = np.array([pair_auc(s["C"][d], wp, wn, F) for F in s["Ff"]])
                pb = np.array([pair_auc(s["C"][f"both_{d}"], wp, wn, F) for F in s["Ff"]])
                d1.append(np.mean(pd_ - pm))
                d2.append(np.mean(pb - pm))
            m, a, b = (pair_auc(Cbar[k], wp, wn) for k in ("meta", d, f"both_{d}"))
            out.update({f"{d}_perfold_d1": np.mean(d1), f"{d}_perfold_d2": np.mean(d2),
                        f"{d}_pooled": a, f"{d}_pooled_d1": a - m, f"{d}_pooled_d2": b - m,
                        f"{d}_between": pair_auc(Cbar[d], wp, wn, None, SAME), f"{d}_within": pair_auc(Cbar[d], wp, wn, SAME),
                        f"{d}_within_lengthresid": pair_auc(Cbar[f"res_{d}"], wp, wn, SAME)})
            for t in tasks:
                out[f"{d}_task_{t}"] = pair_auc(Cbar[d], wp, wn, [SAME[tasks.index(t)]])
        out["meta_pooled"] = pair_auc(Cbar["meta"], wp, wn)
        return out

    point = stats(np.ones(len(pos)), np.ones(len(neg)))
    brng = np.random.default_rng(12345)
    boots, n = [], len(rid)
    for _ in range(N_BOOT):
        wgt = np.bincount(brng.integers(0, n, n), minlength=n).astype(float)
        boots.append(stats(wgt[pos], wgt[neg]))
    one_p, one_n = np.ones(len(pos)), np.ones(len(neg))
    res = {"n": int(n), "n_pos": int(len(pos)), "within_pair_weight": nd(Cbar["meta"], one_p, one_n, SAME)[1] / (len(pos) * len(neg))}
    for k, v in point.items():
        res[k] = {"point": float(v), "ci": np.percentile([b[k] for b in boots], [2.5, 97.5]).tolist()}
    SIX = ["redeep", "tpa", "lumina", "raglens_llama", "lettucedetect", "hhem"]
    def derived(st, dets_):
        w = [st[f"{d}_within"] for d in dets_]; p = [st[f"{d}_pooled"] for d in dets_]
        return (max(w) - min(w)) - (max(p) - min(p)), (max(w) - min(w)) / (max(p) - min(p))
    def ci(v):
        return np.percentile(v, [2.5, 97.5]).tolist()
    def p2(v):
        v = np.asarray(v); return float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))
    pr = {}
    for tag, ds in (("six", SIX), ("five_no_redeep", SIX[1:])):
        d0, r0 = derived(point, ds); bd = [derived(b, ds) for b in boots]
        pr[tag] = {"D": {"point": d0, "ci": ci([x[0] for x in bd]), "p": p2([x[0] for x in bd])},
                   "ratio": {"point": r0, "ci": ci([x[1] for x in bd])}}
    for q in ("perfold_d2", "within"):
        raw = {}
        for d in SIX[1:]:
            v = [b[f"{d}_{q}"] - b[f"redeep_{q}"] for b in boots]
            raw[d] = {"point": point[f"{d}_{q}"] - point[f"redeep_{q}"], "ci": ci(v), "p": p2(v)}
        order = sorted(raw, key=lambda d: raw[d]["p"]); m = len(order); run = 0.0
        for i, d in enumerate(order):
            run = max(run, min(1.0, (m - i) * raw[d]["p"])); raw[d]["p_holm"] = run
        pr[f"minus_redeep_{q}"] = raw
    res["paired"] = pr
    print(json.dumps(res, indent=1))


def mode_w():
    import pandas as pd
    d = pd.read_csv(sys.argv[2])
    out_dir, target, n_sims = sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
    os.makedirs(out_dir, exist_ok=True)
    tasks = sorted(d.task_type.unique())
    X = np.column_stack([(d.task_type == t).astype(float) for t in tasks] + [d.log_words, d.n_chunks])
    y = d.hallucinated.values
    lr = LogisticRegression(max_iter=5000).fit(X, y)
    rng = np.random.default_rng(int(target * 1e4) + 7)

    def pop_inc(beta, nn=200000):
        r = np.random.default_rng(99)
        ix = r.integers(0, len(d), nn)
        f = lr.decision_function(X[ix])
        z = r.standard_normal(nn)
        yy = r.random(nn) < 1 / (1 + np.exp(-(f + beta * z)))
        return A.auc(yy.astype(int), f + beta * z) - A.auc(yy.astype(int), f)

    if target == 0:
        beta = 0.0
    else:
        lo, hi = 0.0, 5.0
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if pop_inc(mid) < target else (lo, mid)
        beta = (lo + hi) / 2
    res = {"target": target, "beta": beta, "pop_increment": float(pop_inc(beta)), "runs": []}
    for k in range(n_sims):
        ix = rng.integers(0, len(d), len(d))
        Xs = X[ix]
        f = lr.decision_function(Xs)
        z = rng.standard_normal(len(d))
        ys = (rng.random(len(d)) < 1 / (1 + np.exp(-(f + beta * z)))).astype(int)
        sim = pd.DataFrame({"response": np.arange(len(d)), "score": f + z, "hallucinated": ys,
                            "task_type": d.task_type.values[ix], "log_words": d.log_words.values[ix],
                            "n_chunks": d.n_chunks.values[ix]})
        p = os.path.join(out_dir, f"t{target}_{k}.csv")
        sim.to_csv(p, index=False)
        jp = p[:-4] + ".json"
        subprocess.run(TOOL + ["--score", "score", "--json", jp, p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            j = json.load(open(jp))
            res["runs"].append({"k": k, "increment": j["increment"], "ci": j["increment_ci"], "perm_p": j["increment_perm_p"],
                                "detected": bool(j["increment_ci"][0] > 0)})
        except Exception as e:  # recorded, not dropped silently
            res["runs"].append({"k": k, "error": repr(e)})
        os.remove(p)
    ok = [r for r in res["runs"] if "detected" in r]
    res["n_ok"] = len(ok)
    res["detection_rate"] = float(np.mean([r["detected"] for r in ok])) if ok else None
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"P": mode_p, "W": mode_w}[sys.argv[1]]()
