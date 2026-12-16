"""Steps 1 and 2 of GATE_redeep_13B_15Dec.md on our re-implemented Llama-2-13B chunk scores.

Same code as the 7B audit (audit.py, paired_ci.py); only the released 13B setting changes:
(i, j, k, m) = (9, 3, 1.8, 1), published in-sample response AUROC 0.8244.
Usage: python -I step12_13b.py scores_13B.jsonl source_info.jsonl audit_dir > step12_13B.json
"""
import contextlib
import io
import json
import sys

import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1])]
tmp = sys.argv[1] + ".as_list.json"
json.dump(rows, open(tmp, "w"))
sys.path.insert(0, sys.argv[3])
import audit as A  # noqa: E402
import paired_ci as P  # noqa: E402

A.I, A.J, A.K, A.M = 9, 3, 1.8, 1
PUB13 = 0.8244

ext, par, lab, resp, meta = A.load(tmp)
out = {"n_responses": len(meta), "n_chunks": int(len(lab)),
       "n_hallucinated_responses": int(sum(lab[resp == r].max() for r in np.unique(resp))),
       "setting": [A.I, A.J, A.K, A.M], "published": PUB13}

# Step 1: in-sample, released setting
o_ext, o_par = A.rank_features(ext, par, lab)
sc = A.chunk_score(ext, par, o_ext, o_par, A.I, A.J, A.K, A.M)
_, s, y = A.response_level(sc, lab, resp)
out["step1_insample_auc"] = float(A.auc(y, s))
out["step1_ranking"] = {"heads": [int(x) for x in o_ext[:A.I]], "layers": [int(x) for x in o_par[:A.J]]}
out["step1_R_pass"] = abs(out["step1_insample_auc"] - PUB13) <= 0.02

# Held-out ReDeEP (published counts kept), 20 seeds
ho = [A.heldout(ext, par, lab, resp, seed) for seed in A.SEEDS]
pooled = [float(A.auc(y_, s_)) for _, s_, y_, _ in ho]
out["heldout_auc_pooled_mean"] = float(np.mean(pooled))
out["heldout_auc_pooled_range"] = [min(pooled), max(pooled)]
out["heldout_auc_foldmean_mean"] = float(np.mean([f for *_, f in ho]))
out["optimism_insample_minus_heldout"] = out["step1_insample_auc"] - out["heldout_auc_pooled_mean"]

# AUROCs of each arm on the metadata model's test folds (fold mean, mean over seeds), descriptive
src = {json.loads(l)["source_id"]: json.loads(l)["task_type"] for l in open(sys.argv[2])}
mrow = {m["i"]: m for m in meta}
arms = {"redeep": [], "meta": [], "meta_plus_redeep": []}
for seed, (rid, s_, y_, _) in zip(A.SEEDS, ho):
    task = np.array([src[mrow[r]["source_id"]] for r in rid])
    tt = np.array([[t == u for u in sorted(set(task))] for t in task], float)
    lw = np.array([[np.log1p(mrow[r]["words"]), mrow[r]["n_chunks"]] for r in rid], float)
    mf = P.fold_preds(np.hstack([tt, lw]), y_, seed)
    bf = P.fold_preds(np.hstack([tt, lw, s_[:, None]]), y_, seed)
    arms["meta"].append(np.mean([A.auc(y_[te], p) for te, p in mf]))
    arms["meta_plus_redeep"].append(np.mean([A.auc(y_[te], p) for te, p in bf]))
    arms["redeep"].append(np.mean([A.auc(y_[te], s_[te]) for te, _ in mf]))
out["arms_foldmean_auc"] = {k: float(np.mean(v)) for k, v in arms.items()}

# Step 2: paired CIs, exactly paired_ci.main with the 13B globals
buf = io.StringIO()
sys.argv = [sys.argv[0], tmp, sys.argv[2]]
with contextlib.redirect_stdout(buf):
    P.main()
step2 = json.loads(buf.getvalue())
out["step2"] = step2
lo, hi = step2["redeep_minus_meta"]["ci_mean"]
out["step2_outcome"] = "H2 ReDeEP better" if lo > 0 else ("H3 ReDeEP worse" if hi < 0 else "H1 indistinguishable")
print(json.dumps(out, indent=1))
